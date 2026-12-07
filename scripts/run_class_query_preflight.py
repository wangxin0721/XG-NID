"""Q0–Q2 1A: archived checks or full train/val streaming preflight, without updates."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

from filelock import FileLock
import numpy as np
import torch
from torch import nn
from torch_geometric.loader import DataLoader

from audit_packet_transitions import transition_fields
import class_candidate_evidence as prior
import ordered_error_overlap as overlap
import prepare_conditional_complement as sources
from launch_representation_diagnosis import publish_snapshot
from xgnid.class_query_preflight import ARMS, TOKEN_WIDTH, QueryCorrection, Transitions, validate_transitions, window_tokens
from xgnid.packet_temporal_specialization import PacketTemporalClassifier


OUTPUT = 'class_query_preflight_v1'
ARCHIVE_OUTPUT = 'class_query_preflight_archive_v1'
CODE = Path(__file__).resolve().parents[1]
COVERAGE = 'packet_temporal_specialization_v1'
PRIOR_RESULT = 'c5bb73d0b8bb4a58c7554a7300315aa94bcff4f7'
raw, archive, require = sources.raw, sources.archive, sources.require
FIELD_SCHEMA = {
    'partitions':['train','val'],'batch_size':16,
    'nodes':{'source':'Packet encoder relus2.packet, before all pooling', 'dtype':'float32', 'width':64},
    'edges':{'identity':'sorted unique existing Ordered-valid forward (p,p+1), same sample',
             'direction':'flow/contain/packet edge_attr[0] for each endpoint',
             'time_ms':'packet/link/packet edge_attr[0]',
             'payload_bytes':'flow/contain/packet edge_attr[3] for each endpoint',
             'stored_zero_policy':'retain stored zero in raw fields; mask as unknown in retrieval where upstream presence is unavailable',
             'invalid_field_policy':'Ordered eligibility excludes invalid or unverified endpoint/direction/time/payload edges'},
    'token_width':TOKEN_WIDTH,'two_step_default':False,
    'two_step_identity':'successive edges with shared middle node in the same sample',
    'candidate_source':'locked train-only eight-class Flow head, stable descending Top-2',
    'correction':'eight additive scores, usable only for a graph with a valid one-step edge',
    'publish':'identity/coverage and metrics only; extract H2 and edge fields by batch from locked graph inputs',
    'optimizer_updates':0,'test_access':False}


def make_arms(device):
    models = {n:QueryCorrection(n).requires_grad_(False).to(device).eval() for n in ARMS}
    assert_arms_match(models)
    return models


def assert_arms_match(models):
    one,two = models['Q1'].state_dict(),models['Q2'].state_dict()
    require(one.keys()==two.keys() and all(torch.equal(one[key],two[key]) for key in one),
            'Q1 and Q2 must have identical parameter shapes and initialization')


def profiles_from_layout(layout):
    groups = validate_transitions(layout).cpu().tolist()
    ptr = layout.packet_ptr.cpu().tolist()
    starts = [[] for _ in layout.lengths]
    # Edges in a segment are implicit from the lengths, so the receipt need not export raw values.
    for owner,src in zip(groups,layout.src.cpu().tolist()):
        starts[owner].append(src-ptr[owner])
    profiles = []
    stop = 0
    for i,connected in enumerate(starts):
        nodes = ptr[i+1]-ptr[i]
        valid = set(connected)
        cuts = [0] + [j for j in range(1,nodes) if j-1 not in valid] + [nodes] if nodes else [0]
        segments = [b-a for a,b in zip(cuts,cuts[1:])]
        start = stop
        stop = start + len(connected)
        absent = (~layout.known[start:stop]).sum(0).cpu().tolist()
        profiles.append({'packet_count':nodes,'segment_lengths':segments,'one_step':len(connected),
            'two_step':sum(max(0,n-2) for n in segments),
            'unknown_metadata_counts':dict(zip(('time','source_payload','destination_payload'),absent))})
    require(sum(r['two_step'] for r in profiles)==len(layout.two_left),'Two-step evidence count differs')
    return profiles


def raw_layout(batch):
    """Extract actual retained edge fields and exactly the legacy Ordered topology."""
    fields = transition_fields(batch)
    keep = np.flatnonzero(fields.valid)
    keep = keep[np.argsort(fields.src[keep],kind='stable')]
    src,dst,meta,lengths,_ = sources.locked.original.chronological_edges(batch)
    require(np.array_equal(src,fields.src[keep]) and np.array_equal(dst,fields.dst[keep]),
            'Raw fields did not align to the sorted Ordered edge indices')
    owners = fields.owner[src]
    paired = np.flatnonzero((dst[:-1]==src[1:]) & (owners[:-1]==owners[1:]))
    direction = np.column_stack((fields.direction[src],fields.direction[dst])).astype(np.int64)
    values = np.column_stack((fields.dt[keep],fields.payload[src],fields.payload[dst])).astype(np.float32)
    known = np.isfinite(values) & (values>0)
    layout = Transitions(batch['packet'].ptr.clone(),*(torch.from_numpy(x) for x in
                         (src,dst,lengths,direction,values,known,paired)))
    validate_transitions(layout)
    ordered = tuple(torch.from_numpy(x) for x in (src,dst,meta,lengths))
    return layout,ordered


def archived_layout(segments_by_graph):
    """Build valid endpoints from audited segments; per-edge metadata is unknown."""
    ptr,src,lengths = [0],[],[]
    for segments in segments_by_graph:
        start = ptr[-1]
        length_before = len(src)
        for count in segments:
            require(type(count) is int and count>0,'Invalid archived segment length')
            src.extend(range(start,start+count-1))
            start += count
        ptr.append(start)
        lengths.append(len(src)-length_before)
    src = torch.tensor(src,dtype=torch.long)
    dst = src+1
    lengths = torch.tensor(lengths,dtype=torch.long)
    group = torch.repeat_interleave(torch.arange(len(lengths)),lengths)
    two = torch.where((dst[:-1]==src[1:]) & (group[:-1]==group[1:]))[0]
    return Transitions(torch.tensor(ptr),src,dst,lengths,torch.full((len(src),2),-1,dtype=torch.long),
                       torch.full((len(src),3),torch.nan),torch.zeros(len(src),3,dtype=torch.bool),two)


@torch.inference_mode()
def check_zero(models, ordered, flow, candidates, nodes, layout, supplement=False):
    require(torch.isfinite(ordered).all().item() and torch.isfinite(flow).all().item(),'Nonfinite frozen scores')
    tokens,groups,lengths = window_tokens(nodes,layout,include_two_step=supplement)
    valid = layout.lengths>0
    result = {}
    for n,model in models.items():
        score = model(ordered,flow,candidates,tokens,groups,lengths,valid)
        require(torch.equal(score,ordered),'Zero-correction scores differ: '+n)
        result[n] = score.argmax(1).tolist()
    return result


def compare_profile(current, archived):
    require(current['packet_count']==archived['nodes'] and current['segment_lengths']==archived['segment_lengths']
            and current['one_step']==archived['valid_links'] and current['two_step']==archived['true_two_step_contexts'],
            'Raw Packet node or transition coverage differs from archive: '+archived['sample_id'])


def fold_id(rows):
    return archive.canonical_sha([(r['sample_id'],r['label']) for r in rows])


def load_coverage(repo, remote, source):
    files = [f'coverage/{part}{suffix}' for part in ('train','val') for suffix in ('.jsonl.gz','_receipt.json')]
    checkpoint = prior.snapshot(repo,remote,overlap.TEMPORAL,COVERAGE,files)
    parts = {}
    for part,size in (('train',107621),('val',13446)):
        path = f'coverage/{part}.jsonl.gz'
        receipt = checkpoint.json(f'coverage/{part}_receipt.json')
        current = checkpoint.rows(path)
        binding = receipt['binding']['source']
        require(len(current)==size and len({r['sample_id'] for r in current})==size
                and receipt['sha256']==checkpoint.verified[path]['sha256']
                and binding['source']==source['source_binding'] and binding['backbone_seed']==42
                and binding['sample_identity_sha256'][part]==receipt['binding']['cohort_sha256']==fold_id(current)
                and binding['source_weights']['joint_ordered']==source['selected_checkpoints']['Ordered']['checkpoint_sha256'],
                'Invalid locked cohort or packet coverage receipt: '+part)
        for r in current:
            overlap.packet_profile(r)
        parts[part] = current
    require({r['sample_id'] for r in parts['train']}.isdisjoint(r['sample_id'] for r in parts['val']),
            'Train and validation coverage overlap')
    return parts


def archive_inputs(repo, remote):
    aligned,source,metrics = overlap.load_inputs(repo,remote)
    overlap.calculate(aligned,source['class_order'],metrics)
    scope = prior.snapshot(repo,remote,PRIOR_RESULT,prior.OUTPUT,('validation_candidates.jsonl','summary.json'))
    result = [json.loads(line) for line in scope.data('validation_candidates.jsonl').splitlines()]
    labels = source['class_order']
    gold = prior.locked_score_rows(aligned,labels)
    require([(r['sample_id'],labels.index(r['true_class']),labels.index(r['ordered_prediction'])) for r in result]==gold,
            'Stage-0 candidate IDs, labels or source predictions differ')
    require(scope.json('summary.json')['ordered_replay']['ordered_checkpoint_sha256']
            ==source['selected_checkpoints']['Ordered']['checkpoint_sha256'],'Stage-0 source weight differs')
    conditional = prior.snapshot(repo,remote,prior.CONDITIONAL,prior.PHASE,
        ('provenance.json','projected_train_receipt.json','projected_val_receipt.json','projected_val.pt',
         prior.FLOW_PT,'preparation/selection.json','preparation/val_diagnosis.jsonl.gz'))
    diagnosis = prior.snapshot(repo,remote,prior.DIAGNOSIS,prior.REPRESENTATION,
        ('provenance.json','representations.pt','selection.json',prior.ORDERED_PT,
         'ordered_validation_replay.jsonl.gz','final_verification.json','publication/github_audit.json'))
    flow,top2,replay,flow_source = prior.evaluate_frozen(aligned,source,conditional,diagnosis)
    require([[labels[i] for i in indices] for indices in top2.tolist()]==[r['flow_top2'] for r in result],
            'Preserved Flow candidates differ from stage 0')
    packet_ids, packet_sources = prior.inspect_packet_cache(aligned,source,diagnosis)
    cache = diagnosis.tensor('representations.pt')
    require({r['sample_id'] for r in cache['queries']}==packet_ids,'Validation H2 identity mismatch')
    weights = conditional.tensor(prior.FLOW_PT)['state']
    teacher = nn.Linear(32,8).requires_grad_(False).eval()
    teacher.load_state_dict({name:weights['teacher_flow.'+name] for name in ('weight','bias')},strict=True)
    parts = load_coverage(repo,remote,source)
    require([(r['sample_id'],r['label']) for r in parts['val']]==[(sid,y) for sid,y,_ in gold],
            'Archived validation IDs differ from the Ordered lock')
    return {'coverage':parts,'source':source,'gold':gold,'flow_teacher':teacher,'validation_top2':top2,
            'validation_flow_scores':flow,'ordered_replay':replay,'teacher_source':flow_source,
            'packet_cache_scope':packet_sources,'node_cache':cache,
            'focus_ids':{r['sample_id'] for r in result if r['focus_common_error']}}


def archive_preflight(inputs):
    """Use real archived H2 nodes and true segment endpoints, with absent fields masked."""
    models = make_arms(torch.device('cpu'))
    cache = inputs['node_cache']
    full = {r['sample_id']:i for i,r in enumerate(inputs['coverage']['val'])}
    validation = {r['sample_id']:r for r in inputs['coverage']['val']}
    counts = {'graphs':0,'with_a_step':0,'without_a_step':0,'supplement_verified':True}
    for start in range(0,len(cache['queries']),16):
        rows = cache['queries'][start:start+16]
        indices = [full[r['sample_id']] for r in rows]
        profiles = [validation[r['sample_id']] for r in rows]
        layout = archived_layout([r['segment_lengths'] for r in profiles])
        for current,expected in zip(profiles_from_layout(layout),profiles):
            compare_profile(current,expected)
        h2 = torch.cat([r['features']['h2.packet'] for r in rows])
        ordered = torch.tensor([cache['ordered_predictions'][i]['log_probs'] for i in indices])
        for supplement in (False,True):
            result = check_zero(models,ordered,inputs['validation_flow_scores'][indices],inputs['validation_top2'][indices],
                                h2,layout,supplement)
            require(all(p==[inputs['gold'][i][2] for i in indices] for p in result.values()),'Archived zero-arm predictions differ')
        counts['graphs'] += len(rows)
        counts['with_a_step'] += int(layout.lengths.gt(0).sum())
        counts['without_a_step'] += int(layout.lengths.eq(0).sum())
    counts['focus_graphs'] = sum(r['sample_id'] in inputs['focus_ids'] for r in cache['queries'])
    require(counts['graphs']==649 and counts['focus_graphs']==72,'Invalid cached-arm replay coverage')
    return {**counts,'passed':True,'mode':'real cached H2 with archived segment endpoints; absent per-edge fields masked',
            'parameter_counts':{n:sum(p.numel() for p in m.parameters()) for n,m in models.items()}}


@torch.inference_mode()
def extract_batch(batch, model, teacher, device):
    """Reusable full-split streaming interface. This function never updates a tensor."""
    layout,ordered_topology = raw_layout(batch)
    captured = {}
    modules = {'h2':model.packet_encoder.relus2['packet'],'projection':model.fusion.flow_projection}
    hooks = [module.register_forward_hook(lambda _,__,out,key=key: captured.__setitem__(key,out))
             for key,module in modules.items()]
    try:
        topology = SimpleNamespace(base=tuple(t.to(device) for t in ordered_topology))
        reference = model(batch.to(device),topology)
    finally:
        for hook in hooks:
            hook.remove()
    require(set(captured)==set(modules),'Frozen Ordered hooks did not capture H2 and Flow projection')
    flow = teacher(captured['projection'])
    return reference,flow,prior.scores_to_top_two(flow),captured['h2'],layout


def immutable_from_archive(output, inputs):
    sources.immutable(output/'field_schema.json',FIELD_SCHEMA)
    code_hashes = {}
    for file in ('scripts/run_class_query_preflight.py','src/xgnid/class_query_preflight.py','scripts/launch_class_query_preflight.sh'):
        code_hashes[file] = hashlib.sha256((CODE/file).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
    payload = {'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=CODE,text=True).strip(),
               'code_sha256':code_hashes,'stage0_commit':PRIOR_RESULT,'cohort_sha256':
               {part:fold_id(rows) for part,rows in inputs['coverage'].items()},
               'backbone_seed':42,'ordered_epoch':191,'ordered_weight_sha256':inputs['ordered_replay']['ordered_checkpoint_sha256'],
               'flow_teacher_sha256':inputs['teacher_source']['weights_sha256']}
    sources.immutable(output/'preflight_binding.json',payload)
    return payload


def run_raw(repo, data_root, output, cached):
    settings = raw.read(sources.CONFIG)
    weights,protocol,_ = sources.lock(repo,output/'sources',settings,True)
    parent = sources.context(repo,data_root,output/'sources',settings,protocol,weights,42)
    _,source,models,data,rows,device,_,paths,binding,before,guard = parent
    for part in ('train','val'):
        require(fold_id(rows[part])==fold_id(cached['coverage'][part]),'Raw graph cohort/order differs: '+part)
    model = PacketTemporalClassifier(source,models['joint_ordered'],'P0').requires_grad_(False).to(device).eval()
    require(raw.state_digest(model.state_dict())==cached['node_cache']['binding']['initial_state_sha256'],
            'Frozen Ordered backbone differs from the representation archive')
    teacher = cached['flow_teacher'].to(device)
    arms = make_arms(device)
    frozen = {'Ordered':model,'Flow_head':teacher,**arms}
    hashes = {n:raw.state_digest(m.state_dict()) for n,m in frozen.items()}
    known_nodes = {r['sample_id']:r['features']['h2.packet'] for key in ('train','queries') for r in cached['node_cache'][key]}
    gold = [p for _,_,p in cached['gold']]
    for part in ('train','val'):
        aligned = []
        loader = DataLoader(raw.GraphRows(data,rows[part],part),batch_size=FIELD_SCHEMA['batch_size'],shuffle=False,num_workers=0)
        for step,batch in enumerate(loader,1):
            offset = len(aligned)
            expected = cached['coverage'][part][offset:offset+batch.num_graphs]
            require(list(zip(batch.sample_id,batch.y.view(-1).tolist()))==[(r['sample_id'],r['label']) for r in expected],
                    'Batch IDs and labels differ from audited order')
            ordered,flow,candidates,nodes,layout = extract_batch(batch,model,teacher,device)
            p0 = ordered.argmax(1).tolist()
            computed = check_zero(arms,ordered,flow,candidates,nodes,layout.to(device))
            profiles = profiles_from_layout(layout)
            if part=='val':
                end = offset+len(expected)
                require(p0==gold[offset:end] and torch.equal(candidates.cpu(),cached['validation_top2'][offset:end]),
                        'Raw Ordered validation predictions or fixed Flow candidates differ')
            for i,(profile,row) in enumerate(zip(profiles,expected)):
                compare_profile(profile,row)
                sid = row['sample_id']
                if sid in known_nodes:
                    actual = nodes[layout.packet_ptr[i]:layout.packet_ptr[i+1]].cpu()
                    require(actual.shape==known_nodes[sid].shape and torch.allclose(actual,known_nodes[sid],rtol=1e-5,atol=1e-5),
                            'Archived H2 tensor or Packet order differs: '+sid)
                aligned.append({'sample_id':sid,'label':row['label'],**profile,'cached_h2_match':sid in known_nodes,
                                'ordered':p0[i],'zero_arm_predictions':{n:p[i] for n,p in computed.items()}})
            if step==1 or step%200==0 or len(aligned)==len(rows[part]):
                raw.progress(output,'stream_'+part,samples=len(aligned),total=len(rows[part]))
        require(fold_id(aligned)==fold_id(rows[part]),'Incomplete streamed partition: '+part)
        raw.save_predictions(output/f'{part}_alignment.jsonl.gz',aligned)
    require(guard=={'train':107621,'val':13446,'test':0},'Unexpected real-graph access counts')
    require(all(raw.state_digest(m.state_dict())==hashes[n] and not any(p.grad is not None for p in m.parameters())
                and not any(component.training for component in m.modules()) for n,m in frozen.items()),
            'Frozen state changed during preflight')
    sources.locked.verify_frozen(source,models,before)
    sources.frozen.evaluation.verify_inputs(paths)
    return {'passed':True,'scope':'full_raw_train_val','raw_graph_reads':dict(guard),'validation_predictions_per_arm':13446,
            'validation_prediction_differences':dict.fromkeys(ARMS,0),'frozen_state_sha256':hashes,
            'cohort_sha256':{part:fold_id(rows[part]) for part in rows},'raw_source':binding['source'],
            'original_weights_and_bn_unchanged':True,'optimizer_updates':0,'test_access':False}


def audit(repo, remote, commit):
    names = ('preflight.json','field_schema.json','preflight_binding.json','train_alignment.jsonl.gz','val_alignment.jsonl.gz')
    result = prior.snapshot(repo,remote,commit,OUTPUT,names)
    saved = result.json('preflight.json')
    binding = result.json('preflight_binding.json')
    inputs = archive_inputs(repo,remote)
    require(saved['scope']=='full_raw_train_val' and saved['passed'] and saved['optimizer_updates']==0
            and saved['test_access'] is False and saved['raw_graph_reads']=={'train':107621,'val':13446,'test':0}
            and saved['original_weights_and_bn_unchanged'] and result.json('field_schema.json')==FIELD_SCHEMA,
            'The server preflight is incomplete or changed scope')
    require(binding['stage0_commit']==PRIOR_RESULT and binding['cohort_sha256']==saved['cohort_sha256']
            and binding['ordered_weight_sha256']==inputs['ordered_replay']['ordered_checkpoint_sha256']
            and binding['flow_teacher_sha256']==inputs['teacher_source']['weights_sha256']
            and saved['raw_source']==inputs['source']['source_binding'],'Archived preflight binding differs')
    for name,digest in binding['code_sha256'].items():
        blob = subprocess.check_output(['git','show',binding['code_commit']+':'+name],cwd=repo)
        require(hashlib.sha256(blob.replace(b'\r\n',b'\n')).hexdigest()==digest,'Preflight code differs from git: '+name)
    for part,expected in inputs['coverage'].items():
        rows = result.rows(f'{part}_alignment.jsonl.gz')
        require(fold_id(rows)==fold_id(expected)==saved['cohort_sha256'][part],'Published alignment identity differs')
        for i,(r,a) in enumerate(zip(rows,expected)):
            compare_profile(r,a)
            require(r['zero_arm_predictions']==dict.fromkeys(ARMS,r['ordered']), 'Published zero-arm replay differs')
            if part=='val':
                require(r['ordered']==inputs['gold'][i][2],'Published raw validation replay differs from locked Ordered')
    return {'result_commit':commit,'passed':True,'train_graph_alignment_rows':107621,'val_graph_alignment_rows':13446,
            'all_validation_zero_arm_predictions_verified':True,'optimizer_updates':0,'test_access':False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--data-root',type=Path)
    p.add_argument('--remote',default='origin')
    modes = p.add_mutually_exclusive_group()
    modes.add_argument('--archive-only',action='store_true')
    modes.add_argument('--audit',metavar='RESULT_COMMIT')
    p.add_argument('--publish',action='store_true')
    args = p.parse_args()
    repo = args.repo.resolve()
    remote = args.remote
    torch.set_num_threads(1)
    if args.audit:
        print(json.dumps(audit(repo,remote,args.audit)))
        return
    if args.archive_only and args.publish:
        p.error('--publish is reserved for the full train/val preflight')
    name = ARCHIVE_OUTPUT if args.archive_only else OUTPUT
    output = repo/'outputs'/name
    output.mkdir(parents=True,exist_ok=True)
    (repo/'tmp').mkdir(exist_ok=True)
    with FileLock(str(repo/'tmp'/(name+'.lock')),timeout=0):
        inputs = archive_inputs(repo,remote)
        binding = immutable_from_archive(output,inputs)
        archived = archive_preflight(inputs)
        if args.archive_only:
            result = {'passed':True,'scope':'archived_node_subset','full_raw_train_val_passed':False,
                      'cached_arm_replay':archived,'locked_ordered_replay':inputs['ordered_replay'],
                      'full_archived_coverage_rows':{part:len(rows) for part,rows in inputs['coverage'].items()},
                      'packet_cache_scope':inputs['packet_cache_scope'],'binding':binding,
                      'new_raw_graph_reads':0,'optimizer_updates':0,'test_access':False}
        else:
            result = run_raw(repo,args.data_root,output,inputs)
            result.update(cached_arm_replay=archived,full_raw_train_val_passed=True)
        raw.write(output/'preflight.json',result)
        if args.publish:
            receipts = output/'publication'
            receipts.mkdir(exist_ok=True)
            lookup = subprocess.run(['git','remote','get-url',remote],cwd=repo,capture_output=True,text=True)
            url = lookup.stdout.strip() if lookup.returncode==0 else remote
            env = archive.lfs_environment(repo)
            commit = publish_snapshot(CODE,repo,receipts,env,url,'snapshot',output_name=OUTPUT)
            raw.write(receipts/'github_audit.json',audit(repo,remote,commit))
            publish_snapshot(CODE,repo,receipts,env,url,'audit_receipt',output_name=OUTPUT)
        print(output/'preflight.json',flush=True)


if __name__=='__main__':
    main()
