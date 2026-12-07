"""Pack the 1A streaming inputs once, then draw paired batches without raw graph reads."""
import torch
from torch_geometric.loader import DataLoader

import run_class_query_preflight as preflight
from xgnid.class_query_preflight import TOKEN_WIDTH, window_tokens
from xgnid.packet_temporal_specialization import PacketTemporalClassifier


raw, sources, require = preflight.raw, preflight.sources, preflight.require
prior = preflight.prior
transaction = sources.training.transaction


class PackedCache:
    def __init__(self, values):
        self.ids = values['ids']
        self.labels = values['labels']
        self.lengths = values['lengths']
        self.ordered = values['ordered']
        self.flow = values['flow']
        self.candidates = values['candidates']
        self.tokens = values['tokens']
        n = len(self.ids)
        require(len(set(self.ids))==n and self.labels.shape==self.lengths.shape==(n,)
                and self.ordered.shape==self.flow.shape==(n,8) and self.candidates.shape==(n,2)
                and self.tokens.shape==(int(self.lengths.sum()),TOKEN_WIDTH) and bool((self.lengths>=0).all()),
                'Packed cache shapes or sample identities differ')
        self.offsets = torch.cat((self.lengths.new_zeros(1),self.lengths.cumsum(0)))

    def batch(self, indices, device):
        rows = torch.as_tensor(list(indices),dtype=torch.long)
        count = self.lengths[rows]
        starts = count.cumsum(0)-count
        local = torch.repeat_interleave(self.offsets[rows]-starts,count)+torch.arange(int(count.sum()))
        groups = torch.repeat_interleave(torch.arange(len(rows)),count)
        features = (self.ordered[rows],self.flow[rows],self.candidates[rows],self.tokens[local],groups,count,count>0)
        return tuple(value.to(device) for value in features), self.labels[rows].to(device)


def load_preflight(repo,remote,settings):
    commit, receipt_commit = settings['preflight_result_commit'],settings['preflight_audit_commit']
    receipt = prior.snapshot(repo,remote,receipt_commit,preflight.OUTPUT,('publication/github_audit.json',))
    audit = receipt.json('publication/github_audit.json')
    names = ('preflight.json','preflight_binding.json','field_schema.json','train_alignment.jsonl.gz','val_alignment.jsonl.gz')
    result = prior.snapshot(repo,remote,commit,preflight.OUTPUT,names)
    report = result.json('preflight.json')
    train,val = settings['training_samples'],settings['validation_samples']
    require(audit['result_commit']==commit and audit['passed'] and audit['all_validation_zero_arm_predictions_verified']
            and audit['train_graph_alignment_rows']==train and audit['val_graph_alignment_rows']==val
            and audit['optimizer_updates']==0 and audit['test_access'] is False,
            'The locked 1A result has no matching independent audit')
    require(report['passed'] and report['full_raw_train_val_passed'] and report['raw_graph_reads']=={'train':train,'val':val,'test':0}
            and report['validation_prediction_differences']==dict.fromkeys(preflight.ARMS,0)
            and report['original_weights_and_bn_unchanged'] and report['optimizer_updates']==0 and report['test_access'] is False
            and result.json('field_schema.json')==preflight.FIELD_SCHEMA,'The locked 1A scope or result differs')
    return result,report


def check_cache(values, expected, val_candidates=None):
    cache = PackedCache(values)
    require(list(zip(cache.ids,cache.labels.tolist()))==[(r['sample_id'],r['label']) for r in expected]
            and cache.lengths.tolist()==[r['one_step'] for r in expected]
            and cache.ordered.argmax(1).tolist()==[r['ordered'] for r in expected],
            'Cached order, window counts or Ordered predictions disagree with 1A')
    if val_candidates is not None:
        require(torch.equal(cache.candidates,val_candidates),'Cached validation candidates differ from stage 0')
    return cache


@torch.no_grad()
def build_partition(data, rows, expected, part, model, teacher, device, settings, output):
    values = {k:[] for k in ('labels','lengths','ordered','flow','candidates','tokens')}
    ids = []
    loader = DataLoader(raw.GraphRows(data,rows,part),batch_size=settings['raw_batch_size'],shuffle=False,num_workers=0)
    for iteration,batch in enumerate(loader,1):
        records = expected[len(ids):len(ids)+batch.num_graphs]
        require(list(zip(batch.sample_id,batch.y.view(-1).tolist()))==[(r['sample_id'],r['label']) for r in records],
                'Raw graph batch differs from locked 1A order')
        ordered,flow,candidates,nodes,layout = preflight.extract_batch(batch,model,teacher,device)
        tokens,_,lengths = window_tokens(nodes,layout.to(device))
        for fresh,previous in zip(preflight.profiles_from_layout(layout),records):
            require(all(fresh[k]==previous[k] for k in fresh),'Raw Packet fields differ from 1A: '+previous['sample_id'])
        for name,x in zip(('labels','lengths','ordered','flow','candidates','tokens'),
                          (batch.y.view(-1),lengths,ordered,flow,candidates,tokens)):
            require(bool(torch.isfinite(x).all()),'Nonfinite packed cache tensor: '+name)
            values[name].append(x.clone().cpu())
        ids.extend(batch.sample_id)
        if iteration==1 or iteration%200==0 or len(ids)==len(rows):
            raw.progress(output,'pack_'+part,samples=len(ids),total=len(rows))
    return {'ids':ids,**{n:torch.cat(chunks) for n,chunks in values.items()}}


def prepare(repo,data_root,remote,settings,output,binding,initial_hashes):
    gate,report = load_preflight(repo,remote,settings)
    require(all(digest==report['frozen_state_sha256'][n] for n,digest in initial_hashes.items()),
            'Initial arm tensors differ from audited 1A on this runtime')
    context = preflight.archive_inputs(repo,remote)
    checked = {part:gate.rows(f'{part}_alignment.jsonl.gz') for part in ('train','val')}
    for part,rows in checked.items():
        require(preflight.fold_id(rows)==report['cohort_sha256'][part]==preflight.fold_id(context['coverage'][part]),
                '1A IDs differ from stage-0 split: '+part)
    expected = gate.json('preflight_binding.json')
    require(expected['ordered_epoch']==settings['ordered_epoch'] and expected['flow_teacher_sha256']==context['teacher_source']['weights_sha256']
            and expected['ordered_weight_sha256']==context['ordered_replay']['ordered_checkpoint_sha256'],
            'Locked Ordered or Flow checkpoint differs from 1A')
    device = torch.device('cuda:0')
    require(torch.cuda.is_available(),'Formal 1B requires the original CUDA environment')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    key = {**binding,'weights':report['frozen_state_sha256'],'cohort_sha256':report['cohort_sha256'],
           'frozen_sources':expected,'environment':sources.fixed_test.environment(device)}
    folder = repo/'tmp'/'class_query_screen_v1_cache'
    folder.mkdir(parents=True,exist_ok=True)
    source_settings = raw.read(sources.CONFIG)
    missing = [part for part in checked if not all((folder/(part+s)).is_file() for s in ('.pt','.json'))]
    first = None
    if missing:
        inputs,protocol,_ = sources.lock(repo,folder/'sources',source_settings,True)
        _,source,refs,data,rows,device,_,paths,_,before,guard = sources.context(repo,data_root,folder/'sources',
                                                        source_settings,protocol,inputs,42)
        model = PacketTemporalClassifier(source,refs['joint_ordered'],'P0').requires_grad_(False).to(device).eval()
        teacher = context['flow_teacher'].to(device)
        first = {n:raw.state_digest(m.state_dict()) for n,m in {'Ordered':model,'Flow_head':teacher}.items()}
        require(all(v==report['frozen_state_sha256'][n] for n,v in first.items()),'Frozen weights differ from audited 1A')
        require(all(preflight.fold_id(rows[p])==report['cohort_sha256'][p] for p in rows),'Raw graph cohort differs')
    caches,receipts = {},{}
    for part,expected_rows in checked.items():
        name, stamp = folder/(part+'.pt'),folder/(part+'.json')
        expected_key = {**key,'partition':part}
        val_candidates = context['validation_top2'] if part=='val' else None
        if part not in missing:
            receipt = raw.read(stamp)
            require(receipt['binding']==expected_key and receipt['sha256']==raw.sha(name),'Existing feature cache differs')
            values = torch.load(name,map_location='cpu',weights_only=True)
            caches[part] = check_cache(values,expected_rows,val_candidates)
        else:
            values = build_partition(data,rows[part],expected_rows,part,model,teacher,device,settings,output)
            caches[part] = check_cache(values,expected_rows,val_candidates)
            transaction.atomic_save(name,values)
            receipt = {'binding':expected_key,'sha256':raw.sha(name),'samples':len(values['ids']),
                       'valid_windows':len(values['tokens']),'test_graph_reads':guard['test']}
            raw.write(stamp,receipt)
        receipts[part] = receipt
    if missing:
        require(guard['test']==0 and all(guard[p]==(len(checked[p]) if p in missing else 0) for p in checked),
                'Frozen cache graph accesses differ')
        require(all(raw.state_digest(m.state_dict())==first[n] and not any(x.training for x in m.modules())
                    for n,m in {'Ordered':model,'Flow_head':teacher}.items()),'Frozen model or BN changed while caching')
        sources.locked.verify_frozen(source,refs,before)
        sources.frozen.evaluation.verify_inputs(paths)
    return caches,receipts,device,report
