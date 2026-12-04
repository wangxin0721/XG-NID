"""Gate and train the paired C0–C3 screen on the locked train/validation cohorts."""
import argparse
from copy import deepcopy
import hashlib
import math
from pathlib import Path
import signal
import subprocess
import traceback

from filelock import FileLock
import torch
from torch.nn import functional as F
from torch_geometric.data import Batch

import node_training_diagnostic as diagnostic
import ordered_error_overlap as overlap
import prepare_conditional_complement as sources
import interlayer_exchange_extension as extension
from xgnid.flow_packet_node_modulation import FlowPacketNodeClassifier
from xgnid.interlayer_exchange import ARMS, COMMON, Exchange, InterlayerClassifier


OUTPUT = 'interlayer_exchange_v1_r1'
CODE = Path(__file__).resolve().parents[1]
CONFIG = CODE/'configs/interlayer_exchange_v1.json'
raw, archive, require = sources.raw, sources.archive, sources.require
training = diagnostic.training
transaction = training.transaction
NAMES = ('Ordered', *ARMS)


def validate_settings(settings, review=False):
    expected = {'arms':list(ARMS), 'backbone_seed':42, 'sampling_seed':42, 'module_seed':42,
                'mode':'flow_queries_packets_then_packetwise_conditioned_gate', 'interaction_width':16,
                'common_trainable_prefixes':list(COMMON), 'new_parameters_each_of_C1_C2_C3':5568,
                'epochs':200 if review else 50, 'batch_size':512, 'eval_batch_size':16, 'training_samples':107621,
                'validation_samples':13446, 'updates_per_epoch':211, 'updates_per_arm':42200 if review else 10550,
                'total_updates':168800 if review else 42200, 'loss':'eight_class_nll', 'test_access':False,
                'minimum_gain_pp':.10 if review else .05, 'maximum_class_drop_pp':.20, 'historical_p1_percent':97.951719,
                'automatic_extension':False}
    require(all(settings.get(k) == v for k,v in expected.items()), 'Registered C0–C3 screen differs')


def make_models(source, ordered, device, settings):
    models = {n:InterlayerClassifier(source, ordered, n).to(device) for n in ARMS}
    reference = FlowPacketNodeClassifier(source, ordered, 'S0').to(device)
    source_state = reference.state_dict()
    trainable = {n:[k for k,p in model.named_parameters() if p.requires_grad] for n,model in models.items()}
    match = models['C1'].exchange.state_dict()
    for n, model in models.items():
        original = {k:v for k,v in model.state_dict().items() if not k.startswith('exchange.')}
        require(original.keys()==source_state.keys() and all(torch.equal(v,source_state[k]) for k,v in original.items()),
                'Public initialization differs from locked Ordered: '+n)
        require([k for k in trainable[n] if not k.startswith('exchange.')] == trainable['C0'], 'Common scope differs')
        if n != 'C0':
            require(sum(p.numel() for p in model.exchange.parameters())==settings['new_parameters_each_of_C1_C2_C3']
                    and all(torch.equal(v,match[k]) for k,v in model.exchange.state_dict().items()),
                    'New parameter count or same-seed initialization differs')
    for prefix in COMMON:
        require(any(k.startswith(prefix) for k in trainable['C0']), 'Missing common trainable module: '+prefix)
    return models,reference,trainable


def optimizer(model, settings):
    params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.Adam(params, lr=settings['learning_rate'], betas=tuple(settings['adam_betas']),
                            eps=settings['adam_eps'], weight_decay=settings['weight_decay'])


@torch.no_grad()
def check_exchange_boundaries(device):
    block = Exchange().to(device).eval()
    rng = torch.Generator().manual_seed(42003)
    flow = torch.randn(3,64,generator=rng).to(device)
    packets = torch.randn(5,64,generator=rng).to(device)
    owner = torch.tensor([0,0,0,2,2],device=device)
    projections = (block.flow_output, block.packet_output)
    for cross in (False,True):
        x,y,alpha = block(flow,packets,owner,cross)
        require(torch.equal(x,flow) and torch.equal(y,packets), 'Zero residual module is not an identity')
        if cross:
            require(torch.allclose(alpha[:3].sum(),alpha.new_tensor(1.))
                    and torch.allclose(alpha[3:].sum(),alpha.new_tensor(1.))
                    and alpha[:3].max() > alpha[:3].min(), 'Flow query failed to select across Packet nodes')
    for layer in projections:
        layer.weight.fill_(.02)
        layer.bias.fill_(.01)
    for cross in (False,True):
        x,y,_ = block(flow,packets,owner,cross)
        edit_flow,edit_packet = flow.clone(),packets.clone()
        edit_flow[2] += 10; edit_packet[3:] -= 7
        u,v,_ = block(edit_flow,edit_packet,owner,cross)
        require(torch.equal(x[:2],u[:2]) and torch.equal(y[:3],v[:3]), 'Cross-sample information leakage')
        require(torch.equal(x[1],flow[1]), 'An empty Packet group changed its Flow')
        z,p,_ = block(flow,packets[:0],owner[:0],cross)
        require(torch.equal(z,flow) and p.shape==(0,64), 'All-empty Packet input did not bypass exchange')
        if not cross:
            only_packet = block(flow,edit_packet,owner,False)[0]
            only_flow = block(edit_flow,packets,owner,False)[1]
            require(torch.equal(x,only_packet) and torch.equal(y,only_flow), 'C1 block is not branch-independent')
    return {'zero_residual':True,'sample_isolation':True,'empty_packet_bypass':True,
            'nonuniform_packet_attention':True,'C1_branch_independent':True}


def probe_score_comparison(actual, expected):
    """Check FP32 forward equivalence separately from the exact validation gate."""
    actual, expected = actual.detach(), expected.detach()
    require(actual.shape==expected.shape, 'Zero-residual score shape differs')
    finite = bool(torch.isfinite(actual).all() and torch.isfinite(expected).all())
    return {'passed':finite and torch.allclose(actual, expected, rtol=1e-5, atol=1e-5),
            'bitwise_equal':torch.equal(actual, expected),
            'max_abs_log_probability_difference':float((actual-expected).abs().max()) if finite else None,
            'argmax_differences':int((actual.argmax(-1)!=expected.argmax(-1)).sum()) if finite else None}


def gradient_probe(models,reference,data,subset,device,score_receipt=None):
    rows = [r for label in range(8) for r in [x for x in subset if x['label']==label][:6]]
    require(len(rows)==48 and all(r['partition']=='train' for r in rows),'Invalid training-only gradient probe')
    batch = Batch.from_data_list([data.load(r) for r in rows])
    training.identity(batch, rows)
    links = training.topology(batch,device)
    batch = batch.to(device)
    with torch.no_grad():
        expected = reference(batch,links)
        repeat = probe_score_comparison(reference(batch,links),expected)
    norms = {}
    score_checks = {'rtol':1e-5,'atol':1e-5,'reference_repeat':repeat,'arms':{}}
    for n,original in models.items():
        model = deepcopy(original).eval()
        with torch.no_grad():
            comparison = probe_score_comparison(model(batch,links),expected)
        score_checks['arms'][n] = comparison
        if score_receipt is not None:
            raw.write(score_receipt,score_checks)
        require(comparison['passed'], f'Zero-residual scores exceed FP32 tolerance: {n}: {comparison}')
        loss = F.nll_loss(model(batch,links),batch.y.flatten())
        require(bool(torch.isfinite(loss)),'Nonfinite gradient-probe loss: '+n)
        loss.backward()

        def get_norms(selected):
            result = {}
            for name,p in model.named_parameters():
                if not p.requires_grad:
                    require(p.grad is None,'Frozen parameter received gradient: '+name)
                if selected(name):
                    require(p.grad is not None and bool(torch.isfinite(p.grad).all()), 'Missing gradient: '+n+'/'+name)
                    result[name] = float(p.grad.norm())
            return result

        first = get_norms(lambda name: name.endswith(('flow_output.weight','packet_output.weight')))
        require(all(value > 0 for value in first.values()), 'Zero-initialized projection cannot learn: '+n)
        if model.exchange is not None:
            model.zero_grad(set_to_none=True)
            with torch.no_grad():
                for layer in (model.exchange.flow_output,model.exchange.packet_output):
                    ramp = torch.linspace(-.02,.02,layer.weight.numel(),device=device).reshape_as(layer.weight)
                    layer.weight.copy_(ramp)
            F.nll_loss(model(batch,links),batch.y.flatten()).backward()
        interior = get_norms(lambda name: name.startswith((*COMMON,'exchange.')) and name.endswith('.weight'))
        required = COMMON if n=='C0' else (*COMMON,'exchange.query.','exchange.key.','exchange.value.','exchange.condition.')
        for prefix in required:
            require(any(k.startswith(prefix) and value > 0 for k,value in interior.items()),
                    'No loss gradient through registered module: '+n+'/'+prefix)
        norms[n] = {'zero_residual_projection_gradients':first,'after_opening_projection_gradients':interior}
    return {'batch_samples':len(rows),'source_score_comparison':score_checks,'optimizer_updates':0,'gradient_norms':norms}


def comparison(records, after, before):
    changed = []
    counts = dict.fromkeys(('repaired','regressed','wrong_changed'),0)
    for row in records:
        a,b,y = row['predictions'][after],row['predictions'][before],row['label']
        if a != b:
            kind = 'repaired' if a == y else 'regressed' if b == y else 'wrong_changed'
            counts[kind] += 1
            changed.append({'sample_id':row['sample_id'],'label':y,'before':b,'after':a,'kind':kind})
    return counts,changed


PAIRS = tuple((n,'Ordered') for n in ARMS) + (('C2','C0'),('C2','C1'),('C3','C0'),('C3','C1'),('C3','C2'))


def cohorts(aligned):
    shared = [r for r in aligned if all(p != r['label'] for p in r['predictions'].values())]
    focus = [r for r in shared if {r['label'], r['predictions']['Ordered']} == {'Benign','Spoofing'}]
    require((len(shared),len(focus)) == (173,72), 'Locked common-error cohorts differ')
    return {'shared_173':[r['sample_id'] for r in shared], 'focus_72':[r['sample_id'] for r in focus]}


def summarize(records, models, groups, settings, historical):
    metrics = {n:diagnostic.record_metrics(records,n) for n in NAMES}
    best_control = max(('C0','C1'), key=lambda n:metrics[n]['macro_f1'])
    delta = lambda a,b: 100*(metrics[a]['macro_f1']-metrics[b]['macro_f1'])
    comparisons = {f'{a}-{b}':{'delta_macro_f1_pp':delta(a,b),'counts':comparison(records,a,b)[0]} for a,b in PAIRS}
    outcomes = {}
    for n in ('C2','C3'):
        drops = {label:100*(metrics['Ordered']['per_class'][label]['f1-score']-metrics[n]['per_class'][label]['f1-score'])
                 for label in settings['focus_classes']}
        gain = delta(n,best_control)
        outcomes[n] = {'gain_over_best_control_pp':gain,'gain_over_p1_pp':100*metrics[n]['macro_f1']-settings['historical_p1_percent'],
                       'class_drop_vs_ordered_pp':drops,
                       'promote':gain+1e-12>=settings['minimum_gain_pp']
                                 and 100*metrics[n]['macro_f1']>settings['historical_p1_percent']
                                 and max(drops.values())<=settings['maximum_class_drop_pp']+1e-12}
    original_errors = {}
    for name,ids in groups.items():
        selected_ids = set(ids)
        selected = [r for r in records if r['sample_id'] in selected_ids]
        require(len(selected)==len(ids), 'Missing common-error sample')
        original_errors[name] = {n:comparison(selected,n,'Ordered')[0] for n in ARMS}
    return {'schema':settings['schema'],'settings':settings,'metrics':metrics,'models':models,
            'comparisons':comparisons,'original_common_errors':original_errors,
            'historical_reference_macro_f1_percent':historical,
            'decision':{'best_noninteraction_control':best_control,'candidates':outcomes,
                        'C3_minus_C2_pp':delta('C3','C2'),'extension_started':settings['epochs']>50},'test_evaluated':False}


def verify_budget(state,settings):
    sampler = transaction.PairedSampler(settings['training_samples'],settings['batch_size'],settings['sampling_seed'])
    require([r['epoch'] for r in state['history']]==list(range(settings['epochs']+1))
            and state['updates']==settings['updates_per_arm'],'Incomplete screen budget')
    for row in state['history'][1:]:
        sampler.start(row['epoch'])
        require(row['order_sha256']==sampler.order_sha256 and row['updates_per_arm']==len(sampler)
                and row['samples_per_arm']==sampler.size and row['cumulative_updates_per_arm']==row['epoch']*len(sampler),
                'Incorrect paired sample order or update count')
        sampler.cursor = sampler.size
    for n in ARMS:
        best = max(state['history'],key=lambda r:r['validation'][n]['macro_f1'])
        require(state['best'][n]['epoch']==best['epoch'],'Earliest-best checkpoint differs')
        require(all(int(step['step'])==state['updates'] for step in state['optimizers'][n]['state'].values()),
                'Adam checkpoint cursor differs')


def run(args,output):
    base = raw.read(CONFIG)
    review = raw.read(extension.CONFIG) if args.extend_200 else None
    settings = extension.settings_for_review(base,review) if review is not None else base
    validate_settings(settings,review is not None)
    raw.seed_all(settings['backbone_seed'])
    revision = subprocess.check_output(['git','rev-parse','HEAD'],cwd=CODE,text=True).strip()
    code_files = ('src/xgnid/interlayer_exchange.py','scripts/run_interlayer_exchange.py',
                  'scripts/audit_interlayer_exchange.py','scripts/launch_interlayer_exchange.py',
                  'scripts/launch_interlayer_exchange.sh','scripts/test_interlayer_exchange.py',
                  'scripts/launch_representation_diagnosis.py','scripts/flow_packet_node_training.py',
                  'scripts/joint_transition_training.py','scripts/node_training_diagnostic.py',
                  'configs/interlayer_exchange_v1.json','docs/interlayer_exchange_v1.md')
    if review is not None:
        code_files += ('scripts/interlayer_exchange_extension.py','configs/interlayer_exchange_200_v1.json',
                       'docs/interlayer_exchange_200_v1.md')
    protocol = {'code_commit':revision,'code_sha256':{n:hashlib.sha256((CODE/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
                                                    for n in code_files},'settings':settings}
    if review is not None:
        protocol['budget_review'] = review
    sources.immutable(output/'protocol_lock.json',protocol)
    sources.immutable(output/'config.json',settings)
    if (output/'final_verification.json').exists() and raw.read(output/'status.json')['status']=='completed':
        return
    source_settings = raw.read(sources.CONFIG)
    inputs,source_protocol,manifest = sources.lock(args.repo,output/'sources',source_settings,True)
    context = sources.context(args.repo,args.data_root,output/'sources',source_settings,source_protocol,inputs,42)
    _,source,references,data,rows,device,_,paths,binding,before,guard = context
    models,reference,trainable = make_models(source,references['joint_ordered'],device,settings)
    initial = {n:transaction.cpu_state(m) for n,m in models.items()}
    frozen = {n:training.frozen_digest(m) for n,m in models.items()}
    ref_digest = raw.state_digest(reference.state_dict())
    subset = diagnostic.diagnostic_subset(rows['train'],settings)
    aligned,archived_sources,metrics = overlap.load_inputs(args.repo,args.remote)
    overlap.calculate(aligned,archived_sources['class_order'],metrics)
    historical = {name:100*metrics[name]['macro_f1'] for name in ('P1','T0')}
    groups = cohorts(aligned)
    spec = manifest['seeds']['42']['models']['joint_ordered']
    expected = sources.locked.stripped(inputs.rows(spec['validation_predictions_path']))
    binding = {**binding,'screen_protocol_sha256':archive.canonical_sha(protocol),
               'fixed_train_sha256':archive.canonical_sha(subset),'source_state_sha256':ref_digest,
               'common_error_cohort_sha256':archive.canonical_sha(groups)}
    sources.immutable(output/'provenance.json',binding)
    sources.immutable(output/'trainable_parameters.json',trainable)
    sources.immutable(output/'common_error_cohorts.json',groups)
    sources.immutable(output/'diagnostic_subset.json',subset)
    sources.immutable(output/'ordered_reference.json',archived_sources)

    if review is not None:
        raw.write(output/'status.json',{'status':'checking_epoch_50_boundary','test_access':False})
        parent = extension.read_parent(args.repo,args.remote,review,base)
        boundary = extension.load_boundary(parent,review,base,binding,trainable,verify_budget)
        extension.install_boundary(boundary,output,settings,binding,review)
        raw.progress(output,'epoch_50_boundary_verified',completed_epoch=50,updates_per_arm=10550)
        del boundary
    else:
        if args.preflight_only:
            require(not (output/'recovery.pt').exists(),'A training run already exists; resume without --preflight-only')
        raw.write(output/'status.json',{'status':'preflight','test_access':False})
        structural = check_exchange_boundaries(device)
        structural.update(gradient_probe(models,reference,data,subset,device,output/'zero_initialization_scores.json'))
        structural.update({'passed':True,'device':str(device),'test_graph_loads':guard['test'],'binding':binding})
        raw.write(output/'structural_preflight.json',structural)

    def observe(current,epoch):
        records, measured = diagnostic.observe(current,reference,initial,data,rows,subset,settings,device,output,epoch)
        if epoch == 0:
            for n in NAMES:
                actual = [{'sample_id':r['sample_id'],'label':r['label'],'prediction':r['predictions'][n]} for r in records]
                sources.fixed_test.compare_replay(actual,expected,output,n+'_source_replay.json')
            raw.write(output/'preflight.json',{'passed':True,'expected_validation_samples':len(expected),
                'test_graph_loads':guard['test'],'zero_optimizer_updates':True,'binding':binding,
                'trainable_parameter_count':{n:sum(p.numel() for p in m.parameters() if p.requires_grad) for n,m in models.items()}})
        return records,measured

    if args.preflight_only:
        observe(models,0)
        sources.locked.verify_frozen(source,references,before)
        raw.write(output/'status.json',{'status':'preflight_passed','test_access':False})
        return
    if review is None and (output/'recovery.pt').exists():
        prior = raw.read(output/'preflight.json')
        require(prior['passed'] and prior['binding']==binding,'Recovery lacks a matching full epoch-zero gate')
    raw.write(output/'status.json',{'status':'budget_review' if review is not None else 'screening','test_access':False})
    state = training.fit(models,data,rows,settings,binding,device,output,resume=True,
                         optimizer_fn=optimizer,evaluate_fn=observe)
    verify_budget(state,settings)
    metadata = {'Ordered':{'best_epoch':0,'updates':0,'new_parameters':0}}
    for n,model in models.items():
        require(training.frozen_digest(model)==frozen[n],'Frozen tensor or BatchNorm changed: '+n)
        model.load_state_dict(state['best'][n]['state'],strict=True)
        metadata[n] = {'best_epoch':state['best'][n]['epoch'],'updates':state['updates'],
                       'new_parameters':0 if n=='C0' else settings['new_parameters_each_of_C1_C2_C3'],
                       'training_seconds':state['training_seconds'][n]}
    records,measured = observe(models,'selected')
    for n in ARMS:
        best = state['best'][n]
        require([r['predictions'][n] for r in records]==best['predictions'],'Best checkpoint replay differs: '+n)
        diagnostic.training.metrics.check_metric(measured[n],best['validation'])
        require(math.isclose(measured[n]['nll'],best['validation']['nll'],abs_tol=1e-6), 'Best checkpoint NLL differs: '+n)
        require(training.frozen_digest(models[n])==frozen[n],'Selected checkpoint changed frozen tensors: '+n)
    actual = [{'sample_id':r['sample_id'],'label':r['label'],'prediction':r['predictions']['Ordered']} for r in records]
    sources.fixed_test.compare_replay(actual,expected,output,'selected_source_replay.json')
    require(guard['test']==0 and ref_digest==raw.state_digest(reference.state_dict()),'Source changed or test accessed')
    sources.locked.verify_frozen(source,references,before)
    sources.frozen.evaluation.verify_inputs(paths)
    summary = summarize(records,metadata,groups,settings,historical)
    if review is not None:
        summary['budget_review'] = raw.read(output/'budget_review_resume.json')
    raw.write(output/'summary.json',summary)
    raw.save_predictions(output/'selected_validation.jsonl.gz',records)
    (output/'changes').mkdir(exist_ok=True)
    for a,b in PAIRS:
        raw.save_predictions(output/'changes'/f'{a}-{b}.jsonl.gz',comparison(records,a,b)[1])
    title = '# 层间 Flow–Packet 交互 200 轮预算复核' if review is not None else '# 层间 Flow–Packet 交互筛选'
    lines = [title, '', '| 模型 | 最佳轮 | 验证 Macro-F1 % |', '|---|---:|---:|']
    for n in NAMES:
        lines.append(f"| {n} | {metadata[n]['best_epoch']} | {100*summary['metrics'][n]['macro_f1']:.9f} |")
    lines.extend(['',f"C3 对 C2 的验证 Macro-F1 差为 {summary['decision']['C3_minus_C2_pp']:+.6f} 个百分点。",
                  '晋级条件、逐类指标及重点错误见 `summary.json`，配对变化见 `changes/`。'])
    if review is not None:
        lines.extend(['','第 50 轮筛选结果保留。四组从已审计的第 50 轮恢复，选择范围为第 0–200 轮。'])
    (output/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    raw.write(output/'final_verification.json',{'passed':True,'test_graph_loads':0,'updates_per_arm':state['updates'],
        'total_updates':len(ARMS)*state['updates'],'selected_raw_replay':True,'frozen_tensors_and_bn_unchanged':True})
    raw.write(output/'status.json',{'status':'completed','test_access':False})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--data-root',type=Path)
    p.add_argument('--remote',default='origin')
    group = p.add_mutually_exclusive_group()
    group.add_argument('--preflight-only',action='store_true')
    group.add_argument('--extend-200',action='store_true')
    args = p.parse_args()
    args.repo = args.repo.resolve()
    output_name = extension.OUTPUT if args.extend_200 else OUTPUT
    output = args.repo/'outputs'/output_name
    output.mkdir(parents=True,exist_ok=True)

    def interrupt(signum, frame):
        raise InterruptedError('Signal '+str(signum))

    for sig in (signal.SIGINT,signal.SIGTERM):
        signal.signal(sig,interrupt)
    with FileLock(str(args.repo/'tmp'/(output_name+'.runner.lock')),timeout=0):
        try:
            run(args,output)
        except BaseException:
            (output/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
            raise
