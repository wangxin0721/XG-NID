"""P0-P3 frozen-Ordered temporal specialization: registered 50-epoch screen only."""
import argparse
import hashlib
import math
from pathlib import Path
import signal
import subprocess
import traceback

from filelock import FileLock
import torch

import packet_temporal_experiment as experiment
import restart_packet_temporal_preflight as restart

parent, training = experiment.parent, experiment.training
raw, require, archive = experiment.raw, experiment.require, experiment.archive
OUTPUT = 'packet_temporal_specialization_v1'
CONFIG = raw.ROOT/('configs/'+OUTPUT+'.json')
NEW_FILES = ('configs/packet_temporal_specialization_v1.json', 'src/xgnid/packet_temporal_layout.py',
    'src/xgnid/packet_temporal_specialization.py', 'scripts/packet_temporal_experiment.py',
    'scripts/run_packet_temporal_specialization.py', 'scripts/audit_packet_temporal_specialization.py',
    'scripts/launch_packet_temporal_specialization.py', 'scripts/launch_packet_temporal_specialization.sh',
    'scripts/restart_packet_temporal_preflight.py')


def validate_settings(settings):
    expected = {'schema':'xgnid.packet-temporal-specialization.v1', 'output_name':OUTPUT,
        'backbone_seed':42, 'sampling_seed':42, 'new_module_seed':42, 'shuffle_seed':42,
        'epochs':50, 'planned_extension_epochs':100, 'batch_size':512, 'eval_batch_size':16, 'workers':2,
        'training_samples':107621, 'validation_samples':13446, 'updates_per_epoch':211,
        'updates_per_arm':10550, 'total_updates':31650, 'reference':'P0', 'arms':list(experiment.ARMS),
        'input_dim':64, 'hidden_dim':16, 'output_dim':64, 'kernel_size':3, 'dilations':[1,2],
        'new_parameters_each':4960, 'new_learning_rate':1e-4, 'adam_betas':[.9,.999],
        'adam_eps':1e-8, 'weight_decay':0., 'loss':'plain_final_eight_class_NLL',
        'screen_gain_pp':{'P0':.05,'P1':.05,'P3':.05}, 'extended_gain_pp':{'P0':.1,'P1':.1,'P3':.05},
        'focus_classes':['WebBased','Recon','Spoofing','BruteForce'], 'focus_max_drop_pp':.3,
        'diagnostic_samples_per_class':64, 'diagnostic_sampling_seed':420064,
        'selection':'validation_macro_f1_including_epoch_zero_earliest_tie',
        'shuffle':'fixed_per_sample_segment_layer_distinct_causal_past_sources_preserve_slot_masks',
        'eligibility':'at_least_one_valid_predecessor_in_same_continuous_segment',
        'automatic_extension':False,'automatic_replication':False,'test_access':False}
    require(settings == expected, 'Registered first-version protocol differs')


def lock(repo, output, download=False):
    settings = raw.read(CONFIG)
    validate_settings(settings)
    source_settings = raw.read(parent.sources.CONFIG)
    inputs, source_protocol, manifest = parent.sources.lock(repo, output/'sources', source_settings, download)
    names = subprocess.check_output(['git','ls-files','src','scripts','configs'], cwd=raw.ROOT, text=True).splitlines()
    names = sorted(set(names) | set(NEW_FILES))
    hashes = {n:hashlib.sha256((raw.ROOT/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
              for n in names if n.endswith(('.py','.json'))}
    protocol = {'schema':'xgnid.packet-temporal-protocol.v1', 'settings':settings, 'stage_epochs':50,
        'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=raw.ROOT,text=True).strip(),
        'source_files_canonical_sha256':hashes, 'source_protocol_sha256':archive.canonical_sha(source_protocol),
        'source_binding':source_settings['seeds']['42']['source_binding'],
        'source_checkpoint':source_settings['seeds']['42']['checkpoints']['joint_ordered'],
        'validation_cohort_sha256':manifest['validation_cohort_sha256'], 'test_access':False}
    parent.sources.immutable(output/'config.json', settings)
    parent.sources.immutable(output/'protocol_lock.json', protocol)
    return settings, protocol, source_settings, source_protocol, inputs, manifest


def verify_budget(state, settings):
    require(state['completed_epoch'] == settings['epochs'] and state['updates'] == settings['updates_per_arm'],
            'Incomplete registered screen budget')
    require([r['epoch'] for r in state['history']] == list(range(settings['epochs']+1)), 'Incomplete validation history')
    sampler = training.transaction.PairedSampler(settings['training_samples'], settings['batch_size'], settings['sampling_seed'])
    for row in state['history'][1:]:
        sampler.start(row['epoch'])
        require(row['order_sha256'] == sampler.order_sha256 and row['updates_per_arm'] == len(sampler)
                and row['samples_per_arm'] == sampler.size and row['cumulative_updates_per_arm'] == row['epoch']*len(sampler),
                'Paired sample order/update coverage differs')
        sampler.cursor = sampler.size
    for name in experiment.ARMS:
        best = max(state['history'], key=lambda r:r['validation'][name]['macro_f1'])
        require(state['best'][name]['epoch'] == best['epoch'], 'Earliest-best selection differs')
        require(all(int(v['step']) == state['updates'] for v in state['optimizers'][name]['state'].values()),
                'Final Adam step differs')


def compare_metric(actual, saved):
    training.metrics.check_metric(actual, saved)
    require(math.isclose(actual['nll'], saved['nll'], abs_tol=1e-6, rel_tol=1e-5)
            and actual['source_comparison'] == saved['source_comparison'], 'NLL/repair/regression replay differs')


def result_summary(records, metrics, metadata, settings):
    best = {'P0':experiment.metric(records,'P0'), **metrics}
    best['P0']['groups'] = experiment.grouped_metrics(records,'P0')
    pairs = {}
    for after, before in (('P1','P0'),('P2','P0'),('P3','P0'),('P2','P1'),('P2','P3')):
        measured, _ = experiment.compare(records,after,before)
        measured['delta_macro_f1_pp'] = 100*(best[after]['macro_f1']-best[before]['macro_f1'])
        pairs[after+'-'+before] = measured
    return {'schema':'xgnid.packet-temporal-results.v1', 'settings':settings, 'backbone_seed':42,
        'partition':'val', 'samples':len(records), 'best':best, 'models':metadata, 'comparisons':pairs,
        'decision':experiment.decision(best,settings,50), 'test_evaluated':False}


def run(repo, data_root, output, download=False, resume=True, coverage_only=False, probe_only=False, lock_only=False):
    previous_binding = None
    if resume:
        revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=raw.ROOT, text=True).strip()
        previous_binding = restart.prepare_restart(output, raw.read(CONFIG), revision)
    settings, protocol, source_settings, source_protocol, inputs, manifest = lock(repo,output,download)
    if lock_only:
        raw.write(output/'status.json', {'status':'source_locked','test_evaluated':False})
        return
    if (output/'artifact_manifest.json').exists():
        require(resume,'Completed screen exists; use resume')
        archive.verify_sealed(output)
        return
    context = parent.sources.context(repo,data_root,output/'sources',source_settings,source_protocol,inputs,42)
    _, source, references, data, rows, device, _, paths, binding, before, guard = context
    binding = {**binding,'temporal_protocol_sha256':archive.canonical_sha(protocol)}
    parent.sources.immutable(output/'provenance.json',binding)
    raw.write(output/'status.json',{'status':'coverage','test_evaluated':False})
    train_coverage = experiment.coverage_split(data,rows['train'],settings,output,binding,previous_binding)
    val_coverage = experiment.coverage_split(data,rows['val'],settings,output,binding,previous_binding)
    coverage = {r['sample_id']:r for r in (*train_coverage,*val_coverage)}
    require(len(coverage) == len(rows['train'])+len(rows['val']), 'Train/validation IDs overlap')
    if coverage_only:
        raw.write(output/'status.json',{'status':'coverage_completed','test_evaluated':False})
        return
    require(sum(r['shuffled_nodes'] for r in train_coverage) > 0,
            'No actual training-neighbor shuffling is possible; do not train an invalid P3 control')
    models, reference = experiment.make_models(source,references['joint_ordered'],settings,device)
    initial = {n:training.transaction.cpu_state(m) for n,m in models.items()}
    frozen = {n:training.frozen_digest(m) for n,m in models.items()}
    reference_digest = raw.state_digest(reference.state_dict())
    subset = experiment.diagnostic.diagnostic_subset(rows['train'],settings)
    parent.sources.immutable(output/'diagnostic_subset.json',subset)
    probe_rows = []
    for label in range(8):
        candidates = [r for r in rows['train'] if r['label'] == label]
        require(candidates, 'Probe must span all eight classes')
        candidates.sort(key=lambda r:(not bool(coverage[r['sample_id']]['shuffled_nodes']),
                                      not bool(coverage[r['sample_id']]['context_nodes']),
                                      coverage[r['sample_id']]['nodes'],r['sample_id']))
        probe_rows.append(candidates[0])
    experiment.gradient_probe(models,reference,data,probe_rows,settings,device,output)
    epoch0,_ = experiment.observe(models,reference,initial,data,rows,subset,settings,device,coverage,output,0)
    spec = manifest['seeds']['42']['models']['joint_ordered']
    expected = parent.sources.locked.stripped(inputs.rows(spec['validation_predictions_path']))
    for name in ('P0',*models):
        actual = [{'sample_id':r['sample_id'],'label':r['label'],'prediction':r['predictions'][name]} for r in epoch0]
        parent.sources.fixed_test.compare_replay(actual,expected,output,name+'_source_replay.json')
    raw.write(output/'server_probe.json',{'passed':True,'full_epoch0_prediction_replay':True,
        'frozen_GNN_gradient_path':True,'trainable_parameters':{n:sum(p.numel() for p in m.parameters() if p.requires_grad) for n,m in models.items()},
        'common_initial_tensors':True,'actual_shuffle_coverage':experiment.coverage_summary(train_coverage)['overall'],
        'test_graph_loads':guard['test']})
    parent.sources.locked.verify_frozen(source,references,before)
    parent.frozen.evaluation.verify_inputs(paths)
    if probe_only:
        raw.write(output/'status.json',{'status':'probe_passed','test_evaluated':False})
        return
    binding = {**binding,'diagnostic_subset_sha256':archive.canonical_sha(subset),
               'coverage_sha256':{part:raw.sha(output/'coverage'/(part+'.jsonl.gz')) for part in ('train','val')}}
    raw.write(output/'status.json',{'status':'training','test_evaluated':False})
    def observe(current,epoch):
        return experiment.observe(current,reference,initial,data,rows,subset,settings,device,coverage,output,epoch)
    state = training.fit(models,data,rows,settings,binding,device,output,resume=resume,
        optimizer_fn=experiment.optimizer,evaluate_fn=observe,
        topology_fn=lambda batch,device:experiment.topology(batch,device,settings['shuffle_seed']))
    verify_budget(state,settings)
    metadata = {'P0':{'best_epoch':0,'updates':0,'new_parameters':0}}
    for name,model in models.items():
        require(training.frozen_digest(model) == frozen[name], 'Frozen state changed during training')
        model.load_state_dict(state['best'][name]['state'],strict=True)
        metadata[name] = {'best_epoch':state['best'][name]['epoch'],'updates':state['updates'],
                          'new_parameters':settings['new_parameters_each'],
                          'last_validation':state['history'][-1]['validation'][name],
                          'training_seconds':state['training_seconds'][name]}
    selected,measured = experiment.observe(models,reference,initial,data,rows,subset,settings,device,coverage,output,'selected')
    for name,model in models.items():
        previous = state['best'][name]['validation']
        require([r['predictions'][name] for r in selected] == state['best'][name]['predictions'],'Best prediction replay differs')
        compare_metric(measured[name],previous)
        require(math.isclose(measured[name]['fixed_train_nll'],previous['fixed_train_nll'],abs_tol=1e-6,rel_tol=1e-5)
                and measured[name]['parameter_delta'] == previous['parameter_delta'], 'Best diagnostic replay differs')
        require(training.frozen_digest(model) == frozen[name], 'Best checkpoint has changed original parameters')
    require([r['predictions']['P0'] for r in selected] == [r['predictions']['P0'] for r in epoch0], 'P0 changed')
    require(raw.state_digest(reference.state_dict()) == reference_digest and guard['test'] == 0, 'Source changed or test loaded')
    parent.sources.locked.verify_frozen(source,references,before)
    parent.frozen.evaluation.verify_inputs(paths)
    raw.save_predictions(output/'selected_validation.jsonl.gz',selected)
    summary = result_summary(selected,measured,metadata,settings)
    raw.write(output/'summary.json',summary)
    (output/'changes').mkdir(exist_ok=True)
    for key in summary['comparisons']:
        after,before_name = key.split('-')
        _,changed = experiment.compare(selected,after,before_name)
        raw.save_predictions(output/'changes'/(key+'.jsonl.gz'),changed)
    lines = ['# Packet 节点级时序编码：50轮筛选', '',
             '| 模型 | 最佳轮 | 验证 Macro-F1 % | 验证 NLL |', '|---|---:|---:|---:|']
    for name in ('P0',*models):
        metric = summary['best'][name]
        lines.append(f"| {name} | {metadata[name]['best_epoch']} | {100*metric['macro_f1']:.9f} | {metric['nll']:.9f} |")
    lines += ['', '投入规则：'+str(summary['decision']), '',
        'P2−P1排除普通节点增容；P2−P3比较真实顺序邻域与随机过去邻域（邻居数量匹配，时间距离分布不匹配）。',
        '全部八类指标、变化样本、连续片段长度分组和实际打乱覆盖率见summary.json、changes/与coverage/。',
        '本次仅完成50轮筛选；不自动延长、不自动开43/44、不访问测试。失败保留，不将本版失败外推为时序建模永久无效。']
    (output/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    raw.write(output/'final_verification.json',{'passed':True,'epochs':settings['epochs'],
        'updates_each':state['updates'],'total_updates':len(models)*state['updates'],
        'selected_raw_replay':True,'original_parameters_and_BN_unchanged':True,'test_graph_loads':0})
    raw.write(output/'status.json',{'status':'completed','test_evaluated':False})
    files = {p.relative_to(output).as_posix():raw.sha(p) for p in sorted(output.rglob('*'))
             if p.is_file() and p.relative_to(output).parts[0] != 'publication'
             and p.name != 'artifact_manifest.json' and not p.name.endswith(('.tmp','.lock','.pid'))}
    raw.write(output/'artifact_manifest.json',{'files_sha256':files})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,default=Path.cwd())
    parser.add_argument('--data-root',type=Path)
    parser.add_argument('--resume',choices=('auto','never'),default='auto')
    parser.add_argument('--download-inputs',action='store_true')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--lock-only',action='store_true')
    group.add_argument('--coverage-only',action='store_true')
    group.add_argument('--probe-only',action='store_true')
    args = parser.parse_args()
    repo = args.repo.resolve()
    output = repo/'outputs'/OUTPUT
    output.mkdir(parents=True,exist_ok=True)
    (repo/'tmp').mkdir(exist_ok=True)
    def stop(signum,frame):
        raise KeyboardInterrupt('signal '+str(signum))
    signal.signal(signal.SIGTERM,stop)
    with FileLock(str(repo/'tmp'/(OUTPUT+'.runner.lock')),timeout=0):
        try:
            run(repo,args.data_root,output,args.download_inputs,args.resume=='auto',args.coverage_only,args.probe_only,args.lock_only)
        except BaseException as exc:
            raw.write(output/'failure.json',{'exception':repr(exc),'traceback':traceback.format_exc(),'test_evaluated':False})
            raise


if __name__ == '__main__':
    main()
