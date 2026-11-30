"""Read exact Git/LFS bytes; recompute temporal coverage/results and verify weights."""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess

import torch

import run_packet_temporal_specialization as run
from xgnid.packet_temporal_layout import layout_from_segments
from xgnid.packet_temporal_specialization import PacketTemporalClassifier, PacketTemporalBlock


def locked_reference_state(inputs):
    settings = inputs.json('sources/config.json')
    expected = run.raw.read(run.parent.sources.CONFIG)
    run.require(settings == expected and run.archive.canonical_sha(inputs.json('sources/source_lock.json')) ==
                expected['checkpoint_manifest_sha256'], 'Archived source config/checkpoint lock differs from registered source')
    mapping = {}
    for name,item in expected['seeds']['42']['checkpoints'].items():
        name_in_snapshot = 'sources/source_checkpoints/seed42/'+name+'.pt'
        payload = inputs.data(name_in_snapshot)
        run.require(len(payload) == item['bytes'] and hashlib.sha256(payload).hexdigest() == item['sha256'],
                    'Original source checkpoint bytes differ: '+name)
        mapping[item['path']] = name_in_snapshot
    class SourceInputs:
        def data(self,name):
            return inputs.data(mapping[name])
        def tensor(self,name):
            return torch.load(io.BytesIO(self.data(name)),map_location='cpu',weights_only=True)
    source,models,_ = run.parent.sources.locked.restore_models(SourceInputs(),expected,42,torch.device('cpu'))
    return run.training.transaction.cpu_state(PacketTemporalClassifier(source,models['joint_ordered'],'P0'))


def verify_weights(inputs, summary, settings):
    reference = locked_reference_state(inputs)
    common = run.training.transaction.cpu_state(PacketTemporalBlock('P1',settings['new_module_seed']))
    for name in run.experiment.ARMS:
        for phase in ('epoch0','best','last'):
            saved = inputs.tensor(name+'/'+phase+'.pt')
            state = saved['state']
            original = {k:v for k,v in state.items() if not k.startswith('adjustment.')}
            added = {k.removeprefix('adjustment.'):v for k,v in state.items() if k.startswith('adjustment.')}
            run.require(set(original) == set(reference) and run.raw.state_digest(original) == run.raw.state_digest(reference),
                        'Original parameters/BN differ from locked source: '+name+'/'+phase)
            run.require(set(added) == set(common) and all(added[k].shape == common[k].shape for k in common), 'New module layout differs')
            if phase == 'epoch0':
                run.require(saved['epoch'] == 0 and all(torch.equal(added[k],common[k]) for k in common),
                            'Initial tensors are not common/zero-output registered tensors')
            else:
                expected_epoch = summary['models'][name]['best_epoch'] if phase == 'best' else settings['epochs']
                run.require(saved['epoch'] == expected_epoch, 'Checkpoint selection epoch differs')
                if phase == 'last':
                    run.require(saved['updates'] == settings['updates_per_arm'], 'Last checkpoint update budget differs')
                squared, source_squared, changed = 0.,0.,0
                for key,value in added.items():
                    delta = value.double()-common[key].double()
                    squared += float(delta.square().sum())
                    source_squared += float(common[key].double().square().sum())
                    changed += int(delta.ne(0).sum())
                observed = summary['best'][name] if phase == 'best' else summary['models'][name]['last_validation']
                receipt = observed['parameter_delta']['adjustment']
                run.require(math.isclose(math.sqrt(squared),receipt['absolute_l2'],abs_tol=1e-12,rel_tol=1e-10)
                            and math.isclose(math.sqrt(squared/source_squared),receipt['relative_l2'],abs_tol=1e-12,rel_tol=1e-10)
                            and changed == receipt['changed_elements'], 'Adjustment parameter changes differ from reloaded weights')


def verify_coverage(records, settings):
    run.require(len({r['sample_id'] for r in records}) == len(records), 'Duplicate coverage identities')
    for row in records:
        run.require(row['label'] in range(8), 'Invalid coverage label')
        rebuilt = layout_from_segments(row['sample_id'],row['segment_lengths'],settings['shuffle_seed'])['coverage']
        run.require(rebuilt == {k:v for k,v in row.items() if k != 'label'}, 'Coverage/permutation recomputation differs')
    return run.experiment.coverage_summary(records)


def check_records(records, expected_ids, coverage, settings):
    run.require([(r['sample_id'],r['label']) for r in records] == expected_ids, 'Prediction identities/labels differ')
    names = {'P0',*run.experiment.ARMS}
    for row in records:
        run.require(set(row['predictions']) == names and set(row['true_log_probability']) == names
                    and all(p in range(8) for p in row['predictions'].values())
                    and all(math.isfinite(v) and v <= 1e-6 for v in row['true_log_probability'].values()),
                    'Invalid prediction/log-probability export')
        run.require(row['coverage'] == coverage[row['sample_id']], 'Prediction coverage differs from actual-layout receipts')


def verify(inputs):
    settings, protocol, status = (inputs.json(n) for n in ('config.json','protocol_lock.json','status.json'))
    run.validate_settings(settings)
    run.require(protocol['settings'] == settings and protocol['test_access'] is False, 'Config/protocol scope differs')
    if status['status'] == 'source_locked':
        return {'passed':True,'completed_training_audited':False,'stage':'source_locked','test_predictions_loaded':False}
    coverage = {}
    cohorts = {}
    for part in ('train','val'):
        records = inputs.rows('coverage/'+part+'.jsonl.gz')
        require_size = settings['training_samples'] if part == 'train' else settings['validation_samples']
        run.require(len(records) == require_size, 'Coverage cohort size differs')
        observed = verify_coverage(records,settings)
        run.require(observed == inputs.json('coverage/'+part+'_summary.json'), 'Coverage summary differs')
        cohorts[part] = [(r['sample_id'],r['label']) for r in records]
        run.require(not set(coverage).intersection(r['sample_id'] for r in records), 'Train/validation coverage IDs overlap')
        coverage.update({r['sample_id']:r for r in records})
    run.require(run.archive.canonical_sha(cohorts['val']) == protocol['validation_cohort_sha256'], 'Wrong validation cohort')
    if status['status'] != 'completed':
        return {'passed':True,'completed_training_audited':False,'stage':status['status'],
                'coverage_recomputed':True,'test_predictions_loaded':False}
    summary, history, subset = (inputs.json(n) for n in ('summary.json','history.json','diagnostic_subset.json'))
    run.require([r['epoch'] for r in history] == list(range(settings['epochs']+1)), 'Incomplete epoch history')
    run.require(summary['settings'] == settings and summary['test_evaluated'] is False, 'Summary config/scope differs')
    train_ids = set(cohorts['train'])
    fixed_ids = [(r['sample_id'],r['label']) for r in subset]
    run.require(len(fixed_ids) == 8*settings['diagnostic_samples_per_class'] and len(set(fixed_ids)) == len(fixed_ids)
                and all(r['partition'] == 'train' for r in subset)
                and all(pair in train_ids for pair in fixed_ids)
                and all(sum(r['label'] == i for r in subset) == settings['diagnostic_samples_per_class'] for i in range(8)),
                'Invalid fixed training subset')
    rebuilt_subset = run.experiment.diagnostic.diagnostic_subset(
        [{'sample_id':sid,'label':label,'partition':'train'} for sid,label in cohorts['train']],settings)
    run.require(fixed_ids == [(r['sample_id'],r['label']) for r in rebuilt_subset], 'Fixed training subset selection changed')
    sampler = run.training.transaction.PairedSampler(settings['training_samples'],settings['batch_size'],settings['sampling_seed'])
    source_predictions = None
    chosen_predictions = {}
    for row in history:
        epoch = row['epoch']
        if epoch:
            sampler.start(epoch)
            run.require(row['order_sha256'] == sampler.order_sha256 and row['updates_per_arm'] == len(sampler)
                        and row['samples_per_arm'] == sampler.size and row['cumulative_updates_per_arm'] == epoch*len(sampler),
                        'Training order/update budget differs')
            sampler.cursor = sampler.size
        folder = 'observations/epoch_'+str(epoch)+'/'
        val, fixed = inputs.rows(folder+'validation.jsonl.gz'), inputs.rows(folder+'fixed_train.jsonl.gz')
        check_records(val,cohorts['val'],coverage,settings)
        check_records(fixed,fixed_ids,coverage,settings)
        actual_source = [r['predictions']['P0'] for r in val]
        run.require(source_predictions is None or actual_source == source_predictions,'Source predictions changed across epochs')
        source_predictions = actual_source
        for name in run.experiment.ARMS:
            actual = run.experiment.metric(val,name)
            saved = row['validation'][name]
            run.compare_metric(actual,saved)
            run.require(run.experiment.grouped_metrics(val,name) == saved['groups'], 'Segment/shuffle grouped metrics differ')
            run.require(math.isclose(run.experiment.metric(fixed,name)['nll'],saved['fixed_train_nll'],abs_tol=1e-6,rel_tol=1e-5),
                        'Fixed train NLL differs')
            run.require(all(v['absolute_l2'] == 0 and v['changed_elements'] == 0 for k,v in saved['parameter_delta'].items() if k != 'adjustment'),
                        'An original module changed')
            if epoch == summary['models'][name]['best_epoch']:
                chosen_predictions[name] = [r['predictions'][name] for r in val]
    selected = inputs.rows('selected_validation.jsonl.gz')
    check_records(selected,cohorts['val'],coverage,settings)
    run.require([r['predictions']['P0'] for r in selected] == source_predictions, 'Selected source changed')
    fixed_selected = inputs.rows('observations/epoch_selected/fixed_train.jsonl.gz')
    check_records(fixed_selected,fixed_ids,coverage,settings)
    run.compare_metric(run.experiment.metric(selected,'P0'),summary['best']['P0'])
    run.require(run.experiment.grouped_metrics(selected,'P0') == summary['best']['P0']['groups'], 'Source grouped metrics differ')
    for name in run.experiment.ARMS:
        best = max(history,key=lambda r:r['validation'][name]['macro_f1'])
        run.require(summary['models'][name]['best_epoch'] == best['epoch'] and
                    summary['models'][name]['updates'] == settings['updates_per_arm'], 'Best selection/budget differs')
        run.require(chosen_predictions[name] == [r['predictions'][name] for r in selected], 'Best raw replay prediction mismatch')
        run.compare_metric(run.experiment.metric(selected,name),summary['best'][name])
        run.training.metrics.check_metric(summary['best'][name],best['validation'][name])
        run.require(run.experiment.grouped_metrics(selected,name) == summary['best'][name]['groups'], 'Selected grouped metrics differ')
        run.require(math.isclose(run.experiment.metric(fixed_selected,name)['nll'],summary['best'][name]['fixed_train_nll'],
                                abs_tol=1e-6,rel_tol=1e-5), 'Selected fixed train NLL differs')
        run.require(summary['models'][name]['last_validation'] == history[-1]['validation'][name], 'Last metrics differ from ledger')
    measured = run.result_summary(selected,{n:summary['best'][n] for n in run.experiment.ARMS},summary['models'],settings)
    run.require(measured == summary, 'Result comparisons/gate recomputation differs')
    for key in summary['comparisons']:
        after,before = key.split('-')
        _,expected = run.experiment.compare(selected,after,before)
        run.require(inputs.rows('changes/'+key+'.jsonl.gz') == expected, 'Changed-sample export differs')
    verify_weights(inputs,summary,settings)
    final = inputs.json('final_verification.json')
    run.require(final['passed'] and final['updates_each'] == settings['updates_per_arm'] and final['total_updates'] == settings['total_updates']
                and final['test_graph_loads'] == 0, 'Final completion/budget/scope receipt differs')
    return {'passed':True,'completed_training_audited':True,'epochs':settings['epochs'],
            'samples':len(selected),'updates_each':settings['updates_per_arm'],'total_updates':settings['total_updates'],
            'coverage_and_permutations_recomputed':True,'all_epoch_metrics_NLL_groups_recomputed':True,
            'epoch0_best_last_weights_reloaded_and_originals_match_locked_source':True,
            'decision':summary['decision'],'test_predictions_loaded':False}


def audit(repo,commit,remote='origin'):
    run.require(len(commit) == 40 and all(c in '0123456789abcdef' for c in commit),'Exact result SHA required')
    env = run.archive.lfs_environment(repo)
    subprocess.run(['git','fetch','--no-tags',remote,commit],cwd=repo,env=env,check=True)
    prefix = 'outputs/'+run.OUTPUT+'/'
    names = subprocess.check_output(['git','ls-tree','-r','--name-only',commit,'--',prefix],cwd=repo,env=env,text=True).splitlines()
    required = {'config.json','protocol_lock.json','status.json','summary.json','history.json','diagnostic_subset.json',
                'selected_validation.jsonl.gz','final_verification.json','coverage/train_summary.json','coverage/val_summary.json',
                'sources/config.json','sources/source_lock.json'}
    selected = [p for p in names if p[len(prefix):] in required or p.endswith('.jsonl.gz')
                or p[len(prefix):].startswith('sources/source_checkpoints/seed42/')
                or any(p[len(prefix):] == n+'/'+phase+'.pt' for n in run.experiment.ARMS for phase in ('epoch0','best','last'))]
    spec = {'source_result_commit':commit,'source_directory':prefix.rstrip('/'),'inputs':{}}
    for path in selected:
        payload = subprocess.check_output(['git','show',commit+':'+path],cwd=repo,env=env)
        if payload.startswith(b'version https://git-lfs.github.com/spec/v1\n'):
            lines = payload.decode().splitlines()
            meta = {'sha256':lines[1].split(':')[1],'bytes':int(lines[2].split()[1])}
        else:
            meta = {'sha256':hashlib.sha256(payload).hexdigest(),'bytes':len(payload)}
        spec['inputs'][path[len(prefix):]] = meta
    inputs = run.archive.Archive(repo,spec,snapshot=True,env=env)
    missing = [prefix+n for n in spec['inputs'] if isinstance(inputs.locate(n),Path) and not inputs.locate(n).is_file()]
    if missing:
        subprocess.run(['git','lfs','fetch','--include='+','.join(missing),'--exclude=',remote,commit],cwd=repo,env=env,check=True)
    inputs.verify_all()
    return {'result_commit':commit,'input_bytes_sha256_verified':True,**verify(inputs)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,default=Path.cwd())
    parser.add_argument('--commit',required=True)
    parser.add_argument('--remote',default='origin')
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    result = audit(args.repo.resolve(),args.commit,args.remote)
    if args.output:
        run.raw.write(args.output,result)
    print(json.dumps(result,ensure_ascii=False))
