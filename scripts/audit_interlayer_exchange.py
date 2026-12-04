"""Recompute C0–C3 selection and gates from an immutable Git/LFS snapshot."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess

import torch

import run_interlayer_exchange as run
from audit_packet_temporal_specialization import locked_reference_state
from xgnid.interlayer_exchange import COMMON, Exchange


def verify_records(records, identities, source_predictions=None):
    run.require([(r['sample_id'],r['label']) for r in records]==identities,'Prediction cohort identities differ')
    for r in records:
        run.require(set(r['predictions'])==set(r['true_log_probability'])==set(run.NAMES)
                    and all(type(p) is int and p in range(8) for p in r['predictions'].values())
                    and all(math.isfinite(p) and p<=0 for p in r['true_log_probability'].values()),'Invalid paired predictions')
        if source_predictions is not None:
            run.require(r['predictions']['Ordered']==source_predictions[r['sample_id']],'Ordered replay changed')


def verify_metric(row, saved, fixed=None):
    run.diagnostic.training.metrics.check_metric(row,saved)
    run.require(math.isclose(row['nll'],saved['nll'],abs_tol=1e-10)
                and row['source_comparison']==saved['source_comparison'],'Recomputed NLL or change counts differ')
    if fixed is not None:
        run.require(math.isclose(fixed,saved['fixed_train_nll'],abs_tol=1e-10),'Recomputed fixed-training NLL differs')


def verify_weights(inputs, state, summary, settings, parent=None):
    source = locked_reference_state(inputs)
    trainable = inputs.json('trainable_parameters.json')
    common = {k for k in source if k.startswith(COMMON)}
    new = Exchange().state_dict()
    run.require(run.raw.state_digest(source)==inputs.json('provenance.json')['source_state_sha256'],'Source state differs')
    run.require(state['binding']==inputs.json('provenance.json') and state['settings']==settings,'Recovery binding differs')
    for n in run.ARMS:
        extra = {} if n=='C0' else {'exchange.'+k:v for k,v in new.items()}
        run.require(set(trainable[n])==common|set(extra),'Unmatched trainable scope: '+n)
        for phase in ('epoch0','best','last'):
            source_inputs = parent if phase=='epoch0' and parent is not None else inputs
            saved = source_inputs.tensor(f'{n}/{phase}.pt')
            weights = saved['state']
            run.require(saved['binding']==source_inputs.json('provenance.json') and weights.keys()==(source|extra).keys(),
                        'Checkpoint binding or layout differs')
            fixed = set(source) if phase=='epoch0' else set(source)-common
            run.require(all(torch.equal(weights[k],source[k]) for k in fixed),'Locked or frozen tensor changed: '+n+'/'+phase)
            run.require(all(weights[k].shape==v.shape for k,v in extra.items()),'Unmatched new parameter shapes')
            if phase=='epoch0':
                run.require(saved['epoch']==0 and all(torch.equal(weights[k],v) for k,v in extra.items()), 'Initial residual differs')
            else:
                expected = state['best'][n]['state'] if phase=='best' else state['models'][n]
                epoch = summary['models'][n]['best_epoch'] if phase=='best' else settings['epochs']
                run.require(saved['epoch']==epoch and all(torch.equal(v,expected[k]) for k,v in weights.items()),
                            'Checkpoint differs from recovery state: '+n+'/'+phase)


def verify(inputs,repo,remote,review_mode=False):
    settings = inputs.json('config.json')
    base = run.raw.read(run.CONFIG)
    review = run.raw.read(run.extension.CONFIG) if review_mode else None
    expected = run.extension.settings_for_review(base,review) if review_mode else base
    run.validate_settings(settings,review_mode)
    run.require(settings==expected,'Published config differs from registered settings')
    protocol = inputs.json('protocol_lock.json')
    run.require(protocol['settings']==settings and protocol.get('budget_review')==review,'Published protocol differs')
    for name,expected in protocol['code_sha256'].items():
        blob = subprocess.check_output(['git','show',protocol['code_commit']+':'+name],cwd=repo)
        run.require(hashlib.sha256(blob.replace(b'\r\n',b'\n')).hexdigest()==expected,'Git source hash differs: '+name)
    binding = inputs.json('provenance.json')
    run.require(binding['screen_protocol_sha256']==run.archive.canonical_sha(protocol),'Protocol binding differs')
    parent = run.extension.read_parent(repo,remote,review,base,include_observations=True) if review_mode else None
    zero_inputs = parent if parent is not None else inputs
    zero_binding = zero_inputs.json('provenance.json')
    structural,preflight = zero_inputs.json('structural_preflight.json'),zero_inputs.json('preflight.json')
    run.require(all(r['passed'] and r['test_graph_loads']==0 and r['binding']==zero_binding for r in (structural,preflight))
                and preflight['zero_optimizer_updates'] is True,'Missing scope or epoch-zero preflight')
    source_score_comparison = structural['source_score_comparison']
    run.require(source_score_comparison==zero_inputs.json('zero_initialization_scores.json')
                and (source_score_comparison['rtol'],source_score_comparison['atol'])==(1e-5,1e-5)
                and set(source_score_comparison['arms'])==set(run.ARMS)
                and all(r['passed'] for r in source_score_comparison['arms'].values()),'Missing source score comparison')
    aligned,source_report,old_metrics = run.overlap.load_inputs(repo,remote)
    run.overlap.calculate(aligned,source_report['class_order'],old_metrics)
    names = source_report['class_order']
    identities = [(r['sample_id'],names.index(r['label'])) for r in aligned]
    gold = {r['sample_id']:names.index(r['predictions']['Ordered']) for r in aligned}
    run.require(run.archive.canonical_sha(identities)==binding['sample_identity_sha256']['val'],'Locked validation hash differs')
    initial = zero_inputs.rows('observations/epoch_0/validation.jsonl.gz')
    verify_records(initial,identities,gold)
    run.require(all(all(gold[r['sample_id']]==p for p in r['predictions'].values()) for r in initial), 'Epoch-zero replay differs')
    status = inputs.json('status.json')['status']
    if status=='preflight_passed':
        return {'passed':True,'completed_screen_audited':False,'phase':status,'validation_samples':len(initial),'test_access':False}
    run.require(status=='completed','The uploaded screen is incomplete')
    summary = inputs.json('summary.json')
    state = inputs.tensor('recovery.pt')
    run.verify_budget(state,settings)
    history = inputs.json('history.json')
    run.require(history==state['history'],'Epoch ledger differs from recovery')
    review_receipt = None
    if parent is not None:
        boundary = run.extension.load_boundary(parent,review,base,binding,inputs.json('trainable_parameters.json'),run.verify_budget)
        review_receipt = run.extension.resume_receipt(boundary,review)
        run.require(inputs.json('budget_review_resume.json')==review_receipt
                    and history[:review['parent_epoch']+1]==boundary['history'],'Published history breaks the epoch-50 lineage')
        del boundary
    groups = run.cohorts(aligned)
    run.require(groups==inputs.json('common_error_cohorts.json'),'Wrong shared-error IDs')
    subset = inputs.json('diagnostic_subset.json')
    fixed_ids = [(r['sample_id'],r['label']) for r in subset]
    run.require(run.archive.canonical_sha(subset)==binding['fixed_train_sha256']
                and all(r['partition']=='train' and r['sample_id'] not in gold for r in subset)
                and len(set(fixed_ids))==8*settings['diagnostic_samples_per_class'],'Fixed diagnostic cohort differs')
    selected = inputs.rows('selected_validation.jsonl.gz')
    verify_records(selected,identities,gold)
    run.require(selected==inputs.rows('observations/epoch_selected/validation.jsonl.gz'),'Selected replay export differs')
    for epoch in history:
        folder = f"observations/epoch_{epoch['epoch']}/"
        epoch_inputs = parent if parent is not None and epoch['epoch']<=review['parent_epoch'] else inputs
        records = epoch_inputs.rows(folder+'validation.jsonl.gz')
        fixed_records = epoch_inputs.rows(folder+'fixed_train.jsonl.gz')
        verify_records(records,identities,gold)
        verify_records(fixed_records,fixed_ids)
        verify_metric(run.diagnostic.record_metrics(records,'Ordered'),epoch_inputs.json(folder+'Ordered.json'),
                      run.diagnostic.record_metrics(fixed_records,'Ordered')['nll'])
        for n in run.ARMS:
            saved = epoch['validation'][n]
            verify_metric(run.diagnostic.record_metrics(records,n),saved,run.diagnostic.record_metrics(fixed_records,n)['nll'])
            if epoch['epoch']==state['best'][n]['epoch']:
                run.require([r['predictions'][n] for r in records]==[r['predictions'][n] for r in selected],
                            'Selected prediction differs from best validation epoch: '+n)
                run.require(summary['models'][n]['best_epoch']==epoch['epoch'],'Selected best epoch differs: '+n)
    historical = {name:100*old_metrics[name]['macro_f1'] for name in ('P1','T0')}
    computed = run.summarize(selected,summary['models'],groups,settings,historical)
    if review_receipt is not None:
        computed['budget_review'] = review_receipt
    run.require(computed==summary,'Selected metrics or promotion gate differs')
    for a,b in run.PAIRS:
        run.require(inputs.rows(f'changes/{a}-{b}.jsonl.gz')==run.comparison(selected,a,b)[1],'Changed samples differ')
    verify_weights(inputs,state,summary,settings,parent)
    final = inputs.json('final_verification.json')
    run.require(final['passed'] and final['selected_raw_replay'] and final['test_graph_loads']==0
                and final['updates_per_arm']==settings['updates_per_arm'] and final['total_updates']==settings['total_updates'],
                'Final server run receipt differs')
    return {'passed':True,'completed_screen_audited':True,'validation_samples':len(selected),
            'updates_per_arm':settings['updates_per_arm'],'total_updates':settings['total_updates'],
            'validated_epoch_range':[0,settings['epochs']],
            'budget_review_resume':review_receipt,
            'all_epoch_predictions_recomputed':True,'checkpoints_and_frozen_bn_verified':True,
            'original_graphs_replayed_during_audit':False,'test_access':False,'decision':summary['decision']}


def audit(repo,commit,remote,review_mode=False):
    run.require(len(commit)==40 and all(c in '0123456789abcdef' for c in commit),'Exact output SHA required')
    env = run.archive.lfs_environment(repo)
    subprocess.run(['git','fetch','--no-tags',remote,commit],cwd=repo,env=env,check=True)
    manifest = json.loads(subprocess.check_output(['git','show',commit+':outputs-manifest.json'],cwd=repo,env=env))
    output_name = run.extension.OUTPUT if review_mode else run.OUTPUT
    prefix = output_name+'/'
    items = {n[len(prefix):]:v for n,v in manifest['files'].items()
             if n.startswith(prefix) and not n[len(prefix):].startswith(('publication/','sources/source_checkpoints/seed43/',
                                                                       'sources/source_checkpoints/seed44/'))}
    run.require(items and not any(v.get('kind')=='symlink' for v in items.values()),'Invalid selected artifact manifest')
    spec = {'source_result_commit':commit,'source_directory':'outputs/'+output_name,'inputs':items}
    inputs = run.archive.open_archive(repo,spec,True)
    torch.set_num_threads(1)
    return {'result_commit':commit,'selected_artifact_sha256_verified':True,**verify(inputs,repo,remote,review_mode)}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--commit',required=True)
    p.add_argument('--remote',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--extend-200',action='store_true')
    args = p.parse_args()
    run.raw.write(args.output,audit(args.repo.resolve(),args.commit,args.remote,args.extend_200))
