"""Registered seed42 Q0–Q2 screen after the audited full-raw 1A preflight."""
import argparse
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import signal
import subprocess
import traceback

import torch
from torch.nn import functional as F
from filelock import FileLock

import class_query_screen_cache as cache_io
import conditional_complement_training as training
import ordered_error_overlap as overlap
import summarize_conditional_complement as metrics
from launch_representation_diagnosis import publish_snapshot
from xgnid.class_query_preflight import ARMS, QueryCorrection


OUTPUT = 'class_query_screen_v1'
CODE = Path(__file__).resolve().parents[1]
CONFIG = CODE/'configs'/(OUTPUT+'.json')
raw, require, transaction = training.raw, training.require, training.transaction
preflight, prior = cache_io.preflight, cache_io.prior
archive = preflight.archive
NAMES = ('Ordered',*ARMS)
PAIRS = [('Q1','Ordered'),('Q2','Ordered'),('Q0','Ordered'),('Q1','Q0'),('Q2','Q0'),('Q2','Q1')]
DIRECTIONS = (('Benign','Spoofing'),('Spoofing','Benign'))


def make_models(settings,device):
    models = {n:QueryCorrection(n,settings['seed']).to(device) for n in ARMS}
    preflight.assert_arms_match(models)
    require({n:sum(p.numel() for p in m.parameters()) for n,m in models.items()}==settings['parameter_counts'],
            'Registered trainable parameter counts differ')
    return models


def optimizer(model,settings):
    return torch.optim.Adam(model.parameters(),lr=settings['learning_rate'],betas=tuple(settings['adam_betas']),
                            eps=settings['adam_eps'],weight_decay=settings['weight_decay'])


def loss_fn(name,model,features,labels):
    loss = F.nll_loss(F.log_softmax(model(*features),dim=1),labels)
    return loss,{'nll':loss}


def measurement(rows,name):
    result = metrics.metrics(rows,name)
    result['nll'] = -math.fsum(r['true_log_probability'][name] for r in rows)/len(rows)
    return result


@torch.no_grad()
def evaluate(models,cache,settings,device,zero=False):
    for m in models.values():
        m.eval()
    records = []
    for start in range(0,len(cache.ids),settings['eval_batch_size']):
        stop = min(start+settings['eval_batch_size'],len(cache.ids))
        features,y = cache.batch(range(start,stop),device)
        reference,has_step = features[0],features[-1]
        paired = {'Ordered':reference,**{n:m(*features) for n,m in models.items()}}
        for n,x in paired.items():
            require(bool(torch.isfinite(x).all()) and torch.equal(x[~has_step],reference[~has_step]),
                    'Nonfinite score or no-window fallback differs: '+n)
            if zero:
                require(torch.equal(x,reference),'Nonzero epoch-0 correction: '+n)
        predictions = {n:x.argmax(1).tolist() for n,x in paired.items()}
        logprob = {n:F.log_softmax(x,dim=1).gather(1,y[:,None]).flatten().tolist() for n,x in paired.items()}
        counts = cache.lengths[start:stop].tolist()
        for i,(sid,label,count) in enumerate(zip(cache.ids[start:stop],y.tolist(),counts)):
            records.append({'sample_id':sid,'label':label,'valid_windows':count,
                            'predictions':{n:v[i] for n,v in predictions.items()},
                            'true_log_probability':{n:v[i] for n,v in logprob.items()}})
    return records


def compare(rows,after,before):
    counts = dict.fromkeys(('repair','regression','wrong_to_wrong'),0)
    changes = []
    before_correct = 0
    for r in rows:
        a,b,y = r['predictions'][after],r['predictions'][before],r['label']
        before_correct += int(b==y)
        if a==b:
            continue
        kind = 'repair' if a==y else 'regression' if b==y else 'wrong_to_wrong'
        counts[kind] += 1
        changes.append({'sample_id':r['sample_id'],'label':y,'before':b,'after':a,
                        'valid_windows':r['valid_windows'],'kind':kind})
    before_errors = len(rows)-before_correct
    return {'samples':len(rows),'before_correct':before_correct,'before_errors':before_errors,**counts,
            'repair_rate':counts['repair']/before_errors if before_errors else None,
            'regression_rate':counts['regression']/before_correct if before_correct else None,
            'net_correct':counts['repair']-counts['regression']},changes


def stage0_diagnostics(repo,remote):
    snap = prior.snapshot(repo,remote,preflight.PRIOR_RESULT,prior.OUTPUT,('validation_candidates.jsonl','summary.json'))
    records = [json.loads(line) for line in snap.data('validation_candidates.jsonl').splitlines()]
    out = {'focus54':set(),'all119':set(),'focus72':set()}
    for r in records:
        if r['focus_common_error']:
            out['focus72'].add(r['sample_id'])
        if r['ordered_error_pair_in_top2'] and r['one_step_windows']:
            out['all119'].add(r['sample_id'])
            if r['focus_common_error']:
                out['focus54'].add(r['sample_id'])
    require({n:len(v) for n,v in out.items()}=={'focus54':54,'all119':119,'focus72':72},'Stage-0 diagnostic sets changed')
    return out


def historical_p1(repo,remote):
    snap = prior.snapshot(repo,remote,overlap.TEMPORAL,preflight.COVERAGE,('summary.json',))
    data = snap.json('summary.json')
    return {'epoch':data['models']['P1']['best_epoch'],'macro_f1':data['best']['P1']['macro_f1'],
            'per_class':data['best']['P1']['per_class'],'result_commit':overlap.TEMPORAL}


def summarize(rows,selected_epochs,groups,p1,settings):
    measured = {n:measurement(rows,n) for n in NAMES}
    focus = {n:{k:measured[n]['per_class'][k]['f1-score'] for k in settings['focus_classes']} for n in NAMES}
    focus['P1'] = {k:p1['per_class'][k]['f1-score'] for k in settings['focus_classes']}
    strata = {'zero':[r for r in rows if r['valid_windows']==0],
              'one':[r for r in rows if r['valid_windows']==1],
              'multiple':[r for r in rows if r['valid_windows']>1]}
    comparisons = {}
    for a,b in PAIRS:
        name = a+'-'+b
        item,_ = compare(rows,a,b)
        item['macro_f1_pp'] = 100*(measured[a]['macro_f1']-measured[b]['macro_f1'])
        item['by_window_count'] = {key:compare(subset,a,b)[0] for key,subset in strata.items()}
        zero = item['by_window_count']['zero']
        require(zero['repair']==zero['regression']==zero['wrong_to_wrong']==0,
                'No-window fallback does not agree across arms')
        comparisons[name] = item
    directional = {a+'→'+b:{n:measured[n]['confusion_matrix'][metrics.LABELS.index(a)][metrics.LABELS.index(b)]
                           for n in NAMES} for a,b in DIRECTIONS}
    cohorts = {group:{n:compare([r for r in rows if r['sample_id'] in ids],n,'Ordered')[0] for n in ARMS}
               for group,ids in groups.items()}
    q2_gain = comparisons['Q2-Q1']['macro_f1_pp']
    ordered_gain = comparisons['Q2-Ordered']['macro_f1_pp']
    drops = {k:100*(focus['Ordered'][k]-focus['Q2'][k]) for k in settings['focus_classes']}
    gate = {'minimum_gain_vs_q1_pp':settings['min_q2_minus_q1_pp'],
            'gain_vs_q1_pp':q2_gain,'gain_vs_ordered_pp':ordered_gain,
            'maximum_allowed_focus_drop_pp':settings['max_focus_f1_drop_pp'],'focus_drops_vs_ordered_pp':drops,
            'promote_to_feedback':q2_gain+1e-12>=settings['min_q2_minus_q1_pp'] and ordered_gain>0
                                  and max(drops.values())<=settings['max_focus_f1_drop_pp']+1e-12,
            'feedback_started':False}
    return {'schema':settings['schema'],'settings':settings,'selected_epochs':selected_epochs,'validation':measured,
            'historical_P1':p1,'comparisons':comparisons,'focus_f1':focus,'directional_errors':directional,
            'stage0_diagnostic_cohorts':cohorts,'decision':gate,'test_evaluated':False}


def render(summary):
    lines = ['# Frozen Q0–Q2 30轮筛选', '', '|模型|最佳轮|验证 Macro-F1 %|', '|---|---:|---:|']
    for n in NAMES:
        lines.append(f"|{n}|{summary['selected_epochs'][n]}|{100*summary['validation'][n]['macro_f1']:.9f}|")
    p1 = summary['historical_P1']
    lines.extend([f"|P1（历史）|{p1['epoch']}|{100*p1['macro_f1']:.9f}|", '', '|对照|差值（百分点）|修复|退步|',
                  '|---|---:|---:|---:|'])
    for name,r in summary['comparisons'].items():
        lines.append(f"|{name}|{r['macro_f1_pp']:+.6f}|{r['repair']}|{r['regression']}|")
    lines.extend(['', '|窗口数|样本|Q2−Q1 修复|Q2−Q1 退步|Q2−Ordered 修复|Q2−Ordered 退步|',
                  '|---|---:|---:|---:|---:|---:|'])
    for key,label in (('zero','0'),('one','1'),('multiple','多个')):
        q1 = summary['comparisons']['Q2-Q1']['by_window_count'][key]
        ordered = summary['comparisons']['Q2-Ordered']['by_window_count'][key]
        lines.append(f"|{label}|{q1['samples']}|{q1['repair']}|{q1['regression']}|{ordered['repair']}|{ordered['regression']}|")
    lines.extend(['','|重点类|'+ '|'.join((*NAMES,'P1（历史）'))+'|','|---|'+('---:|'*5)])
    for label in summary['settings']['focus_classes']:
        lines.append('|'+label+'|'+'|'.join(f"{100*summary['focus_f1'][n][label]:.6f}%" for n in (*NAMES,'P1'))+'|')
    lines.extend(['','|错分方向|'+ '|'.join(NAMES)+'|','|---|'+('---:|'*4)])
    for direction,counts in summary['directional_errors'].items():
        lines.append('|'+direction+'|'+'|'.join(str(counts[n]) for n in NAMES)+'|')
    conclusion = '达到' if summary['decision']['promote_to_feedback'] else '未达到'
    lines.extend(['',f'Q2 {conclusion}反馈实验的晋级条件。逐样本对照和 54／119／72 诊断子集见汇总及预测。'])
    return '\n'.join(lines)+'\n'


def verify_budget(state,settings):
    sampler = transaction.PairedSampler(settings['training_samples'],settings['batch_size'],settings['sampling_seed'])
    require(state['completed_epoch']==settings['epochs'] and state['updates']==settings['updates_per_arm']
            and [row['epoch'] for row in state['history']]==list(range(settings['epochs']+1)), 'Unfinished paired budget')
    require(len(sampler)==settings['updates_per_epoch'] and int(state['sampler']['cursor'])==sampler.size,
            'Final sampler cursor differs')
    for entry in state['history'][1:]:
        sampler.start(entry['epoch'])
        require(entry['order_sha256']==sampler.order_sha256 and entry['samples_per_arm']==sampler.size
                and entry['updates_per_arm']==len(sampler) and entry['cumulative_updates_per_arm']==entry['epoch']*len(sampler),
                'Random order or paired update accounting differs')
        sampler.cursor = sampler.size
    require(torch.equal(sampler.generator.get_state(),state['sampler']['generator'])
            and sampler.order_sha256==state['sampler']['order_sha256'],'Final random generator or sampler order differs')
    for n in ARMS:
        saved = state['best'][n]
        expected = max(state['history'],key=lambda row:row['validation'][n]['macro_f1'])
        require(saved['epoch']==expected['epoch'] and saved['validation']==expected['validation'][n],
                'Selected epoch differs from validation history: '+n)
        optim = state['optimizers'][n]
        require(optim['state'] and all(int(x['step'])==state['updates'] for x in optim['state'].values()),
                'Adam cursor differs: '+n)
        require(all(group['lr']==settings['learning_rate'] and list(group['betas'])==settings['adam_betas']
                    and group['eps']==settings['adam_eps'] and group['weight_decay']==settings['weight_decay']
                    for group in optim['param_groups']), 'Adam settings changed: '+n)


def run(repo,data_root,remote,output):
    settings = raw.read(CONFIG)
    require(settings['epochs']==30 and settings['test_access'] is False and settings['automatic_feedback'] is False
            and settings['automatic_extension'] is False and settings['window']=='ordered_valid_h2_one_step_only',
            'Expected the registered seed42 30-epoch screen only')
    raw.seed_all(settings['seed'])
    files = ('configs/class_query_screen_v1.json','scripts/run_class_query_screen.py','scripts/class_query_screen_cache.py',
             'scripts/run_class_query_preflight.py','src/xgnid/class_query_preflight.py',
             'scripts/conditional_complement_training.py','scripts/launch_class_query_screen.sh')
    binding = {'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=CODE,text=True).strip(),
               'code_sha256':{n:hashlib.sha256((CODE/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for n in files},
               'settings_sha256':archive.canonical_sha(settings),'preflight_audit_commit':settings['preflight_audit_commit']}
    preflight.sources.immutable(output/'config.json',settings)
    preflight.sources.immutable(output/'protocol_lock.json',binding)
    if (output/'final_verification.json').exists() and raw.read(output/'status.json')['status']=='completed':
        return
    raw.write(output/'status.json',{'status':'pack_frozen_features','test_access':False})
    models = make_models(settings,torch.device('cpu'))
    initial = {n:raw.state_digest(m.state_dict()) for n,m in models.items()}
    caches,receipts,device,gated = cache_io.prepare(repo,data_root,remote,settings,output,binding,initial)
    preflight.sources.immutable(output/'cache_receipts.json',receipts)
    binding = {**binding,'cached_inputs':{part:r['sha256'] for part,r in receipts.items()},
               'audited_frozen_state_sha256':gated['frozen_state_sha256']}
    for m in models.values():
        m.to(device)
    raw.write(output/'status.json',{'status':'training','test_access':False})

    def observe(current,epoch):
        rows = evaluate(current,caches['val'],settings,device,zero=epoch==0)
        folder = output/'observations'/f'epoch_{epoch}'
        folder.mkdir(parents=True,exist_ok=True)
        raw.save_predictions(folder/'validation.jsonl.gz',rows)
        return {n:[r['predictions'][n] for r in rows] for n in ARMS},{n:measurement(rows,n) for n in NAMES}

    state = training.fit(models,caches['train'],settings,binding,device,output,loss_fn,
                         optimizer_fn=optimizer,evaluate_epoch=observe)
    verify_budget(state,settings)
    for name,model in models.items():
        model.load_state_dict(state['best'][name]['state'],strict=True)
    chosen = evaluate(models,caches['val'],settings,device)
    for n in ARMS:
        saved = state['best'][n]
        require([r['predictions'][n] for r in chosen]==saved['predictions']
                and measurement(chosen,n)==saved['validation'],'Selected frozen-cache replay differs: '+n)
    epochs = {'Ordered':0,**{n:state['best'][n]['epoch'] for n in ARMS}}
    summary = summarize(chosen,epochs,stage0_diagnostics(repo,remote),historical_p1(repo,remote),settings)
    raw.write(output/'summary.json',summary)
    raw.write(output/'history.json',state['history'])
    raw.save_predictions(output/'selected_validation.jsonl.gz',chosen)
    (output/'changes').mkdir(exist_ok=True)
    for a,b in PAIRS:
        raw.save_predictions(output/'changes'/f'{a}-{b}.jsonl.gz',compare(chosen,a,b)[1])
    (output/'report.md').write_text(render(summary),encoding='utf-8')
    raw.write(output/'final_verification.json',{'passed':True,'epochs':settings['epochs'],'updates_per_arm':state['updates'],
        'total_updates':len(ARMS)*state['updates'],'validation_samples':len(chosen),'selected_cache_replay':True,
        'frozen_modules_used_in_optimizer':0,'verified_parent_preflight':settings['preflight_result_commit'],
        'test_graph_reads':0,'test_access':False})
    raw.write(output/'status.json',{'status':'completed','test_access':False})


def audit(repo,remote,commit):
    settings = raw.read(CONFIG)
    parent,gated = cache_io.load_preflight(repo,remote,settings)
    aligned = parent.rows('val_alignment.jsonl.gz')
    requested = ('config.json','protocol_lock.json','history.json','summary.json','final_verification.json','cache_receipts.json',
                 'status.json','recovery.pt','selected_validation.jsonl.gz','report.md')
    requested += tuple(f'{n}/{tag}.pt' for n in ARMS for tag in ('epoch0','last','best'))
    requested += tuple(f'changes/{a}-{b}.jsonl.gz' for a,b in PAIRS)
    requested += tuple(f'observations/epoch_{e}/validation.jsonl.gz' for e in range(settings['epochs']+1))
    result = prior.snapshot(repo,remote,commit,OUTPUT,requested)
    protocol,final = result.json('protocol_lock.json'),result.json('final_verification.json')
    require(result.json('config.json')==settings and result.json('status.json')['status']=='completed'
            and final['passed'] and final['selected_cache_replay'] and final['test_graph_reads']==0
            and final['test_access'] is False and final['frozen_modules_used_in_optimizer']==0
            and final['epochs']==settings['epochs'] and final['total_updates']==settings['total_updates'], 'Incomplete screen')
    for name,digest in protocol['code_sha256'].items():
        blob = subprocess.check_output(['git','show',protocol['code_commit']+':'+name],cwd=repo)
        require(hashlib.sha256(blob.replace(b'\r\n',b'\n')).hexdigest()==digest,'Screen code digest differs: '+name)
    state = result.tensor('recovery.pt')
    receipts = result.json('cache_receipts.json')
    for part,stamp in receipts.items():
        require(stamp['binding']['partition']==part and stamp['binding']['cohort_sha256']==gated['cohort_sha256']
                and stamp['binding']['weights']==gated['frozen_state_sha256'] and stamp['test_graph_reads']==0,
                'Published cache binding differs')
    require(state['binding']=={**protocol,'cached_inputs':{p:s['sha256'] for p,s in receipts.items()},
            'audited_frozen_state_sha256':gated['frozen_state_sha256']} and state['settings']==settings,
            'Recovery state is not bound to the audited split')
    verify_budget(state,settings)
    require(result.json('history.json')==state['history'],'Recovery history differs')
    expected = [(r['sample_id'],r['label'],r['one_step'],r['ordered']) for r in aligned]

    def records(path,zero=False):
        rows = result.rows(path)
        require([(r['sample_id'],r['label'],r['valid_windows'],r['predictions']['Ordered']) for r in rows]==expected,
                'Published identities, Ordered predictions or window counts differ')
        for r in rows:
            require(set(r['predictions'])==set(r['true_log_probability'])==set(NAMES)
                    and all(isinstance(p,int) and 0<=p<8 for p in r['predictions'].values())
                    and all(math.isfinite(p) and p<=0 for p in r['true_log_probability'].values()),'Invalid prediction row')
            if zero or r['valid_windows']==0:
                require(all(p==r['predictions']['Ordered'] for p in r['predictions'].values()),'Zero/fallback replay differs')
        return rows

    chosen = records('selected_validation.jsonl.gz')
    for epoch in state['history']:
        e = epoch['epoch']
        rows = records(f'observations/epoch_{e}/validation.jsonl.gz',zero=e==0)
        for n in NAMES:
            require(measurement(rows,n)==epoch['validation'][n],'Epoch metric recomputation differs')
            if n in ARMS and e==state['best'][n]['epoch']:
                require([r['predictions'][n] for r in rows]==state['best'][n]['predictions']
                        ==[r['predictions'][n] for r in chosen] and measurement(chosen,n)==epoch['validation'][n],
                        'Selected checkpoint replay differs')
    template = make_models(settings,torch.device('cpu'))
    for n in ARMS:
        epoch_zero = result.tensor(f'{n}/epoch0.pt')
        shape = template[n].state_dict()
        initial_state = epoch_zero['state']
        require(epoch_zero['binding']==state['binding'] and epoch_zero['epoch']==0 and initial_state.keys()==shape.keys()
                and all(v.shape==shape[k].shape and v.dtype==shape[k].dtype for k,v in initial_state.items())
                and raw.state_digest(initial_state)==gated['frozen_state_sha256'][n],
                'Epoch 0 tensors differ from audited 1A')
        for label,target in (('best',state['best'][n]['state']),('last',state['models'][n])):
            view = result.tensor(f'{n}/{label}.pt')
            require(view['binding']==state['binding'] and view['state'].keys()==target.keys()
                    and all(torch.equal(v,target[k]) for k,v in view['state'].items()),'Checkpoint view differs')
    epochs = {'Ordered':0,**{n:state['best'][n]['epoch'] for n in ARMS}}
    computed = summarize(chosen,epochs,stage0_diagnostics(repo,remote),historical_p1(repo,remote),settings)
    require(result.json('summary.json')==computed and result.data('report.md').decode().replace('\r\n','\n')==render(computed),
            'Selected summary, report or promotion rule differs')
    for a,b in PAIRS:
        require(result.rows(f'changes/{a}-{b}.jsonl.gz')==compare(chosen,a,b)[1],'Paired sample changes differ')
    return {'passed':True,'result_commit':commit,'validated_epoch_range':[0,settings['epochs']],
            'updates_per_arm':state['updates'],'total_updates':len(ARMS)*state['updates'],
            'predictions_and_windows_recomputed':True,'selected_frozen_cache_replay_verified':True,
            'preflight_audit_commit':settings['preflight_audit_commit'],'test_access':False,'decision':computed['decision']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--data-root',type=Path)
    p.add_argument('--remote',default='origin')
    p.add_argument('--publish',action='store_true')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--audit',metavar='COMMIT')
    mode.add_argument('--publish-only',action='store_true')
    args = p.parse_args()
    repo,remote = args.repo.resolve(),args.remote
    torch.set_num_threads(1)
    if args.audit:
        print(json.dumps(audit(repo,remote,args.audit)))
        return
    output = repo/'outputs'/OUTPUT
    receipts = output/'publication'
    receipts.mkdir(parents=True,exist_ok=True)
    (repo/'tmp').mkdir(exist_ok=True)
    lookup = subprocess.run(['git','remote','get-url',remote],cwd=repo,capture_output=True,text=True)
    url = lookup.stdout.strip() if lookup.returncode==0 else remote
    def interrupt(signum,frame):
        raise InterruptedError('Signal '+str(signum))

    with FileLock(str(repo/'tmp'/(OUTPUT+'.lock')),timeout=0):
        previous = {sig:signal.signal(sig,interrupt) for sig in (signal.SIGINT,signal.SIGTERM)}
        try:
            if args.publish_only:
                require(raw.read(output/'status.json')['status']=='completed','Screen has not completed')
            else:
                run(repo,args.data_root,remote,output)
        except BaseException:
            (output/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
            if args.publish and not args.publish_only:
                for sig in previous:
                    signal.signal(sig,signal.SIG_IGN)
                try:
                    publish_snapshot(CODE,repo,receipts,archive.lfs_environment(repo),url,'interrupted',output_name=OUTPUT)
                except Exception:
                    (receipts/'publication_failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
            raise
        finally:
            for sig,handler in previous.items():
                signal.signal(sig,handler)
        if args.publish or args.publish_only:
            publish = partial(publish_snapshot,CODE,repo,receipts,archive.lfs_environment(repo),url,output_name=OUTPUT)
            try:
                commit = publish('snapshot')
                raw.write(receipts/'github_audit.json',audit(repo,remote,commit))
                publish('audit_receipt')
            except Exception:
                (receipts/'publication_failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
                raise


if __name__=='__main__':
    main()
