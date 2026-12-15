"""User-invoked CPU screen, epoch-boundary recovery, GitHub publication and replay."""
import gzip
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import torch
from filelock import FileLock
import conditional_pair_screen as s
from launch_representation_diagnosis import publish_snapshot
from sync_server_outputs import lfs_environment


def verify_selected(view, val):
    """Recount from uploaded labels and predictions without the training metrics implementation."""
    summary = json.loads(view.data('summary.json'))
    rows = [json.loads(line) for line in gzip.decompress(view.data('selected.jsonl.gz')).splitlines()]
    s.check([(r['sample_id'], r['label'], r['steps']) for r in rows] ==
            list(zip(val['ids'], val['y'].tolist(), val['lengths'].tolist())), 'Selected cohort drift')
    for a in s.ALL:
        cm = [[0]*8 for _ in range(8)]
        for r in rows:
            pred = max(range(8), key=r['logp'][a].__getitem__)
            s.check(pred == r['pred'][a] and (r['steps'] or r['logp'][a]==r['logp']['G0']), 'Argmax or empty')
            cm[r['label']][pred] += 1
        macro = sum(2*cm[i][i]/max(1,sum(cm[i])+sum(line[i] for line in cm)) for i in range(8))/8
        stats = summary['metrics'][a]
        s.check(cm == stats['confusion'] and abs(macro-stats['macro'])<1e-12,'Class metrics '+a)
    for a,b in s.PAIRS:
        fixes = sum(r['pred'][a]==r['label']!=r['pred'][b] for r in rows)
        harms = sum(r['pred'][b]==r['label']!=r['pred'][a] for r in rows)
        paired = summary['paired'][a+'-'+b]['full']
        s.check((fixes, harms, fixes-harms)==(paired['repairs'],paired['regressions'],paired['net']),
                'Paired counts '+a+'-'+b)


def verify_result(view, model, val, binding, *, size=107621, pairs=42923):
    """Rebuild the 124 validation passes from uploaded weights, never refit."""
    state=view.tensor('recovery.pt')
    history=view.json('history.json')
    s.check(state['binding']==binding and history==state['history']
            and len(history)==len(state['weights'])==s.EPOCHS+1,'Invalid saved trajectory')
    heads={a:s.Correction() for a in s.ARMS}
    initial=s.Correction()
    steps=(size+511)//512
    order_hashes=[None]+[digests for _,_,_,digests in s.schedule(size,pairs)]
    for a in s.ARMS:
        opt=s.optimizer(heads[a])
        opt.load_state_dict(state['optim'][a])
        heads[a].load_state_dict(state['weights'][-1][a])
        s.check_state(heads[a],opt,s.EPOCHS*steps)
    for epoch,(row,weights) in enumerate(zip(history,state['weights'])):
        s.check((row['epoch'],row['updates'],row['order'])==(epoch,steps*epoch,order_hashes[epoch])
                and row['train_examples']==(size if epoch else 0)
                and row['pairs_per_aux_arm']==(pairs if epoch else 0),
                'Epoch sequence or order mismatch')
        for a,p in heads.items():
            p.load_state_dict(weights[a])
            s.check(all(torch.equal(v,initial.initial.state_dict()[k]) for k,v in p.initial.state_dict().items()),
                    'Frozen initial changed')
            if not epoch:
                s.check(all(torch.equal(v,weights[a][k]) for k,v in initial.state_dict().items()),'Nonzero epoch 0')
        s.check(s.score(model,val,heads)==row['validation'],'Wrong validation scores at '+str(epoch))
        if epoch%5==0:
            print('GitHub validation replay',epoch,'/',s.EPOCHS,flush=True)
    for name,payload in s.results(model,val,history,state['weights']).items():
        s.check(view.data(name)==payload,'Selected result mismatch '+name)
    verify_selected(view,val)


def train(repo,out):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    print('Checking archived preflight, train and validation inputs',flush=True)
    tr,v,models,digests,checks=s.sources.load(repo)
    model=models['pair_true']
    s.verify_frozen(models,digests)
    checks['model_digests']=digests
    binding=s.sha((out/'config.json').read_bytes()+s.dump(checks))
    if (out/'checks.json').exists():
        s.check((out/'checks.json').read_bytes()==s.dump(checks),'Source or checks changed')
    s.save(out/'checks.json',s.dump(checks))
    print('Training replay and validation zero checks passed',checks['exact_val_matches'],flush=True)
    hist,weights=s.run_epochs(model,tr,v,out,binding)
    s.verify_frozen(models,digests)
    for name,data in s.results(model,v,hist,weights).items():
        s.save(out/name,data)
    s.save(out/'status.json',s.dump(dict(status='completed',epoch=30,updates_per_arm=6330,
                                         frozen_verified=True,test_reads=0)))
    print((out/'report.md').read_text(encoding='utf-8'),flush=True)
    return models,digests,v,binding


def run(repo,rev):
    code=Path(__file__).resolve().parents[1]
    env=lfs_environment(repo)
    os.environ['PATH']=env['PATH']
    remote=subprocess.check_output(['git','remote','get-url','origin'],cwd=repo,text=True).strip()
    out=repo/'outputs'/s.OUT
    s.check(not out.is_symlink(),'Output symlink')
    cfg=s.dump(s.config(rev))
    if out.exists():
        s.check((out/'config.json').read_bytes()==cfg,'Different configuration, preserve old output')
        allowed=set(s.FILES)|{'publication'}|{str(Path(n).with_suffix(Path(n).suffix+'.partial')) for n in s.FILES}
        s.check(all(not p.is_symlink() and p.name in allowed for p in out.iterdir()),'Unrecognized files')
    else:
        out.mkdir(parents=True)
        s.save(out/'config.json',cfg)
    receipts=out/'publication'
    receipts.mkdir(exist_ok=True)
    receipt='publication/github_audit.json'
    path=out/receipt

    def publish(stage):
        print('Publishing',stage,flush=True)
        return publish_snapshot(code,repo,receipts,env,remote,stage,output_name=s.OUT)

    def readback(commit,names):
        view=s.snapshot(repo,'origin',commit,s.OUT,names)
        for n in names:
            s.check(view.data(n)==(out/n).read_bytes(),'GitHub payload differs '+n)
        return view

    def interrupt(sig,frame):
        raise InterruptedError('Signal '+str(sig))

    stop_signals=[signal.SIGTERM, signal.SIGINT]
    for sig in stop_signals:
        signal.signal(sig,interrupt)
    stage='prepare'
    try:
        if path.exists():
            # A stopped second push can be retried without further training.
            saved=json.loads(path.read_bytes())
            s.check(saved['source_commit']==rev and saved['passed'],'Receipt binding')
            before=readback(saved['result_commit'],s.FILES)
            s.check(saved['sha256']=={n:s.sha(before.data(n)) for n in s.FILES},'Receipt hashes')
        else:
            stage='screen'
            models,digests,v,binding=train(repo,out)
            stage='snapshot'
            commit=publish(stage)
            stage='readback'
            view=readback(commit,s.FILES)
            verify_result(view,models['pair_true'],v,binding)
            s.verify_frozen(models,digests)
            audit=dict(passed=True,source_commit=rev,result_commit=commit,
                       protocol=s.LOCK,preflight=s.sources.PREFLIGHT,retained_pairs=42923,
                       sha256={n:s.sha(view.data(n)) for n in s.FILES},
                       recomputed=True,validation_ids=13446,validation_epochs_per_arm=31,
                       updates_per_arm=6330,model_updates=25320,test_reads=0,
                       formal_predictions_changed=0)
            s.save(path,s.dump(audit))
        stage='receipt'
        final=publish(stage)
        readback(final,s.FILES+[receipt])
        print('Verified GitHub result commit:',final,flush=True)
        print('Receipt:',path,flush=True)
    except (Exception,KeyboardInterrupt) as exc:
        if stage in ('screen','snapshot','readback'):
            for sig in stop_signals:
                signal.signal(sig,signal.SIG_IGN)
            # Keep the intact epoch checkpoint. Do not publish a torn temporary file.
            for name in s.FILES:
                p=out/name
                partial=p.with_suffix(p.suffix+'.partial')
                if partial.is_file() and not partial.is_symlink():
                    partial.unlink()
            s.save(out/'status.json',s.dump(dict(status='stopped',stage=stage,
                         error=type(exc).__name__,checkpoint=(out/'recovery.pt').exists(),test_reads=0)))
            failed=publish('stopped')
            names=[n for n in s.FILES if (out/n).is_file()]
            readback(failed,names)
            print('Verified stopped snapshot:',failed,flush=True)
        raise


if __name__=='__main__':
    repo=Path(sys.argv[1]).resolve()
    with FileLock(str(repo/'tmp'/(s.OUT+'.lock')),timeout=0):
        run(repo,sys.argv[2])
