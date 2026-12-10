"""Run the gated screen and audit the exact GitHub snapshot."""
import argparse
import math
from pathlib import Path
import signal
import subprocess
import traceback

from filelock import FileLock

from class_candidate_evidence import snapshot
from flow_packet_pair_objective import ARMS, COUNTS, SETTINGS, V2, load_pairs, require
from flow_pair_preflight import ORDERED
from launch_representation_diagnosis import publish_snapshot
from run_flow_packet_pair_screen import locked_validation, raw, run, summarize, training
from sync_server_outputs import lfs_environment

CODE = Path(__file__).resolve().parents[1]
OUT = 'flow_packet_pair_screen_v1'
FILES = ('binding.json','exit.json','preflight.json','summary.json','history.json','selected_validation.jsonl.gz',
         'report.md','recovery.pt',*(arm+'/best.pt' for arm in ARMS),*(arm+'/last.pt' for arm in ARMS))


def verify(repo, commit, config):
    archived = snapshot(repo,'origin',commit,OUT,FILES)
    require(archived.json('binding.json')==config and archived.json('exit.json')['exit_code']==0,
            'Wrong result binding')
    pre = archived.json('preflight.json')
    require(pre['passed'] and pre['formal_updates']==pre['raw_graph_reads']['test']==0
            and pre['zero_matches_each']==dict.fromkeys(ARMS,13446) and pre['pair_inputs']==config['pairs']
            and pre['gradient']['same_input_max_abs_difference']>=0
            and all(pre['gradient']['arms'][n]['triplet_only_packet_gradient_l2']>0 for n in ('C','H')),
            'Preflight receipt missing required checks')
    rows = archived.rows('selected_validation.jsonl.gz')
    ids,gold = locked_validation(repo)
    require([(r['sample_id'],r['label']) for r in rows]==ids
            and [r['predictions']['Ordered'] for r in rows]==gold,'Archived validation predictions differ from source')
    rebuilt,reported = summarize(rows),archived.json('summary.json')
    require(all(reported[k]==v for k,v in rebuilt.items()) and reported['updates_each']==4220
            and reported['test_reads']==reported['raw_graph_reads']['test']==0,'Archived summary differs')
    history = archived.json('history.json')
    require([r['epoch'] for r in history]==list(range(21)) and history[0]['validation']==pre['zero_metrics'],
            'Incomplete history or mismatched epoch zero')
    for epoch,row in enumerate(history[1:],1):
        require(row['updates_per_arm']==211 and row['samples_per_arm']==107621 and row['cumulative_updates_per_arm']==211*epoch,
                'Inconsistent epoch budget')
        for n in ARMS:
            losses = row['loss_components'][n]
            expected = {'nll':107621, **(COUNTS if n in ('C','H') else {})}
            require({k:v['count'] for k,v in losses.items()}==expected and
                    all(math.isfinite(v['sum']) and math.isfinite(v['mean']) for v in losses.values()),
                    'Coverage or loss audit differs')
    for n in ARMS:
        epoch = max(range(21),key=lambda i:history[i]['validation'][n]['macro_f1'])
        observed = [r['predictions'][n] for r in rows]
        best,last = (archived.tensor(f'{n}/{label}.pt') for label in ('best','last'))
        require(epoch==reported['best_epochs'][n]==best['epoch'] and best['predictions']==observed
                and last['epoch']==20 and last['updates']==4220 and reported['last'][n]==history[-1]['validation'][n],
                'Best selection or last checkpoint differs')
        for saved in (best,last):
            require(saved['binding']['revision']==config['revision'],'Checkpoint revision differs')
        training.metrics.check_metric(rebuilt['metrics'][n],history[epoch]['validation'][n])
    return {'passed':True,'result_commit':commit,'code_commit':config['revision'],'preflight_verified':True,
            'updates_each':4220,'validation_rows':len(rows),'test_reads':0,
            'H_minus_C_pp':rebuilt['pairs']['H-C']['delta_pp'],'eligible_for_recheck':rebuilt['eligible_for_recheck'],
            'result_files_sha256':{name:meta['sha256'] for name,meta in archived.verified.items()}}


def execute(args):
    repo = args.repo.resolve()
    root = repo/'tmp'/OUT
    root.mkdir(parents=True,exist_ok=True)
    out = repo/'outputs'/OUT
    pub = out/'publication'
    pub.mkdir(parents=True,exist_ok=True)
    remote = subprocess.check_output(['git','remote','get-url','origin'],cwd=repo,text=True).strip()
    env = lfs_environment(repo)
    def publish(stage):
        return publish_snapshot(CODE,repo,pub,env,remote,stage,output_name=OUT)
    def stop(signum, _frame):
        raise InterruptedError(f'Signal {signum}')
    with FileLock(str(root/'launcher.lock'),timeout=0):
        prepared = load_pairs(repo)
        config = {'revision':args.revision,'ordered_sha256':ORDERED,'pair_commit':V2,'settings':SETTINGS,'pairs':prepared[2]}
        if (out/'binding.json').exists():
            require(raw.read(out/'binding.json')==config,'Output already bound to a different source or protocol')
        else:
            require(not any(p.name!='publication' for p in out.iterdir()),'Unbound output directory already exists')
            raw.write(out/'binding.json',config)
        if not (out/'exit.json').exists() or raw.read(out/'exit.json')['exit_code']!=0:
            handlers = {s:signal.signal(s,stop) for s in (signal.SIGINT,signal.SIGTERM)}
            try:
                run(repo,args.graph_root.resolve(),out,root/'source',config,prepared)
                raw.write(out/'exit.json',{'exit_code':0})
            except (Exception,KeyboardInterrupt):
                raw.write(out/'exit.json',{'exit_code':1,'traceback':traceback.format_exc()})
                publish('stopped')
                raise
            finally:
                for s,handler in handlers.items():
                    signal.signal(s,handler)
        result = publish('results')
        audit = verify(repo,result,config)
        receipt = 'publication/github_audit.json'
        raw.write(out/receipt,audit)
        final = publish('audit_receipt')
        checked = snapshot(repo,'origin',final,OUT,(*FILES,receipt))
        require(checked.json(receipt)==audit and
                all(checked.verified[name]['sha256']==digest for name,digest in audit['result_files_sha256'].items()),
                'Final publication differs from audited results')
        print('Verified GitHub result commit:',final,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('repo',type=Path)
    p.add_argument('revision')
    p.add_argument('graph_root',type=Path)
    execute(p.parse_args())
