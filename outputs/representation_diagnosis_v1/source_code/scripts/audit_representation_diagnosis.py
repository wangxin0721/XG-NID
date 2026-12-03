"""Read a Git/LFS snapshot and recompute diagnosis from archived representations."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess

import torch

import ordered_error_overlap as overlap
import representation_diagnosis as diagnosis
import fixed_transition_archive as archive
from audit_packet_temporal_specialization import locked_reference_state


def close(a,b,path='root'):
    if isinstance(a,dict):
        diagnosis.require(isinstance(b,dict) and a.keys()==b.keys(),'Audit keys differ: '+path)
        for k in a:
            close(a[k],b[k],path+'.'+k)
    elif isinstance(a,list):
        diagnosis.require(isinstance(b,list) and len(a)==len(b),'Audit length differs: '+path)
        for i,(x,y) in enumerate(zip(a,b)):
            close(x,y,path+'.'+str(i))
    elif isinstance(a,float):
        diagnosis.require(isinstance(b,(float,int)) and math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-8),'Audit value differs: '+path)
    else:
        diagnosis.require(a==b,'Audit value differs: '+path)


def verify(inputs,repo,remote):
    settings = inputs.json('config.json')
    expected_settings = json.loads((Path(__file__).resolve().parents[1]/'configs/representation_diagnosis_v1.json').read_text())
    diagnosis.require(settings==expected_settings,'Diagnostic configuration differs from registered code')
    torch.set_num_threads(1)
    cache = inputs.tensor('representations.pt')
    final = inputs.json('final_verification.json')
    diagnosis.require(final['passed'] and final['new_optimizer_updates']==0 and final['test_graph_loads']==0
                      and final['source_parameters_and_BN_unchanged'] and final['full_validation_predictions_reproduced']==13446,
                      'Missing completion/source/scope receipt')
    diagnosis.require(final['features_sha256']==hashlib.sha256(inputs.data('representations.pt')).hexdigest(), 'Feature hash differs')
    original = locked_reference_state(inputs)
    diagnosis.require(archive.raw.state_digest(original)==final['initial_state_sha256']==cache['binding']['initial_state_sha256'],
                      'Original Ordered state differs')
    aligned,source_report,metrics = overlap.load_inputs(repo,remote)
    overlap.calculate(aligned,source_report['class_order'],metrics)
    close(inputs.json('reference_predictions_sources.json'),source_report)
    close(diagnosis.pair_cases(aligned),cache['pairs'])
    selection = inputs.json('selection.json')
    population = inputs.rows('training_selection_population.jsonl.gz')
    diagnosis.require(len(population)==107621 and len({r['sample_id'] for r in population})==107621,
                      'Incomplete training-selection population')
    diagnosis.require([r['sample_id'] for r in diagnosis.balanced(population,settings['reference_per_class'],42)]
                      ==selection['train_reference_ids'],'Training reference selection differs')
    diagnosis.require([r['sample_id'] for r in cache['train']]==selection['train_reference_ids']
                      and {r['sample_id'] for r in cache['queries']}==set(selection['query_ids'])
                      and cache['monitor_ids']==selection['monitor_ids'],'Selected features differ')
    val_rows = [{'sample_id':r['sample_id'],'label':diagnosis.LABELS.index(r['label'])} for r in aligned]
    diagnosis.require([r['sample_id'] for r in diagnosis.balanced(val_rows,settings['monitor_per_class'],420064)]
                      ==cache['monitor_ids'],'Monitoring subset differs')
    replay = inputs.rows('ordered_validation_replay.jsonl.gz')
    close(replay,cache['ordered_predictions'])
    diagnosis.require(len(replay)==len(aligned),'Incomplete raw graph validation replay')
    for actual,expected in zip(replay,aligned):
        diagnosis.require(actual['sample_id']==expected['sample_id'] and actual['label']==diagnosis.LABELS.index(expected['label'])
                          and actual['prediction']==diagnosis.LABELS.index(expected['predictions']['Ordered']),
                          'Source raw replay disagrees with archived prediction')
    profiles = inputs.json('input_profiles.json')
    close(profiles['train_reference']+profiles['validation'],cache['input_profiles'])
    diagnosis.require(inputs.json('status.json')['status']=='completed','Diagnosis not completed')
    summary,evidence = diagnosis.analyze(cache,settings)
    close(summary,inputs.json('summary.json'));close(evidence,inputs.json('evidence.json'))
    protocol = diagnosis.next_protocol(summary)
    protocol['diagnostic_summary_sha256'] = hashlib.sha256(inputs.data('summary.json')).hexdigest()
    close(protocol,inputs.json('next_50_epoch_protocol.json'))
    diagnosis.require(inputs.data('report.md').decode()==diagnosis.report(summary),'Rendered diagnosis differs')
    registration = inputs.json('registration.json')
    for name,digest in registration['files_sha256'].items():
        diagnosis.require(hashlib.sha256(inputs.data('source_code/'+name).replace(b'\r\n',b'\n')).hexdigest()==digest,
                          'Archived computation source differs: '+name)
        source_bytes = subprocess.check_output(['git','show',registration['code_commit']+':'+name],cwd=repo)
        diagnosis.require(hashlib.sha256(source_bytes.replace(b'\r\n',b'\n')).hexdigest()==digest,
                          'Registered source differs from its Git commit: '+name)
    return {'passed':True,'source_based_neighbor_recomputation':True,'raw_graphs_replayed_during_audit':False,
            'raw_graph_replay_server_receipt_verified':True,'new_optimizer_updates':0,'test_access':False,
            'matched_pairs':len(cache['pairs']),'decision':summary['decision']}


def audit(repo,commit,remote='origin'):
    diagnosis.require(len(commit)==40 and all(c in '0123456789abcdef' for c in commit),'Exact result SHA required')
    env = archive.lfs_environment(repo)
    subprocess.run(['git','fetch','--no-tags',remote,commit],cwd=repo,env=env,check=True)
    prefix = 'outputs/'+diagnosis.OUTPUT+'/'
    names = subprocess.check_output(['git','ls-tree','-r','--name-only',commit,'--',prefix],cwd=repo,env=env,text=True).splitlines()
    spec = {'source_result_commit':commit,'source_directory':prefix.rstrip('/'),'inputs':{}}
    for path in names:
        name = path[len(prefix):]
        if name.startswith(('publication/','extraction/')) or name.startswith('sources/') and not (
                name in ('sources/config.json','sources/source_lock.json') or name.startswith('sources/source_checkpoints/seed42/')):
            continue
        payload = subprocess.check_output(['git','show',commit+':'+path],cwd=repo,env=env)
        if payload.startswith(b'version https://git-lfs.github.com/spec/v1\n'):
            lines = payload.decode().splitlines()
            meta = {'sha256':lines[1].split(':')[1],'bytes':int(lines[2].split()[1])}
        else:
            meta = {'sha256':hashlib.sha256(payload).hexdigest(),'bytes':len(payload)}
        spec['inputs'][name] = meta
    inputs = archive.open_archive(repo,spec,True)
    return {'result_commit':commit,'input_bytes_sha256_verified':True,**verify(inputs,repo,remote)}


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=Path.cwd())
    p.add_argument('--commit',required=True)
    p.add_argument('--remote',default='origin')
    p.add_argument('--output',type=Path,required=True)
    args = p.parse_args()
    result = audit(args.repo.resolve(),args.commit,args.remote)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
