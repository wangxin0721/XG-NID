"""Extract fixed Ordered stages from train/validation only, without updates."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import signal
import subprocess
import traceback

from filelock import FileLock
import torch
from torch_geometric.loader import DataLoader

import ordered_error_overlap as overlap
import packet_temporal_experiment as temporal
import prepare_conditional_complement as sources
import representation_diagnosis as diagnosis
from audit_packet_transitions import audit_batch
from xgnid.packet_temporal_specialization import PacketTemporalClassifier

raw,archive,require = sources.raw,sources.archive,sources.require
OUTPUT = diagnosis.OUTPUT
CODE = Path(__file__).resolve().parents[1]


def save_analysis(output, cache, settings):
    # Keep independent readback comparisons deterministic across CPU BLAS threads.
    torch.set_num_threads(1)
    summary,evidence = diagnosis.analyze(cache,settings)
    raw.write(output/'summary.json',summary)
    raw.write(output/'evidence.json',evidence)
    protocol = diagnosis.next_protocol(summary)
    protocol['diagnostic_summary_sha256'] = raw.sha(output/'summary.json')
    raw.write(output/'next_50_epoch_protocol.json',protocol)
    (output/'report.md').write_text(diagnosis.report(summary),encoding='utf-8')


def extract(data, rows, part, selected_ids, model, device, config, output, binding, gold=None):
    folder = output/'extraction'
    folder.mkdir(exist_ok=True)
    records,profiles,predictions = [],[],[]
    for offset in range(0,len(rows),512):
        chunk = rows[offset:offset+512]
        path = folder/(part+'_'+str(offset).zfill(6)+'.pt')
        receipt = path.with_suffix('.json')
        identity = archive.canonical_sha([(r['sample_id'],r['label']) for r in chunk])
        expected = {'source':binding,'partition':part,'identity_sha256':identity,
                    'selected_ids_sha256':archive.canonical_sha(sorted(selected_ids))}
        if path.exists() and receipt.exists():
            prior = raw.read(receipt)
            require(prior['binding']==expected and prior['sha256']==raw.sha(path),'Extraction cache binding/hash changed')
            saved = torch.load(path,map_location='cpu',weights_only=True)
        else:
            saved = {'records':[],'profiles':[],'predictions':[],'binding':expected}
            loader = DataLoader(raw.GraphRows(data,chunk,'train' if part=='train_ref' else 'val'),
                                batch_size=config['eval_batch_size'],shuffle=False,num_workers=config['workers'],
                                generator=torch.Generator().manual_seed(42))
            cursor = 0
            for batch in loader:
                expected_rows = chunk[cursor:cursor+batch.num_graphs]
                temporal.training.identity(batch,expected_rows)
                # NumPy topology and input audits must precede Batch.to(cuda).
                layout = temporal.topology(batch,device,42)
                input_rows = diagnosis.input_profile(batch,layout,model)
                audits,_ = audit_batch(batch)
                for r,audit in zip(input_rows,audits):
                    r['edge_input_audit'] = audit
                with torch.inference_mode():
                    scores,features = diagnosis.capture(model,batch.to(device),layout)
                for row,score in zip(expected_rows,scores.cpu()):
                    pred = int(score.argmax())
                    if gold is not None:
                        require(pred==gold[row['sample_id']], 'Locked Ordered prediction differs: '+row['sample_id'])
                    saved['predictions'].append({'sample_id':row['sample_id'],'label':row['label'],'prediction':pred,
                                                  'log_probs':score.tolist()})
                saved['records'].extend(r for r in features if r['sample_id'] in selected_ids)
                saved['profiles'].extend(input_rows)
                cursor += batch.num_graphs
            require(cursor==len(chunk),'Incomplete extraction shard')
            temporal.training.transaction.atomic_save(path,saved)
            raw.write(receipt,{'binding':expected,'sha256':raw.sha(path)})
        require(saved['binding']==expected and [(r['sample_id'],r['label']) for r in saved['predictions']]
                == [(r['sample_id'],r['label']) for r in chunk], 'Shard identities differ')
        if gold is not None:
            require(all(r['prediction']==gold[r['sample_id']] for r in saved['predictions']), 'Cached Ordered replay differs')
        records.extend(saved['records']);profiles.extend(saved['profiles']);predictions.extend(saved['predictions'])
        raw.progress(output,'extract_'+part,samples=offset+len(chunk),total=len(rows))
    require({r['sample_id'] for r in records}==selected_ids, 'Missing selected representation')
    return records,profiles,predictions


def run(args):
    repo = args.repo.resolve()
    output = repo/'outputs'/OUTPUT
    output.mkdir(parents=True,exist_ok=True)
    settings = raw.read(CODE/'configs'/('representation_diagnosis_v1.json'))
    require(settings['new_optimizer_updates']==0 and settings['test_access'] is False,'Scope changed')
    revision = subprocess.check_output(['git','rev-parse','HEAD'],cwd=CODE,text=True).strip()
    names = ('configs/representation_diagnosis_v1.json','scripts/representation_diagnosis.py',
             'scripts/run_representation_diagnosis.py','scripts/audit_representation_diagnosis.py',
             'scripts/launch_representation_diagnosis.py','scripts/launch_representation_diagnosis.sh',
             'scripts/test_representation_diagnosis.py','docs/representation_diagnosis_v1.md',
             'docs/representation_diagnosis_v1_preflight.json')
    hashes = {n:hashlib.sha256((CODE/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for n in names}
    registration = {'code_commit':revision,'files_sha256':hashes,'settings':settings,'test_access':False}
    sources.immutable(output/'config.json',settings)
    sources.immutable(output/'registration.json',registration)
    for name in names:
        dest = output/'source_code'/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes((CODE/name).read_bytes())
    if (output/'final_verification.json').exists():
        final = raw.read(output/'final_verification.json')
        require(final['passed'] and final['features_sha256']==raw.sha(output/'representations.pt'), 'Completed cache changed')
        cache = torch.load(output/'representations.pt',map_location='cpu',weights_only=True)
        save_analysis(output,cache,settings)
        raw.write(output/'status.json',{'status':'completed','new_optimizer_updates':0,'test_access':False})
        return
    aligned,source_report,expected_metrics = overlap.load_inputs(repo,args.remote)
    overlap.calculate(aligned,source_report['class_order'],expected_metrics)
    pairs = diagnosis.pair_cases(aligned)
    raw.write(output/'reference_predictions_sources.json',source_report)
    sources_settings = raw.read(sources.CONFIG)
    inputs,source_protocol,manifest = sources.lock(repo,output/'sources',sources_settings,True)
    context = sources.context(repo,args.data_root,output/'sources',sources_settings,source_protocol,inputs,42)
    _,source,references,data,rows,device,config,paths,binding,before,guard = context
    sources.immutable(output/'provenance.json',binding)
    train_rows = diagnosis.balanced(rows['train'],settings['reference_per_class'],42)
    raw.save_predictions(output/'training_selection_population.jsonl.gz',
                         [{'sample_id':r['sample_id'],'label':r['label']} for r in rows['train']])
    monitor = diagnosis.balanced(rows['val'],settings['monitor_per_class'],420064)
    focus_ids = {p[k] for p in pairs for k in ('error_id','control_id')}
    query_ids = focus_ids | {r['sample_id'] for r in monitor}
    selected = {'pairs':pairs,'train_reference_ids':[r['sample_id'] for r in train_rows],
                'monitor_ids':[r['sample_id'] for r in monitor],'query_ids':sorted(query_ids)}
    preflight = raw.read(CODE/'docs/representation_diagnosis_v1_preflight.json')
    require(archive.canonical_sha(selected['train_reference_ids'])==preflight['reference_ids_sha256']
            and archive.canonical_sha(selected['monitor_ids'])==preflight['monitor_ids_sha256']
            and pairs==preflight['matched_pairs'] and len(query_ids)==preflight['total_query_samples_after_deduplication'],
            'Registered preflight selections changed')
    sources.immutable(output/'selection.json',selected)
    model = PacketTemporalClassifier(source,references['joint_ordered'],'P0').to(device).eval()
    model.requires_grad_(False)
    initial = raw.state_digest(model.state_dict())
    config.update(eval_batch_size=settings['eval_batch_size'],workers=settings['workers'])
    extraction_binding = {'source':binding,'registration':registration,'initial_state_sha256':initial}
    train,train_profiles,_ = extract(data,train_rows,'train_ref',set(selected['train_reference_ids']),model,device,
                                      config,output,extraction_binding)
    gold = {r['sample_id']:diagnosis.LABELS.index(r['predictions']['Ordered']) for r in aligned}
    queries,val_profiles,predictions = extract(data,rows['val'],'val',query_ids,model,device,config,output,extraction_binding,gold)
    cache = {'train':train,'queries':queries,'pairs':pairs,'monitor_ids':selected['monitor_ids'],
             'input_profiles':train_profiles+val_profiles,'ordered_predictions':predictions,'binding':extraction_binding}
    temporal.training.transaction.atomic_save(output/'representations.pt',cache)
    raw.save_predictions(output/'ordered_validation_replay.jsonl.gz',predictions)
    raw.write(output/'input_profiles.json',{'train_reference':train_profiles,'validation':val_profiles})
    save_analysis(output,cache,settings)
    sources.locked.verify_frozen(source,references,before)
    require(raw.state_digest(model.state_dict())==initial and all(not p.requires_grad and p.grad is None for p in model.parameters()),
            'Diagnosis changed source parameters or gradients')
    require(guard['test']==0 and guard['train']<=len(train_rows) and guard['val']<=len(rows['val']),
            'Unexpected graph partition access')
    raw.write(output/'final_verification.json',{'passed':True,'features_sha256':raw.sha(output/'representations.pt'),
        'source_parameters_and_BN_unchanged':True,'new_optimizer_updates':0,'test_graph_loads':guard['test'],
        'graph_loads_this_invocation':dict(guard),'full_validation_predictions_reproduced':len(predictions),
        'initial_state_sha256':initial})
    raw.write(output/'status.json',{'status':'completed','new_optimizer_updates':0,'test_access':False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,default=Path.cwd())
    parser.add_argument('--data-root',type=Path)
    parser.add_argument('--remote',default='origin')
    args = parser.parse_args()
    output = args.repo.resolve()/'outputs'/OUTPUT
    output.mkdir(parents=True,exist_ok=True)
    def interrupted(signum,frame):
        raise InterruptedError('Signal '+str(signum))
    for signum in (signal.SIGINT,signal.SIGTERM):
        signal.signal(signum,interrupted)
    with FileLock(str(output/'.diagnosis.lock'),timeout=0):
        try:
            run(args)
        except BaseException as exc:
            raw.write(output/'status.json',{'status':'failed','exception':repr(exc),'new_optimizer_updates':0,'test_access':False})
            (output/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
            raise


if __name__=='__main__':
    main()
