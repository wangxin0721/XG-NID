"""Gated seed42 Packet pair screen using the original graph and Ordered path."""
from copy import deepcopy

import torch
from torch_geometric.data import Batch

import prepare_conditional_complement as sources
from flow_packet_pair_objective import (ARMS, DIRECTIONS, LABELS, SETTINGS, PacketModel,
                                        load_pairs, objective, optimizer, pair_values, require, training, triplets)
from class_candidate_evidence import CONDITIONAL, PHASE, snapshot
from flow_pair_preflight import ORDERED

raw = training.raw


def locked_validation(repo):
    name = 'projected_val.pt'
    snap = snapshot(repo,'origin',CONDITIONAL,PHASE,(name,'projected_val_receipt.json'))
    values, receipt = snap.tensor(name), snap.json('projected_val_receipt.json')
    identities = list(zip(values['ids'],values['labels']))
    require(receipt['partition']=='val' and receipt['samples']==len(identities)==13446
            and receipt['binding']==values['binding'] and receipt['sha256']==snap.verified[name]['sha256']
            and values['binding']['source_weights']['joint_ordered']==ORDERED
            and sources.archive.canonical_sha(identities)==values['binding']['sample_identity_sha256']['val'],
            'Ordered validation reference differs')
    return identities, values['reference_predictions']['joint_ordered']


def probe(models, data, train, pairs, load_training_graph, device):
    sampler = training.transaction.PairedSampler(len(train), SETTINGS['batch_size'], SETTINGS['sampling_seed'])
    sampler.start(1)
    rows = [train[i] for i in sampler.peek()]
    batch = Batch.from_data_list([data.load(r) for r in rows])
    training.identity(batch,rows)
    links = training.topology(batch,device)
    batch = batch.to(device)
    ids = list(batch.sample_id)
    common = triplets('C',ids,pairs)
    require(common and {(r[0],r[1],r[3]) for r in common}==
            {(r[0],r[1],r[3]) for r in triplets('H',ids,pairs)}, 'Probe lacks common anchors')
    copies_before = {arm:raw.state_digest(m.state_dict()) for arm,m in models.items()}
    with torch.no_grad():
        on_common = {}
        for arm in ('C','H'):
            _,vec = models[arm].packet_vectors(batch,links)
            on_common[arm] = pair_values(models[arm],vec,ids,common,load_training_graph,device)
        require(torch.allclose(on_common['C'],on_common['H'],rtol=1e-6,atol=1e-6),
                'C and H do not agree on identical inputs')
        max_gap = float((on_common['C']-on_common['H']).abs().max())
    observed = {}
    for arm in ('C','H'):
        copy = deepcopy(models[arm]).eval()
        frozen = training.frozen_digest(copy)
        opt = optimizer(copy, SETTINGS)
        params = [p for p in copy.parameters() if p.requires_grad]
        start = [p.detach().clone() for p in params]
        _,vectors = copy.packet_vectors(batch,links)
        triples = triplets(arm,ids,pairs)
        loss = pair_values(copy,vectors,ids,triples,load_training_graph,device).mean()
        require(bool(torch.isfinite(loss)), 'Nonfinite triplet probe')
        loss.backward()
        grads = [p.grad for p in params if p.grad is not None]
        require(grads and all(bool(torch.isfinite(g).all()) for g in grads)
                and all(p.requires_grad or p.grad is None for p in copy.parameters()), 'Invalid probe gradients')
        norm = sum(float(g.detach().double().square().sum()) for g in grads)**.5
        opt.step()
        delta = sum(float((p.detach()-q).double().square().sum()) for p,q in zip(params,start))**.5
        require(norm>0 and delta>0 and training.frozen_digest(copy)==frozen, 'Triplet lost Packet gradient or changed frozen state')
        observed[arm] = {'triplets':len(triples),'triplet_loss':float(loss.detach()),
                         'triplet_only_packet_gradient_l2':norm,'packet_update_l2':delta}
    require(copies_before=={arm:raw.state_digest(m.state_dict()) for arm,m in models.items()},
            'Original model changed during disposable probe')
    return {'arms':observed,'same_input_max_abs_difference':max_gap,'same_input_atol':1e-6,'same_input_rtol':1e-6}


def summarize(records):
    metrics = {n:training.metrics.metrics(records,n) for n in ('Ordered',*ARMS)}
    directions = {n:{d:m['confusion_matrix'][LABELS.index(d.split(' -> ')[0])][LABELS.index(d.split(' -> ')[1])]
                     for d in DIRECTIONS} for n,m in metrics.items()}
    pairs = {}
    for after,before in (('H','C'),('H','P0'),('H','Ordered'),('C','P0'),('C','Ordered'),('P0','Ordered')):
        repaired = [r['sample_id'] for r in records if r['predictions'][before]!=r['label']==r['predictions'][after]]
        regressed = [r['sample_id'] for r in records if r['predictions'][before]==r['label']!=r['predictions'][after]]
        direction_changes = {}
        for d in DIRECTIONS:
            start,end = (LABELS.index(x) for x in d.split(' -> '))
            fixed = [r['sample_id'] for r in records if r['label']==start and
                     r['predictions'][before]==end and r['predictions'][after]==start]
            lost = [r['sample_id'] for r in records if r['label']==start and
                    r['predictions'][before]==start and r['predictions'][after]==end]
            direction_changes[d] = {'repaired':len(fixed),'regressed':len(lost),
                                    'repaired_ids':fixed,'regressed_ids':lost}
        pairs[after+'-'+before] = {'delta_pp':100*(metrics[after]['macro_f1']-metrics[before]['macro_f1']),
            'repaired':len(repaired),'regressed':len(regressed),'net':len(repaired)-len(regressed),
            'repaired_ids':repaired,'regressed_ids':regressed,'direction_changes':direction_changes}
    drops = {c:100*(metrics['H']['per_class'][c]['f1-score']-metrics['Ordered']['per_class'][c]['f1-score'])
             for c in LABELS}
    gates = {'H_minus_C_at_least_0.05_pp':pairs['H-C']['delta_pp']>=.05,
             'H_above_P0':pairs['H-P0']['delta_pp']>0,
             'H_above_Ordered':pairs['H-Ordered']['delta_pp']>0,
             'all_class_drops_at_most_0.20_pp':min(drops.values())>=-.20}
    return dict(metrics=metrics,directions=directions,pairs=pairs,class_deltas_H_Ordered_pp=drops,
                promotion_gates=gates,eligible_for_recheck=all(gates.values()))


def report(summary):
    lines = ['# Flow 引导 Packet 难样本配对筛选','',
             '| 模型 | 最佳轮 | Macro-F1 | WebBased P / R / F1 | Recon P / R / F1 | WebBased→Recon | Recon→WebBased |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for arm,metrics in summary['metrics'].items():
        class_scores = [' / '.join(f"{100*metrics['per_class'][c][k]:.4f}%" for k in ('precision','recall','f1-score'))
                        for c in ('WebBased','Recon')]
        direction_cells = [str(summary['directions'][arm][d]) for d in DIRECTIONS]
        lines.append(f"| {arm} | {summary['best_epochs'].get(arm,0)} | {100*metrics['macro_f1']:.6f}% | "+
                     ' | '.join([*class_scores,*direction_cells])+' |')
    lines += ['', '| 比较 | Macro-F1 差（百分点） | 修复 | 退步 | 净变化 |','|---|---:|---:|---:|---:|']
    for name,result in summary['pairs'].items():
        lines.append(f"| {name} | {result['delta_pp']:+.6f} | {result['repaired']} | {result['regressed']} | {result['net']} |")
    verdict = '达到事前门槛，可进入独立复核。' if summary['eligible_for_recheck'] else '未达到事前晋级门槛，本版筛选结束。'
    lines += ['', verdict, '逐类结果、定向修复与退步及其样本 ID 见 summary.json。'
              '逐方向三元组训练损失见 history.json。', '', '测试读取为 0。']
    return '\n'.join(lines)+'\n'


def run(repo, graph_root, out, scratch, config, prepared=None):
    pairs,cohort,pair_receipt = prepared if prepared is not None else load_pairs(repo)
    source_settings = raw.read(sources.CONFIG)
    spec = source_settings['validation_archive']
    configured = source_settings['seeds']['42']['checkpoints']
    known = {v['path']:spec['inputs'][v['path']] for v in configured.values()}
    checkpoint = configured['joint_ordered']
    require(checkpoint['sha256']==ORDERED and checkpoint['epoch']==191,'Wrong Ordered checkpoint')
    inputs = sources.archive.open_archive(repo,{**spec,'inputs':known},True)
    scratch.mkdir(parents=True, exist_ok=True)
    _,source,refs,data,rows,device,_,original_files,lineage,before,guard = sources.context(
        repo,graph_root,scratch,source_settings,config,inputs,42)
    train = rows['train']
    require(cohort==[(r['sample_id'],r['label'],r['group_id']) for r in train], 'Actual train cohort differs from paired archive')
    val_ids,gold = locked_validation(repo)
    require(val_ids==[(r['sample_id'],r['label']) for r in rows['val']], 'Validation cohort differs')
    train_by_id = {r['sample_id']:r for r in train}
    def load_training_graph(sid):
        row = train_by_id[sid]
        require(row['partition']=='train','Non-training triplet read')
        return data.load(row)
    models = {arm:PacketModel(source,refs['joint_ordered']).to(device).eval() for arm in ARMS}
    for m in models.values():
        optimizer(m,SETTINGS)
    initial = {n:raw.state_digest(m.state_dict()) for n,m in models.items()}
    fixed = {n:training.frozen_digest(m) for n,m in models.items()}
    require(len(set(initial.values()))==len(set(fixed.values()))==1, 'Initial model state differs')
    def verify_frozen():
        sources.locked.verify_frozen(source,refs,before)
        sources.frozen.evaluation.verify_inputs(original_files)
        require(guard['test']==0 and all(training.frozen_digest(m)==fixed[n] for n,m in models.items()),
                'Frozen digest, BN or test-access check failed')
    def evaluate(current, epoch):
        records, measured = training.evaluate(current,data,rows['val'],SETTINGS,device,out,'validation_'+str(epoch))
        if epoch==0:
            require(all([r['predictions'][n] for r in records]==gold for n in current), 'Zero-epoch Ordered predictions differ')
        return records,measured
    zero_rows,zero = evaluate(models,0)
    gradient = probe(models,data,train,pairs,load_training_graph,device)
    verify_frozen()
    preflight = {'passed':True,'zero_matches_each':dict.fromkeys(ARMS,len(gold)), 'zero_metrics':zero,'gradient':gradient,
                 'initial_digests':initial,'frozen_digests':fixed,'pair_inputs':pair_receipt,
                 'trainable_names':{n:[k for k,p in m.named_parameters() if p.requires_grad] for n,m in models.items()},
                 'raw_graph_reads':dict(guard),'formal_updates':0}
    raw.write(out/'preflight.json',preflight)
    def loss(name, model, batch, links, _indices):
        return objective(name,model,batch,links,pairs,load_training_graph,device)
    def evaluate_training(current, epoch):
        return (zero_rows,zero) if epoch==0 else evaluate(current,epoch)
    state = training.fit(models,data,rows,SETTINGS,{**config,'lineage':lineage,'pair_inputs':pair_receipt},
                         device,out,optimizer_fn=optimizer,evaluate_fn=evaluate_training,loss_fn=loss)
    require(state['completed_epoch']==20 and state['updates']==4220,'Incorrect screening budget')
    for n,m in models.items():
        m.load_state_dict(state['best'][n]['state'],strict=True)
    verify_frozen()
    selected,_ = evaluate(models,'selected')
    for n in ARMS:
        require([r['predictions'][n] for r in selected]==state['best'][n]['predictions'],'Best checkpoint predictions differ')
    for row,label in zip(selected,gold):
        row['predictions']['Ordered'] = label
    verify_frozen()
    summary = summarize(selected)
    summary.update(best_epochs={n:state['best'][n]['epoch'] for n in ARMS},updates_each=state['updates'],
                   last=state['history'][-1]['validation'],raw_graph_reads=dict(guard),test_reads=guard['test'])
    raw.save_predictions(out/'selected_validation.jsonl.gz',selected)
    raw.write(out/'summary.json',summary)
    (out/'report.md').write_text(report(summary),encoding='utf-8')
