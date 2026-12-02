"""Bounded read-only representation comparisons; all scalers fit training only."""
from collections import Counter
import hashlib
import json

import numpy as np
import torch

LABELS = ('Benign', 'WebBased', 'Spoofing', 'Recon', 'Mirai', 'Dos', 'DDos', 'BruteForce')
OUTPUT = 'representation_diagnosis_v1'
STAGES = ('input.flow', 'input.packet', 'h1.flow', 'h1.packet', 'h2.flow', 'h2.packet',
          'pool.flow', 'pool.packet', 'query.packet', 'cross.packet', 'ordered.packet',
          'projection.flow', 'projection.packet', 'prefusion', 'fused')


def require(value, message):
    if not value:
        raise ValueError(message)


def ranked(rows, seed):
    return sorted(rows, key=lambda r: (hashlib.sha256((str(seed)+':'+r['sample_id']).encode()).hexdigest(), r['sample_id']))


def balanced(rows, per_class, seed):
    selected = []
    for y in range(8):
        candidates = ranked([r for r in rows if r['label'] == y], seed)
        require(len(candidates) >= per_class, 'Insufficient fixed-reference class '+str(y))
        selected.extend(candidates[:per_class])
    return selected


def pair_cases(aligned):
    focus = [r for r in aligned if {r['label'], r['predictions']['Ordered']} == {'Benign', 'Spoofing'}
             and all(r['predictions'][m] != r['label'] for m in ('Frozen Single', 'Ordered', 'T0', 'P1'))]
    require(len(focus) == 72, 'Locked common-error focus changed')
    available = [r for r in aligned if all(v == r['label'] for v in r['predictions'].values())]
    pairs, used = [], set()
    for error in sorted(focus, key=lambda r:r['sample_id']):
        p = error['packet']
        candidates = [r for r in available if r['label'] == error['label'] and r['sample_id'] not in used]
        require(candidates, 'No same-class correct match')
        def distance(r):
            q = r['packet']
            return (abs(q['packet_count']-p['packet_count']), abs(q['longest_segment']-p['longest_segment']),
                    abs(len(q['segment_lengths'])-len(p['segment_lengths'])), r['sample_id'])
        match = min(candidates, key=distance)
        used.add(match['sample_id'])
        pairs.append({'error_id':error['sample_id'], 'control_id':match['sample_id'],
                      'label':LABELS.index(error['label']), 'matching_distance':list(distance(match)[:3]),
                      'exact_packet_and_longest_segment':distance(match)[:2] == (0,0)})
    return pairs


def input_profile(batch, layout, model):
    """CPU metadata only. Zero bytes do not establish missing payload."""
    output = []
    for i, coverage in enumerate(layout.coverage):
        row = {'sample_id':str(batch.sample_id[i]), 'label':int(batch.y.view(-1)[i]),
               'packet_count':coverage['nodes'], 'segment_lengths':coverage['segment_lengths'],
               'longest_segment':max(coverage['segment_lengths']), 'valid_edges':coverage['valid_links'],
               'original_packet_count':None, 'upstream_packet_retention_fraction':None}
        for kind in ('flow','packet'):
            store = batch[kind]
            values = store.x[store.ptr[i]:store.ptr[i+1]].float()
            width = getattr(getattr(model,kind+'_encoder'), kind+'_input_dim')
            require(values.ndim == 2 and values.shape[0] > 0 and torch.isfinite(values).all().item(),
                    'Empty or nonfinite input '+kind)
            row[kind] = {'nodes':len(values), 'stored_width':values.shape[1], 'encoder_width':width,
                         'alignment_dropped_columns':max(0,values.shape[1]-width),
                         'dropped_nonzero_entries':int(torch.count_nonzero(values[:,width:])),
                         'all_zero_nodes':int((values == 0).all(1).sum()),
                         'zero_entry_fraction':float((values == 0).float().mean())}
        # Metadata indices are supported by audit_packet_transitions.py, not inferred from attention.
        packet = batch['packet'].x[batch['packet'].ptr[i]:batch['packet'].ptr[i+1]].float()
        row['payload_all_zero_nodes'] = int((packet[:,13:] == 0).all(1).sum()) if packet.shape[1] == 1513 else None
        row['payload_byte_limit_observable'] = 1500 if packet.shape[1] == 1513 else None
        row['pre_encoding_byte_truncation_known'] = False
        output.append(row)
    return output


@torch.no_grad()
def capture(model, batch, layout):
    """Observe the existing P0 forward without duplicating its computations."""
    from xgnid.model import _align_feature_dim
    observed, handles = {}, []
    for branch in ('flow','packet'):
        encoder = getattr(model, branch+'_encoder')
        for level in (1,2):
            key = 'h'+str(level)+'.'+branch
            handles.append(getattr(encoder,'relus'+str(level))[branch].register_forward_hook(
                lambda m,a,out,k=key:observed.__setitem__(k,out.detach())))
    for module,key in ((model.packet_pool,'query.packet'), (model.cross_layer,'cross.packet'),
                       (model.fusion.flow_projection,'projection.flow'),
                       (model.fusion.packet_projection,'projection.packet')):
        handles.append(module.register_forward_hook(
            lambda m,a,out,k=key:observed.__setitem__(k,(out[0] if isinstance(out,tuple) else out).detach())))
    def fusion_input(m,args):
        observed['pool.flow'], observed['ordered.packet'] = (v.detach() for v in args)
    handles.append(model.fusion.register_forward_pre_hook(fusion_input))
    handles.append(model.fusion.shared_head.register_forward_pre_hook(
        lambda m,a:observed.__setitem__('fused',a[0].detach())))
    try:
        scores = model(batch,layout)
    finally:
        for h in handles:
            h.remove()
    for kind in ('flow','packet'):
        observed['input.'+kind] = _align_feature_dim(batch[kind].x.float(),getattr(getattr(model,kind+'_encoder'),kind+'_input_dim'))
    from xgnid.packet_pooling import ordered_mean_pool
    observed['pool.packet'] = ordered_mean_pool(observed['h2.packet'],batch['packet'].batch,batch.num_graphs)
    observed['prefusion'] = torch.cat((observed['projection.flow'],observed['projection.packet']),-1)
    require(set(observed) == set(STAGES), 'Incomplete representation hooks')
    records = []
    for i in range(batch.num_graphs):
        features = {}
        for key in STAGES:
            value = observed[key]
            if key.startswith(('input.','h1.','h2.')):
                store = batch[key.split('.')[1]]
                value = value[store.ptr[i]:store.ptr[i+1]]
            else:
                value = value[i:i+1]
            require(torch.isfinite(value).all().item(), 'Nonfinite representation '+key)
            features[key] = value.detach().cpu().clone()
        records.append({'sample_id':str(batch.sample_id[i]),'label':int(batch.y.view(-1)[i]),'features':features})
    return scores,records


def neighbors(train, queries, settings):
    """Binary and eight-class neighborhoods; no fitted classifier or optimizer."""
    result = {r['sample_id']:{'label':r['label'],'stages':{}} for r in queries}
    scalers = {}
    for stage in STAGES:
        reference = np.concatenate([r['features'][stage].numpy() for r in train]).astype(np.float64)
        labels = np.concatenate([np.repeat(r['label'],len(r['features'][stage])) for r in train])
        ids = [r['sample_id'] for r in train for _ in range(len(r['features'][stage]))]
        mean, deviation = reference.mean(0),reference.std(0)
        scale = np.maximum(deviation,settings['standard_deviation_floor'])
        normalized = (reference-mean)/scale
        centroids = {y:normalized[labels==y].mean(0) for y in range(8)}
        scalers[stage] = {'mean':mean.tolist(),'scale':scale.tolist(),
                         'constant_dimensions':int((deviation < settings['standard_deviation_floor']).sum()),
                         'reference_nodes':len(reference),'reference_nodes_by_class':dict(Counter(LABELS[y] for y in labels))}
        binary = np.flatnonzero(np.isin(labels,[0,2]))
        for row in queries:
            query = (row['features'][stage].numpy().astype(np.float64)-mean)/scale
            distances = np.maximum(0,(query**2).sum(1)[:,None]+(normalized**2).sum(1)[None,:]-2*query@normalized.T)
            distances = np.round(distances,settings['distance_round_decimals'])
            entry = {}
            if row['label'] in (0,2):
                other = 2 if row['label']==0 else 0
                correct_distance = ((query-centroids[row['label']])**2).sum(1)
                other_distance = ((query-centroids[other])**2).sum(1)
                entry['binary_centroid_margin'] = float(np.mean((other_distance-correct_distance)/
                                                                (other_distance+correct_distance+1e-12)))
            for name,indices in (('all',np.arange(len(reference))),('binary',binary)):
                if name == 'binary' and row['label'] not in (0,2):
                    continue
                order = indices[np.argsort(distances[:,indices],axis=1,kind='stable')[:,:max(settings['neighbors'])]]
                entry[name] = {str(k):float((labels[order[:,:k]] == row['label']).mean()) for k in settings['neighbors']}
                k = settings['primary_neighbors']
                entry[name+'_nearest'] = [{'node':n,'neighbors':[{'sample_id':ids[j],'label':int(labels[j]),
                    'squared_distance':float(distances[n,j])} for j in order[n,:k]]} for n in range(len(query))]
            result[row['sample_id']]['stages'][stage] = entry
    return result,scalers


def location(evidence, pairs, profiles, settings):
    key = str(settings['primary_neighbors'])
    def support(sid,stage):
        return evidence[sid]['stages'][stage]['binary'][key]
    transitions = [('encoding','input.packet','h2.packet'),('encoding','h1.packet','h2.packet'),
                   ('encoding','input.flow','h2.flow'),('encoding','h1.flow','h2.flow'),
                   ('pooling','h2.packet','pool.packet'),('pooling','h2.packet','ordered.packet'),
                   ('pooling','h2.flow','pool.flow'),('fusion','prefusion','fused')]
    drops = []
    for kind,before,after in transitions:
        errors = [support(p['error_id'],before)-support(p['error_id'],after) for p in pairs]
        controls = [support(p['control_id'],before)-support(p['control_id'],after) for p in pairs]
        error_drop,control_drop = float(np.mean(errors)),float(np.mean(controls))
        count = sum(x >= settings['diagnostic_drop'] for x in errors)
        drops.append({'kind':kind,'before':before,'after':after,'mean_error_drop':error_drop,
                      'mean_control_drop':control_drop,'excess_drop':error_drop-control_drop,'cases_with_drop':count,
                      'mean_error_centroid_margin_drop':float(np.mean([
                          evidence[p['error_id']]['stages'][before].get('binary_centroid_margin',0.)
                          -evidence[p['error_id']]['stages'][after].get('binary_centroid_margin',0.) for p in pairs])),
                      'flagged':error_drop >= settings['diagnostic_drop']
                          and error_drop-control_drop >= settings['excess_drop_over_controls']
                          and count >= settings['minimum_cases_with_drop']})
    flagged = sorted((d for d in drops if d['flagged']),key=lambda d:(-d['excess_drop'],-d['mean_error_drop'],d['before']))
    empty = lambda sid: profiles[sid].get('payload_all_zero_nodes',0) == profiles[sid]['packet_count']
    empty_error = sum(empty(p['error_id']) for p in pairs)
    empty_control = sum(empty(p['control_id']) for p in pairs)
    input_flag = empty_error >= settings['minimum_cases_with_drop'] and (empty_error-empty_control)/len(pairs) >= .2
    choice = 'input_audit' if input_flag else 'between_graph_layers' if flagged and flagged[0]['kind']=='encoding' else 'before_pooling'
    return {'priority':choice,'evidence_strength':'observational_flag' if input_flag or flagged else 'inconclusive',
            'selected_transition':flagged[0] if flagged else None,'transitions':drops,
            'all_zero_payload_errors':empty_error,'all_zero_payload_controls':empty_control,
            'input_flag_requires_upstream_verification':input_flag,
            'caveat':'Neighborhood changes locate a candidate bottleneck; they do not identify causation. '
                     'If inconclusive, before_pooling is a bounded experimental hypothesis, not a diagnosed defect.'}


def analyze(cache, settings):
    train,queries,pairs = cache['train'],cache['queries'],cache['pairs']
    require(len(train)==8*settings['reference_per_class'] and len({r['sample_id'] for r in train})==len(train), 'Wrong train reference')
    require(not set(r['sample_id'] for r in train)&set(r['sample_id'] for r in queries), 'Reference/query leakage')
    evidence,scalers = neighbors(train,queries,settings)
    profiles = {r['sample_id']:r for r in cache['input_profiles']}
    source_predictions = {r['sample_id']:r for r in cache.get('ordered_predictions',[])}
    for sid,row in evidence.items():
        row['input_profile'] = profiles[sid]
        if sid in source_predictions:
            row['ordered_model'] = source_predictions[sid]
    decision = location(evidence,pairs,profiles,settings)
    def aggregate(rows):
        return {stage: {str(k):float(np.mean([evidence[r['sample_id']]['stages'][stage]['all'][str(k)] for r in rows]))
                        for k in settings['neighbors']} for stage in STAGES} if rows else None
    monitor_ids = set(cache['monitor_ids'])
    summary = {'schema':'xgnid.representation-results.v1','new_optimizer_updates':0,'test_access':False,
               'training_reference_graphs':len(train),'query_graphs':len(queries),'matched_pairs':len(pairs),
               'exact_packet_and_longest_segment_matches':sum(p['exact_packet_and_longest_segment'] for p in pairs),
               'decision':decision,'all_classes_monitor':{label:aggregate([r for r in queries if r['label']==y and r['sample_id'] in monitor_ids])
                                                        for y,label in enumerate(LABELS)},
               'flow_node_count_histogram':dict(Counter(str(r['flow']['nodes']) for r in cache['input_profiles'])),
               'retention_limit':'Retained graph only; original packet counts and pre-graph payload lengths unavailable.',
               'primary_measure':'mean per-node same-class fraction among 9 training neighbors; graph pooling stages have one vector',
               'node_reference_weighting':'all retained nodes in 128 fixed training graphs per class; node counts reported; not a classifier score'}
    return summary,{'samples':evidence,'scalers':scalers,'pairs':pairs}


def next_protocol(summary):
    decision = summary['decision']
    return {'schema':'xgnid.token-screen-protocol.v1','status':'draft_requires_token_preflight',
            'insertion_priority':decision['priority'],'diagnostic_evidence_strength':decision['evidence_strength'],
            'input_audit_blocks_training':decision['priority']=='input_audit',
            'seed':42,'epochs':50,'batch_size':512,'updates_per_epoch':211,'updates_per_arm':10550,
            'reference':'locked Ordered; archived P1 and T0 remain external references',
            'arms':['M0 fair continuation','M1 independent same-token processing','M2 packet queries flow',
                    'M3 bidirectional cross attention'],
            'internal_position_controls':['same-range unfreezing without interaction','last-layer interaction',
                                          'between-layer interaction followed by next graph layer'],
            'gain_over_strongest_fair_control_pp':.05,'gain_over_P1_required':True,'P1_macro_f1_percent':97.951719,
            'focus_classes':['Benign','Spoofing','WebBased','Recon','BruteForce'],'maximum_class_drop_vs_Ordered_pp':.20,
            'selection':'full validation Macro-F1 including epoch 0, earliest exact tie; compare selected checkpoints',
            'loss':'original eight-class NLL','test_access':False,'automatic_training':False,
            'prerequisites':['verify multiple meaningful Flow tokens; single Flow node is insufficient',
                             'lock token groups from verified field schema or actual valid nodes',
                             'lock exact trainable tensors, BN, learning rates and parameter counts before any updates',
                             'epoch-0 source replay; masks, empty groups, sample boundaries, optimizer and recovery checks']}


def report(summary):
    d = summary['decision']
    lines = ['# 锁定 Ordered 表征诊断','',f"训练参照 {summary['training_reference_graphs']} 条；诊断查询 {summary['query_graphs']} 条；"
             f"72组配对中报文数和最长片段均完全一致 {summary['exact_packet_and_longest_segment_matches']} 组。",'',
             f"优先位置：`{d['priority']}`；证据等级：`{d['evidence_strength']}`。",'',
             '以下数值为固定训练参照上的同类邻居比例变化，不能作为类别信息丢失或输入不可分类的证明。', '',
             '|位置|前→后|错误样本平均下降|匹配正确样本平均下降|超额下降|达到下降阈值例数|触发|',
             '|---|---|---:|---:|---:|---:|---|']
    for r in d['transitions']:
        lines.append(f"|{r['kind']}|{r['before']} → {r['after']}|{r['mean_error_drop']:.5f}|"
                     f"{r['mean_control_drop']:.5f}|{r['excess_drop']:.5f}|{r['cases_with_drop']}|{r['flagged']}|")
    lines += ['', '全部输入检查基于保留后的原图。零字节、1500字节表示边界、维度截断与原始报文丢失须分别解释；'
              '缺少上游原始长度时，不估计保留率。Flow节点数量分布见summary.json。', '',
              '逐样本证据、训练邻居ID及标签、训练均值/标准差见evidence.json；'
              '原图表示快照见representations.pt。八类监测与不同k的敏感性见summary.json。', '',
              '没有优化器、参数更新、测试集读取或自动训练。next_50_epoch_protocol.json与源码docs中的协议必须一起阅读。', '',
              '若证据未定位单一位置，before_pooling仅作为受限小试的假设。若input_audit触发，先核查现有输入，模型训练保持阻塞。']
    return '\n'.join(lines)+'\n'
