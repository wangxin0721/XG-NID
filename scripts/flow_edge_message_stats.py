"""Recompute classification, displacement and paired group intervals from the held records."""
import numpy as np
import torch

from dpti_replay import LABELS, check
from flow_edge_diagnostics import binding, confusion, f1
from xgnid.flow_behavior import donors, fold
from xgnid.flow_edge_deviation import ACTIVE
from xgnid.flow_edge_message import SOURCES, ARMS, PRIMARY, MAIN, REPLAY

ALL = ARMS+REPLAY
I = ALL.index(MAIN)
DRAWS = 1000
DID = 'local_gap_minus_mean_gap'


def verify(rows):
    ids = [r['sample_id'] for r in rows]
    groups = [r['group_id'] for r in rows]
    check(len(ids) == len(set(ids)) > 0 and all(ids) and all(groups), 'C ID conflict')
    lengths = torch.tensor([r['windows'] if r['complete'] else 0 for r in rows])
    folds = torch.tensor([fold(g) for g in groups])
    check((folds == 4).all(), 'Outside training C')
    for row, partner in zip(rows, donors(ids, groups, lengths, folds).tolist()):
        check(row['label'] in range(8) and row['windows'] in range(20)
              and row['donor'] == (ids[partner] if partner >= 0 else None), 'Label or donor changed')
        if partner < 0:
            check(all(row[k] is None for k in ('pred','movement','permutable_edges')), 'Unmatched output')
            continue
        p, moved = row['pred'], row['permutable_edges']
        check(set(p) == set(ALL) and all(v in range(8) for v in p.values()), 'Invalid predictions')
        diff = np.asarray(row['movement'])
        check(diff.shape == (len(SOURCES),2) and np.isfinite(diff).all() and (diff >= 0).all()
              and 0 <= moved <= row['windows'] and moved != 1, 'Invalid movement')
        check(moved or not diff.any(), 'Unpermutable flow changed')
        if diff[-1,1] == 0:
            check(p[MAIN] == p['fixed.shuffled.aligned'], 'Identical features changed frozen decision')


def describe(y, pred):
    cms = confusion(y,pred)
    scores = f1(cms)
    macro = scores.mean(1)
    correct = pred[I] == y
    metrics, changes = {}, {}
    for j,name in enumerate(ALL):
        cm = cms[j]
        metrics[name] = dict(macro=float(macro[j]), f1=scores[j].tolist(),
            confusion=cm.tolist(), web_recon=[int(cm[1,3]), int(cm[3,1])],
            benign_spoofing=[int(cm[0,2]), int(cm[2,0])])
        if j == I:
            continue
        right = pred[j] == y
        changes[name] = dict(repairs=int((correct & ~right).sum()),
            regressions=int((~correct & right).sum()), wrong_switch=int(
                ((pred[j] != pred[I]) & ~correct & ~right).sum()),
            net=int(correct.sum()-right.sum()), delta_pp=100*float(macro[I]-macro[j]))
    support = np.bincount(y,minlength=8).tolist()
    return dict(n=len(y), support=support, all_classes_present=all(support),
                metrics=metrics, local_aligned_minus=changes)


def intervals(groups, y, pred):
    """Resample recipient group IDs, holding models, assignments and donors fixed."""
    groups, inv = np.unique(groups,return_inverse=True)
    inv = inv.reshape(-1)
    rng = np.random.default_rng(42)
    bins = 8*y + pred
    macro = np.empty((DRAWS,len(ALL)))
    for j in range(DRAWS):
        draw = rng.integers(0,len(groups),size=len(groups))
        weights = np.bincount(draw,minlength=len(groups))[inv].astype(float)
        cms = np.array([np.bincount(q,weights=weights,minlength=64) for q in bins]).reshape(-1,8,8)
        macro[j] = f1(cms).mean(1)
    gaps = 100*(macro[:,I,None]-macro)
    extra = gaps[:,ALL.index('local.template')] - 100*(
        macro[:,ALL.index('mean.aligned')]-macro[:,ALL.index('mean.template')])
    result = dict(zip(ALL,np.quantile(gaps,[.025,.975],axis=0).T.tolist()))
    result[DID] = np.quantile(extra,[.025,.975]).tolist()
    return dict(seed=42,draws=DRAWS,groups=len(groups),paired_pp=result)


def summarize(rows):
    verify(rows)
    samples = [r for r in rows if r['pred'] is not None]
    check(samples, 'No comparable records')
    pred = np.array([[r['pred'][k] for r in samples] for k in ALL])
    y = np.array([r['label'] for r in samples])
    n = np.array([r['windows'] for r in samples])
    eligible = np.array([r['permutable_edges'] > 0 for r in samples])
    movement = np.asarray([r['movement'] for r in samples])
    moved = {}
    for j,k in enumerate(SOURCES):
        moved[k] = dict(message_changed=int((movement[:,j,0]>ACTIVE).sum()),
                        readout_changed=int((movement[:,j,1]>ACTIVE).sum()))
    parts = {'all':describe(y,pred)}
    masks = {'unseen_flow':np.array([not r['seen'] for r in samples]), 'permutable':eligible,
             'not_permutable':~eligible}
    for lo,hi in ((2,3),(4,7),(8,18),(19,19)):
        masks[f'{lo}-{hi}'] = (n>=lo)&(n<=hi)
    for k,mask in masks.items():
        parts[k] = describe(y[mask],pred[:,mask]) if mask.any() else dict(n=0)
    by_class = {}
    for j,name in enumerate(LABELS):
        group = y == j
        by_class[name] = dict(held=sum(r['label']==j for r in rows), matched=int(group.sum()),
            permutable=int((eligible & group).sum()), correct={key:int((arm[group]==j).sum())
                                                              for key,arm in zip(ALL,pred)})
    main = parts['all']
    metric = main['metrics']
    old = 100*(metric['mean.aligned']['macro']-metric['mean.template']['macro'])
    gap = main['local_aligned_minus']['local.template']['delta_pp']
    higher = [k for k in PRIMARY if main['local_aligned_minus'][k]['delta_pp'] > 0]
    return dict(held_rows=len(rows), matched=len(samples), split_ids=binding(rows), by_class=by_class,
                subsets=parts, movement=moved, intervals=intervals([r['group_id'] for r in samples],y,pred),
                mean_gap_pp=old, local_gap_pp=gap, local_gap_minus_mean_gap=gap-old,
                positive_over=higher, joint_signal=len(higher)==len(PRIMARY), repeated_training_holdout=True,
                automatic_training=False, model_updates=0, validation_reads=0, test_reads=0)


def report(summary):
    held, path = summary['held'], summary['packet_path']
    parts = held['subsets']
    full, ci = parts['all'], held['intervals']['paired_pp']
    errors = summary['structure']['max_abs_error']

    def interval(k):
        a,b = ci[k]
        return f'[{a:+.5f}, {b:+.5f}]'

    lines = [
        '# 保留位置的 Flow 条件偏差与 Packet 消息',
        '',
        f"训练内 C 区 {held['held_rows']} 条，{full['n']} 条可比较，{parts['permutable']['n']} 条可在桶内置换。"
        '同一区域此前已用于探索。以下为训练内探针，不与 Ordered 的完整验证分数横比。',
        '',
        '## 三个问题',
        '',
        f"1. 固定模板上的差值。真实 Flow 减模板，幅度均值 {held['mean_gap_pp']:+.6f}，"
        f"局部读出 {held['local_gap_pp']:+.6f}，两项之差 {held[DID]:+.6f} 个百分点，区间 {interval(DID)}。",
        f"2. 位置贡献。局部真实对应较同维度打乱为 "
        f"{full['local_aligned_minus']['shuffled.aligned']['delta_pp']:+.6f} 个百分点，"
        f"区间 {interval('shuffled.aligned')}。可置换仅指同流同方向、同节奏掩码内至少有两个位置。",
        f"3. 独立路径检查。{path['graphs']} 张训练图，H1 新投影梯度范数 {path['grad_norm']:.6g}，"
        f"H2 打开响应最大值 {path['open_max_abs']:.6g}，零初始化和短流最大误差分别为 "
        f"{path['zero_max_abs']:.4g} 和 {path['short_max_abs']:.4g}。冻结参数与 BN 不变。只验证通路。",
        '',
        '## 配对结果',
        '',
        '比较方向为 local.aligned 减表中各项，差值和区间均为百分点。mean 只追加 3 维，'
        'local 与 shuffled 各追加 33 维。fixed 使用同一 local.aligned 系数和缩放，只替换 C 输入。'
        '两个混淆列依次为正向和反向。',
        '',
        '|条件|Macro-F1 %|差值|组重采样区间|修复|退步|错到错|净变化|Web/Recon|Benign/Spoofing|',
        '|---|---:|---:|---|---:|---:|---:|---:|---|---|']
    for key in ALL:
        m = full['metrics'][key]
        item = full['local_aligned_minus'].get(key)
        block = '—|—|—|—|—|—'
        if item:
            block = (f"{item['delta_pp']:+.6f}|{interval(key)}|{item['repairs']}|{item['regressions']}|"
                     f"{item['wrong_switch']}|{item['net']:+d}")
        dirs = '|'.join('/'.join(map(str,m[k])) for k in ('web_recon','benign_spoofing'))
        lines.append(f"|{key}|{100*m['macro']:.6f}|{block}|{dirs}|")
    lines.extend(['','## 按条件和切片核查','',
                  '置换后逐边消息和读出最大变化超过 1e−5 的流数。阈值不参与选样。','',
                  '|条件|消息变化|读出变化|','|---|---:|---:|'])
    for k,m in held['movement'].items():
        lines.append(f"|{k}|{m['message_changed']}|{m['readout_changed']}|")
    lines.extend(['','下列差值均为 local.aligned 减对照，单位为百分点。缺失类别以零纳入八类平均。','',
                  '|切片|可比流|八类齐全|同流 %|'+'|'.join(PRIMARY)+'|','|---|---:|---|---:|'+'---:|'*len(PRIMARY)])
    for k,part in parts.items():
        if part['n']:
            gap = '|'.join(f"{part['local_aligned_minus'][c]['delta_pp']:+.5f}" for c in PRIMARY)
            lines.append(f"|{k}|{part['n']}|{part['all_classes_present']}|"
                         f"{part['metrics'][MAIN]['macro']*100:.5f}|{gap}|")
    lines.extend(['','各真实类净增正确条数和同流 F1。全量混淆矩阵与每组逐类 F1 见 summary.json。','',
                  '|类别|可比/总计|可置换|同流 F1 %|'+'|'.join(PRIMARY)+'|','|---|---:|---:|---:|'+'---:|'*len(PRIMARY)])
    for j,name in enumerate(LABELS):
        row = held['by_class'][name]
        correct = row['correct']
        diff = '|'.join(f'{correct[MAIN]-correct[k]:+d}' for k in PRIMARY)
        lines.append(f"|{name}|{row['matched']}/{row['held']}|{row['permutable']}|"
                     f"{100*full['metrics'][MAIN]['f1'][j]:.5f}|{diff}|")
    higher = held['positive_over']
    uncertain = [k for k in PRIMARY if ci[k][0] <= 0 <= ci[k][1]]
    lines.extend(['','## 解释边界','',
        '点估计领先的主要对照为 '+('、'.join(higher) or '无')+'。',
        '区间包含零的主要对照为 '+('、'.join(uncertain) or '无')+'。',
        '区间固定供体和拟合，按接收组重采样 1000 次。差异很小或区间跨零时方向可能不稳定。'])
    if held['joint_signal']:
        lines.append('五项点估计均领先，可进一步验证联合线索。尚不能确认端到端分类收益。')
    elif 'shuffled.aligned' in higher and 'local.template' not in higher:
        lines.append('有保留局部位置的线索，固定模板仍能解释结果，缺少个体化 Flow 优势的证据。')
    else:
        lines.append('尚未同时超过五项对照。单看错配、反转或降低维数的差异不足以确认互补。')
    lines.extend(['',f"逐位置恒等式最大误差 {max(errors.values()):.5g}。"
                  '短流旁路、图指纹分组和字段同源性限制解释。固定系数替换只检查依赖。'
                  '正式模型更新、正式预测变化、验证及测试读取均为 0。未启动训练。'])
    return '\n'.join(lines)+'\n'
