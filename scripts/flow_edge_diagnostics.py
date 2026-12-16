"""Recompute train-internal statistics from exported per-flow losses and decisions."""
import numpy as np
import torch

from dpti_replay import check, LABELS
from xgnid.flow_behavior import donors, fold
from xgnid.flow_edge_deviation import ARMS, CHANNELS, SHAPES, ACTIVE, TOL

DRAWS = 1000
MAIN = ('template', 'swap', 'reverse')


def verify(rows):
    ids = [r['sample_id'] for r in rows]
    groups = [r['group_id'] for r in rows]
    check(len(set(ids)) == len(ids) > 0 and all(ids) and all(groups), 'Duplicate or missing C IDs')
    n = torch.tensor([r['windows'] if r['complete'] else 0 for r in rows])
    folds = torch.tensor([fold(g) for g in groups])
    check(bool((folds == 4).all()), 'Non-C group')
    # Reconstruct the complete deterministic donor permutation with no labels.
    mapping = donors(ids, groups, n, folds)
    for r, d in zip(rows, mapping.tolist()):
        check(r['label'] in range(8) and r['windows'] in range(20)
              and r['donor'] == (ids[d] if d >= 0 else None), 'Label, length or donor drift')
        if d < 0:
            check(r['pred'] is None and r['values'] is None, 'Unmatched prediction')
            continue
        check(set(r['pred']) == set(ARMS) and all(p in range(8) for p in r['pred'].values())
              and len(r['values']) == 3, 'Invalid probe data')
        for k, v in enumerate(r['values']):
            check((v is not None) == (r['windows'] >= (2, 2, 3)[k]), 'Channel mask drift')
            if v is None:
                continue
            check(len(v['amplitude']) == len(ARMS) and len(v['mse']) == len(SHAPES)
                  and len(v['changed']) == 2, 'Invalid diagnostic dimensions')
            a, e = v['amplitude'], v['mse']
            check(min(a[3:]) >= a[0] - TOL and all(t*t <= a[0]**2 + u + TOL for t,u in zip(a[3:], e)),
                  'Invalid amplitude bounds')
            for i, name in enumerate(('swap', 'reverse')):
                check(abs(a[-1] - a[ARMS.index(name)]) <= v['changed'][i] + TOL, 'Impossible position response')


def arrays(rows):
    n = len(rows)
    y = np.array([r['label'] for r in rows])
    pred = np.array([[r['pred'][a] for r in rows] for a in ARMS])
    valid = np.zeros((n, 3), dtype=bool)
    mse = np.zeros((n, 3, len(SHAPES)))
    amp = np.zeros((n, 3, len(ARMS)))
    shift = np.zeros((n, 3, 2))
    for i, row in enumerate(rows):
        for k, v in enumerate(row['values']):
            if v is not None:
                valid[i, k] = True
                mse[i, k], amp[i, k], shift[i, k] = v['mse'], v['amplitude'], v['changed']
    check(all(np.isfinite(x).all() and (x >= 0).all() for x in (mse, amp, shift)), 'Invalid loss or amplitude')
    return y, pred, valid, mse, amp, shift


def confusion(y, pred):
    return np.stack([np.bincount(8*y + p, minlength=64).reshape(8, 8) for p in pred])


def f1(cm):
    return 2. * np.diagonal(cm, axis1=-2, axis2=-1) / np.maximum(1, cm.sum(-1) + cm.sum(-2))


def classify(y, pred):
    cms = confusion(y, pred)
    scores = f1(cms)
    output = {}
    for i, name in enumerate(ARMS):
        cm = cms[i]
        output[name] = dict(macro=float(scores[i].mean()), f1=scores[i].tolist(), confusion=cm.tolist(),
                            web_recon=[int(cm[1, 3]), int(cm[3, 1])],
                            benign_spoofing=[int(cm[0, 2]), int(cm[2, 0])])
    paired = {}
    new = pred[-1] == y
    for i, name in enumerate(ARMS[:-1]):
        old = pred[i] == y
        paired[name] = dict(repairs=int((new & ~old).sum()), regressions=int((old & ~new).sum()),
                            wrong_switch=int((~old & ~new & (pred[i] != pred[-1])).sum()),
                            net=int(new.sum() - old.sum()),
                            delta_pp=100*float(scores[-1].mean() - scores[i].mean()))
    support = np.bincount(y, minlength=8).tolist()
    return dict(support=support, all_classes_present=all(support), metrics=output, aligned_minus=paired)


def channel_errors(valid, mse, amp, shift):
    results = {}
    for k, name in enumerate(CHANNELS):
        mask = valid[:, k]
        info = dict(n=int(mask.sum()))
        results[name] = info
        if not info['n']:
            continue
        e, a = mse[mask, k], amp[mask, k]
        means = dict(zip(SHAPES, e.mean(0).tolist()))
        info['mse'] = means
        info['aligned_lower_than_main_controls'] = all(means['aligned'] < means[t] for t in MAIN)
        info['advantage'] = {key: means[key] - means['aligned'] for key in SHAPES[:-1]}
        info['local_excess'] = {}
        for key in SHAPES:
            gap = a[:, ARMS.index(key)] - a[:, 0]
            info['local_excess'][key] = dict(mean=float(gap.mean()), positive=int((gap > ACTIVE).sum()))
        info['sensitivity'] = {}
        for j, key in enumerate(('swap', 'reverse')):
            diff = np.abs(a[:, -1] - a[:, ARMS.index(key)])
            move = shift[mask, k, j] > ACTIVE
            info['sensitivity'][key] = dict(shape_changed=int(move.sum()),
                amplitude_changed=int((diff > ACTIVE).sum()), mean_abs_amplitude_change=float(diff.mean()))
    return results


def intervals(rows, y, pred, valid, mse):
    """Paired fixed-fit intervals. The unit resampled is the recipient group."""
    groups, inv = np.unique([r['group_id'] for r in rows], return_inverse=True)
    rng = np.random.default_rng(42)
    bins = 8*y + pred
    macro = np.empty((DRAWS, len(ARMS)-1))
    diffs = (mse[:, :, :-1] - mse[:, :, -1:]).reshape(len(y), -1)
    risks = np.empty((DRAWS, len(CHANNELS), len(SHAPES)-1))
    counts = np.empty((DRAWS, 3))
    for j in range(DRAWS):
        w = np.bincount(rng.integers(0, len(groups), size=len(groups)), minlength=len(groups))[inv].astype(float)
        mat = np.array([np.bincount(b, weights=w, minlength=64) for b in bins]).reshape(-1, 8, 8)
        scores = f1(mat).mean(1)
        macro[j] = 100 * (scores[-1] - scores[:-1])
        counts[j] = w @ valid
        risks[j] = (w @ diffs).reshape(3, -1) / np.maximum(1., counts[j, :, None])
    def limits(x):
        return np.quantile(x, [.025, .975], axis=0).T.tolist()
    by_channel = {}
    for k, name in enumerate(CHANNELS):
        good = counts[:, k] > 0
        by_channel[name] = dict(usable_draws=int(good.sum()),
            control_minus_aligned=dict(zip(SHAPES[:-1], limits(risks[good,k]))) if good.any() else {})
    return dict(seed=42, draws=DRAWS, groups=len(groups), fixed_predictions_and_donors=True,
                macro_aligned_minus_pp=dict(zip(ARMS[:-1], limits(macro))), shape_mse=by_channel)


def summarize(rows):
    verify(rows)
    sample = [r for r in rows if r['donor']]
    check(sample, 'Zero matched C flows')
    y, pred, valid, mse, amp, shift = arrays(sample)
    n = np.array([r['windows'] for r in sample])
    unseen = np.array([not r['seen'] for r in sample])

    def describe(mask):
        if not mask.any():
            return dict(n=0)
        return dict(n=int(mask.sum()), channels=channel_errors(valid[mask], mse[mask], amp[mask], shift[mask]),
                    **classify(y[mask], pred[:, mask]))

    parts = dict(all=describe(n >= 2), unseen_flow=describe(unseen))
    for lo, hi in ((2, 3), (4, 7), (8, 18), (19, 19)):
        parts[f'{lo}-{hi}'] = describe((n >= lo) & (n <= hi))
    by_class = {}
    for i, name in enumerate(LABELS):
        sub = describe(y == i)
        sub['total_in_C'] = sum(r['label'] == i for r in rows)
        by_class[name] = sub
    return dict(held_rows=len(rows), matched=len(sample), unmatched=len(rows)-len(sample),
                split_ids=binding(rows), subsets=parts, by_class=by_class,
                intervals=intervals(sample, y, pred, valid, mse), repeated_holdout=True,
                automatic_training=False, model_updates=0, validation_reads=0, test_reads=0)


def binding(rows):
    from xgnid.flow_behavior import digest
    return digest('|'.join(r['sample_id'] for r in rows))


def report(summary):
    held = summary['held']
    main, ci = held['subsets']['all'], held['intervals']
    errors = summary['structure']['max_abs_error']
    lines = [
        '# 同流 Flow 与报文位置偏差',
        '',
        f"重复使用训练内 C 区 {held['held_rows']} 条，比较 {main['n']} 条。技术核验通过只说明计算可复核。",
        '原图、分组、供体与上轮三项行为及六组判决已核对。正式参数更新、验证读取、测试读取均为 0。',
        f"局部到整流的最大恒等式误差 {max(errors.values()):.5g}，容差 {TOL:g}。",
        '',
        '## 去掉整流均值后，Flow 能否预测局部变化？',
        '',
        '每流等权，形状 MSE 越小越好。五组保留相同整流 Flow 预期。',
        '',
        '|通道|可比较流|'+'|'.join(SHAPES)+'|低于模板、错配和反转|',
        '|---|---:|'+'---:|'*len(SHAPES)+'---|',
    ]
    for name, d in main['channels'].items():
        if d['n']:
            cells = '|'.join(f"{d['mse'][k]:.7g}" for k in SHAPES)
            lines.append(f"|{name}|{d['n']}|{cells}|"+('是' if d['aligned_lower_than_main_controls'] else '否')+'|')
    lines += ['', '各对照的 MSE 减同流 MSE，正值支持同流。最后两列为同流相对该对照的变化流数。', '',
              '|通道|对照|MSE 差|重采样分位区间|形状变化|幅度变化|', '|---|---|---:|---|---:|---:|']
    for name, d in main['channels'].items():
        if not d['n']:
            continue
        for k in MAIN:
            a,b = ci['shape_mse'][name]['control_minus_aligned'][k]
            v = d['sensitivity'].get(k, {})
            lines.append(f"|{name}|{k}|{d['advantage'][k]:+.6g}|[{a:+.5g}, {b:+.5g}]|"
                         f"{v.get('shape_changed','—')}|{v.get('amplitude_changed','—')}|")
        excess = d['local_excess']['aligned']
        lines.append(f"|{name}|逐边幅度超过整流幅度|{excess['positive']} / {d['n']}|平均差 {excess['mean']:.6g}|—|—|")
    lines += ['', '## 同维度分类探针', '',
              '各臂共用上轮公共输入，另加三个坐标。global 为整流幅度，raw 为逐边原始偏离幅度，length 使用整流长度均值。',
              'broadcast 为本流整流预期，template 另加固定位置模板，swap 跨组交换位置增量，reverse 反转位置增量，aligned 使用真实对应。',
              '分类差值为 aligned 减对照，修复及退步也按这一方向。错分数按真实类别到预测类别。', '',
              '|探针|Macro-F1 %|差值 pp|重采样分位区间 pp|修复|退步|净变化|Web→Recon|Recon→Web|Benign→Spoofing|Spoofing→Benign|',
              '|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for k, m in main['metrics'].items():
        contrast = main['aligned_minus'].get(k)
        block = '—|—|—|—|—'
        if contrast:
            a,b = ci['macro_aligned_minus_pp'][k]
            block = (f"{contrast['delta_pp']:+.6f}|[{a:+.5f}, {b:+.5f}]|"
                     f"{contrast['repairs']}|{contrast['regressions']}|{contrast['net']:+d}")
        lines.append(f"|{k}|{100*m['macro']:.6f}|{block}|"+'|'.join(map(str,m['web_recon']+m['benign_spoofing']))+'|')
    lines += ['', '按训练内 C 区切片。类别缺失时该类按零纳入八类均值，只在同一切片内比较。', '',
              '|切片|流数|八类齐全|同流 %|对模板 pp|对错配 pp|对反转 pp|', '|---|---:|---|---:|---:|---:|---:|']
    for name, section in held['subsets'].items():
        if section['n']:
            gap = '|'.join(f"{section['aligned_minus'][k]['delta_pp']:+.5f}" for k in MAIN)
            lines.append(f"|{name}|{section['n']}|{section['all_classes_present']}|"
                         f"{section['metrics']['aligned']['macro']*100:.5f}|{gap}|")
    lines += ['', '|真实类别|可比较流 / 总流数|同流 F1 %|对模板净变化|对错配净变化|对反转净变化|',
              '|---|---:|---:|---:|---:|---:|']
    for i, name in enumerate(LABELS):
        sect = held['by_class'][name]
        net = '|'.join(f"{sect['aligned_minus'][k]['net']:+d}" for k in MAIN) if sect['n'] else '—|—|—'
        lines.append(f"|{name}|{sect['n']} / {sect['total_in_C']}|"
                     f"{100*main['metrics']['aligned']['f1'][i]:.5f}|{net}|")
    positive = [k for k,d in main['channels'].items() if d.get('aligned_lower_than_main_controls')]
    ahead = [k for k in MAIN if main['aligned_minus'][k]['delta_pp'] > 0]
    lines += ['', '## 解释范围', '',
              '形状 MSE 同时优于三项对照的通道为 '+(', '.join(positive) or '无')+'。',
              '分类点估计高于以下主要对照 '+(', '.join(ahead) or '无')+'。']
    if not positive:
        lines.append('本次没有充分的位置预测迹象。保留整流预测结论，避免声称定位能力。')
    elif len(ahead) == len(MAIN):
        lines.append('两项比较的点估计方向一致，可进一步检验逐边消息。仍需结合区间、其他对照与类别取舍。')
    else:
        lines.append('保留位置预测结果。幅度读出尚未一致优于主要分类对照，应区分形状变化、平均后保留的响应及误伤。')
    lines += ['', '区间为固定拟合与供体后对接收流按组抽样 1,000 次所得 2.5% 和 97.5% 分位数。'
              'C 区已用于上轮分析，不能据此作显著性、跨设备泛化、正式分类提升或实时检测结论。',
              '短流未参加位置比较。字段可重构性、截断和图指纹分组仍限制解释。无自动晋级。']
    return '\n'.join(lines)+'\n'
