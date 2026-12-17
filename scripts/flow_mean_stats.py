"""Recount the training C cohort from the public per-sample diagnostics."""
import numpy as np
import torch

from dpti_replay import check, LABELS
from flow_edge_diagnostics import binding, confusion, f1
from xgnid.flow_behavior import CHANNELS, donors, fold
from xgnid.flow_edge_deviation import TOL, ACTIVE
from xgnid.flow_mean import WIDTH, DECISIONS, CONTROLS

DRAWS = 1000
REF = DECISIONS.index('J4')


def verify(rows):
    ids = [r['sample_id'] for r in rows]
    groups = [r['group_id'] for r in rows]
    check(len(ids)==len(set(ids))>0 and all(ids) and all(groups), 'Missing or repeated ID')
    folds = torch.tensor([fold(g) for g in groups])
    check((folds==4).all(), 'Non-C group')
    n = torch.tensor([r['windows'] if r['complete'] else 0 for r in rows])
    for r,i in zip(rows,donors(ids,groups,n,folds).tolist()):
        check(r['label'] in range(8) and r['windows'] in range(20)
              and r['donor']==(ids[i] if i>=0 else None), 'Bad label, length or donor')
        if i<0:
            check(all(r[k] is None for k in ('pred','movement','mse')), 'Unexpected ineligible decision')
            continue
        check(set(r['pred'])==set(WIDTH) and set(r['movement'])==set(CONTROLS)
              and len(r['mse'])==3, 'Incomplete outputs')
        for k,e in enumerate(r['mse']):
            check((e is not None)==(k<2 or r['windows']>=3), 'Timing mask')
            if e is not None:
                check(len(e)==3 and np.isfinite(e).all() and min(e)>=0, 'Invalid MSE')
        for p in r['pred'].values():
            check(set(p)==set(DECISIONS) and all(q in range(8) for q in p.values()), 'Invalid decisions')
        for arm,(shift,gap) in r['movement'].items():
            check(np.isfinite([shift,gap]).all() and 0<=gap<=2*shift+TOL and shift>=0 and
                  (shift>0 or gap==0), 'Invalid offset or readout response')
            if gap==0:
                check(all(p['J4']==p['fixed.'+arm] for p in r['pred'].values()), 'Fixed prediction drift')


def pair(y,new,old):
    win,base = new==y,old==y
    return dict(n=len(y),changed=int((new!=old).sum()),repairs=int((win & ~base).sum()),
                regressions=int((base & ~win).sum()),wrong_switch=int((~win & ~base & (new!=old)).sum()),
                net=int(win.sum()-base.sum()))


def describe(y,pred):
    support = np.bincount(y,minlength=8).tolist()
    cms = confusion(y,pred)
    scores = f1(cms)
    macro = scores.mean(1)
    metrics,paired = {},{}
    for i,name in enumerate(DECISIONS):
        cm = cms[i]
        metrics[name] = dict(macro=float(macro[i]), f1=scores[i].tolist(), confusion=cm.tolist(),
                            web_recon=[int(cm[1,3]),int(cm[3,1])],
                            benign_spoofing=[int(cm[0,2]),int(cm[2,0])])
        if i!=REF:
            paired[name] = dict(**pair(y,pred[REF],pred[i]),delta_pp=100*float(macro[REF]-macro[i]))
    return dict(n=len(y),support=support,all_classes_present=all(support),metrics=metrics,J4_minus=paired)


def intervals(rows,y,pred,mse,valid):
    """Only recipient groups are redrawn, with common draws for all comparisons."""
    groups,inv = np.unique([r['group_id'] for r in rows],return_inverse=True)
    rng = np.random.default_rng(42)
    bins = (pred+8*y).reshape(-1,len(y))
    scores = np.empty((DRAWS,len(WIDTH),len(DECISIONS)))
    diffs = (mse[:,:,:2]-mse[:,:,2:3]).reshape(len(y),-1)
    errors = np.empty((DRAWS,3,2))
    counts = np.empty((DRAWS,3))
    for j in range(DRAWS):
        draw = rng.integers(0,len(groups),size=len(groups))
        w = np.bincount(draw,minlength=len(groups))[inv.reshape(-1)].astype(float)
        cm = np.stack([np.bincount(b,weights=w,minlength=64) for b in bins]).reshape(-1,8,8)
        scores[j] = f1(cm).mean(1).reshape(len(WIDTH),-1)
        counts[j] = w @ valid
        errors[j] = (w @ diffs).reshape(3,2)/np.maximum(1,counts[j,:,None])

    def limits(a):
        return np.quantile(a,[.025,.975],axis=0).T.tolist()
    gaps = 100*(scores[:,:,REF:REF+1]-scores)
    result = {k:dict(zip(DECISIONS,limits(gaps[:,i]))) for i,k in enumerate(WIDTH)}
    channels = {}
    for i,k in enumerate(CHANNELS):
        ok = counts[:,i]>0
        channels[k] = dict(draws=int(ok.sum()),control_minus_J4=dict(zip(CONTROLS,limits(errors[ok,i])))
                           if ok.any() else {})
    return dict(groups=len(groups),draws=DRAWS,seed=42,paired_pp=result,mse=channels)


def summarize(rows):
    verify(rows)
    sample = [r for r in rows if r['pred'] is not None]
    check(sample,'Empty comparison pool')
    y = np.array([r['label'] for r in sample])
    pred = np.array([[[r['pred'][mode][k] for r in sample] for k in DECISIONS] for mode in WIDTH])
    n = np.array([r['windows'] for r in sample])
    valid = np.array([[e is not None for e in r['mse']] for r in sample])
    mse = np.array([[e or [0.,0.,0.] for e in r['mse']] for r in sample])
    channels = {}
    for i,k in enumerate(CHANNELS):
        ok = valid[:,i]
        means = mse[ok,i].mean(0) if ok.any() else None
        channels[k] = dict(n=int(ok.sum()),mse=dict(zip(('J2','J3','J4'),means.tolist())) if ok.any() else {},
                           control_minus_J4=dict(zip(CONTROLS,(means[:2]-means[2]).tolist())) if ok.any() else {})
    masks = {'all':n>=2,'unseen_flow':np.array([not r['seen'] for r in sample])}
    for a,b in ((2,3),(4,7),(8,18),(19,19)):
        masks[f'{a}-{b}'] = (n>=a)&(n<=b)
    tables,positive = {},{}
    for mode,p in zip(WIDTH,pred):
        tables[mode] = {k:describe(y[m],p[:,m]) if m.any() else dict(n=0) for k,m in masks.items()}
        paired = tables[mode]['all']['J4_minus']
        positive[mode] = all(paired[k]['delta_pp']>0 for k in CONTROLS)
    changes = {}
    for arm in CONTROLS:
        offsets, gap = np.array([r['movement'][arm] for r in sample]).T
        coverage = dict(offset_changed=int((offsets>ACTIVE).sum()), readout_changed=int((gap>ACTIVE).sum()),
                        identical=int((gap==0).sum()))
        for mode,p in zip(WIDTH,pred):
            coverage[mode] = {}
            for key in (arm,'fixed.'+arm):
                q = p[DECISIONS.index(key)]
                coverage[mode][key] = {k:pair(y[m],p[REF,m],q[m])
                                        for k,m in [('identical',gap==0),('different',gap!=0)]}
        changes[arm] = coverage
    by_class = {}
    for label,name in enumerate(LABELS):
        m = y==label
        by_class[name] = dict(held=sum(r['label']==label for r in rows),matched=int(m.sum()),
            correct={mode:{k:int((v[m]==label).sum()) for k,v in zip(DECISIONS,p)} for mode,p in zip(WIDTH,pred)})
    return dict(held_rows=len(rows),matched=len(y),unmatched=len(rows)-len(y),split_ids=binding(rows),
                tables=tables,by_class=by_class,channels=channels,movement=changes,
                intervals=intervals(sample,y,pred,mse,valid),positive_over_both=positive,
                supports_local_contribution=all(positive.values()),repeated_training_holdout=True,
                automatic_training=False,model_updates=0,validation_reads=0,test_reads=0)


def report(summary):
    h = summary['held']
    ci = h['intervals']

    def interval(x):
        return f'[{x[0]:+.6f}, {x[1]:+.6f}]'
    lines = ['# 整体行为预期对局部报文偏差的贡献','',
        f"训练内 C 区共 {h['held_rows']} 条，比较 {h['matched']} 条，未参加比较 {h['unmatched']} 条。"
        'A 区拟合行为预期及模板，B 区拟合八类岭探针，C 区重复用于探索。未运行 Ordered。',
        '', '## 两个主对照','',
        '|口径|J4−J2 百分点|区间|J4−J3 百分点|区间|均为正|','|---|---:|---|---:|---|---|']
    for mode,t in h['tables'].items():
        cells = '|'.join(f"{t['all']['J4_minus'][arm]['delta_pp']:+.6f}|{interval(ci['paired_pp'][mode][arm])}"
                         for arm in CONTROLS)
        lines.append(f"|{mode}|{cells}|{'是' if h['positive_over_both'][mode] else '否'}|")
    if h['supports_local_contribution']:
        conclusion = '两种口径的点估计均超过长度和错配参照，支持进一步验证整体预期参与局部偏差构造的作用。'
    elif h['positive_over_both']['no_mu']:
        conclusion = '主表有整体预期线索。直接给出 μ 后优势未同时保留，暂不能确认偏差构造有独立贡献。'
    else:
        conclusion = '主表未同时领先长度和错配参照。仅优于错配仍可能来自错配引起的退化。'
    uncertain = [mode+'−'+arm for mode in WIDTH for arm in CONTROLS
                 if ci['paired_pp'][mode][arm][0]<=0<=ci['paired_pp'][mode][arm][1]]
    lines += ['',conclusion,'主差区间含零的比较为 '+('、'.join(uncertain) or '无')+'。',
        'J0 原始行为，J1 扣除排列期望，J2 至 J4 使用相同固定位置模板，依次扣除长度、错配和本流预期。'
        '五组均保留 Flow82 与相同整流统计。J1 到 J2 同时引入长度与位置参照。',
        '', '## 各通道预测误差','',
        '每条流等权，误差越低越好。区间为对照减 J4。','',
        '|通道|流数|J2 MSE|J3 MSE|J4 MSE|J2−J4|区间|J3−J4|区间|',
        '|---|---:|---:|---:|---:|---:|---|---:|---|']
    for k,d in h['channels'].items():
        if d['n']:
            means = '|'.join(f'{v:.7g}' for v in d['mse'].values())
            diffs = '|'.join(f"{d['control_minus_J4'][a]:+.6f}|{interval(ci['mse'][k]['control_minus_J4'][a])}"
                             for a in CONTROLS)
            lines.append(f"|{k}|{d['n']}|{means}|{diffs}|")
    for mode,t in h['tables'].items():
        name = '主表，公共输入不含 μ' if mode=='no_mu' else '归因表，全部共享本流 μ'
        lines += ['',f"## {name} · {WIDTH[mode]} 维",'',
            '变化方向为 J4 减表中各组。fixed 冻结 J4 标准化与读出，仅替换 C 的局部输入。'
            '最后两列各按先正向、后反向列出。','',
            '|组|Macro-F1 %|差值 pp|修复|退步|错到错|净增|Web/Recon|Benign/Spoofing|',
            '|---|---:|---:|---:|---:|---:|---:|---|---|']
        all_rows = t['all']
        for k,m in all_rows['metrics'].items():
            p = all_rows['J4_minus'].get(k)
            stats = (f"{p['delta_pp']:+.6f}|{p['repairs']}|{p['regressions']}|{p['wrong_switch']}|{p['net']:+d}"
                     if p else '—|—|—|—|—')
            dirs = '|'.join('/'.join(map(str,m[key])) for key in ('web_recon','benign_spoofing'))
            lines.append(f"|{k}|{100*m['macro']:.6f}|{stats}|{dirs}|")
        lines += ['','|类别|可比/总计|J4 F1 %|对 J2 净增|对 J3 净增|','|---|---:|---:|---:|---:|']
        for i,label in enumerate(LABELS):
            item = h['by_class'][label]
            v = item['correct'][mode]
            score = 100*all_rows['metrics']['J4']['f1'][i]
            lines.append(f"|{label}|{item['matched']}/{item['held']}|{score:.5f}|"
                         f"{v['J4']-v['J2']:+d}|{v['J4']-v['J3']:+d}|")
        lines += ['','|切片|流数|八类齐全|J4−J2 pp|J4−J3 pp|','|---|---:|---|---:|---:|']
        for key,d in t.items():
            if d['n']:
                gap = '|'.join(f"{d['J4_minus'][a]['delta_pp']:+.6f}" for a in CONTROLS)
                lines.append(f"|{key}|{d['n']}|{d['all_classes_present']}|{gap}|")
    lines += ['','## 输入变化和归因限制','',
              '预期变化与读出变化按最大差超过 1e−5 描述。完全一致逐值比较。'
              '输入完全一致时各自拟合仍可能改变判决，固定系数回放须保持一致。','',
              '|对照|预期变化|读出变化|完全一致|一致时改判数 主表/归因表|一致时固定回放改判数 主表/归因表|',
              '|---|---:|---:|---:|---:|---:|']
    for k,d in h['movement'].items():
        changes = '|'.join('/'.join(str(d[mode][q]['identical']['changed']) for mode in WIDTH)
                           for q in (k,'fixed.'+k))
        lines.append(f"|{k}|{d['offset_changed']}|{d['readout_changed']}|{d['identical']}|{changes}|")
    lines += ['',f"归因表 J4 复现第三阶段 local.template 的 {summary['structure']['prior_decisions']} 条判决。"
              'J2 至 J4 的 15 个有符号上下文坐标一致，差别限于 18 个幅度坐标。',
              '完整分类矩阵、逐类 F1、配对变化见 summary.json。切片缺失类别以零纳入八类均值。'
              '按接收组配对重采样 1,000 次，固定拟合及供体。小差值、区间跨零或少数样本主导时应保留不确定性。'
              '行为误差下降不等于分类改善，结果仅适用于训练内可比较流。正式模型更新、验证和测试读取均为 0。无自动训练。']
    return '\n'.join(lines)+'\n'
