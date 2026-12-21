"""Recount paired results from C only. All slices and contrasts are fixed in the protocol."""
import numpy as np
import torch

from dpti_replay import check, LABELS
from flow_edge_diagnostics import binding, confusion, f1
from flow_mean_stats import pair
from flow_permutation_stats import coverage
from xgnid.flow_first_edge import ARMS, MODES, CONTROLS, k

DRAWS = 1000
PAIRS = [('L1',a) for a in (*CONTROLS,'L2')] + [('L6','L1')]
NAMES = dict(zip(ARMS,('普通中心化','首边预期差','同权等价展开','仅首包距离','仅尾部离散度',
                       '等长错配差值','完整排列幅度')))


def validate(rows):
    ids = [r['sample_id'] for r in rows]
    groups = [r['group_id'] for r in rows]
    check(len(ids)==len(set(ids))>0 and all(ids) and all(groups), 'Invalid training C identities')
    folds = torch.tensor([k.b.fold(g) for g in groups])
    n = torch.tensor([r['windows'] for r in rows])
    packets = torch.tensor([r['packets'] for r in rows])
    complete = torch.tensor([r['complete'] for r in rows],dtype=torch.bool)
    check((folds==4).all() and complete.all() and torch.equal(n+1,packets),'C fold or continuity')
    donor = k.b.donors(ids,groups,n,folds)
    peaks = []
    for r,d in zip(rows,donor.tolist()):
        check(r['label'] in range(8) and r['donor']==(ids[d] if d>=0 else None)
              and len(r['peak'])==3, 'Donor or class drift')
        for v,lim in zip(r['peak'],(2,2,3)):
            check((v is not None)==(r['windows']>=lim) and (v is None or (np.isfinite(v) and v>=0)),
                  'Invalid channel mask')
        peaks.append([v or 0. for v in r['peak']])
        if d<0:
            check(r['pred'] is None and r['active'] is None and r['length_vote'] is None,
                  'Short/unmatched prediction')
            continue
        check(len(r['active'])==2 and all(type(x) is bool for x in r['active'])
              and set(r['pred'])==set(MODES) and r['length_vote'] in range(8), 'Missing prediction')
        for p in r['pred'].values():
            check(set(p)==set(ARMS) and all(type(v) is int and v in range(8) for v in p.values())
                  and p['L1']==p['L2'], 'L1/L2 or decision drift')
    return coverage([r['label'] for r in rows],n,packets,complete,donor>=0,peaks)


def metrics(cm):
    hits = np.diag(cm)
    scores = f1(cm)
    return dict(macro=float(scores.mean()),correct=int(hits.sum()),
                precision=(hits/np.maximum(1,cm.sum(0))).tolist(),
                recall=(hits/np.maximum(1,cm.sum(1))).tolist(), f1=scores.tolist(),
                confusion=cm.tolist(),web_recon=[int(cm[1,3]),int(cm[3,1])],
                benign_spoofing=[int(cm[0,2]),int(cm[2,0])])


def describe(y,p):
    cm = confusion(y,p)
    support = cm[0].sum(1).tolist()
    results = {a:metrics(matrix) for a,matrix in zip(ARMS,cm)}
    pairs = {}
    for a,b in PAIRS:
        v,w = p[ARMS.index(a)],p[ARMS.index(b)]
        pairs[a+'-'+b] = dict(**pair(y,v,w),delta_pp=100*(results[a]['macro']-results[b]['macro']),
            by_class={tag:pair(y[y==i],v[y==i],w[y==i]) for i,tag in enumerate(LABELS)})
    return dict(n=len(y), support=support,all_classes_present=all(support),metrics=results,paired=pairs)


def intervals(sample,y,p):
    groups, ix = np.unique([r['group_id'] for r in sample],return_inverse=True)
    rng = np.random.default_rng(42)
    bins = (p+8*y).reshape(-1,len(y))
    values = np.empty((DRAWS,len(MODES),len(ARMS)))
    for d in range(DRAWS):
        pick = rng.integers(len(groups),size=len(groups))
        weights = np.bincount(pick,minlength=len(groups))[ix.reshape(-1)].astype(float)
        cm = np.stack([np.bincount(row,weights=weights,minlength=64) for row in bins]).reshape(-1,8,8)
        values[d] = f1(cm).mean(1).reshape(len(MODES),len(ARMS))
    delta = {m:{a+'-'+b:np.quantile(100*(values[:,t,ARMS.index(a)]-values[:,t,ARMS.index(b)]),
                                     [.025,.975]).tolist() for a,b in PAIRS}
             for t,m in enumerate(MODES)}
    return dict(groups=len(groups),seed=42,draws=DRAWS,paired_pp=delta)


def summarize(rows):
    counts = validate(rows)
    sample = [r for r in rows if r['pred'] is not None]
    check(sample, 'Empty C')
    y = np.array([r['label'] for r in sample])
    n = np.array([r['windows'] for r in sample])
    p = np.array([[[r['pred'][m][a] for r in sample] for a in ARMS] for m in MODES])
    votes = np.array([r['length_vote'] for r in sample])
    activity = np.array([r['active'] for r in sample])
    masks = {'all':n>=2, 'nine':n==9, 'other':n!=9}
    tables, decision = {}, {}
    for m, pred in zip(MODES,p):
        tables[m] = {tag:describe(y[mask],pred[:,mask]) for tag,mask in masks.items()}
        failed = [arm for arm in CONTROLS if tables[m]['all']['paired']['L1-'+arm]['delta_pp']<=0]
        decision[m] = dict(not_ahead_of=failed,above_all_controls=not failed)
    decision['consistent'] = all(decision[m]['above_all_controls'] for m in MODES)
    decision['main_supported'] = decision['no_mu']['above_all_controls']
    length = {tag:metrics(confusion(y[cut],votes[None,cut])[0]) for tag,cut in masks.items()}
    active = {tag:dict(total=int(mask.sum()),either=int(activity[mask].any(1).sum()),
                       direction=int(activity[mask,0].sum()),payload=int(activity[mask,1].sum()))
              for tag,mask in [('all',n>=2),('WebBased',y==1),('Recon',y==3),
                               ('Recon_nine',(y==3)&(n==9)),('Recon_other',(y==3)&(n!=9))]}
    return dict(held_rows=len(rows),matched=len(sample),split_ids=binding(rows),coverage=counts,
                tables=tables,intervals=intervals(sample,y,p),decision=decision,length_only=length,
                response=active,repeated_training_holdout=True,model_updates=0,validation_reads=0,
                test_reads=0,automatic_training=False)


def report(summary):
    h = summary['held']
    decision = h['decision']
    if decision['consistent']:
        result = '三种口径下 L1 均超过四个指定对照。结果支持继续检验显式首边差编码。'
    elif decision['main_supported']:
        result = '主表满足探索条件，复核口径未全部支持。保留替代解释。'
    else:
        result = '主表 L1 未严格超过 ' + '、'.join(decision['no_mu']['not_ahead_of'])+'。独立贡献证据不足。'
    lines = ['# 第六阶段 · 首边预期差与 Recon 长度来源','',result,
             '仅用训练集。A 估计行为预期，B 求解闭式岭读出，C 已反复用于探索。'
             '公共区含排列均值，测量的是显式差在当前读出下的增量。不能推断泛化、攻击语义或 Ordered 收益。',
             'L3 仍需尾部报文。first 表各组共享原图首包方向、载荷与首边变化。L2 只核对恒等式。',
             '区间为固定系数和供体的接收组配对重采样分位数。跨零需保留不确定性。','']
    for m in MODES:
        diag = summary['structure']['diagnostics'][m]
        tab = h['tables'][m]['all']
        ci = h['intervals']['paired_pp'][m]
        lines += ['## '+m,'',f"L1/L2 最大逐分数误差 {diag['L2_score_error']:.3g}。"
                  f" L1 未领先的对照为 {'、'.join(decision[m]['not_ahead_of']) or '无'}。",
                  '', '|组|内容|局部秩/增秩|Macro-F1 %|Web→Recon|Recon→Web|Recon 召回 %|',
                  '|---|---|---:|---:|---:|---:|---:|']
        for arm,d in tab['metrics'].items():
            r = diag['local'].get(arm)
            rank = str(r['rank'])+'/'+str(r['incremental']) if r else '同权'
            wr,rw = d['web_recon']
            lines.append(f"|{arm}|{NAMES[arm]}|{rank}|{100*d['macro']:.6f}|{wr}|{rw}|{100*d['recall'][3]:.3f}|")
        lines += ['', '|对照|差值（百分点）|探索区间|修复|退步|错到错|净增|Recon 净增|',
                  '|---|---:|---:|---:|---:|---:|---:|---:|']
        for name,d in tab['paired'].items():
            lo,hi = ci[name]
            lines.append(f"|{name}|{d['delta_pp']:+.6f}|[{lo:+.5f}, {hi:+.5f}]|{d['repairs']}|"
                         f"{d['regressions']}|{d['wrong_switch']}|{d['net']:+d}|{d['by_class']['Recon']['net']:+d}|")
        lines += ['', '|范围|多窗流|Recon|L0 正确 Recon|L1 正确 Recon|L3 正确 Recon|仅长度正确 Recon|L1−L3 全类净增|',
                  '|---|---:|---:|---:|---:|---:|---:|---:|']
        for tag,t in h['tables'][m].items():
            a = [t['metrics'][arm]['confusion'][3][3] for arm in ('L0','L1','L3')]
            lines.append(f"|{tag}|{t['n']}|{t['support'][3]}|{a[0]}|{a[1]}|{a[2]}|"
                         f"{h['length_only'][tag]['confusion'][3][3]}|{t['paired']['L1-L3']['net']:+d}|")
        lines += ['','缺类时 F1 按零计。仅长度为 B 同窗众数。分层统计不参与判断。','']
    lines += ['## Recon 的短流和 9 窗','',
              '|分区|总量|零窗|单窗|可用|九窗|Flow 候选 10 包|10 节点|9 正向边|方向计数吻合|IP 字节和吻合|',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for split,table in summary['trace'].items():
        d = table['Recon']
        cov = summary['coverage'][split]['Recon']
        lines.append(f"|{split}|{d['total']}|{cov['zero']}|{cov['one']}|{cov['eligible']}|{d['valid_nine']}|"
                     f"{d['candidate_ten']}|{d['nodes_ten']}|{d['forward_nine']}|{d['count_direction_agree']}|"
                     f"{d['byte_sum_agree']}|")
    c = summary['trace']['C']
    a = c['Recon']
    count_hist = a['candidate_count_hist_0_20_plus']
    node_hist = a['windows_0_to_19']
    lines += ['',f"训练内 C 有 {c['zero']['total']+c['one']['total']} 条 Recon 因无边或固定首包后只有一种次序而不可比。"
              '这些行未拟合也未改判。',
              '原图节点数减一、正向相邻边、有效窗口逐图相同，排除本轮有效边过滤造成长度峰值。',
              f"9 窗 Recon 中 {a['ten_to_nine']}/{a['valid_nine']} 在候选包数列已为 10。"
              f"候选总量小于/等于/大于节点数分别为 {a['candidate_less']}/{a['candidate_equal']}/{a['candidate_more']}，"
              f"不可用 {a['count_unusable']}。",
              f"按 9、10、11 包比较，Flow 候选计数为 {count_hist[9:12]}，对应图节点数为 {node_hist[8:11]}。"
              f"9 窗 Recon 中有 {c['nine']['seen_in_B_recon_nine']} 条的联合模式也在 B 的 9 窗 Recon 中出现。",'',
              '|C 区|条数|组数|单向|全零载荷量|最常见方向及频次|最常见载荷非零模式及频次|间隔众数频次|联合模式众数频次|B 出现过|',
              '|---|---:|---:|---:|---:|---|---|---:|---:|---:|']
    for tag in ('zero','one','nine','other_multi','non_recon_nine'):
        d = c[tag]
        lines.append(f"|{tag}|{d['total']}|{d['groups']}|{d['all_one_direction']}|{d['all_zero_payload']}|"
                     f"{d['direction_top'][:1]}|{d['payload_nonzero_mask_top'][:1]}|"
                     f"{d['interval_sequence']['modal_count']}|{d['full_pattern']['modal_count']}|{d['seen_in_B']}|")
    lines += ['','|C 区首边修正|可比|方向有响应|载荷有响应|任一有响应|',
              '|---|---:|---:|---:|---:|']
    for tag,d in h['response'].items():
        lines.append(f"|{tag}|{d['total']}|{d['direction']}|{d['payload']}|{d['either']}|")
    lines += ['','响应按有符号修正绝对值超过 1e−5 计，节奏修正理论为零。响应不用于筛选。',
              '联合模式按方向、载荷长度序列和缓存间隔精确匹配，不能据此认定同一设备或重复采集。'
              '零窗没有间隔。候选列按历史顺序核对，无法确认历史采集参数。'
              '参考提取器在 20 包时设置过期，无法单独解释 10 包集中。未追溯到原始抓包的原因保持未决。',
              '逐类统计、掩码、模式重合和区间见 summary.json。正式训练、验证读取、测试读取均为 0。','']
    return '\n'.join(lines)
