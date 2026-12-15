"""Recount behavior prediction and diagnostic probes from the held-group export."""
import math
import numpy as np
from dpti_replay import LABELS, check
from xgnid.flow_behavior import CHANNELS, PROBES, fold


def coverage(n, complete, active):
    return dict(n=len(n), incomplete=int((~complete).sum()), no_window=int((n==0).sum()),
                one=int((n==1).sum()), eligible=int(((n>=2)&complete).sum()),
                timing_eligible=int(((n>=3)&complete).sum()), any_deviation=int(active.any(1).sum()),
                deviations=dict(zip(CHANNELS,active.sum(0).tolist())))


def full_coverage(n, complete, labels, target):
    n, complete, labels = np.asarray(n), np.asarray(complete), np.asarray(labels)
    active = np.abs(np.asarray(target))>1e-5
    def counts(m):
        return coverage(n[m],complete[m],active[m])
    return dict(all=counts(n>=0), by_class={name:counts(labels==k) for k,name in enumerate(LABELS)})


def verify(rows):
    index = {r['sample_id']:r for r in rows}
    check(len(index)==len(rows)>0,'Empty or duplicate diagnostic rows')
    donors = []
    for r in rows:
        check(fold(r['group_id'])==4 and r['label'] in range(8)
              and r['windows'] in range(20),'Wrong diagnostic partition')
        for k, cut in enumerate((2,2,3)):
            valid = r['complete'] and r['windows']>=cut
            for key in ('observed','null','expected','length','column'):
                v = r[key][k]
                check(math.isfinite(v) if valid else v is None,'Incorrect channel mask')
            check(valid or not r['missing'][k],'Invalid length fallback')
        if r['donor'] is None:
            check(r['pred'] is None and r['wrong'] is None,'Unmatched prediction')
            continue
        donors.append(r['donor'])
        d = index[r['donor']]
        check(r['complete'] and r['windows']>=2 and d['windows']==r['windows'] and d['complete']
              and d['group_id']!=r['group_id'] and r['wrong']==d['expected'],'Invalid wrong-context reference')
        check(set(r['pred'])==set(PROBES) and all(j in range(8) for j in r['pred'].values()),'Invalid probes')
    check(sorted(donors)==sorted(r['sample_id'] for r in rows if r['donor']),'Donor multiset')


def errors(rows,k):
    sample = [r for r in rows if r['observed'][k] is not None]
    if not sample:
        return dict(n=0)
    truth = np.array([r['observed'][k]-r['null'][k] for r in sample])
    baseline = float(np.mean((truth-truth.mean())**2))
    def stats(key):
        diff = np.asarray([r[key][k] for r in sample])-truth
        return dict(mae=float(np.abs(diff).mean()),mse=float((diff**2).mean()))
    out = dict(n=len(sample), target_mean=float(truth.mean()), variance=baseline,
               missing_length=sum(r['missing'][k] for r in sample),
               nonzero=int((np.abs(truth)>1e-5).sum()),expected=stats('expected'),
               length=stats('length'),column=stats('column'),
               predicted_mean=float(np.mean([r['expected'][k] for r in sample])))
    out['single_column_r2'] = 1-out['column']['mse']/baseline if baseline>1e-14 else None
    out['near_copy_warning'] = out['single_column_r2'] is not None and out['single_column_r2']>=.999
    m = out['length']['mse']
    out['relative_mse_reduction'] = 1-out['expected']['mse']/m if m>1e-14 else None
    matched = [r for r in sample if r['donor']]
    out['matched'] = dict(n=len(matched))
    if matched:
        for key in ('expected','length','wrong'):
            diff = np.array([r[key][k]-(r['observed'][k]-r['null'][k]) for r in matched])
            out['matched'][key] = float((diff**2).mean())
    return out


def classification(rows):
    sample = [r for r in rows if r['donor']]
    out = dict(n=len(sample))
    if not sample:
        return out
    y = np.array([r['label'] for r in sample])
    pred = {a:np.array([r['pred'][a] for r in sample]) for a in PROBES}
    out['support'] = np.bincount(y,minlength=8).tolist()
    met, paired = {}, {}
    for a,p in pred.items():
        cm = np.bincount(8*y+p,minlength=64).reshape(8,8)
        f = 2*cm.diagonal()/np.maximum(cm.sum(0)+cm.sum(1),1)
        met[a] = dict(macro=float(f.mean()),f1=f.tolist(),confusion=cm.tolist(),
                      web_recon=[int(cm[1,3]),int(cm[3,1])],
                      benign_spoofing=[int(cm[0,2]),int(cm[2,0])])
    for a,p in pred.items():
        if a=='aligned':
            continue
        good, old = pred['aligned']==y,p==y
        paired[a] = dict(repairs=int((good&~old).sum()),regressions=int((old&~good).sum()),
                         net=int(good.sum()-old.sum()),wrong_switch=int((~old&~good&(p!=pred['aligned'])).sum()),
                         delta_pp=100*(met['aligned']['macro']-met[a]['macro']))
    return dict(out,metrics=met,aligned_minus=paired,all_classes_present=all(out['support']))


def summarize(rows):
    verify(rows)
    def describe(sample):
        return dict(n=len(sample),behavior={name:errors(sample,k) for k,name in enumerate(CHANNELS)},
                    probes=classification(sample))
    parts = dict(all=describe(rows),unseen_flow=describe([r for r in rows if not r['seen']]))
    for lo,hi in ((2,3),(4,7),(8,18),(19,19)):
        parts[str(lo)+'-'+str(hi)] = describe([r for r in rows if lo<=r['windows']<=hi])
    by_class = {}
    for i,label in enumerate(LABELS):
        sub = [r for r in rows if r['label']==i]
        by_class[label] = dict(n=len(sub),matched=sum(r['donor'] is not None for r in sub),
                              behavior={key:errors(sub,k) for k,key in enumerate(CHANNELS)})
    signals = {}
    for channel, values in parts['all']['behavior'].items():
        ref = values.get('matched',{})
        signals[channel] = bool(ref.get('n') and values['relative_mse_reduction'] is not None
             and values['relative_mse_reduction']>0 and ref['expected']<min(ref['length'],ref['wrong']))
    full = parts['all']['probes']
    contrasts = {a:full['aligned_minus'][a]['delta_pp']>0 for a in PROBES[1:-1]} if full['n'] else {}
    return dict(held_rows=len(rows),seen_flow=sum(r['seen'] for r in rows),subsets=parts,
                by_class=by_class,prediction_comparisons=signals,probe_comparisons=contrasts,
                automatic_training=False,formal_updates=0,validation_reads=0,test_reads=0)


def show(v):
    return 'NA' if v is None else format(v,'.7g')


def report(s):
    full = s['held']['subsets']['all']
    a = s['coverage']['all']
    lines = ['# Flow 条件下的局部行为偏差预检','',
             '仅训练集，A 拟合行为期望，B 拟合诊断探针，C 隔组评估。正式更新、验证和测试读取均为零。','',
             f"训练流 {a['n']}，完整多窗 {a['eligible']}，至少一项偏离排列期望 {a['any_deviation']}。"
             f" C 区 {full['n']}，其中 {s['held']['seen_flow']} 条 Flow82 已在 A 或 B 出现。",'',
             '|训练类别|全部|无窗|单窗|多窗可比较|至少一项偏离|','|---|---:|---:|---:|---:|---:|']
    for name,r in s['coverage']['by_class'].items():
        lines.append(('|'+name+'|{n}|{no_window}|{one}|{eligible}|{any_deviation}|').format(**r))
    lines += ['','按原图关系分别统计目标节点入度。同一关系内只有一个邻居时，归一化注意力为 1。','',
              '|关系|零邻居|单邻居|多个邻居|','|---|---:|---:|---:|']
    for key,v in s['relation_in_degrees'].items():
        lines.append(('|'+key+'|{zero}|{one}|{multiple}|').format(**v))
    lines += ['','下表按同一可置换子集比较 MSE。单列 R² 用该通道 C 区全部有资格流。','',
              '|行为|同分母|长度|错配|同流|单列 R²|','|---|---:|---:|---:|---:|---:|']
    for name,r in full['behavior'].items():
        m = r.get('matched',dict(n=0))
        lines.append('|'+name+'|'+str(m['n'])+'|'+
                     '|'.join(show(m.get(k)) for k in ('length','wrong','expected'))+'|'+show(r.get('single_column_r2'))+'|')
    for subset in ('all','unseen_flow'):
        pr = s['held']['subsets'][subset]['probes']
        lines += ['',f"## 训练内 C 区诊断 {subset}，{pr['n']} 条",'',
                  '|探针|Macro-F1 %|同流差 pp|同流修复|同流退步|','|---|---:|---:|---:|---:|']
        if pr['n'] and not pr['all_classes_present']:
            lines.append('|存在无支持类别，缺失类按零计入八类均值|—|—|—|—|')
        for arm,metrics in pr.get('metrics',{}).items():
            d = pr['aligned_minus'].get(arm)
            diff = ('%+.6f|%d|%d'%(d['delta_pp'],d['repairs'],d['regressions'])) if d else '—|—|—'
            lines.append('|%s|%.6f|%s|'%(arm,100*metrics['macro'],diff))
    signals = [k for k,v in s['held']['prediction_comparisons'].items() if v]
    probes = [k for k,v in s['held']['probe_comparisons'].items() if v]
    warnings = [k for k,v in full['behavior'].items() if v.get('near_copy_warning')]
    lines += ['', '预测误差同时低于两项参照的通道为 '+(', '.join(signals) or '无')+'。',
              '同流偏差探针 Macro-F1 高于以下对照 '+(', '.join(probes) or '无')+'。',
              '原始单列近复制预警 '+(', '.join(warnings) or '无')+'。该检查不能排除多列重构。',
              '偏离排列均值只说明顺序统计有响应。诊断探针不能替代完整 Ordered 分类实验。',
              '无窗和单窗不参加排列比较。按长度、类别、未见 Flow 的结果见 summary.json。无自动晋级。']
    return '\n'.join(lines)+'\n'
