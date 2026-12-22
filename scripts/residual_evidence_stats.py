"""Recount X solely from training-internal exports. No tensor fits here."""
from collections import defaultdict

import numpy as np

from dpti_replay import LABELS, check
from evidence_availability_stats import moves
from xgnid import residual_evidence as x

DRAWS, BOOT = 32, 1000
POSITIVES = ('half_a','half_b','no_9_19','strict','template')


def overlap(values):
    n = len(values)
    check(values.shape==(n,sum(3+len(src) for _,src in x.BLOCKS)) and
          np.isfinite(values).all() and (values>=0).all(), 'Bad overlap rows')
    result = {}
    offset = 0
    for name,sources in x.BLOCKS:
        size = 3+len(sources)
        z = values[:,offset:offset+size]
        valid,skip,den,*errors = z.sum(0).tolist()
        check(np.array_equal(z[:,:2],np.floor(z[:,:2])), 'Fractional count')
        score = {k:1-e/den if den>x.EPS else None for k,e in zip(sources,errors)}
        delta = {k+'-'+j:score[k]-score[j] if den>x.EPS else None
                 for k,j in zip(sources[1:3],sources[:2])}
        result[name] = dict(n=n,rows=int((z[:,0]>0).sum()),included=int(valid),excluded=int(skip),
                            denominator=den,sse=dict(zip(sources,errors)),r2=score,increment=delta)
        offset += size
    return result


def strata(rows, fields, key, y, active):
    cells = defaultdict(list)
    for i in np.where(active)[0]:
        cells[tuple(rows[i][f] for f in fields)].append(i)
    varying, mixed = [], []
    for ix in cells.values():
        if len({rows[i][key] for i in ix})>1:
            varying.append(ix)
            if len(set(y[ix]))>1:
                mixed.append(ix)
    return dict(keys=list(fields),n=int(active.sum()),cells=len(cells),varying=len(varying),
                varying_rows=sum(map(len,varying)),mixed_varying=len(mixed),
                mixed_varying_rows=sum(map(len,mixed)))


def exchange(rows, name, y, active):
    _,_,fields,key = x.PATHS[name]
    # Never use labels or predicted classes in donor selection.
    ids,ok = moves(rows,'X5-'+name,fields,active,DRAWS)
    sender = np.array([r[key] for r in rows])
    group = np.array([r['group_id'] for r in rows])
    pools = defaultdict(list)
    for j in np.where(ok)[0]:
        pools[tuple(rows[j][f] for f in fields)].append(j)
    use, codes, mixed = [], [], 0
    for ix in pools.values():
        if len(set(sender[ix]))<2:
            continue
        mixed += int(len(set(y[ix]))>1)
        codes.extend([len(use)]*len(ix))
        use.append(ix)
    audit = strata(rows,fields,key,y,active)
    audit.update(rotatable=int(ok.sum()),effective=len(use),mixed_effective=mixed,
                 matched=len(codes),changed=None)
    if not use:
        return audit,None
    flat = np.concatenate(use)
    donor = ids[:,flat]
    check((group[flat]!=group[donor]).all() and
          (np.sort(donor,axis=1)==np.sort(flat)).all(), 'X cross-group exchange')
    for f in fields:
        v = np.array([r[f] for r in rows])
        check((v[flat]==v[donor]).all(),'X changed receiver')
    audit['changed'] = (sender[flat]!=sender[donor]).mean(axis=1).tolist()
    return audit,(flat,donor,np.asarray(codes))


def pairing(y, base, msg, assignment):
    if assignment is None:
        return None
    ix,j,code = assignment
    # Matched gain over the wrong correspondence = loss(wrong) - loss(true).
    e = np.eye(8)[y[ix]]-base[ix]
    actual = np.square(e-msg[ix]).sum(1)
    swapped = np.square(e[None]-msg[j]).sum(2)
    diff = swapped-actual[None]
    per = np.bincount(code,diff.mean(0))/np.bincount(code)
    return dict(n=len(ix),actual=float(actual.mean()),swapped=float(swapped.mean()),
                by_draw=diff.mean(1).tolist(),gain=float(diff.mean()),equal_cell=float(per.mean()),
                min_delete=float((per.sum()-per.max())/(len(per)-1)) if len(per)>1 else None)


def cluster(values, groups):
    """Paired row mean with groups resampled as indivisible units."""
    _,g = np.unique(groups,return_inverse=True)
    g = g.ravel()
    sums = np.bincount(g,values)
    counts = np.bincount(g)
    m = len(sums)
    res = dict(groups=m,mean=float(values.mean()),group_mean=float((sums/counts).mean()),
               ci=None,without_three=None)
    if m>3:
        drop = np.argsort(-sums,kind='stable')[:3]
        res['without_three'] = float((sums.sum()-sums[drop].sum())/(len(values)-counts[drop].sum()))
    if m>=2:
        rng = np.random.Generator(np.random.PCG64(42))
        means = []
        for first in range(0,BOOT,25):
            picks = rng.integers(0,m,(min(25,BOOT-first),m))
            means.extend((sums[picks].sum(1)/counts[picks].sum(1)).tolist())
        res['ci'] = np.quantile(means,[.025,.975]).tolist()
    return res


def masks(rows, y, obs, windows, active):
    strict = obs & np.array([not (any(r['seen']) or r['shared_hist'] or r['shared_prefix'])
                             for r in rows])
    left = np.array([x.u.bucket(r['group_id'])<2 for r in rows])
    return dict(all=np.ones(len(y),bool),active=active,zero=active&(windows==0),
                single=active&(windows==1),multi=active&(windows>1),empty=~obs,
                no_9_19=active&~np.isin(windows,[9,19]),strict=active&strict,
                template=active&strict&np.array([not r['template_seen'] for r in rows]),
                WR=active&np.isin(y,[1,3]),BS=active&np.isin(y,[0,2]),
                half_a=active&left,half_b=active&~left)


def metrics(y, pred, ref, losses):
    cm = np.bincount(8*y+pred,minlength=64).reshape(8,8)
    hits = np.diag(cm)
    counts = cm.sum(1)
    denom = cm.sum(0)+counts
    f1 = [200*int(hits[k])/int(denom[k]) if counts[k] else None for k in range(8)]
    macro = sum(f1)/8 if counts.min() else None
    repair = int(((ref!=y)&(pred==y)).sum())
    harm = int(((ref==y)&(pred!=y)).sum())
    return dict(mse=float(losses.mean()),correct=int(hits.sum()),repairs=repair,regressions=harm,
                wrong_switch=int(((ref!=y)&(pred!=y)&(pred!=ref)).sum()),net=repair-harm,
                confusion=cm.tolist(),f1_pct=f1,macro_pct=macro)


def scores(y, groups, z, selections, assignment):
    check(z.shape==(len(y),len(x.ARMS),8) and np.isfinite(z).all(), 'X invalid logits')
    a = selections['active']
    check((z[~a]==z[~a,:1]).all(), 'X missing payload drift')
    base = z[:,0]
    msg = z[:,x.ARMS.index('double')]-base
    error = np.eye(8)[y]-base
    alignment = 2*(error*msg).sum(1)
    cost = np.square(msg).sum(1)
    loss = np.square(np.eye(8)[y,None,:]-z).sum(2)
    benefit = loss[:,0]-loss[:,x.ARMS.index('double')]
    check(np.allclose(benefit,alignment-cost,rtol=1e-9,atol=1e-9),'X gain identity')
    pred = z.argmax(2)
    panels = {}
    for k,ix in selections.items():
        if not ix.any():
            panels[k] = None
            continue
        parts = {arm:metrics(y[ix],pred[ix,j],pred[ix,0],loss[ix,j])
                 for j,arm in enumerate(x.ARMS)}
        double = parts['double']
        better = {arm:v['mse']-double['mse'] for arm,v in parts.items() if arm!='double'}
        macro = double['macro_pct']
        panels[k] = dict(n=int(ix.sum()),groups=len(set(groups[ix])),
                         counts=np.bincount(y[ix],minlength=8).tolist(),arms=parts,
                         gain_vs=better,alignment=float(alignment[ix].mean()),cost=float(cost[ix].mean()),
                         macro_pp=None if macro is None else macro-parts['receiver']['macro_pct'])
    return dict(scopes=panels,matched=pairing(y,base,msg,assignment),
                paired=cluster(benefit[a],groups[a]) if a.any() else None)


def evidence(panel, support):
    a = panel['scopes']['active']
    group,swap = panel['paired'],panel['matched']
    all_rows = panel['scopes']['all']
    def above(values):
        if any(v is None for v in values):
            return None
        return bool(min(values)>x.EPS)
    gain = None
    if a is not None and group['ci'] is not None:
        gain = above([a['gain_vs'][k] for k in ('receiver','expected','extra')]+
                     [group['ci'][0],group['group_mean'],group['without_three']])
    real = None
    if swap is not None and support['mixed_effective']>=2:
        real = above([swap[k] for k in ('gain','equal_cell','min_delete')])
    value = None
    if a is not None:
        controls = [a['gain_vs'][k] for k in ('label','raw')]
        extra = [panel['scopes'][k] for k in POSITIVES]
        value = above(controls+[p['gain_vs']['receiver'] if p else None for p in extra])
    return dict(direction=gain,correspondence=real,method=value,
                joint_gain=None if a is None else a['arms']['receiver']['mse']-a['arms']['joint']['mse'],
                classification=above([all_rows['macro_pp'],all_rows['arms']['double']['net']]))


def summarize(b,c,design):
    y = np.asarray([r['label'] for r in c])
    windows = np.asarray([r['windows'] for r in c])
    groups = np.asarray([r['group_id'] for r in c])
    obs = np.array([bool(r['filled']) for r in c])
    manifest = dict(n=len(y),windows=np.bincount(windows,minlength=20).tolist(),
                    classes=np.bincount(y,minlength=8).tolist(),
                    availability_by_class=np.bincount(
                        4*y+np.array([int(r['present'][0])+2*int(r['present'][1]) for r in c]),
                        minlength=32).reshape(8,4).tolist(),
                    x_given_layout=strata(c,('d','y'),'x',y,np.ones(len(y),bool)))
    result = dict(class_order=LABELS,design=design,support=manifest,overlap={},paths={},
                  automatic_training=False)
    arrays = {}
    for family in x.FAMILIES:
        result['overlap'][family] = {tag:overlap(np.array([r['errors'][family] for r in rows]))
                                     for tag,rows in [('B_oof',b),('C',c)]}
        arrays[family] = np.asarray([r['scores'][family] for r in c])
        check(arrays[family].shape==(len(y),len(x.PATHS),len(x.ARMS),8),'Bad X score shape')
    for i,name in enumerate(x.PATHS):
        active = obs if name=='payload' else np.ones(len(y),bool)
        support,assignment = exchange(c,name,y,active)
        selections = masks(c,y,obs,windows,active)
        item = dict(support=support,models={})
        for family in x.FAMILIES:
            p = scores(y,groups,arrays[family][:,i],selections,assignment)
            p['evidence'] = evidence(p,support)
            item['models'][family] = p
        def combine(k):
            values = [p['evidence'][k] for p in item['models'].values()]
            return False if False in values else None if None in values else True
        flags = {k:combine(k) for k in ('direction','correspondence','method','classification')}
        item['decision'] = dict(**flags,consider_ablation=all(flags[k] is True for k in
                                                          ('direction','correspondence','method')))
        result['paths'][name] = item
    return result


def report(s):
    def fmt(t):
        if t is None:
            return '—'
        if isinstance(t,bool):
            return '支持' if t else '未过'
        if isinstance(t,float):
            return f'{t:.7g}'
        if isinstance(t,list):
            return ' / '.join(map(fmt,t))
        return str(t)
    lines = ['# X0–X6 · 同源 Flow 与 Packet 的双残差互补监督',
             '', 'X0 已核验 W 的训练归档、数据重建及分组隔离。B 组外拟合，C 是多次探索的训练内部留出。'
             '只有闭式探针。正式训练更新、正式预测变更、验证和测试读取均为 0。',
             '', '## X1 证据可用性和可替换范围',
             '', '可换层要求固定接收侧全部输入、发送块有变化且能跨组完整置换。混合层还要求有不同标签。']
    def heading(t):
        lines.extend(['',t,'|'+'---|'*t.count('|',1)])
    def row(*a):
        lines.append('|'+'|'.join(map(fmt,a))+'|')
    heading('|类别|无内容|仅方向 0|仅方向 1|双向|')
    for name,counts in zip(LABELS,s['support']['availability_by_class']):
        row(name,*counts)
    q = s['support']['x_given_layout']
    lines.extend(['',f"同布局的 {q['cells']} 层中，额外 Flow 统计有变化的为 {q['varying']} 层。"])
    heading('|发送块|有效行|接收层|有变化|可换层|混合可换层|可换行|')
    for k,d in s['paths'].items():
        r = d['support']
        row(k,*[r[f] for f in ('n','cells','varying','effective','mixed_effective','matched')])
    lines.extend(['','## X2–X3 跨路预测','',
                  '下表为样本外 R²，允许负数。D 表示结构，DL 加长度，DF 加额外 Flow。'
                  '重构失败也可能源自噪声或探针能力限制。'])
    heading('|探针|样本|目标|来源及 R²|有效／排除坐标|')
    for family,parts in s['overlap'].items():
        for part,scores_by_block in parts.items():
            for block,r in scores_by_block.items():
                row(family,part,block,'，'.join(k+' '+fmt(v) for k,v in r['r2'].items()),
                    [r['included'],r['excluded']])
    lines.extend(['','## X4 误差与判决','',
                  'payload 是 P 补 L+X，flow 是 X 补 L+P，layout 是 Y 补 D+X。'
                  '前两项控住了长度。风险用八维分数平方误差，差值为对照减双残差，正值有利于双残差。'])
    heading('|发送块|探针|有效行|方向项|规模代价|相对接收侧|相对原始消息|相对可预测项|相对标签监督|相对同宽非线性|相对拼接|')
    for k,d in s['paths'].items():
        for family,p in d['models'].items():
            t = p['scopes']['active']
            if t:
                row(k,family,t['n'],t['alignment'],t['cost'],
                    *[t['gain_vs'][a] for a in x.ARMS if a!='double'])
    heading('|发送块|探针|全体 C 接收 F1 %|双残差 F1 %|差值 pp|修复／退步／错到错|净正确|')
    for k,d in s['paths'].items():
        for family,p in d['models'].items():
            t = p['scopes']['all']
            m = t['arms']['double']
            row(k,family,t['arms']['receiver']['macro_pct'],m['macro_pct'],t['macro_pp'],
                [m['repairs'],m['regressions'],m['wrong_switch']],m['net'])
    lines.extend(['','## X5 组间与真实对应核查','',
                  '区间以来源组为单位重抽，为探索性描述。错配只在可完整交换且发送证据有变化的层内计入。'])
    heading('|发送块|探针|有效行收益区间|去最有利三组|去 9/19|去模板|真实优于错配|层等权|删一层最小|')
    for k,d in s['paths'].items():
        for family,p in d['models'].items():
            m = p['matched'] or {}
            g = p['paired'] or {}
            row(k,family,g.get('ci'),g.get('without_three'),
                *[p['scopes'][scope]['gain_vs']['receiver'] if p['scopes'][scope] else None
                  for scope in ('no_9_19','template')],
                m.get('gain'),m.get('equal_cell'),m.get('min_delete'))
    lines.extend(['','## X6 判读','',
                  '两种预测族都通过才记为支持。横线表示缺少可辨识支持或分母。'
                  '方法列检验同等消息通路下的双残差优势和分层稳健性，八分类列另检验净正确与宏 F1。'])
    heading('|发送块|方向|真实对应|方法|八分类|建议模型消融|')
    for k,d in s['paths'].items():
        a = d['decision']
        row(k,a['direction'],a['correspondence'],a['method'],a['classification'],
            '仅建议' if a['consider_ablation'] else '暂缓')
    lines.extend(['','逐类 F1、混淆、分层与分组计数详见 summary.json。'
                  '本结果限定于可追踪的输入块和给定预测族。不能据此认定隐表示独立、因果互补或 Ordered 提分。'
                  '未启动后续实验。'])
    return '\n'.join(lines)+'\n'
