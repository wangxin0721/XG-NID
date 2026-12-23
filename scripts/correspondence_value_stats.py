"""Y2–Y6. Recountable from the two training-internal score files."""
from itertools import combinations
import numpy as np

from dpti_replay import LABELS, check
from xgnid import correspondence_value as y
import residual_evidence_stats as xs
import within_structure_stats as vs


def stability(rows):
    a = np.asarray(rows,dtype=float)
    result = vs.contrast(a)
    result['drop_best_three'] = vs.avg(np.sort(a)[:-3])
    return result


def decomposition(labels,q,z,assignment):
    if assignment is None:
        return None
    ix,j,code = assignment
    check(np.allclose(q[ix],q[j],atol=1e-9,rtol=0),'Y2 changed receiver')
    msg = z-q
    wrong = q[ix]+msg[j]
    target = np.eye(8)[labels[ix]]
    sse = lambda pred: np.square(pred-target).sum(-1)
    correct = lambda pred: (pred.argmax(-1)==labels[ix]).astype(int)

    def split(metric,sign,as_count):
        ref,true,shuffle = [metric(p) for p in (q[ix],z[ix],wrong)]
        a,b,v = sign*(true-ref),sign*(shuffle-ref),sign*(true-shuffle)
        check(np.allclose(a,b+v,atol=1e-9,rtol=0),'Y2 per-row identity')
        unit = np.bincount(code,v.mean(0))/np.bincount(code)
        reduce = np.sum if as_count else np.mean
        return dict(real_vs_receiver=float(reduce(a)),wrong_vs_receiver=float(reduce(b,axis=1).mean()),
                    real_vs_wrong=float(reduce(v,axis=1).mean()),
                    wrong_by_draw=reduce(b,axis=1).tolist(),gap_by_draw=reduce(v,axis=1).tolist(),
                    rate_per_structure=stability(unit))
    res = dict(n=len(ix),sse=split(sse,-1,False),net_correct=split(correct,1,True))
    old = xs.pairing(labels,q,msg,assignment)
    check(np.allclose(res['sse']['gap_by_draw'],old['by_draw'],atol=1e-9,rtol=0),
          'Y2 differs from X5')
    return res


def recount_swap(rows,labels,active,name,z,history=None):
    support,assignment = xs.exchange(rows,name,labels,active)
    models = {f:decomposition(labels,z[:,h,0],z[:,h,1],assignment)
              for h,f in enumerate(y.FAMILIES)}
    if name=='payload' and history is not None:
        for arm in ('W_base','W_pair'):
            # The same X linear receiver anchors both W readouts. Their raw score gaps are descriptive.
            models[arm] = decomposition(labels,z[:,0,0],history[arm],assignment)
    return dict(support=support,models=models)


def decisions(labels,windows,scores):
    out = {}
    for k,family in enumerate(y.FAMILIES):
        moves,repairs = {},{}
        for j,path in enumerate(y.PATHS):
            a,b = scores[:,k,j].argmax(2).T
            repairs[path] = set(np.flatnonzero((a!=labels)&(b==labels)))
            masks = {'all':np.ones(len(labels),bool),'Recon_zero':(labels==3)&(windows==0),
                     'Recon_single':(labels==3)&(windows==1)}
            moves[path] = {}
            for tag,mask in masks.items():
                hit = int(((a!=labels)&(b==labels)&mask).sum())
                hurt = int(((a==labels)&(b!=labels)&mask).sum())
                moves[path][tag] = dict(n=int(mask.sum()),fix=hit,harm=hurt,net=hit-hurt,
                    receiver_to_double=np.bincount(8*a[mask]+b[mask],minlength=64).reshape(8,8).tolist())
        overlaps = {'+'.join(c):len(set.intersection(*(repairs[k] for k in c)))
                    for n in (2,3) for c in combinations(y.PATHS,n)}
        out[family] = dict(moves=moves,repair_intersections=overlaps)
    return out


def auc(value,score,weight):
    """One structure. Sorted negative prefix weights avoid quadratic tables."""
    pos,neg = value>y.EPS,value < -y.EPS
    if not pos.any() or not neg.any():
        return None
    order = np.argsort(score[neg],axis=0,kind='stable')
    negatives = np.take_along_axis(score[neg],order,axis=0)
    mass = np.cumsum(weight[neg][order],axis=0)
    mass = np.vstack((np.zeros(score.shape[1]),mass/mass[-1]))
    wp = weight[pos]/weight[pos].sum()
    def one(a,w,t):
        lo = np.searchsorted(a,t-y.EPS,side='left')
        hi = np.searchsorted(a,t+y.EPS,side='right')
        return wp@((w[lo]+w[hi])/2)
    return np.array([one(a,w,t) for a,w,t in zip(negatives.T,mass.T,score[pos].T)])


def panel_metric(groups,labels,target,predict,extra):
    """No cross-structure pairs. Within-class comparisons are averaged within each layer first."""
    contrasts,ordinary,same,errors,nrows = [],[],[],[],[]
    signs = np.zeros(3,dtype=int)
    skipped = 0
    for g in groups:
        a = target[g]
        signs += [int((a>y.EPS).sum()),int((a < -y.EPS).sum()),int((abs(a)<=y.EPS).sum())]
        p = predict[g]
        if not np.isfinite(p).all():
            check(np.isnan(p[:,0]).all(),'Partial forecast coverage inside structure')
            skipped += 1
            continue
        label = labels[g]
        w = y.weights(label)
        e = p-a[:,None]
        errors.append(w@((e-w@e)**2))
        t = auc(a,p,w)
        if t is None:
            continue
        contrasts.append(t)
        nrows.append(len(g))
        ordinary.append(auc(a,p,np.ones(len(g))))
        parts = []
        for k in np.unique(label):
            sub = label==k
            s = auc(a[sub],p[sub],np.ones(int(sub.sum())))
            if s is not None:
                parts.append(s)
        if parts:
            same.append(np.mean(parts,axis=0))

    names = list(y.HEADS)+['Null','Receiver','Energy']+extra
    def merged(vals):
        v = np.asarray(vals).reshape(-1,predict.shape[1])
        return np.column_stack((v[:,:4],v[:,4:4+y.DRAWS].mean(1),v[:,4+y.DRAWS:]))
    def averages(vals):
        return {k:vs.avg(a) for k,a in zip(names,merged(vals).T)}
    matrix = merged(contrasts)
    delta = {k:stability(matrix[:,0]-matrix[:,h]) for h,k in enumerate(names) if h}
    delta['Chance'] = stability(matrix[:,0]-.5)
    return dict(signs=signs.tolist(),missing_fit=skipped,two_sign_cells=len(contrasts),
        two_sign_rows=sum(nrows),weighted=averages(contrasts),unweighted=averages(ordinary),
        unweighted_by_rows=dict(zip(names,np.average(merged(ordinary),axis=0,weights=nrows).tolist()))
                           if nrows else None,
        same_class=averages(same),same_class_cells=len(same),centered_mse=averages(errors),
        mse_cells=len(errors),delta=delta)


def signs(a):
    return dict(n=len(a),mean=vs.avg(a),positive=int((a>y.EPS).sum()),
                negative=int((a < -y.EPS).sum()),tie=int((abs(a)<=y.EPS).sum()))


def evaluate(rows,labels,q,z,name,forecast,masks,legacy):
    extra = ['V_E'] if name=='payload' else []
    fixed = [q.max(1),-np.square(z-q).sum(1)]
    if extra:
        fixed.append(legacy['V'])
    result = {}
    for tag,use in masks.items():
        vals,number,mixed,count = y.values(rows,name,q,z,use)
        ix = number>0
        count['all_legal'] = {k:signs(vals[ix,j]) for j,k in enumerate(('a','v','b','t'))}
        count['partner_min_max'] = [int(number[ix].min()),int(number[ix].max())] if ix.any() else None
        for isolated in (False,True) if tag in ('all','template') else (False,):
            pred = np.column_stack([forecast[:,int(isolated)]]+fixed)
            key = ('purged_'+tag) if isolated else tag
            result[key] = dict(support=count)
            for t,j in [('t',3),('v',1)]:
                result[key][t] = panel_metric(mixed,labels,vals[:,j],pred,extra)
    return result


def gate(swap,family,panels):
    """None denotes insufficient support. No positive decision with any missing condition."""
    def above(*values):
        if any(v is None for v in values):
            return None
        return bool(min(values)>y.EPS)
    def both(values):
        return False if False in values else None if None in values else True
    out = dict(correspondence=None)
    if swap['support']['mixed_effective']>=2:
        d = swap['models'][family]['sse']
        g = d['rate_per_structure']
        out['correspondence'] = above(d['real_vs_wrong'],g['mean'],g['min_delete'])
    for tag in ('t','v'):
        m = panels['all'][tag]
        a = m['delta']['Chance']
        learn = above(a['mean'],a['ci'][0] if a['ci'] else None,a['drop_best_three'],
                      m['delta']['Null']['mean'])
        control = {'same_class':above(m['same_class']['Y']-.5) if m['same_class_cells']>=2 else None}
        for key in ('strict','template','purged_all','purged_template'):
            metric = panels[key][tag]
            control[key] = above(metric['weighted']['Y']-.5) if metric['two_sign_cells']>=2 else None
        independent = {k:above(m['delta'][k]['mean'],m['delta'][k]['drop_best_three'])
                       for k in ('M','Raw')}
        out[tag] = dict(main=learn,controls=control,method=independent)
    out['learnable'] = both([out[i]['main'] for i in ('t','v')])
    out['shortcut_checks'] = both([v for t in ('t','v') for v in out[t]['controls'].values()])
    out['independent'] = both([v for t in ('t','v') for v in out[t]['method'].values()])
    out['eligible'] = all(out[k] is True for k in (
        'correspondence','learnable','shortcut_checks','independent'))
    return out


def summarize(b,c,design,trace):
    labels = np.array([r['label'] for r in c])
    win = np.array([r['windows'] for r in c])
    obs = np.array([bool(r['filled']) for r in c])
    strict = np.array([r['strict'] for r in c])
    novel = np.array([r['novel'] for r in c])
    check(not (strict&~obs).any() and not (novel&~strict).any(),'Template membership')
    masks = dict(all=np.ones(len(c),bool),zero=win==0,single=win==1,multi=win>1,
                 no_9_19=~np.isin(win,[9,19]),empty=~obs,observed=obs,strict=strict,template=novel)
    legacy = {k:np.array([r['legacy'][k] for r in c]) for k in ('V','W_base','W_pair')}
    check(legacy['V'].shape==(len(c),) and all(legacy[k].shape==(len(c),8) for k in ('W_base','W_pair'))
          and all(np.isfinite(a).all() for a in legacy.values()),'History input')
    def array(rows):
        z = np.array([r['scores'] for r in rows])
        missing = np.array([not r['filled'] for r in rows])
        check(z.shape==(len(rows),2,3,2,8) and np.isfinite(z).all() and
              (z[missing,:,0,0]==z[missing,:,0,1]).all(),'Y scores or bypass')
        return z
    fit,held = array(b),array(c)
    out = dict(class_order=LABELS,design=design,extremes=trace,decisions=decisions(labels,win,held),
               paths={},automatic_training=False,sign_order=['positive','negative','tie'])
    export = [dict(i=i,scores={}) for i in range(len(c))]
    for j,name in enumerate(y.PATHS):
        active = obs if name=='payload' else masks['all']
        swap = recount_swap(c,labels,active,name,held[:,:,j],legacy)
        keys = [{k:r[k] for k in y.PATHS[name][2]} for r in c]
        bkeys = {y.key(r,name) for r in b if name!='payload' or r['filled']}
        ckeys = [y.key(keys[i],name) for i in np.flatnonzero(active)]
        path = dict(swap=swap,models={},overlap=dict(B=len(bkeys),C=len(set(ckeys)),
                    shared=len(bkeys.intersection(ckeys)),C_seen=sum(k in bkeys for k in ckeys)))
        for h,f in enumerate(y.FAMILIES):
            q,z = held[:,h,j,0],held[:,h,j,1]
            pred,meta = y.forecasts(b,keys,fit[:,h,j,0],fit[:,h,j,1],q,z,name)
            panels = evaluate(c,labels,q,z,name,pred,{k:v&active for k,v in masks.items()},legacy)
            path['models'][f] = dict(fit=meta,panels=panels,gate=gate(swap,f,panels))
            for i in np.flatnonzero(active):
                export[i]['scores'][name+'_'+f] = [
                    a[:4].tolist() if np.isfinite(a).all() else None for a in pred[i]]
        path['consider_ablation'] = all(r['gate']['eligible'] for r in path['models'].values())
        out['paths'][name] = path
    return out,export


def report(s):
    def fmt(v):
        return '—' if v is None else f'{v:+.6g}'
    def yes(flag):
        return '未辨识' if flag is None else ('通过' if flag else '未通过')
    parts = ['# Y0–Y6 真实消息与错配消息的判别价值',
             '', '训练集内部预检。C 为多轮探索使用的训练内留出。零正式更新，零验证及测试读取。',
             '', '## Y1 固定系数下的极端 Recon',
             '', '|预测族|C 行|首列|B 非零数|标准化残差|原损失|去首列|去标志位|两条占总损害|',
             '|---|---|---|---|---|---|---|---|---|']
    for f,h in s['extremes'].items():
        for r in h['cases']:
            a = r['top'][0]
            parts.append('|'+ '|'.join(map(str,[f,r['i'],a['name'],a['b_nonzero'],
                fmt(a['normalized_residual']),fmt(r['full']['sse']),fmt(a['without']['sse']),
                fmt(r['no_flags']['sse']),fmt(h['sensitivity']['harm_share'])]))+'|')
    parts += ['', '两条保留。列分解解释固定读出的放大过程，不能断定原始抓包错误。',
              '', '## Y2 盲置换的平方误差减少与净正确变化',
              '', '|路径|预测族|交换数|混合层|真对接收|错对接收|真对错|等层|删一层最小|真对错净正确|',
              '|---|---|---|---|---|---|---|---|---|---|']
    for name,p in s['paths'].items():
        for f,d in p['swap']['models'].items():
            if d is None:
                parts.append(f'|{name}|{f}|0|0|—|—|—|—|—|—|')
                continue
            a = d['sse']
            unit = a['rate_per_structure']
            parts.append('|'+ '|'.join(map(str,[name,f,d['n'],p['swap']['support']['mixed_effective'],
                fmt(a['real_vs_receiver']),fmt(a['wrong_vs_receiver']),fmt(a['real_vs_wrong']),
                fmt(unit['mean']),fmt(unit['min_delete']),fmt(d['net_correct']['real_vs_wrong'])]))+'|')
    parts += ['', 'W 两项使用同一 X 线性接收端作参照。错配保留的收益可以含先验和校准。',
              '', '## Y3–Y5 同结构内的单流排序',
              '', 'v 衡量真实消息相对所有合法错配的优势。t 再扣除伙伴类别比例参照。层内按类别配平，层间等权。空项表示缺乏支持。',
              '', '|路径|族|目标|两符号层|Y|M|Raw|Total|Null|同类|严格|模板|隔离|隔离模板|',
              '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for name,p in s['paths'].items():
        for f,row in p['models'].items():
            for tag in ('t','v'):
                g = row['panels']
                a = g['all'][tag]
                cells = [fmt(a['weighted'][k]) for k in (*y.HEADS,'Null')]+[fmt(a['same_class']['Y'])]
                cells += [fmt(g[k][tag]['weighted']['Y']) for k in
                          ('strict','template','purged_all','purged_template')]
                parts.append(f"|{name}|{f}|{tag}|{a['two_sign_cells']}|"+'|'.join(cells)+'|')
    parts += ['', '## Y6 事前判读', '', '|路径|预测族|对应收益|可学习|捷径检查|独立方法价值|两族均支持进入消融|',
              '|---|---|---|---|---|---|---|']
    for name,p in s['paths'].items():
        for f,r in p['models'].items():
            parts.append('|'+ '|'.join([name,f]+[yes(r['gate'][k]) for k in
                ('correspondence','learnable','shortcut_checks','independent')]+[yes(p['consider_ablation'])])+'|')
    parts += ['', '详见 summary.json 的方向分层、删组、重采样和固定系数诊断。结构隔离只适用于价值读出。'
              '模板仅指登记的高四位模板。结果不能证明正式分类收益或独立泛化，不自动启动训练。']
    return '\n'.join(parts)+'\n'
