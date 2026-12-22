"""U1-U6 paired diagnostics, replayable from the held TRAIN export. Never open graphs."""
from collections import defaultdict

import numpy as np
import torch

from dpti_replay import LABELS, check
from flow_first_edge_stats import metrics
from flow_mean_stats import pair
import short_payload_stats as t
from xgnid import evidence_availability as u

BOOT = 1000
PAIRS = {'packet':['J','DF'], 'layout':['DFL','DF'], 'payload':['J','DFL'], 'flow':['J','DLP'],
         'flags':['J','NF'], 'guard':['Guard','J'], 'mod':['Mod','Guard']}
BLOCKS = {'payload':['d','x','y'], 'flow':['d','y','p'], 'layout':['d','x','p']}
CHANGED = {'payload':'p','flow':'x','layout':'y'}
CELLS = ('zero','single','multi')
STATES = ('empty','one_direction','both')
GRID = tuple(a+'_'+d for a in CELLS for d in STATES)
EPS = 1e-12


def coverage(y, windows, present, folds):
    y = np.asarray(y)
    code = (np.minimum(windows,2)*3 + present.sum(1))*8+y
    return {name:np.bincount(code[take],minlength=72).reshape(3,3,8).tolist()
            for name,take in [('A',folds<3),('B',folds==3),('C',folds==4)]}


def moves(rows, tag, fields, use, repeat):
    """Identity fillers are always accompanied by a separate exclusion mask."""
    check(len(rows)==len(use) and 0<repeat<=t.DRAWS, 'Population or repeat count')
    pools = defaultdict(list)
    for i in np.flatnonzero(use):
        pools[tuple(rows[i][k] for k in fields)].append(i)
    donors = np.tile(np.arange(len(rows)), (repeat,1))
    ok = np.zeros(len(rows),bool)
    for key,ix in pools.items():
        if len(ix)<2:
            continue
        assigned = t.rotate([rows[i] for i in ix],tag,key)
        if assigned is not None:
            ok[ix] = True
            donors[:,ix] = np.asarray(ix)[assigned[:repeat]]
    return donors,ok


def strata(rows, indices, fields, block):
    counts = defaultdict(list)
    for i in indices:
        counts[tuple(rows[i][k] for k in fields)].append(i)
    mixed, varied, effective, support = 0,0,0,0
    for ix in counts.values():
        a = len({rows[i]['label'] for i in ix})>1
        b = len({rows[i][block] for i in ix})>1
        mixed += int(a)
        varied += int(b)
        if a and b:
            effective += 1
            support += len(ix)
    return dict(units=len(counts), mixed=mixed, varying=varied, effective=effective, effective_rows=support)


def validate(rows,design):
    check(len(rows)==len({r['sample_id'] for r in rows})>0,'Missing or duplicate training C rows')
    codes = defaultdict(dict)
    y = np.asarray([r['label'] for r in rows],dtype=np.int64)
    n = np.asarray([r['windows'] for r in rows])
    seen = np.asarray([r['present'] for r in rows])
    check(seen.shape==(len(rows),2) and seen.dtype==bool and
          coverage(y,n,seen,np.full_like(n,4))['C']==design['coverage']['C'], 'Availability coverage drift')
    for r in rows:
        check(u.b.fold(r['group_id'])==4 and r['windows'] in range(20) and r['label'] in range(8)
              and 0<=r['filled']<=r['windows']+1 and (r['filled']>0)==any(r['present'])
              and sum(r['present'])<=r['filled'] and r['file'] in (0,1)
              and set(r['forecasts'])==set(u.TARGETS) and set(r['scores'])==set(u.ARMS)
              and all(type(r[k]) is int and r[k]>=0 for k in ('slot','d','x','y','p')),
              'Invalid C row')
        for key,value in [('slot', r['windows']),('d',(r['slot'],r['filled'],r['present'])),
                          ('p',r['present'])]:
            check(codes[key].setdefault(r[key],value)==value, 'Inconsistent evidence block')
        if not r['active']:
            check(r['signal']==0., 'Unsupported signal')
        if not r['filled']:
            check(not r['active'] and r['scores']['Mod']==r['scores']['Guard']==r['scores']['DFL'],
                  'Missing-payload side effect')
        else:
            check(r['scores']['Guard']==r['scores']['J'], 'Observed guard drift')
    sizes = design['permutations']
    check(len(sizes['refit_ranks'])==u.REPEATS and
          design['specs']['Mod']['width']==design['specs']['J']['width']+33,'Refit width drift')
    return y,n,seen.sum(1)


def intervals(groups, net, gain):
    """Bootstrap independent receiver groups, treating fitted models and donors as fixed."""
    code = np.unique(groups,return_inverse=True)[1].reshape(-1)
    size = np.bincount(code)
    if len(size)<2:
        return None
    gains = np.bincount(code,weights=gain)
    wins = np.bincount(code,weights=net)
    gen = np.random.Generator(np.random.PCG64(42))
    sample = []
    for start in range(0,BOOT,32):
        ix = gen.integers(len(size),size=(min(BOOT-start,32),len(size)))
        sample.extend(zip(wins[ix].sum(1),gains[ix].sum(1)/size[ix].sum(1)))
    ci = np.quantile(sample,[.025,.975],axis=0)
    return dict(groups=len(size),net=ci[:,0].tolist(),loss_gain=ci[:,1].tolist())


def slices(rows,n,d,y):
    active = d>0
    focus = np.isin(y,[0,2])
    data = dict(all=n>=0, observed=active, empty=~active, single=n==1,
                single_observed=(n==1)&active, single_BS=(n==1)&focus,
                single_BS_observed=(n==1)&active&focus, WR=np.isin(y,[1,3]),
                no_9_19=~np.isin(n,[9,19]))
    for a,part in enumerate(CELLS):
        for k,state in enumerate(STATES):
            data[part+'_'+state] = (np.minimum(n,2)==a) & (d==k)
    for name in ('strict','template','file0','file1'):
        # Empty rows are retained for historical source controls only.
        data[name] = np.array([v['file']==int(name[-1]) if name.startswith('file')
                               else t.include(v,name) for v in rows])
    return data


def arrays(rows,y):
    scores = {k:np.asarray([r['scores'][k] for r in rows],float) for k in u.ARMS}
    check(all(x.shape==(len(y),8) and np.isfinite(x).all() for x in scores.values()),'Nonfinite scores')
    pred = {k:z.argmax(1) for k,z in scores.items()}
    risk = {k:((z-np.eye(8)[y])**2).sum(1) for k,z in scores.items()}
    return scores,pred,risk


def table(take,y,groups,pred,risk,bootstrap):
    labels = y[take]
    if not len(labels):
        return dict(n=0,metrics=None,paired=None)
    cms,delta = {},{}
    for name,p in pred.items():
        cm = np.bincount(labels*8+p[take],minlength=64).reshape(8,8)
        cms[name] = dict(**metrics(cm),loss=float(risk[name][take].mean()),
                         benign_spoofing_to_recon=cm[[0,2],3].tolist())
    for name,(a,b) in PAIRS.items():
        new,old = pred[a][take],pred[b][take]
        gain = (risk[b]-risk[a])[take]
        net = (new==labels).astype(float)-(old==labels)
        delta[name] = dict(**pair(labels,new,old),
            delta_pp=100*(cms[a]['macro']-cms[b]['macro']),loss_gain=float(gain.mean()),
            by_class={label:pair(labels[labels==i],new[labels==i],old[labels==i])
                      for i,label in enumerate(LABELS)},
            ci=intervals(groups[take],net,gain) if bootstrap else None)
    return dict(n=len(labels), support=np.bincount(labels,minlength=8).tolist(),metrics=cms,paired=delta)


def comparison(y,g,own,base,risk,ref,ci):
    """Compare real outcomes to a single reference or repeated matched nulls on the same rows."""
    base,ref = np.atleast_2d(base),np.atleast_2d(ref)
    check(base.shape==ref.shape and base.shape[1]==len(y)>0, 'Empty or uneven comparison')
    right = own==y
    other = base==y[None,:]
    net = right.astype(float)-other
    gain = ref-risk[None,:]
    def mean_count(x):
        return float(x.sum(1).mean())
    return dict(n=len(y),repairs=mean_count(right & ~other),regressions=mean_count(other & ~right),
                changed=mean_count(own!=base),wrong_switch=mean_count((own!=base)&~right&~other),
                net=mean_count(net),loss_gain=float(gain.mean()),draw_net=net.sum(1).tolist(),
                draw_loss_gain=gain.mean(1).tolist(),
                ci=intervals(g,net.mean(0),gain.mean(0)) if ci else None)


def improves(result):
    return result['net']>=0 and result['loss_gain']>EPS


def exchange(rows,y,groups,scores,pred,risk,masks,name,tag='all'):
    fields = BLOCKS[name]
    use = masks[tag].copy()
    if name=='payload':
        use &= masks['observed']
    draws,matched = moves(rows,'U4-'+name+'-'+tag,fields,use,t.DRAWS)
    block = CHANGED[name]
    part = dict(eligible=int(use.sum()),matched=int(matched.sum()),panels={})
    codes = np.asarray([r[block] for r in rows])
    j = scores['J']
    new,other = PAIRS[name]
    square = (j*j).sum(1)+1
    for scope,m in masks.items():
        if tag!='all' and scope not in ('all','single_BS_observed','no_9_19'):
            continue
        if tag=='all' and scope in ('strict','template'):
            continue
        ix = np.flatnonzero(m & matched)
        if not len(ix):
            part['panels'][scope] = dict(n=0,signal=None)
            continue
        donor = draws[:,ix]
        labels = y[ix]
        donor_risk = square[donor]-2*j[donor,labels]
        diff = codes[donor]!=codes[ix]
        effect = strata(rows,ix,fields,block)
        # U3's layout increment is DFL-DF. The fixed intervention always holds J
        # coefficients and all remaining blocks (including P) unchanged.
        use_ci = scope=='all' or (tag=='all' and scope in GRID)
        swap = comparison(labels,groups[ix],pred['J'][ix],pred['J'][donor],
                          risk['J'][ix],donor_risk,use_ci)
        increment = comparison(labels,groups[ix],pred[new][ix],pred[other][ix],
                               risk[new][ix],risk[other][ix],use_ci)
        signal = None
        if use_ci and effect['effective']>=2 and diff.any() and swap['ci'] is not None:
            signal = bool(improves(increment) and improves(swap) and swap['ci']['loss_gain'][0]>EPS)
        part['panels'][scope] = dict(n=len(ix),**effect,mean_changed_block=float(diff.sum(1).mean()),
                                     increment=increment,swap=swap,signal=signal)
    return part

def modulation(rows,design,y,groups,scores,pred,risk,masks):
    donor,match = moves(rows,'U5-C',('slot',),masks['observed'],u.REPEATS)
    item = design['permutations']['C']
    z = np.asarray([r['signal'] for r in rows])
    dz = z[donor]-z
    check(item['matched']==int(match.sum()) and item['changed']==(dz!=0).sum(1).tolist(),
          'Signal swap identity drift')
    slope = np.asarray([r['slope'] for r in rows])
    fixed = scores['Mod'][None,:,:]+dz[:,:,None]*slope
    check(np.isfinite(fixed).all(), 'Invalid fixed swap')
    p_fix = fixed.argmax(2)
    r_fix = ((fixed-np.eye(8)[y])**2).sum(2)
    p_refit = np.array([r['random_pred'] for r in rows]).T
    r_refit = np.array([r['random_loss'] for r in rows]).T
    check(p_refit.shape==p_fix.shape==r_refit.shape and np.isfinite(r_refit).all()
          and (r_refit>=0).all() and np.isin(p_refit,np.arange(8)).all(), 'Invalid refit')
    empty = masks['empty']
    check((p_refit[:,empty]==pred['DFL'][empty]).all() and
          np.allclose(r_refit[:,empty],risk['DFL'][empty],rtol=0,atol=1e-10),
          'No-content refit drift')
    support = strata(rows,np.flatnonzero(match),('slot',),'signal')
    tests = dict(**support,matched=int(match.sum()),active=int(sum(r['active'] for r in rows)),
                 changed_per_draw=item['changed'],panels={},signal=None)
    for scope in ('all','single','single_BS','no_9_19','strict','template',*GRID):
        ix = np.flatnonzero(match & masks[scope])
        if not len(ix):
            tests['panels'][scope] = None
            continue
        def compare(p,l):
            return comparison(y[ix],groups[ix],pred['Mod'][ix],p[:,ix],risk['Mod'][ix],l[:,ix],
                              scope=='all' or scope in GRID)
        tests['panels'][scope] = dict(ordinary=compare(pred['Guard'][None,:],risk['Guard'][None,:]),
                                       fixed=compare(p_fix,r_fix),refit=compare(p_refit,r_refit))
    overall = tests['panels']['all']
    if overall and support['effective']>=2 and min(item['changed'])>0 and min(design['permutations']['B']['changed'])>0:
        tests['signal'] = bool(all(improves(v) for v in overall.values()) and
                               improves(comparison(y[~empty],groups[~empty],pred['Mod'][~empty],
                                        pred['Guard'][~empty],risk['Mod'][~empty],risk['Guard'][~empty],False)))
    return tests


def forecast_test(rows,design,y,scores,masks):
    target,changed = u.utilities({k:torch.from_numpy(scores[k]) for k in u.OOF},
                                torch.from_numpy(y),rows,masks['observed'],np.zeros(len(rows),int))
    info = dict(effective_matched=int(changed.sum()), tests={})
    for name,val in target.items():
        available = design['oof']['targets'][name]
        pred = [r['forecasts'][name] for r in rows]
        active = available['groups']>=2
        check(all((p is not None)==active for p in pred), 'Missing forecast')
        if active:
            forecast = np.asarray(pred)
            check(forecast.shape==(len(y),3) and np.isfinite(forecast).all()
                  and np.max(np.abs(forecast[:,0]-available['mean']))<1e-10, 'Forecast drift')
        test = {}
        for scope,m in masks.items():
            ix = np.flatnonzero(m & np.isfinite(val))
            actual = val[ix]
            rec = dict(n=len(ix),groups=len({rows[i]['group_id'] for i in ix}),
                       positives=int((actual>EPS).sum()),negatives=int((actual<-EPS).sum()),
                       mean=float(actual.mean()) if len(ix) else None,signal=None)
            if active and len(ix):
                f = forecast[ix]
                pos = f[:,2]>0
                mse = ((f-actual[:,None])**2).mean(0)
                def mean(take):
                    return float(actual[take].mean()) if take.any() else None
                rec.update(mse=mse.tolist(), predicted_positive=int(pos.sum()),
                           realized_if_positive=mean(pos),realized_otherwise=mean(~pos),
                           signs_agree=int(((np.sign(f[:,2])==np.sign(actual)) & (np.abs(actual)>EPS)).sum()))
                if rec['groups']>=2 and rec['positives'] and rec['negatives'] and (
                        available['positives'] and available['negatives']):
                    rec['signal'] = bool(mse[2]+EPS<min(mse[:2]))
            test[scope] = rec
        info['tests'][name] = test
    return info


def summarize(rows,design):
    y,n,d = validate(rows,design)
    groups = np.asarray([r['group_id'] for r in rows])
    masks = slices(rows,n,d,y)
    scores,pred,risk = arrays(rows,y)
    panels = {k:table(ix,y,groups,pred,risk,k in ('all','observed','empty','single_observed',*GRID))
              for k,ix in masks.items()}
    swaps = {name:exchange(rows,y,groups,scores,pred,risk,masks,name) for name in BLOCKS}
    for tag in ('strict','template'):
        swaps[tag] = exchange(rows,y,groups,scores,pred,risk,masks,'payload',tag)
    mod = modulation(rows,design,y,groups,scores,pred,risk,masks)
    oof = forecast_test(rows,design,y,scores,masks)
    check(oof['tests']['matched']['all']['n']>=swaps['payload']['matched'],
          'Matched analytic support too small')
    evidence = {k:r['panels']['all']['signal'] for k,r in swaps.items()}
    evidence.update(availability=mod['signal'],**{'forecast_'+k:r['all']['signal'] for k,r in oof['tests'].items()})
    return dict(panels=panels,swaps=swaps,modulation=mod,forecast=oof,signals=evidence,
                automatic_promotion=False,novelty_established=False)


def report(summary):
    data = summary['results']
    panels = data['panels']
    design = summary['design']
    def signal(x):
        return '有线索' if x else ('未辨识' if x is None else '未满足')
    def result(x):
        return '—' if x is None else f"{x['net']:+.2f} / {x['loss_gain']:+.6g}"
    lines = ['# U0–U6　证据可用性与跨粒度增量',
        '', '仅训练内部 C，历史反复使用，以下为探索性诊断。正值表示净正确增加或平方损失下降。八分类闭式读出与正式 Ordered 性能分开解释。',
        '', '## U0–U1　复现与支持','',
        f"复现 S {summary['replay']['S']['predictions']} 个判决和 T {summary['replay']['T']['decisions']} 组分数。"
        '单窗的有内容与无内容样本分别核对了 S2−S1 的修复和退步。','',
        '|证据条件|A|B|C|C 类数|','|---|---:|---:|---:|---:|']
    for a,part in enumerate(CELLS):
        for k,state in enumerate(STATES):
            arrays_ = [design['coverage'][j][a][k] for j in 'ABC']
            values = '|'.join(str(sum(xs)) for xs in arrays_)
            lines.append(f'|{part} / {state}|{values}|{np.count_nonzero(arrays_[-1])}|')
    lines += ['', '## U2–U3　同一接收集上的净正确 / 平均损失改善',
              '', 'Flow 为 J−DLP，Packet 为 J−DF，布局为 DFL−DF，内容为 J−DFL。空载荷格的内容差额反映联合重拟合。','',
              '|条件|C|Flow|Packet|布局|内容|旁路−J|调制−旁路|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for k,row in panels.items():
        if row['n']:
            vals = '|'.join(result(row['paired'][j]) for j in ('flow','packet','layout','payload','guard','mod'))
            lines.append(f"|{k}|{row['n']}|{vals}|")
    lines += ['','|全 C 读出|正确|八类 Macro-F1|Benign↔Spoofing|两类→Recon|WebBased↔Recon|',
              '|---|---:|---:|---|---|---|']
    for k,v in panels['all']['metrics'].items():
        lines.append(f"|{k}|{v['correct']}|{100*v['macro']:.5f}%|{v['benign_spoofing']}|"
                     f"{v['benign_spoofing_to_recon']}|{v['web_recon']}|")
    lines += ['','## U4　结构匹配的异组替换','',
              '|交换块|可配 / 候选|混合且有变化的层|同集加块|本流−错配|判读|','|---|---:|---:|---:|---:|---|']
    for k,r in data['swaps'].items():
        m = r['panels']['all']
        lines.append(f"|{k}|{r['matched']} / {r['eligible']}|{m.get('effective',0)}|"
                     f"{result(m.get('increment'))}|{result(m.get('swap'))}|{signal(m['signal'])}|")
    lines += ['', '### 分层复核', '',
              '每格给出可配条数、有效层数、真实减错配的净正确、损失改善的接收组重采区间。'
              '空白表示没有合规配对。有效层不足两个时不判定方向。分层结果只作解释。','',
              '|条件|Flow|布局|载荷|','|---|---|---|---|']
    for scope in GRID:
        cells = []
        for name in ('flow','layout','payload'):
            h = data['swaps'][name]['panels'][scope]
            if not h['n']:
                cells.append('—')
                continue
            ci = h['swap']['ci']
            bands = ', '.join(f'{z:+.4g}' for z in ci['loss_gain']) if ci else '—'
            cells.append(f"{h['n']} / {h['effective']} / {h['swap']['net']:+.2f} / [{bands}]")
        lines.append('|'+scope+'|'+'|'.join(cells)+'|')
    mod = data['modulation']
    lines += ['','## U5　可用性调制','',
              f"有内容且可配 {mod['matched']} 条，混合且调制有变化 {mod['effective']} 层。"
              f"调制信号判读为{signal(mod['signal'])}。无内容时保留 Flow 与布局。"]
    if mod['panels']['all']:
        lines.extend(['',*[f"- 相对 {k} {result(v)}" for k,v in mod['panels']['all'].items()]])
    lines += ['', '## U6　五折增量预测','',
              '|目标|B 支持|C 支持|C 正 / 负|均方误差（常数 / D / 对侧）|判读|',
              '|---|---:|---:|---:|---|---|']
    for key,num in design['oof']['targets'].items():
        h = data['forecast']['tests'][key]['all']
        errors = ' / '.join(f'{v:.6g}' for v in h.get('mse',[])) or '—'
        lines.append(f"|{key}|{num['n']}|{h['n']}|{h['positives']} / {h['negatives']}|{errors}|{signal(h['signal'])}|")
    lines += ['',f"同结构净载荷价值中有不同内容供体的 B / C 分别为 {design['oof']['effective_matched']} / "
                 f"{data['forecast']['effective_matched']}。无供体不计为零。", '',
              '展开见 summary.json。去重后支持、方向及集中窗敏感性限制归因。仅预测价值或出现分数变化，均不足以证明协同学习。',
              '本阶段不判定首创、不晋级。正式更新、验证读取、测试读取、正式改判均为 0。']
    return '\n'.join(lines)+'\n'
