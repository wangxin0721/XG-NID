"""Cross the fixed weights and operators. Positive effects favor double centering."""
import numpy as np

from dpti_replay import check, LABELS
from fusion_replay_probe import ARMS, VIEWS, STATS, EPS
from fusion_replay_history import masks
from scales_joint_stats import f1

J = {k:i for i,k in enumerate(VIEWS)}
OUTCOMES = ("logp","margin","correct")


def effects(rr, rp, pr, pp):
    # Weight is the first index. Operator is the second.
    dr, dp = rp-rr, pp-pr
    op, weight = (dr+dp)/2, ((pr-rr)+(pp-rp))/2
    check(np.allclose(op+weight, pp-rr, atol=1.e-10, rtol=0), "Factorial identity")
    return dict(dR=dr, dP=dp, operator=op, weights=weight, adaptation=dp-dr, native=pp-rr)


def outcomes(y, scores):
    s = scores.astype(float)
    pred = s.argmax(2)
    true = s[np.arange(len(y)),:,y].copy()
    s[np.arange(len(y)),:,y] = -np.inf
    return pred, np.stack([true, true-s.max(2), (pred==y[:,None]).astype(float)],2)


def gain(v, key, use):
    return float((v[use,J[key+"_pair"],0]-v[use,J[key+"_row"],0]).mean()) if use.any() else None


def leg(values, pred, stats, y, use):
    v = values[use]
    dr = v[:,1]-v[:,0]
    left = ((v[:,2]-v[:,0])+(v[:,1]-v[:,3]))/2
    right = ((v[:,3]-v[:,0])+(v[:,1]-v[:,2]))/2
    check(np.allclose(left+right, dr, atol=1.e-10, rtol=0), "Side accounting")
    d = stats[use].astype(float)
    valid = (d[:,4]>EPS)&(d[:,5]>EPS)
    movement = {}
    if valid.any():
        scaled = v[valid,J["equal"],0]
        movement = dict(equal_gain=float((scaled-v[valid,0,0]).mean()),
                        remaining_scale=float((v[valid,1,0]-scaled).mean()))
    return dict(fixed=int((dr[:,2]>0).sum()), lost=int((dr[:,2]<0).sum()),
                changed=int((pred[use,0]!=pred[use,1]).sum()),
                flow=float(left[:,0].mean()), packet=float(right[:,0].mean()),
                norm_support=int(valid.sum()), **movement, flat_gain=gain(values,"flat",use),
                diagnostics=dict(zip(STATS,d.mean(0).tolist())))


def conditioned(rows, pred, vals, stats, use, main):
    if not use.any():
        return None
    y = rows[use,0]
    rr, rp, pr, pp = (vals[k][use,J[o]] for k in ARMS for o in ("row","pair"))
    # Net correct is a count. Other two measures are per flow.
    def aggregate(x):
        v = x.mean(0)
        v[-1] = x[:,-1].sum()
        return v
    views = effects(*[aggregate(x) for x in (rr,rp,pr,pp)])
    result = {name:{k:float(v[i]) for k,v in views.items()} for i,name in enumerate(OUTCOMES)}
    result.update(n=len(y), sparse=len(y)<30, by_weight={k:leg(vals[k],pred[k],stats[k],rows[:,0],use)
                                                        for k in ARMS})
    if main:
        result["macro_pp"] = effects(*(f1(y,pred[k][use,J[o]]) for k in ARMS for o in ("row","pair")))
    return result


def contrasts(rows, table, scores, stats, vals, use):
    if not use.any():
        return None
    n = rows[:,2]
    matched = (table[:,-2]!=np.arange(len(rows))) & use
    out = {}
    for k in ARMS:
        v, s = vals[k], scores[k]
        result = {}
        for name, cond in (("single",use&(n>=3)), ("roll",use&(n>=4)),
                           ("donor",matched), ("add",matched)):
            if not cond.any():
                result[name] = None
                continue
            base = v[cond,:2]
            alt = v[cond,J[name+"_row"]:J[name+"_pair"]+1]
            diff = base-alt
            actual = {}
            for j,key in enumerate(("row","pair")):
                change = np.abs(np.exp(s[cond,j])-np.exp(s[cond,J[name+"_"+key]])).max(1)
                actual[key] = dict(logp=float(diff[:,j,0].mean()), net=int(diff[:,j,2].sum()),
                                   changed=int((change>1.e-6).sum()))
            result[name] = dict(n=int(cond.sum()), **actual,
                operator_under_intervention=gain(v,name,cond),
                interaction_logp=float((diff[:,1,0]-diff[:,0,0]).mean()))
            if name in ("single","roll"):
                result[name]["input_changed"] = int((stats[k][cond,8+int(name=="roll")]>1.e-6).sum())
        out[k] = result
    return dict(n=int(use.sum()), matched=int(matched.sum()),
                layouts=len(np.unique(table[matched,-4])), donors=len(np.unique(table[matched,-2])),
                by_weight=out)


def standardize(rows, compare, values, detailed):
    """Contrast per-flow effects on common support. All weights are outcome-blind."""
    y, _, n, f, dual = rows.T[:5]
    long = n==20
    cells = y*6 + dual*3 + np.where(f==0,0,np.where(f==n,2,1)) if detailed else y
    def means(mask):
        return values[mask].mean(0) if mask.any() else None
    def contrast(x,z):
        if x is None or z is None:
            return None
        def unpack(arr):
            return dict(native_accuracy_pp=float(100*arr[0]), operator_logp=float(arr[1]))
        return dict(twenty=unpack(x), comparison=unpack(z), difference=unpack(x-z))
    records = []
    for key in np.unique(cells):
        a, b = long&(cells==key), compare&(cells==key)
        support = min(int(a.sum()),int(b.sum()))
        if support>=20:
            records.append((int(key), int(y[a][0]), int(a.sum()), int(b.sum()), support, means(a), means(b)))
    kept = [sum(x[j] for x in records) for j in (2,3)]
    weights = [x[4] for x in records]
    adjusted = None
    if weights:
        adjusted = contrast(*(np.average([x[j] for x in records],axis=0,weights=weights) for j in (5,6)))
    return dict(rows=[int(long.sum()),int(compare.sum())], retained=kept, overlap=sum(weights),
                classes=[LABELS[j] for j in sorted({x[1] for x in records})],
                cells=[list(x[:5]) for x in records],
                crude=contrast(means(long),means(compare)), adjusted=adjusted)


def endpoint(rows, table, traces, tag, replay):
    pred, vals, stats, scores = {}, {}, {}, {}
    for k in ARMS:
        scores[k], stats[k] = replay[k]
        pred[k], vals[k] = outcomes(rows[:,0], scores[k])
    per_row = effects(*(vals[k][:,J[o],0] for k in ARMS for o in ("row","pair")))
    native = vals["Pair"][:,1,2]-vals["Row"][:,0,2]
    values = np.column_stack([native,per_row["operator"]])
    groups = masks(rows)
    off = [np.sort(np.exp(scores[k][:,J["off"]].astype(float)),axis=1) for k in ARMS]
    low = np.mean([s[:,-1]-s[:,-2] for s in off],axis=0)<.1
    groups.update(low_margin=low, other_margin=~low)
    for k in ARMS:
        changes = np.count_nonzero(np.diff(traces[k][-11:],axis=0),axis=0)
        groups["repeated_"+k] = changes>=2
    conditions = {key:conditioned(rows,pred,vals,stats,use,key in ("all","twenty","shorter"))
                  for key,use in groups.items()}
    replay_stats = {key:contrasts(rows,table,scores,stats,vals,groups[key]) for key in
                    ("all","twenty","shorter","ten","near","template_unique","twenty_unique",
                     "shorter_unique","twenty_no_major","shorter_no_major","low_margin","other_margin")}
    adjusted = {key:{level:standardize(rows,groups[key],values,level=="joint") for level in ("class","joint")}
                for key in ("shorter","near","ten")}
    return dict(conditions=conditions, interventions=replay_stats, standardization=adjusted), per_row


def bootstrap(rows, per_row, reps):
    # Shared group draws for both checkpoints and all three strata.
    y, group, n = rows.T[:3]
    total = int(group.max())+1
    use = dict(all=n>=1, twenty=n==20, shorter=n!=20)
    keys = [(tag,key) for tag in per_row for key in per_row[tag]]
    values = np.column_stack([per_row[t][k] for t,k in keys])
    draws = {k:[] for k in use}
    rng = np.random.default_rng(42)
    for _ in range(reps):
        w = np.bincount(rng.integers(total,size=total),minlength=total)[group]
        for k,mask in use.items():
            weights = w*mask
            if weights.sum():
                draws[k].append((weights@values)/weights.sum())
    result = {}
    for k, data in draws.items():
        intervals = {} if not data else {t+"_"+name:bounds.tolist() for (t,name),bounds in
                      zip(keys,np.percentile(np.array(data),[2.5,97.5],axis=0).T)}
        result[k] = dict(replicates=len(data), ci95=intervals)
    return result


def consistency(endpoints):
    result = {}
    for key in endpoints["last"]["conditions"]:
        states = []
        for tag in ("last","best"):
            item = endpoints[tag]["conditions"][key]
            if not item:
                states.append("empty")
            elif item["sparse"]:
                states.append("sparse")
            else:
                a,b = item["logp"]["dR"],item["logp"]["dP"]
                states.append("benefit" if min(a,b)>0 else "harm" if max(a,b)<0 else
                              "native_preference" if a<0<b else "inconclusive")
        result[key] = dict(last=states[0], best=states[1], repeated=states[0]==states[1]
                           and states[0] in ("benefit","harm","native_preference"))
    return result
