"""Paired attribution, within-run variability, and across-initialization evidence."""
import numpy as np

from directional_joint_report import metrics, matrix, paired, panels
from directional_replication_stats import ci, draws, stability
from dpti_replay import check
from fusion_replay_history import movements
from paired_fusion_stats import stratified
from row_replication_replay import ARMS, PAIRS, PARTS, SEEDS, TAGS, VIEWS, read
from scales_joint_stats import dispersion, lengths, LENGTHS
from scales_joint_support import masks

CONTROLS = ("Add","M2","Pair")
USAGE = ("off","ij","ji","additive")


def tail_statistics(rows, ledger, traces, span, *, arms=ARMS, pairs=PAIRS, candidate="Row", controls=CONTROLS):
    result = stability(rows, ledger, traces, span, arms=arms, pairs=pairs)
    y, _, n = rows.T[:3]
    for k in arms:
        slab = traces[k][-span-1:]
        cms = np.array([matrix(y,p) for p in slab[1:]])
        classes = np.array([metrics(cm)["f1"] for cm in cms])*100
        macro = classes.mean(1)
        cov = ((classes-classes.mean(0))*(macro-macro.mean())[:,None]).sum(0)/(8*(span-1))
        check(abs(cov.sum()-macro.var(ddof=1))<1.e-9, "Class covariance identity")
        result["arms"][k].update(class_cov_pp2=cov.tolist(), class_mean_pct=classes.mean(0).tolist(),
            movements=movements(y, slab, n>0),
            repeated_by_class=np.bincount(y[(slab[1:]!=slab[:-1]).sum(0)>=2],minlength=8).tolist(),
            web_recon=cms[:,1,3].tolist(), recon_web=cms[:,3,1].tolist(),
            benign_spoof=cms[:,0,2].tolist(), spoof_benign=cms[:,2,0].tolist(),
            brute_errors=(cms[:,7].sum(1)-cms[:,7,7]).tolist())
    for k in controls:
        parts = [lengths(y,n,p,q) for p,q in zip(traces[candidate][-span:],traces[k][-span:])]
        means = {key:float(np.mean([v[key] for v in parts])) for key in LENGTHS[:3]}
        contrast = result["contrasts"][candidate+"-"+k]
        check(abs(sum(means.values())-contrast["mean_pp"])<1.e-9, "Tail length identity")
        contrast["lengths"] = means
    return result


def frozen(files, tag, k, rows, table, pred, expected_nll, *, parts=PARTS, view_names=VIEWS):
    p, lp, norms, dp = read(files, tag, k, rows, table, pred, expected_nll, parts=parts, view_names=view_names)
    if len(view_names[k]) == 1:
        return dict(verified=True)
    y, n = rows[:,0], rows[:,2]
    sub = masks(rows,table)
    matched = sub["donor"]
    matches = dict(matched=matched, unique=matched&sub["unique_template"],
                   other=matched&sub["other"], twenty=matched&(n==20))
    views, gains = {}, {}
    for j,name in enumerate(view_names[k][1:],1):
        delta = gains[name] = lp[:,0]-lp[:,j]
        use = matched if name in ("ij","ji","jj","additive","pair_ij","pair_ji","pair_jj") else n>0
        if not use.any():
            views[name] = None
            continue
        views[name] = dict(n=int(use.sum()), nll_gain=float(delta[use].mean()),
            changed=int((dp[use,j]>1.e-6).sum()), **paired(y[use],p[use,0],p[use,j]),
            native_net_by_class=(np.bincount(y[use&(p[:,0]==y)],minlength=8)-
                                 np.bincount(y[use&(p[:,j]==y)],minlength=8)).tolist())
    gains["four_logp"] = lp[:,0]-lp[:,2]-lp[:,3]+lp[:,4]
    strata = {}
    for name,use in matches.items():
        if not use.any():
            strata[name] = None
            continue
        layouts = table[use,-4]
        strata[name] = dict(n=int(use.sum()), layouts=int(len(np.unique(layouts))),
            distinct_donors=int(len(np.unique(table[use,-2]))),
            mean_four_norm=float(norms[use,1].mean()),
            relative_four_median=float(np.median(norms[use,1]/np.maximum(norms[use,2],1.e-8))),
            gain={key:stratified(delta[use],layouts) for key,delta in gains.items()})
    return dict(views=views, strata=strata, mean_write=float(norms[:,0].mean()))


def paired_endpoint(files, tag, rows, table, pred, selected, *, arms, pairs, parts, view_names):
    y, _, n = rows.T[:3]
    contrasts = {}
    for a,b in pairs:
        x,z = selected[a][tag], selected[b][tag]
        contrasts[a+"-"+b] = dict(delta_pp=100*(x["macro_f1"]-z["macro_f1"]),
            nll_gain=z["val_nll"]-x["val_nll"], **paired(y,pred[a],pred[b]),
            **lengths(y,n,pred[a],pred[b]))
    extra = {k:v for k,v in masks(rows,table).items() if k in
             ("ten","twenty","other","dual","two_payload","two_empty","donor","mixed_layout","matched_other")}
    replay = {k:frozen(files,tag,k,rows,table,pred[k],selected[k][tag]["val_nll"],
                       parts=parts, view_names=view_names) for k in arms}
    return dict(contrasts=contrasts, subgroups=panels(rows,pred,pairs=pairs,extra=extra), frozen=replay)


def endpoint(files, tag, rows, table, pred, selected):
    result = paired_endpoint(files, tag, rows, table, pred, selected, arms=ARMS, pairs=PAIRS,
                             parts=PARTS, view_names=VIEWS)
    replay = result["frozen"]
    # Both effects are expressed as Row minus Pair with the host model fixed.
    on_row = replay["Row"]["views"]["Pair"]["nll_gain"]
    on_pair = -replay["Pair"]["views"]["Row"]["nll_gain"]
    op = (on_row+on_pair)/2
    result["row_minus_pair"] = dict(on_row=on_row, on_pair=on_pair, operator=op,
                                    weights=result["contrasts"]["Row-Pair"]["nll_gain"]-op)
    return result


def describe(values):
    check(len(values)==len(SEEDS), "Missing seed")
    return dict(**dispersion(values), values=values, fresh_mean_pp=float(np.mean(values[1:])))


def combine(rows, runs, predictions, reps, *, seeds=SEEDS, pairs=PAIRS, describe_scores=describe):
    # Resample one validation cohort. Take paired differences before averaging seeds.
    sims = draws(rows, predictions, reps)
    all_runs = [runs[str(s)] for s in seeds]
    combined = {}
    for tag in TAGS:
        result = combined[tag] = {}
        for a,b in pairs:
            key = a+"-"+b
            records = [r["endpoints"][tag]["contrasts"][key] for r in all_runs]
            deltas = [sims[s,tag,a]-sims[s,tag,b] for s in seeds]
            for record,samples in zip(records,deltas):
                record["group_ci95_pp"] = ci(samples)
            out = describe_scores([r["delta_pp"] for r in records])
            out["group_ci95_pp"] = ci(np.mean(deltas,axis=0))
            out["nll_gain"] = float(np.mean([r["nll_gain"] for r in records]))
            for field in LENGTHS:
                x = [v[field] for v in records]
                out[field] = None if None in x else float(np.mean(x))
            result[key] = out
    combined["tail"] = {a+"-"+b:describe_scores([r["tail"]["contrasts"][a+"-"+b]["mean_pp"] for r in all_runs])
                        for a,b in pairs}
    return combined


def verdict(combined, runs):
    classification, steady = {}, {}
    all_runs = [runs[str(s)] for s in SEEDS]
    for k in CONTROLS:
        key = "Row-"+k
        x = combined["last"][key]
        classification[k] = (x["mean_pp"]>0 and x["positive"]>=2 and x["fresh_mean_pp"]>0
                             and combined["tail"][key]["mean_pp"]>0)
        values = np.array([[r["tail"]["arms"]["Row"][v]-r["tail"]["arms"][k][v]
                            for v in ("sd_pp","churn_rate")] for r in all_runs])
        wins = int((values<0).all(1).sum())
        steady[k] = dict(both_lower=wins, sd_delta_pp=float(values[:,0].mean()),
                         churn_delta=float(values[:,1].mean()), supported=bool(wins>=2 and (values.mean(0)<0).all()))
    changes = [r["endpoints"]["last"]["frozen"]["Row"]["views"] for r in all_runs]
    sufficient = all(x[k] is not None for x in changes for k in USAGE)
    means, wins = {}, 0
    if sufficient:
        means = {k:float(np.mean([x[k]["nll_gain"] for x in changes])) for k in USAGE}
        wins = sum(all(x[k]["nll_gain"]>0 for k in USAGE) for x in changes)
    usage = sufficient and wins>=2 and min(means.values())>0
    independent = classification["M2"] and classification["Add"]
    return dict(contrasts=classification, independent=independent, usage=usage,
                mean_nll_gains=means, joint_usage_wins=wins, stability=steady,
                core_candidate=independent and usage, automatic_followup=False)
