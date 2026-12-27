"""Statistics on paired validation predictions, with training and group variation kept separate."""
import io

import numpy as np

from dpti_replay import check
from directional_joint_report import matrix, metrics, paired, panels
from directional_replication import ARMS, PAIRS, SWAPS, TAGS, VIEWS


def ci(x):
    return np.percentile(x, [2.5, 97.5]).tolist()


def draws(rows, predictions, reps):
    """Each draw uses identical group multiplicities for all endpoints, arms and seeds."""
    y, group = rows.T[:2]
    ngroup = int(group.max())+1
    keys = list(predictions)
    patterns, remap = np.unique(np.column_stack([y]+[predictions[k] for k in keys]),
                                axis=0, return_inverse=True)
    # Only compress predictions. Never sample patterns as if they were groups.
    remap = remap.reshape(-1)
    offsets = 64*np.arange(len(keys))[:, None]
    codes = (offsets+8*patterns[:, 0]+patterns[:, 1:].T).ravel()
    result = np.empty((len(keys), reps))
    gen = np.random.default_rng(42)
    for i in range(reps):
        freq = np.bincount(gen.integers(ngroup, size=ngroup), minlength=ngroup)
        counts = np.bincount(remap, weights=freq[group], minlength=len(patterns))
        cm = np.bincount(codes, weights=np.tile(counts, len(keys)),
                         minlength=64*len(keys)).reshape(-1, 8, 8)
        result[:, i] = (200*cm.diagonal(axis1=1, axis2=2)/np.maximum(1, cm.sum(1)+cm.sum(2))).mean(1)
    return dict(zip(keys, result))


def masks(rows, flags):
    y, _, size, _, dual, _, unique = rows.T
    return dict(changed=flags == 2, unchanged=flags != 2, changed_unique=(flags == 2) & (unique == 1),
                benign20=(y == 0) & (size == 20), bidirectional_two=(dual == 1) & (size == 2))


def stability(rows, history, traces, tail, *, arms=ARMS, pairs=PAIRS):
    """Each transition in the window ends at a window epoch, including its first."""
    check(2 <= tail <= len(history)-1, "Tail span")
    y, _, n = rows.T[:3]
    benign20 = (y == 0) & (n == 20)
    rates, result = {}, {}
    start = len(history)-tail
    for arm in arms:
        pred = traces[arm]
        log = [v["arms"][arm] for v in history]
        f = 100*np.array([entry["macro_f1"] for entry in log])
        rates[arm] = f[start:]
        nll = np.array([v["val_nll"] for v in log[start:]])
        down = f[start-1:-1]-f[start:]
        churn = (pred[start:] != pred[start-1:-1]).mean(1)
        errors = (pred[:, benign20] == 2).sum(1)
        result[arm] = dict(first_epoch=start, mean_pct=float(f[start:].mean()),
                           sd_pp=float(f[start:].std(ddof=1)), minimum_pct=float(f[start:].min()),
                           best_to_final_pp=float(f[1:].max()-f[-1]),
                           max_drop_pp=max(0., float(down.max())),
                           drop_epoch=start+int(down.argmax()) if down.max() > 0 else None,
                           churn_rate=float(churn.mean()), peak_churn=float(churn.max()),
                           mean_val_nll=float(nll.mean()), peak_val_nll=float(nll.max()),
                           benign20_n=int(benign20.sum()), benign20_to_spoofing=errors.tolist(),
                           peak_benign20_to_spoofing=int(errors[start:].max()),
                           peak_error_epoch=start+int(errors[start:].argmax()) if benign20.any() else None)
    contrasts = {}
    for a, b in pairs:
        gain = rates[a]-rates[b]
        contrasts[a+"-"+b] = dict(mean_pp=float(gain.mean()), wins=int((gain > 0).sum()),
                                   losses=int((gain < 0).sum()), ties=int((gain == 0).sum()))
    return dict(arms=result, contrasts=contrasts)


def endpoint(rows, flags, preds, ledger, selected, tag):
    y = rows[:, 0]
    extras = masks(rows, flags)
    contrasts = {}
    for a, b in PAIRS:
        x, z = selected[a][tag], selected[b][tag]
        loss_a = ledger[x["epoch"]]["arms"][a]["val_nll"]
        loss_b = ledger[z["epoch"]]["arms"][b]["val_nll"]
        contrasts[a+"-"+b] = dict(delta_pp=100*(x["macro_f1"]-z["macro_f1"]),
                                   nll_gain=loss_b-loss_a, **paired(y, preds[a], preds[b]))
    return dict(contrasts=contrasts, subgroups=panels(rows, preds, pairs=PAIRS, extra=extras))


def frozen(rows, flags, blob, chosen, ledger, traces):
    y = rows[:, 0]
    result = {}
    with np.load(io.BytesIO(blob), allow_pickle=False) as archive:
        check(set(archive.files) == {f"{tag}_{arm}_{key}" for tag in TAGS for arm in SWAPS
                                     for key in ("pred", "nll")}, "Unknown frozen fields")
        for tag in TAGS:
            out = result[tag] = {}
            for arm in SWAPS:
                epoch = chosen[arm][tag]["epoch"]
                pred = archive[f"{tag}_{arm}_pred"]
                nll = archive[f"{tag}_{arm}_nll"].astype(float)
                check(pred.shape == nll.shape == (len(rows), len(VIEWS)) and pred.dtype == np.uint8
                      and pred.max() < 8 and np.isfinite(nll).all() and nll.min() >= 0
                      and np.array_equal(pred[:, 0], traces[arm][epoch])
                      and abs(nll[:, 0].mean()-ledger[epoch]["arms"][arm]["val_nll"]) <= 1e-5,
                      "Unbound counterfactual")
                out[arm] = {}
                for j, mask in [(1, flags != 2), (2, rows[:, 4] == 0)]:
                    check(np.array_equal(pred[mask, 0], pred[mask, j])
                          and np.allclose(nll[mask, 0], nll[mask, j], atol=1e-6, rtol=1e-6),
                          "Partition equivalence failed")
                    orig, alt = pred[:, 0], pred[:, j]
                    delta = chosen[arm][tag]["macro_f1"]-metrics(matrix(y, alt))["macro_f1"]
                    strata = masks(rows, flags)
                    strata["dual_multi"] = (rows[:, 4] == 1) & (rows[:, 2] >= 3)
                    out[arm][VIEWS[j]] = dict(delta_pp=100*delta,
                        nll_gain=float((nll[:, j]-nll[:, 0]).mean()), **paired(y, orig, alt),
                        panels={k: dict(n=int(m.sum()), **paired(y[m], orig[m], alt[m])) if m.any()
                                else dict(n=0, fixed=None, lost=None, wrong_switch=None)
                                for k, m in strata.items()})
    return result


def pool_seeds(rows, runs, predictions, reps):
    sims = draws(rows, predictions, reps)
    combined = {}
    for tag in TAGS:
        combined[tag] = {}
        for a, b in PAIRS:
            key = a+"-"+b
            effects, draws_by_seed = [], []
            for seed, run in runs.items():
                delta = sims[seed, tag, a]-sims[seed, tag, b]
                row = run["endpoints"][tag]["contrasts"][key]
                row["group_ci95_pp"] = ci(delta)
                draws_by_seed.append(delta)
                effects.append(row["delta_pp"])
            arr = np.asarray(effects)
            new = [x for x, seed in zip(effects, runs) if int(seed) in (43, 44)]
            combined[tag][key] = dict(mean_pp=float(arr.mean()), sd_pp=float(arr.std(ddof=1)),
                                      minimum_pp=float(arr.min()), maximum_pp=float(arr.max()),
                                      positive=int((arr > 0).sum()),
                                      fresh_mean_pp=float(np.mean(new)) if new else None,
                                      group_ci95_pp=ci(np.mean(draws_by_seed, axis=0)))
    return combined
