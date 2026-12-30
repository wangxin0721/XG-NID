"""Preregistered contrasts for the three fresh Pair seeds. No fitting or model selection."""
import numpy as np

from dpti_replay import check
from row_replication_replay import BASE, TAGS, ARMS as EXISTING, PARTS as ARCHIVE
from row_replication_stats import USAGE, combine, paired_endpoint, tail_statistics
from scales_joint_stats import dispersion

SEEDS = (45, 46, 47)
ARMS = {k: EXISTING[k] for k in ("M2", "Add", "Pair")}
CONTROLS = ("M2", "Add")
PAIRS = (("Pair", "M2"), ("Pair", "Add"), ("Add", "M2"))
VIEWS = dict(M2=("ii",), Add=BASE, Pair=BASE)
PARTS = {(tag, k): ARCHIVE[tag, k] for tag in TAGS for k in ARMS}


def describe(values):
    check(len(values) == len(SEEDS) and np.isfinite(values).all(), "Missing seed or invalid score")
    # All seeds are new. No post hoc subset can replace the full estimate.
    drops = {str(seed): float(np.delete(values, i).mean()) for i, seed in enumerate(SEEDS)}
    return dict(**dispersion(values), values=values, omit_seed_mean_pp=drops)


def measurements(item, rows, table, traces, ledger, selected, seed, predictions, span):
    endpoints = {}
    for tag in TAGS:
        pred = {}
        for k in ARMS:
            point = selected[k][tag]
            epoch = point["epoch"]
            point["val_nll"] = ledger[epoch]["arms"][k]["val_nll"]
            predictions[seed, tag, k] = pred[k] = traces[k][epoch]
        endpoints[tag] = paired_endpoint(item, tag, rows, table, pred, selected, arms=ARMS,
                                         pairs=PAIRS, parts=PARTS, view_names=VIEWS)
    tail = tail_statistics(rows, ledger, traces, span, arms=ARMS, pairs=PAIRS,
                           candidate="Pair", controls=CONTROLS)
    return dict(seed=seed, arms=selected, endpoints=endpoints, tail=tail)


def classification(paired):
    result = {}
    for control in CONTROLS:
        key = "Pair-" + control
        last = paired["last"][key]
        signal = dict(positive_mean=last["mean_pp"] > 0, two_wins=last["positive"] >= 2,
                      positive_tail=paired["tail"][key]["mean_pp"] > 0)
        result[control] = dict(**signal, supported=all(signal.values()),
                               interval_positive=last["group_ci95_pp"][0] > 0,
                               all_omissions_positive=min(last["omit_seed_mean_pp"].values()) > 0)
    return result


def stability(runs):
    result = {}
    for control in CONTROLS:
        gaps = np.array([[r["tail"]["arms"]["Pair"][field] - r["tail"]["arms"][control][field]
                          for field in ("sd_pp", "churn_rate")] for r in runs])
        wins = int((gaps < 0).all(axis=1).sum())
        result[control] = dict(both_lower=wins, sd_delta_pp=float(gaps[:, 0].mean()),
                               churn_delta=float(gaps[:, 1].mean()),
                               supported=bool(wins >= 2 and (gaps.mean(0) < 0).all()))
    return result


def replay_summary(runs, tag, arm):
    """Report missing support explicitly. Never impute unmatched recipients with zero effect."""
    items = [r["endpoints"][tag]["frozen"][arm] for r in runs]
    gains, net = {}, {}
    for name in BASE[1:]:
        views = [x["views"][name] for x in items]
        if any(v is None for v in views):
            gains[name] = net[name] = None
            continue
        gains[name] = float(np.mean([v["nll_gain"] for v in views]))
        net[name] = [v["fixed"] - v["lost"] for v in views]
    joint = [seed for seed, item in zip(SEEDS, items) if all(
        item["views"][key] is not None and item["views"][key]["nll_gain"] > 0 for key in USAGE)]
    use = len(joint) >= 2 and all(gains[key] is not None and gains[key] > 0 for key in USAGE)
    strata = {}
    for name in ("matched", "unique", "other", "twenty"):
        group = [x["strata"][name] for x in items]
        if any(v is None for v in group):
            strata[name] = None
            continue
        values = [v["gain"]["additive"] for v in group]
        strata[name] = dict(n=group[0]["n"], layouts=group[0]["layouts"],
                            distinct_donors=group[0]["distinct_donors"],
                            gains=[v["mean"] for v in values],
                            mean=float(np.mean([v["mean"] for v in values])),
                            equal_layout=float(np.mean([v["equal_layout"] for v in values])),
                            delete_min=[v["delete_min"] for v in values],
                            delete_max=[v["delete_max"] for v in values],
                            mean_four_norm=float(np.mean([v["mean_four_norm"] for v in group])))
    result = dict(mean_nll_gains=gains, net_correct=net, additive=strata)
    # Floating-point noise around Add's zero four-corner difference has no usage interpretation.
    if arm == "Pair":
        result.update(joint_seeds=joint, usage=use)
    return result


def verdict(paired, runs):
    contrasts = classification(paired)
    independent = all(v["supported"] for v in contrasts.values())
    replay = {tag: {k: replay_summary(runs, tag, k) for k in ("Add", "Pair")} for tag in TAGS}
    pair = replay["last"]["Pair"]
    candidate = independent and pair["usage"]
    unique = pair["additive"]["unique"]
    matched = pair["additive"]["matched"]
    robustness = dict(both_intervals=all(v["interval_positive"] for v in contrasts.values()),
                      all_seed_omissions=all(v["all_omissions_positive"] for v in contrasts.values()),
                      unique_positive=unique is not None and unique["mean"] > 0,
                      equal_layout_positive=matched is not None and matched["equal_layout"] > 0)
    return dict(contrasts=contrasts, independent=independent, stability=stability(runs),
                replay=replay, usage=pair["usage"], joint_usage_wins=len(pair["joint_seeds"]),
                core_candidate=candidate, robustness=robustness,
                strong_confirmation=candidate and all(robustness.values()), automatic_followup=False)


def summarize(rows, runs, predictions, reps):
    paired = combine(rows, runs, predictions, reps, seeds=SEEDS, pairs=PAIRS, describe_scores=describe)
    ordered = [runs[str(s)] for s in SEEDS]
    scores = {}
    for k in ARMS:
        scores[k] = {tag: describe([100*r["arms"][k][tag]["macro_f1"] for r in ordered]) for tag in TAGS}
        scores[k]["tail"] = describe([r["tail"]["arms"][k]["mean_pct"] for r in ordered])
    n = rows[:, 2]
    remaining = {name: np.bincount(rows[mask, 0], minlength=8).tolist()
                 for name, mask in (("no10", n != 10), ("no20", n != 20),
                                    ("no10_20", (n != 10) & (n != 20)))}
    return dict(arm_scores_pct=scores, paired=paired, assessment=verdict(paired, ordered),
                remaining_counts=remaining)
