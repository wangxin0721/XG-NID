"""One prespecified seed. Group bootstrap describes validation samples only."""
import numpy as np

from add_pair_replay import PARTS, TAGS, VIEWS
from directional_cf_report import unpack
from directional_joint_report import paired
from directional_replication_stats import ci, draws
from row_replication_stats import USAGE, paired_endpoint, tail_statistics
from xgnid.add_pair import ARMS, CANDIDATE

SEED = 42
CONTROLS = ("Add", "Pair", "M2")
PAIRS = tuple((CANDIDATE, k) for k in CONTROLS) + (("Pair", "M2"), ("Pair", "Add"), ("Add", "M2"))
REQUIRED = USAGE + ("no_pair", "no_add", "pair_ij", "pair_ji")


def compare_matched(files, rows, table, tag):
    """Keep the same recipients for within-model and separately trained comparisons."""
    y, n, filled = rows[:, 0], rows[:, 2], rows[:, 3]
    matched = table[:, -2] != np.arange(len(y))
    groups = dict(all_matched=matched, web_matched=matched & (y == 1),
                  single_matched=matched & (n == 1),
                  two_payload_matched=matched & (n == 2) & (filled > 0),
                  unique_matched=matched & (rows[:, 6] == 1))
    scores = {}
    for k in ("Add", "Pair", CANDIDATE):
        chunks = [unpack(files[path])["scores"] for path in PARTS[tag, k]]
        scores[k] = np.concatenate(chunks).astype(np.float64)
    native = scores[CANDIDATE][:, 0]
    refs = {k: scores[k][:, 0] for k in ("Add", "Pair")}
    for name in ("additive", "no_pair", "no_add", "pair_ij", "pair_ji", "norm_add"):
        refs[name] = scores[CANDIDATE][:, VIEWS[CANDIDATE].index(name)]
    result = {}
    for name, use in groups.items():
        if not use.any():
            result[name] = None
            continue
        a = native[use].argmax(1)
        ids = np.flatnonzero(use)
        by_ref = {}
        for key, other in refs.items():
            counts = paired(y[use], a, other[use].argmax(1))
            delta = native[ids, y[use]] - other[ids, y[use]]
            by_ref[key] = dict(**counts, net=counts["fixed"] - counts["lost"],
                               nll_gain=float(delta.mean()))
        result[name] = dict(n=len(ids), references=by_ref)
    return result


def measurements(item, rows, table, traces, ledger, selected, span, reps):
    predictions, endpoints = {}, {}
    for tag in TAGS:
        pred = {}
        for k in ARMS:
            point = selected[k][tag]
            epoch = point["epoch"]
            point["val_nll"] = ledger[epoch]["arms"][k]["val_nll"]
            predictions[tag, k] = pred[k] = traces[k][epoch]
        result = paired_endpoint(item, tag, rows, table, pred, selected, arms=ARMS,
                                 pairs=PAIRS, parts=PARTS, view_names=VIEWS)
        result["matched_comparisons"] = compare_matched(item, rows, table, tag)
        endpoints[tag] = result
    samples = draws(rows, predictions, reps)
    for tag in TAGS:
        for a, b in PAIRS:
            stats = endpoints[tag]["contrasts"][a + "-" + b]
            stats["group_ci95_pp"] = ci(samples[tag, a] - samples[tag, b])
    tail = tail_statistics(rows, ledger, traces, span, arms=ARMS, pairs=PAIRS,
                           candidate=CANDIDATE, controls=CONTROLS)
    return dict(seed=SEED, arms=selected, endpoints=endpoints, tail=tail)


def verdict(run):
    last = run["endpoints"]["last"]
    evidence = {}
    for k in CONTROLS:
        key = CANDIDATE + "-" + k
        point = last["contrasts"][key]
        evidence[k] = dict(positive=point["delta_pp"] > 0,
                           interval_positive=point["group_ci95_pp"][0] > 0,
                           positive_tail=run["tail"]["contrasts"][key]["mean_pp"] > 0)
    independent = all(v["positive"] for v in evidence.values())

    def usage(arm, required):
        views = last["frozen"][arm]["views"]
        return {key: views[key] is not None and views[key]["nll_gain"] > 0 for key in required}

    pair = usage("Pair", USAGE)
    components = usage(CANDIDATE, REQUIRED)
    supported = all(components.values())
    candidate = independent and supported
    replay = last["frozen"][CANDIDATE]
    unique, matched = (replay["strata"][k] for k in ("unique", "matched"))
    scale = replay["views"]["norm_add"]
    extra = dict(intervals=all(v["interval_positive"] for v in evidence.values()),
                 tail=all(v["positive_tail"] for v in evidence.values()),
                 unique=unique is not None and unique["gain"]["additive"]["mean"] > 0,
                 equal_layout=matched is not None and matched["gain"]["additive"]["equal_layout"] > 0,
                 scale=scale is not None and scale["nll_gain"] > 0)
    return dict(contrasts=evidence, independent=independent, interventions=components,
                usage=supported, pair_usage=all(pair.values()), pair_interventions=pair,
                single_seed_candidate=candidate, robustness=extra,
                strong_single_seed=candidate and all(extra.values()), automatic_followup=False)
