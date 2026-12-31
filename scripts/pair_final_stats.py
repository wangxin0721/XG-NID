"""Recount prespecified matched contrasts from anonymous validation evidence."""
import numpy as np

from directional_replication_stats import ci, draws
from dpti_replay import check
from pair_final_design import ARMS, CORE, PAIRS, CONTROLS, INTERACTION
from pair_final_replay import PARTS, TAGS, VIEWS, read_switches
from row_replication_stats import USAGE, paired_endpoint, tail_statistics


def interaction(v):
    return (v["Pair"]-v["M2"]) - (v["NoOrder"]-v["D32"])


def measurements(item, rows, table, traces, ledger, selected, span, reps):
    predictions, endpoints = {}, {}
    coverage = None
    for tag in TAGS:
        pred, scores = {}, {}
        for k in ARMS:
            point = selected[k][tag]
            epoch = point["epoch"]
            point["val_nll"] = ledger[epoch]["arms"][k]["val_nll"]
            predictions[tag, k] = pred[k] = traces[k][epoch]
            scores[k] = 100*point["macro_f1"]
        ep = paired_endpoint(item, tag, rows, table, pred, selected, arms=ARMS,
                             pairs=PAIRS, parts=PARTS, view_names=VIEWS)
        ep["switches"], counts = read_switches(item, tag, rows, pred["Pair"], selected["Pair"][tag]["val_nll"])
        check(coverage is None or np.array_equal(coverage, counts), "Endpoint transition coverage changed")
        coverage = counts
        ep["interaction"] = dict(name=INTERACTION, delta_pp=interaction(scores))
        endpoints[tag] = ep
    samples = draws(rows, predictions, reps)
    for tag, ep in endpoints.items():
        for a, b in PAIRS:
            ep["contrasts"][a+"-"+b]["group_ci95_pp"] = ci(samples[tag, a]-samples[tag, b])
        ep["interaction"]["group_ci95_pp"] = ci(interaction({k: samples[tag, k] for k in ARMS}))
    tail = tail_statistics(rows, ledger, traces, span, arms=ARMS, pairs=PAIRS,
                           candidate="Pair", controls=CONTROLS)
    tail["interaction_pp"] = interaction({k: v["mean_pct"] for k, v in tail["arms"].items()})
    return dict(arms=selected, endpoints=endpoints, tail=tail)


def assess(result):
    ep = result["endpoints"]["last"]
    signs = {}
    for k in CORE:
        key = "Pair-"+k
        c = ep["contrasts"][key]
        signs[k] = dict(last=c["delta_pp"] > 0, lower_positive=c["group_ci95_pp"][0] > 0,
                        tail=result["tail"]["contrasts"][key]["mean_pp"] > 0)
    replay = ep["frozen"]["Pair"]
    signal = {key: replay["views"][key] is not None and replay["views"][key]["nll_gain"] > 0
              for key in USAGE}
    layout, unique = (replay["strata"][k] for k in ("matched", "unique"))
    return dict(core=signs, primary_positive=signs["M2"]["last"],
                independent=all(v["last"] for v in signs.values()),
                all_lower_positive=all(v["lower_positive"] for v in signs.values()),
                all_tail_positive=all(v["tail"] for v in signs.values()),
                interventions=signal, usage=all(signal.values()),
                layout_positive=layout is not None and layout["gain"]["additive"]["equal_layout"] > 0,
                unique_positive=unique is not None and unique["gain"]["additive"]["mean"] > 0,
                automatic_followup=False)
