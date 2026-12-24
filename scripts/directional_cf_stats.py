"""Pure paired validation estimands. All reported F1 differences are percentage points."""
import numpy as np

from dpti_replay import check, LABELS
from xgnid.directional_counterfactual import EPS, NATIVE, MODES, PRIMARY, scenarios

CORNERS = ("G00", "G11", "D00", "D11")
CONTRASTS = (("G11", "G00"), ("D00", "G00"), ("D11", "D00"), ("D11", "G11"))
PAIRS = (("M3", "M2"), ("M4", "M2"), ("M5", "M4"), ("M5", "M3"))


def metrics(y, pred, nll):
    cm = np.bincount(y*8+pred, minlength=64).reshape(8, 8)
    f1 = 200.*cm.diagonal()/np.maximum(1, cm.sum(0)+cm.sum(1))
    return dict(f1_pct=float(f1.mean()), class_f1_pct=f1.tolist(), confusion=cm.tolist(),
                correct=int(cm.trace()), nll=float(nll.mean(dtype=np.float64)))


def paired(y, pred_a, pred_b, nll_a, nll_b):
    a = pred_a == y
    b = pred_b == y
    return dict(n=len(y), fixed=int((a & ~b).sum()), lost=int((b & ~a).sum()),
                wrong_switch=int((~a & ~b & (pred_a != pred_b)).sum()),
                net_correct=int(a.sum()-b.sum()),
                nll_gain=float((nll_b.astype(float)-nll_a).mean()) if len(a) else None)


def masks(rows):
    y, _, n, f, dual, unique, template = rows.T
    keys = dict(one=n == 1, two=n == 2, multi=n >= 3, dual_multi=(n >= 3) & (dual == 1),
                one_way=dual == 0, empty=f == 0, partial=(f > 0) & (f < n), full=f == n,
                recon_two=(y == 3) & (n == 2), recon_ten=(y == 3) & (n == 10),
                recon_other_multi=(y == 3) & (n >= 3) & (n != 10),
                unique_packet=unique == 1, unique_template=template == 1)
    keys.update({name: y == i for i, name in enumerate(LABELS)})
    return keys


def bootstrap(rows, data, reps):
    """Group bootstrap; aggregate identical outcome vectors AFTER sampling whole groups."""
    y, group = rows.T[:2]
    outcomes = np.column_stack([y]+[data[w]["pred"][:, MODES.index(k)] for w in NATIVE for k in CORNERS])
    patterns, inverse = np.unique(outcomes, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    width = len(NATIVE)*len(CORNERS)
    ids = (64*np.arange(width)[:, None]+patterns[:, 0]*8+patterns[:, 1:].T).ravel()
    count = int(group.max())+1
    rng = np.random.default_rng(42)
    values = np.empty((width, reps))
    for i in range(reps):
        multiplicity = np.bincount(rng.integers(count, size=count), minlength=count)[group]
        weights = np.bincount(inverse, weights=multiplicity, minlength=len(patterns))
        cm = np.bincount(ids, weights=np.tile(weights, width), minlength=64*width).reshape(width, 8, 8)
        denom = cm.sum(1)+cm.sum(2)
        values[:, i] = (200*cm.diagonal(axis1=1, axis2=2)/np.maximum(1, denom)).mean(1)
    return {w: {k: values[j*4+i] for i, k in enumerate(CORNERS)} for j, w in enumerate(NATIVE)}


def interval(x):
    return np.percentile(x, [2.5, 97.5]).tolist()


def interaction(v, prefix=None):
    if prefix:
        return v[prefix+"11"]-v[prefix+"01"]-v[prefix+"10"]+v[prefix+"00"]
    return v["D11"]-v["D00"]-v["G11"]+v["G00"]


def dual_reference(rows, partners, evidence):
    """Brier value relative to the recipient label and the sampled donor label mixture."""
    num = (partners >= 0).sum(1)
    use = num > 0
    target = np.eye(8)[rows[:, 0]]
    valid = partners >= 0
    scale = np.maximum(1, num)
    donor = evidence["donors"].astype(float)
    native, local = evidence["native"].astype(float), evidence["local"].astype(float)
    labels = target[partners.clip(min=0)]
    pi = (labels*valid[:, :, None]).sum(1)/scale[:, None]
    mu = donor.sum(1)/scale[:, None]

    def brier(a, b):
        return np.square(a-b).sum(-1)

    def value(reference):
        loss = (brier(donor, reference[:, None])*valid).sum(1)/scale
        return loss-brier(native, reference)

    total = brier(local, target)-brier(native, target)
    v, b = value(target), value(pi)
    t = 2*((target-pi)*(native-mu)).sum(1)
    check(np.allclose((v-b)[use], t[use], rtol=0, atol=1e-10), "Brier correspondence identity")
    mixed = use & ((labels != target[:, None]).any(2) & valid).any(1)
    check(np.allclose(t[use & ~mixed], 0, atol=1e-12), "Same-label reference")
    active = (((abs(donor-native[:, None])).max(2) > EPS) & valid).any(1)

    def describe(mask):
        values = dict(local_gain=total, V=v, B=b, T=t)
        return dict(n=int(mask.sum()), active=int(active[mask].sum()), draws=int(num[mask].sum()),
                    means={k: float(x[mask].mean()) for k, x in values.items()} if mask.any() else None)

    return dict(eligible_multiflow=int((rows[:, 2] > 1).sum()), supported=describe(use),
                mixed=describe(mixed), dual_multi=describe(use & masks(rows)["dual_multi"]),
                unique_template=describe(use & masks(rows)["unique_template"]),
                single_label=describe(use & ~mixed))


def arm_stats(rows, partners, arm, evidence, boot):
    names = scenarios(arm)
    y = rows[:, 0]
    pred, loss = evidence["pred"].T, evidence["nll"].T
    native = NATIVE[arm]
    idx = names.index(native)
    stats = {}
    for j, key in enumerate(names):
        stats[key] = dict(**metrics(y, pred[j], loss[j]),
                          native_vs_alternative=paired(y, pred[idx], pred[j], loss[idx], loss[j]),
                          prob_changed=int((evidence["dp"][:, j] > EPS).sum()),
                          message_changed=int((evidence["dm"][:, j] > EPS).sum()) if key in MODES else None)
    f = {k: v["f1_pct"] for k, v in stats.items()}
    contrasts = {}
    comparisons = list(CONTRASTS)
    for p in ("G", "D"):
        comparisons.extend((p+a, p+b) for a, b in (("10", "00"), ("01", "00"), ("11", "01"), ("11", "10")))
    for a, b in comparisons:
        i, j = names.index(a), names.index(b)
        row = paired(y, pred[i], pred[j], loss[i], loss[j])
        row["delta_pp"] = f[a]-f[b]
        if (a, b) in CONTRASTS:
            row["ci95_pp"] = interval(boot[a]-boot[b])
        if a == native and b in PRIMARY[arm]:
            row["subgroups"] = {k: paired(y[m], pred[i, m], pred[j, m], loss[i, m], loss[j, m])
                                for k, m in masks(rows).items()}
            pool, residual = f["pool_"+b], f["ordered_"+b]
            row["pool_pp"] = ((f[a]-pool)+(residual-f[b]))/2
            row["ordered_pp"] = ((f[a]-residual)+(pool-f[b]))/2
            row["path_interaction_pp"] = f[a]-pool-residual+f[b]
            check(abs(row["pool_pp"]+row["ordered_pp"]-row["delta_pp"]) < 1e-10, "Path identity")
        contrasts[a+"-"+b] = row
    contrasts["interaction"] = dict(delta_pp=interaction(f), ci95_pp=interval(interaction(boot)))
    sat, high, both, valid = evidence["slot_counts"].sum(0)
    size = int(rows[:, 2].sum())
    far = evidence["far"]
    active = evidence["valid_pair"]
    j = MODES.index("far")
    return dict(modes=stats, contrasts=contrasts,
                self_interaction_pp={p: interaction(f, p) for p in ("G", "D")},
                slots=dict(active_channels=int(sat), saturated=int(high),
                           saturation_rate=float(high/sat) if sat else None,
                           dual_active=int(both), packet_count=size, dual_fraction=float(both/size),
                           zero_denominator=int(both-valid),
                           mean_cancellation=float(evidence["cancellation"].sum()/valid) if valid else None),
                remote=dict(support=int(far.sum()), valid_first_pair=int(active.sum()),
                            first_pair_changed=int(((evidence["pair"] > EPS) & active).sum()),
                            native_vs_swap=paired(y[far], pred[idx, far], pred[j, far], loss[idx, far], loss[j, far])),
                correspondence=dual_reference(rows, partners, evidence))


def attribution(values):
    """A two-order identity. Weights include all fitted differences between arms."""
    out = {}
    for left, right in PAIRS:
        a, b = NATIVE[left], NATIVE[right]
        x, y = values[left], values[right]
        out[left+"-"+right] = dict(total=x[a]-y[b], mode=((x[a]-x[b])+(y[a]-y[b]))/2,
                                   weights=((x[a]-y[a])+(x[b]-y[b]))/2)
    for path, first, second in (("via_exclusion", "M5-M4", "M3-M2"),
                                ("via_direction", "M5-M3", "M4-M2")):
        out[path] = {k: out[first][k]-out[second][k] for k in ("total", "mode", "weights")}
    for terms in out.values():
        check(np.allclose(terms["mode"]+terms["weights"], terms["total"], atol=1e-10, rtol=0),
              "Weight and mode identity")
    check(np.allclose(out["via_exclusion"]["total"], out["via_direction"]["total"],
                      atol=1e-10, rtol=0), "Between-arm interaction")
    return out


def compare(rows, partners, data, reps):
    boot = bootstrap(rows, data, reps)
    arms = {arm: arm_stats(rows, partners, arm, result, boot[arm]) for arm, result in data.items()}
    values = {arm: {k: row["modes"][k]["f1_pct"] for k in CORNERS} for arm, row in arms.items()}
    components = attribution(values)
    uncertainty = attribution(boot)
    for k, row in components.items():
        row["ci95_pp"] = {name: interval(arr) for name, arr in uncertainty[k].items()}
    y = rows[:, 0]
    base = data["M5"]["pred"][:, MODES.index("D11")] == y
    rescue = {}
    for parent in ("M3", "M4"):
        j = MODES.index(NATIVE[parent])
        p, disabled = data[parent]["pred"][:, j] == y, data["M5"]["pred"][:, j] == y
        rescue[parent] = dict(parent_only=int((p & ~base).sum()),
                              recovered=int((p & ~base & disabled).sum()),
                              new_errors=int((base & ~disabled).sum()),
                              lost_shared=int((base & p & ~disabled).sum()),
                              lost_M5_only=int((base & ~p & ~disabled).sum()))
    return dict(arms=arms, decomposition_pp=components, M5_recovery=rescue)
