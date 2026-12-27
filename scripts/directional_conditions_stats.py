"""Condition-specific paired effects, exact global F1 attribution and group bootstrap."""
import numpy as np

from directional_conditions_data import DRAWS
from directional_replication import SEEDS, TAGS
from dpti_replay import check, LABELS

LENGTH = ["1", "2", "3-9", "10", "11-19", "20"]
DIRECTION = ["one_way", "one_switch", "repeated_switch"]
PAYLOAD = ["empty", "partial_0", "partial_1", "partial_both", "full"]
PAIRS = ["M4-M2", "M4-R", "M4-M0", "M4-swap", "M4-global", "R-true", "M4-free", "M4-keep"]
INTERVALS = ["M4-M2", "M4-R", "M4-free", "M4-keep"]
SETS = {str(s): [i] for i, s in enumerate(SEEDS)}
SETS.update(mean=[0, 1, 2], mean43_44=[1, 2])
COLUMNS = ["rows", "groups", "sparse", "fixed", "lost", "wrong_to_wrong", "net",
           "accuracy_pp", "nll_gain", "global_macro_contribution_pp"]
BINS = [f"{n}/{d}/{p}" for n in LENGTH for d in DIRECTION for p in PAYLOAD]
REPEATS = 2000


def supports(codes, groups, count):
    totals = np.bincount(codes, minlength=count)
    distinct = np.unique(np.column_stack((codes, groups)), axis=0)[:, 0]
    return totals, np.bincount(distinct, minlength=count)


def matching(pos, neg, keys):
    """Min-count weighted overlap. Each side contributes its own stratum mean."""
    check(not (pos & neg).any(), "Overlapping sides")
    _, cell = np.unique(np.column_stack(keys), axis=0, return_inverse=True)
    cell = cell.reshape(-1)
    a, b = (np.bincount(cell[mask], minlength=cell.max()+1) for mask in (pos, neg))
    w = np.minimum(a, b)
    hit = w[cell] > 0
    info = dict(left=int(pos.sum()), right=int(neg.sum()), overlap_cells=int((w > 0).sum()),
                left_in_overlap=int((hit & pos).sum()), right_in_overlap=int((hit & neg).sum()),
                weight=int(w.sum()))
    if w.sum() == 0:
        return info, None
    return info, tuple(mask*w[cell]/np.maximum(side[cell], 1)/w.sum()
                       for mask, side in ((pos, a), (neg, b)))


class Layout:
    def __init__(self, rows, flags, index):
        y, group, n, f, dual, up, ut = rows.T
        self.y, self.group = y, group
        self.moved = index["changed"]
        n0, f0, switches = (index[k] for k in ("n0", "filled0", "switches"))
        lengths = np.searchsorted([1, 2, 9, 10, 19, 20], n)
        direction = np.minimum(switches, 2)
        pay = np.select([f == 0, f == n, f == f0, f0 == 0], [0, 4, 1, 2], 3)
        bins = (lengths*3+direction)*5+pay
        self.codes = {"grid": (bins, len(BINS)), "grid_by_true": (bins*8+y, 8*len(BINS)),
                      "true": (y, 8)}
        self.support = {k: supports(c, group, size) for k, (c, size) in self.codes.items()}
        side = (dual == 1) & (n >= 3)
        both = (f0 > 0) & (f > f0)
        one = (f > 0) & ~both
        partial = side & (f > 0) & (f < n)
        rare = np.minimum(n0, n-n0) == 1
        self.focus = dict(all=n > 0, dual3=side, dual3_empty=side & (f == 0),
                          dual3_one=side & one, dual3_both=side & both,
                          dual3_once=side & (switches == 1), dual3_repeat=side & (switches >= 2),
                          dual3_short=side & (n < 10), dual3_long=side & (n >= 10),
                          changed_unique=(flags == 2) & (ut == 1))
        self.masks = dict(self.focus, dual=dual == 1, minority_one=rare, single=dual == 0,
                          two=n == 2, changed=flags == 2, unique_packet=up == 1, unique_template=ut == 1,
                          Benign20=(y == 0) & (n == 20), Recon2=(y == 3) & (n == 2),
                          Recon10=(y == 3) & (n == 10))
        self.masks.update({f"n{i}": n == i for i in range(1, 21)})
        for values, names in ((lengths, LENGTH), (direction, DIRECTION), (pay, PAYLOAD)):
            self.masks.update({f"bin_{k}": values == i for i, k in enumerate(names)})
        self.masks.update({"class_"+k: y == i for i, k in enumerate(LABELS)})
        self.margins = {k: (int(v.sum()), len(np.unique(group[v]))) for k, v in self.masks.items()}
        self.matches = dict(
            both_minus_one=matching(partial & both, partial & one, [y, n, f, n0, direction]),
            repeat_minus_once=matching(side & (switches >= 2), side & (switches == 1),
                                       [y, n, f, n0, f0]),
            long_minus_short=matching(side & (n >= 10), side & (n < 10), [y, direction, pay, rare]))


def compare(y, a, b, la, lb):
    """Per-row [fix, regression, changed error, net, NLL gain, F1 pp] and global effects."""
    b, lb = b.reshape(len(y), -1), lb.reshape(len(y), -1)
    ca, cb = a == y, b == y[:, None]
    fix = ca[:, None] & ~cb
    lost = ~ca[:, None] & cb
    wrong = ~ca[:, None] & ~cb & (b != a[:, None])
    net = fix.astype(float)-lost
    gain = lb.astype(float)-la[:, None]
    def confusion(pred):
        return np.bincount(8*y+pred, minlength=64).reshape(8, 8)
    left = confusion(a)
    right = np.stack([confusion(p) for p in b.T])
    t1, t2 = left.diagonal(), right.diagonal(axis1=1, axis2=2)
    d1, d2 = left.sum(0)+left.sum(1), right.sum(2)+right.sum(1)
    check((d1 > 0).all() and (d2 > 0).all(), "All eight classes required globally")
    first = 1/d1+1/d2
    second = (t1+t2)/(d1*d2)
    draw = np.arange(b.shape[1])
    def credit(pred, hit):
        return (first[draw, pred]*hit-second[draw, pred])*12.5
    attr = credit(a[:, None], ca[:, None])-credit(b, cb)
    delta = 200*(t1/d1-t2/d2)
    check(np.allclose(attr.sum(0), delta.mean(1), rtol=0, atol=1e-9)
          and np.allclose(net.sum(0), t1.sum()-t2.sum(1)), "Incorrect F1 or error accounting")
    values = np.column_stack([v.mean(1) for v in (fix, lost, wrong, net, gain, attr)])
    return dict(values=values, cm=left-right.mean(0), f1=delta.mean(0),
                left_f1=200*t1/d1, right_f1=(200*t2/d2).mean(0))


def contrasts(y, table, archived, tag):
    p, l = table["pred"], table["nll"]
    out = {}
    for key, col in zip(PAIRS[:3], (1, 3, 0)):
        out[key] = compare(y, p[:, 2], p[:, col], l[:, 2], l[:, col])
    for key, arm, col in zip(PAIRS[3:6], ("M4", "M4", "R"), (1, 2, 1)):
        ap, al = (archived[tag+"_"+arm+"_"+k] for k in ("pred", "nll"))
        out[key] = compare(y, ap[:, 0], ap[:, col], al[:, 0], al[:, col])
    for key, start in zip(PAIRS[6:], (4, 4+DRAWS)):
        sl = slice(start, start+DRAWS)
        out[key] = compare(y, p[:, 2], p[:, sl], l[:, 2], l[:, sl])
    return out


def row(n, g, v):
    if not n:
        return [0, 0, True]+[None]*7
    fixed, lost, wrong, net, gain, macro = v.tolist()
    return [int(n), int(g), bool(g < 30), fixed, lost, wrong, net, 100*net/n, gain/n, macro]


def tabulate(layout, values, macro):
    out = {}
    for key, (codes, size) in layout.codes.items():
        sums = np.stack([np.bincount(codes, weights=v, minlength=size) for v in values.T], 1)
        check(abs(sums[:, -1].sum()-macro) < 1e-9, "Cell or class attribution drift")
        out[key] = [row(n, g, v) for n, g, v in zip(*layout.support[key], sums)]
    out["margins"] = {k: row(*layout.margins[k], values[mask].sum(0))
                      for k, mask in layout.masks.items()}
    return out


def conditional(layout, values):
    result = {}
    for key, (support, weights) in layout.matches.items():
        sides = None
        if weights is not None:
            scores = [np.einsum("i,ij->j", w, values[:, 3:5])*[100, 1] for w in weights]
            sides = dict(left=scores[0].tolist(), right=scores[1].tolist(),
                         difference=(scores[0]-scores[1]).tolist())
        result[key] = dict(support, accuracy_pp_and_nll_gain=sides)
    return result


def signs(values):
    pos, neg = np.any(values > 0), np.any(values < 0)
    return "mixed" if pos and neg else "positive" if pos else "negative" if neg else "zero"


def describe(layout, effects, selection):
    avg = {k: np.mean([effects[i][k] for i in selection], 0) for k in effects[0]}
    v, f = avg["values"], avg["f1"]/8
    panels = tabulate(layout, v, f.sum())
    check(abs(v[:, 5].sum()-f.sum()) < 1e-9 and abs(v[:, 3].sum()-avg["cm"].trace()) < 1e-9,
          "Global contribution mismatch")
    summary = dict(total=dict(zip(COLUMNS, panels["margins"]["all"])), macro_pp=float(f.sum()),
                   f1_delta_pp=avg["f1"].tolist(), left_f1_pct=avg["left_f1"].tolist(),
                   right_f1_pct=avg["right_f1"].tolist(), class_credit_pp=f.tolist(),
                   positive_pp=float(f[f > 0].sum()), negative_pp=float(f[f < 0].sum()),
                   confusion_delta=avg["cm"].tolist(), true_class=panels["true"],
                   focus={k: panels["margins"][k] for k in layout.focus},
                   conditional=conditional(layout, v))
    return summary, panels


def agreement(layout, effects):
    by_seed = np.stack([e["values"][:, 3] for e in effects])
    masks = dict(layout.masks)
    masks.update({"grid/"+k: layout.codes["grid"][0] == i for i, k in enumerate(BINS)})
    result = {}
    stable_pos, stable_neg = (by_seed > 0).all(0), (by_seed < 0).all(0)
    mixed = (by_seed > 0).any(0) & (by_seed < 0).any(0)
    for key, mask in masks.items():
        totals = by_seed[:, mask].sum(1)
        result[key] = dict(net_by_seed=totals.tolist(), sign=signs(totals) if mask.any() else None,
                           consistent_fix=int((mask & stable_pos).sum()),
                           consistent_loss=int((mask & stable_neg).sum()),
                           flipped=int((mask & mixed).sum()))
    return result


def responses(layout, tables, selection):
    """Summarize draws within flow first. Common draws use a shared per-flow denominator."""
    moved = layout.moved
    joint = moved[:, :DRAWS] & moved[:, DRAWS:]
    count = joint.sum(1)
    p = np.stack([tables[i]["pred"] for i in selection])
    l = np.stack([tables[i]["nll"] for i in selection]).astype(float)
    changed = p[:, :, 4:] != p[:, :, 2:3]
    hit = p == layout.y[None, :, None]
    net = hit[:, :, 2:3].astype(float)-hit[:, :, 4:]
    gain = l[:, :, 4:]-l[:, :, 2:3]
    metrics = dict(group=moved[None], message=np.stack([tables[i]["dm"] for i in selection]),
                   probability=np.stack([tables[i]["dp"] for i in selection]), label=changed)
    any_draw = {k: v.reshape(len(v), len(count), 2, DRAWS).any(3).mean(0) for k, v in metrics.items()}
    rates = {k: v.reshape(len(v), len(count), 2, DRAWS).mean((0, 3)) for k, v in metrics.items()}
    def paired(v):
        return (v.mean(0).reshape(len(count), 2, DRAWS)*joint[:, None]).sum(2)/np.maximum(count[:, None], 1)
    common = np.column_stack((100*paired(net), paired(gain)))
    result = {}
    for k, mask in layout.masks.items():
        use = mask & (count > 0)
        groups = len(np.unique(layout.group[use]))
        means = common[use].mean(0) if use.any() else None
        result[k] = dict(rows=int(mask.sum()), common_rows=int(use.sum()), common_groups=groups,
                         common_sparse=groups < 30, common_draws=int(count[mask].sum()),
                         any_draw_rows={m: v[mask].sum(0).tolist() for m, v in any_draw.items()},
                         draw_rates={m: v[mask].mean(0).tolist() if mask.any() else None
                                     for m, v in rates.items()},
                         common_free_keep_acc_pp_nll=None if means is None else means.tolist(),
                         common_free_minus_keep=None if means is None else (means[::2]-means[1::2]).tolist())
    return result


def bootstrap(groups, masks, net, repeats=REPEATS):
    """Same cluster draws for every column and panel. Compress identical row outcomes."""
    _, group = np.unique(groups, return_inverse=True)
    group = group.reshape(-1)
    n = int(group.max())+1
    membership = np.column_stack(list(masks.values()))
    patterns, cells = np.unique(np.column_stack((membership, net)), axis=0, return_inverse=True)
    cells = cells.reshape(-1)
    included, effect = patterns[:, :len(masks)], patterns[:, len(masks):]
    weights = included[:, :, None]*effect[:, None, :]
    rng = np.random.default_rng(42)
    values = np.full((repeats, len(masks), net.shape[1]), np.nan)
    for r in range(repeats):
        mult = np.bincount(rng.integers(n, size=n), minlength=n)
        w = np.bincount(cells, weights=mult[group], minlength=len(patterns))
        den = np.einsum("i,ij->j", w, included)
        sums = np.einsum("i,ijk->jk", w, weights)
        np.divide(100*sums, den[:, None], where=den[:, None] > 0, out=values[r])
    output = []
    for j in range(net.shape[1]):
        results = {}
        for i, k in enumerate(masks):
            draws = values[:, i, j]
            valid = draws[np.isfinite(draws)]
            results[k] = dict(valid=len(valid), accuracy_pp_95=None if not len(valid) else
                              np.quantile(valid, [.025, .975]).tolist())
        output.append(results)
    return output


def analyze(rows, flags, index, evidence, archived):
    layout = Layout(rows, flags, index)
    summary = dict(columns=COLUMNS, labels=LABELS, seeds=list(SEEDS), endpoints={})
    panels = dict(columns=COLUMNS, grid_order=BINS, true_order=LABELS,
                  grid_by_true_order="grid-major, true label minor", endpoints={})
    jobs, net = [], []
    for tag in TAGS:
        tables = [evidence[s, tag] for s in SEEDS]
        contrasts_by_seed = [contrasts(layout.y, t, archived[s], tag) for s, t in zip(SEEDS, tables)]
        endpoint = summary["endpoints"][tag] = dict(pairs={}, responses={})
        detail = panels["endpoints"][tag] = dict(pairs={}, responses={})
        for pair in PAIRS:
            effects = [c[pair] for c in contrasts_by_seed]
            agreement_rows = agreement(layout, effects)
            main = endpoint["pairs"][pair] = dict(agreement={k: agreement_rows[k] for k in layout.focus})
            full = detail["pairs"][pair] = dict(agreement=agreement_rows)
            for name, selection in SETS.items():
                main[name], full[name] = describe(layout, effects, selection)
            if pair in INTERVALS:
                jobs.append(main)
                net.append(np.mean([e["values"][:, 3] for e in effects], 0))
        for name, selection in SETS.items():
            response = detail["responses"][name] = responses(layout, tables, selection)
            endpoint["responses"][name] = {k: response[k] for k in layout.focus}
    for entry, ci in zip(jobs, bootstrap(layout.group, layout.focus, np.column_stack(net))):
        entry["group_bootstrap_mean"] = ci
    return summary, panels
