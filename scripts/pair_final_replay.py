"""Frozen interventions on the existing Pair only, with downstream recomputation."""
import numpy as np
import torch

from directional_cf_inputs import frozen
from directional_cf_report import pack, unpack
from directional_joint_report import paired, matrix, metrics
from dpti_replay import check
from pair_final_design import ARMS, SEED, build_model
from row_replication_replay import TAGS, BASE

VIEWS = {k: ("ii",) if s["residual"] == "M2" else BASE for k, s in ARMS.items()}
PARTS = {(tag, k): [f"frozen/{tag}_{k}_{i}.npz" for i in range(1 if len(v) == 1 else 4)]
         for tag in TAGS for k, v in VIEWS.items()}
SWITCHES = ("native", "Row", "Uniform", "half_direct", "half_both", "NoOrder", "Single", "Point")
FIXED = {tag: f"frozen/{tag}_pair_switches.npz" for tag in TAGS}


@torch.no_grad()
def switch_batch(net, args):
    """Reuse the exact pre-transition summary. No subtraction of rounded residuals."""
    heads, base, steps = [], [], []
    hooks = [net.fusion.register_forward_pre_hook(lambda _, x: heads.append(x)),
             net.cross_layer.register_forward_hook(lambda _, x, value: base.append(value)),
             net.readout.register_forward_pre_hook(lambda _, x: steps.append(x))]
    try:
        native = net(*args)
    finally:
        for h in hooks:
            h.remove()
    check(len(heads) == len(base) == len(steps) == 1 and not net.training
          and net.readout.mode == "ordered" and net.fusion.arm == "Pair", "Unexpected Pair path")
    flow, packet = heads[0]
    head = net.fusion
    f, p, gate, z = head.inputs(flow, packet)
    r = head.residual
    write = r(f, p, gate, "Pair")
    check(torch.equal(native, head.classify(z + write)), "Native D32 replay mismatch")
    uniform = r(f, p, gate, "Uniform")
    half = .5*f + .5*p
    scores = [native, head.classify(z + r(f, p, gate, "Row")), head.classify(z + uniform),
              head.classify(half + write), head.classify(half + uniform),
              head(flow, base[0])[0]]
    query, features, lengths = steps[0]
    owner = torch.repeat_interleave(torch.arange(len(lengths), device=lengths.device), lengths)
    contexts = torch.bincount(owner[features[:, -1].bool()], minlength=len(lengths))
    try:
        for mode in ("single", "pointwise"):
            net.readout.mode = mode
            delta, _ = net.readout(query, features, lengths)
            scores.append(head(flow, base[0]+delta)[0])
    finally:
        net.readout.mode = "ordered"
    return torch.stack(scores, 1), torch.stack((lengths, contexts), 1)


@torch.no_grad()
def switch_replay(race, fresh, refs):
    files = {}
    batch = race.binding["eval_batch"]
    for tag, path in FIXED.items():
        ref = refs["Pair"][tag]
        obj = torch.load(race.work/"models"/"Pair"/(tag+".pt"), map_location="cpu", weights_only=True)
        check(obj["binding"] == race.binding and obj["epoch"] == ref["epoch"]
              and obj["arm"] == "Pair", "Wrong Pair endpoint")
        net = build_model("Pair", SEED)
        net.load_state_dict(obj["state"], strict=True)
        net.requires_grad_(False).eval().to(race.device)
        frozen(net, ref)
        chunks = []
        for start in range(0, fresh.size, batch):
            race.stop()
            args, _ = fresh.batch(range(start, min(start+batch, fresh.size)), race.device)
            score, count = switch_batch(net, args)
            chunks.append((score.cpu(), count.int().cpu()))
        frozen(net, ref)
        score, count = (torch.cat(col).numpy() for col in zip(*chunks))
        files[path] = pack(dict(scores=score, counts=count))
    return files


def read_switches(item, tag, rows, pred, nll):
    record = unpack(item[FIXED[tag]])
    s, counts = record["scores"], record["counts"]
    check(set(record) == {"scores", "counts"} and s.dtype == np.float32
          and s.shape == (len(rows), len(SWITCHES), 8)
          and counts.dtype == np.int32 and counts.shape == (len(rows), 2),
          "Invalid switch archive")
    s = s.astype(float)
    y, n = rows[:, 0], rows[:, 2]
    edges, two = counts.T
    check((counts >= 0).all() and (edges <= n-1).all() and (two <= np.maximum(0, edges-1)).all()
          and np.isfinite(s).all() and (s <= 0).all()
          and np.allclose(np.exp(s).sum(2), 1., atol=1.e-6, rtol=0), "Invalid transition evidence")
    p = s.argmax(2)
    lp = s[np.arange(len(rows)), :, y]
    check(np.array_equal(pred, p[:, 0]) and abs(lp[:, 0].mean()+nll) <= 1.e-5,
          "Native switch replay differs")
    check(np.allclose(s[edges == 0, 5], s[edges == 0, 0], atol=1e-6, rtol=0)
          and np.allclose(s[two == 0, 6:], s[two == 0, :1], atol=1e-6, rtol=0),
          "Unavailable transition altered logits")
    views = {}
    for j, name in enumerate(SWITCHES[1:], 1):
        gain = lp[:, 0] - lp[:, j]
        change = np.abs(np.exp(s[:, j])-np.exp(s[:, 0])).max(1) > 1.e-6
        use = {"NoOrder": edges > 0, "Single": two > 0, "Point": two > 0}.get(name, n > 0)

        def compare(mask):
            if not mask.any():
                return None
            return dict(n=int(mask.sum()), changed=int(change[mask].sum()), nll_gain=float(gain[mask].mean()),
                        **paired(y[mask], pred[mask], p[mask, j]))
        delta = metrics(matrix(y, pred))["macro_f1"] - metrics(matrix(y, p[:, j]))["macro_f1"]
        views[name] = dict(all=compare(n > 0), eligible=compare(use), delta_pp=100*delta)
    return dict(edges=int(edges.sum()), contexts=int(two.sum()), with_edge=int((edges > 0).sum()),
                with_context=int((two > 0).sum()), views=views), counts
