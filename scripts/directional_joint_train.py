"""A transaction consists of all paired arms on identical graphs."""
from pathlib import Path
import hashlib
import json
import math
import os
import random
import time

import numpy as np
import torch

from dpti_replay import check, dump
from xgnid.directional_joint import ARMS, JointOrdered

EPOCHS, BATCH, EVAL = 150, 512, 256


def seed(value=42):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)


def rng():
    return dict(python=random.getstate(), numpy=np.random.get_state(), cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def atomic(path, emit):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix+".tmp")
    with tmp.open("wb") as f:
        emit(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write(path, obj):
    atomic(path, lambda f: f.write(dump(obj)))


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def digest(state):
    h = hashlib.sha256()
    for k, t in state.items():
        h.update(k.encode())
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def order_sha(idx):
    return hashlib.sha256(idx.numpy().astype("<i8", copy=False).tobytes()).hexdigest()


def loss(scores, y):
    return -scores.gather(1, y[:, None]).mean()


def prediction_f1(y, preds):
    # Independent of the report's NumPy confusion matrix implementation.
    y, p = y.tolist(), preds.tolist()
    support, guess, tp = [0]*8, [0]*8, [0]*8
    for a, b in zip(y, p):
        support[a] += 1
        guess[b] += 1
        tp[a] += int(a == b)
    return sum(2*t/max(1, a+b) for t, a, b in zip(tp, support, guess))/8


@torch.no_grad()
def evaluate(models, val, device, stop, zero=False):
    for net in models.values():
        net.eval()
    results = {k: [] for k in models}
    for start in range(0, val.size, EVAL):
        stop()
        args, labels = val.batch(range(start, min(start+EVAL, val.size)), device)
        first = None
        for k, net in models.items():
            scores = net(*args)
            check(scores.shape == (len(labels), 8) and torch.isfinite(scores).all(), "Invalid validation")
            if zero and first is not None:
                check(torch.allclose(first, scores, rtol=1e-6, atol=1e-6) and
                      torch.equal(first.argmax(1), scores.argmax(1)), "Unequal epoch-zero predictions")
            if first is None:
                first = scores
            results[k].append(scores.cpu())
    y = val.v["y"]
    return {k: (p.argmax(1).byte(), float(loss(p.double(), y))) for k, chunks in results.items()
            for p in [torch.cat(chunks)]}


def gradient(net):
    fields = {}
    for name, module in net.named_children():
        groups = list(module.parameters())
        grads = [p.grad for p in groups if p.grad is not None]
        fields[name] = dict(total=sum(t.numel() for t in groups),
                            nonzero=sum(int(t.count_nonzero()) for t in grads))
        if name == "message":
            fields["message_paths"] = {k: sum(int(p.grad.count_nonzero()) for p in layer.parameters()
                                              if p.grad is not None)
                                       for k, layer in module.named_children()}
    paths = dict(flow_h1=net.flow_encoder.convs1, flow_h2=net.flow_encoder.convs2,
                 packet_h1=net.packet_encoder.convs1, packet_h2=net.packet_encoder.convs2,
                 ordered_edge=net.readout.edge, ordered_context=net.readout.context)
    fields["depths"] = {k: sum(int(p.grad.count_nonzero()) for p in layer.parameters()
                               if p.grad is not None) for k, layer in paths.items()}
    return fields


def verify_paths(arm, probes):
    for k in ("flow_h1", "flow_h2", "packet_h1", "packet_h2", "ordered_edge", "ordered_context"):
        check(any(v["depths"][k] > 0 for v in probes), arm+" missing active path "+k)
    for k in ("flow_encoder", "packet_encoder", "cross_layer", "readout", "fusion", "packet_pool"):
        check(any(v[k]["nonzero"] > 0 for v in probes), arm+" missing gradient "+k)
    if arm != "M0":
        required = ["output", "query"]
        if arm not in ("M1", "M7"):
            required.extend(("sender", "context"))
        for k in required:
            check(any(v["message_paths"][k] > 0 for v in probes), arm+" missing message "+k)


def cpu_state(net):
    return {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}


def verify_steps(net, opt, updates):
    bn = [int(m.num_batches_tracked) for m in net.modules() if isinstance(m, torch.nn.BatchNorm1d)]
    check(len(bn) == 8 and all(x == updates for x in bn), "BN or optimizer budget drift")
    for group in opt.param_groups:
        check(group["lr"] == .001 and group["weight_decay"] == 0 and group["eps"] == 1e-8
              and group["betas"] == (.9, .999) and not group["amsgrad"], "Optimizer settings")
    steps = [int(s["step"]) for s in opt.state.values()]
    check((not updates and not steps) or (steps and max(steps) == updates and min(steps) > 0),
          "Adam steps")
    return bn


class Race:
    path_check = staticmethod(verify_paths)

    def __init__(self, work, binding, train, val, device, stop, epochs=EPOCHS, batch=BATCH,
                 *, seed_value=42, arms=ARMS, model_factory=JointOrdered):
        self.work, self.binding = Path(work), binding
        self.train, self.val, self.device, self.stop = train, val, device, stop
        self.epochs, self.batch = epochs, batch
        self.batches = math.ceil(train.size / batch)
        check(train.size % batch != 1, "Unexpected singleton tail")
        self.marker = self.work/"checkpoint.json"
        self.seed_value = seed_value
        seed(seed_value)
        self.gen = torch.Generator().manual_seed(seed_value)
        self.model_factory = model_factory
        self.nets = {k: self.model_factory(k, seed_value) for k in arms}
        common = {digest({n: v for n, v in m.state_dict().items() if not n.startswith("message.")})
                  for m in self.nets.values()}
        added = {digest(m.message.state_dict()) for m in self.nets.values() if m.message is not None}
        check(len(common) == len(added) == 1 and all(p.requires_grad for m in self.nets.values()
              for p in m.parameters()), "Mismatched initialization or frozen path")
        self.init = dict(common=common.pop(), message=added.pop(),
                         parameters={k: sum(p.numel() for p in m.parameters()) for k, m in self.nets.items()})
        for net in self.nets.values():
            net.to(device)
        self.opts = {k: torch.optim.Adam(m.parameters(), lr=.001, foreach=False) for k, m in self.nets.items()}
        self.slot = 1
        if self.marker.exists():
            self.resume()
        else:
            self.s = dict(epoch=0, order=None, cursor=0, best={}, history=[], probes={k: [] for k in self.nets},
                          predictions={k: [] for k in self.nets}, time={k: 0. for k in self.nets},
                          peak={k: 0 for k in self.nets}, total_loss={k: 0. for k in self.nets})
            self.validate(0)
            self.save()

    @property
    def updates(self):
        return self.s["epoch"]*self.batches + math.ceil(self.s["cursor"]/self.batch)

    def check_state(self):
        s, b = self.s, self.batch
        check(0 <= s["epoch"] <= self.epochs and 0 <= s["cursor"] <= self.train.size
              and len(s["history"]) == s["epoch"]+1 and
              all(len(v) == len(s["history"]) for v in s["predictions"].values()),
              "Ledger cursor")
        if s["order"] is None:
            check(s["cursor"] == 0, "Missing order")
        else:
            check(s["epoch"] < self.epochs and (s["cursor"] % b == 0 or s["cursor"] == self.train.size)
                  and torch.equal(s["order"].sort().values, torch.arange(self.train.size)), "Order")
        for k, model in self.nets.items():
            verify_steps(model, self.opts[k], self.updates)

    def save(self):
        self.check_state()
        slot = 1-self.slot
        path = self.work/f"recovery{slot}.pt"
        obj = dict(binding=self.binding, init=self.init, sampler=self.gen.get_state(),
                   state=self.s, rng=rng(), budget=(self.epochs, self.batch),
                   networks={k: m.state_dict() for k, m in self.nets.items()},
                   optimizers={k: a.state_dict() for k, a in self.opts.items()})
        atomic(path, lambda f: torch.save(obj, f))
        best = {k: dict(epoch=v["epoch"], macro_f1=v["f1"]) for k, v in self.s["best"].items()}
        write(self.marker, dict(slot=slot, sha256=file_sha(path), epoch=self.s["epoch"],
                                cursor=self.s["cursor"], updates=self.updates, best=best))
        self.slot = slot

    def resume(self):
        marker = json.loads(self.marker.read_bytes())
        self.slot = marker["slot"]
        check(self.slot in (0, 1), "Checkpoint slot")
        path = self.work/f"recovery{self.slot}.pt"
        check(file_sha(path) == marker["sha256"], "Damaged recovery checkpoint")
        obj = torch.load(path, map_location="cpu", weights_only=False)
        check(self.binding == obj["binding"] and self.init == obj["init"]
              and (self.epochs, self.batch) == obj["budget"], "Recovery source/data/environment drift")
        self.s = obj["state"]
        for k, model in self.nets.items():
            model.load_state_dict(obj["networks"][k], strict=True)
            self.opts[k].load_state_dict(obj["optimizers"][k])
        self.check_state()
        check((marker["updates"], marker["epoch"], marker["cursor"]) ==
              (self.updates, self.s["epoch"], self.s["cursor"]), "Recovery marker")
        self.gen.set_state(obj["sampler"])
        ref = torch.Generator().manual_seed(self.seed_value)
        for j in range(1, self.s["epoch"]+1):
            check(order_sha(torch.randperm(self.train.size, generator=ref)) == self.s["history"][j]["order"],
                  "Previous order drift")
        if self.s["order"] is not None:
            check(torch.equal(torch.randperm(self.train.size, generator=ref), self.s["order"]), "Active order")
        check(torch.equal(ref.get_state(), self.gen.get_state()), "Sampler state")
        restore(obj["rng"])
        print("Resumed epoch/cursor/updates", self.s["epoch"], self.s["cursor"], self.updates, flush=True)

    def validate(self, epoch):
        s = self.s
        result = evaluate(self.nets, self.val, self.device, self.stop, zero=not epoch)
        row = dict(epoch=epoch, order=order_sha(s["order"]) if epoch else None,
                   updates=epoch*self.batches, arms={})
        for k, (p, nll) in result.items():
            f1 = prediction_f1(self.val.v["y"], p)
            s["predictions"][k].append(p)
            row["arms"][k] = dict(macro_f1=f1, wrong=int((p != self.val.v["y"]).sum()),
                                  val_nll=nll, train_nll=s["total_loss"][k]/self.train.size if epoch else None)
            if epoch and (k not in s["best"] or f1 > s["best"][k]["f1"]):
                s["best"][k] = dict(epoch=epoch, f1=f1, state=cpu_state(self.nets[k]))
            s["total_loss"][k] = 0.
        s["epoch"], s["cursor"], s["order"] = epoch, 0, None
        s["history"].append(row)
        print("Validation", epoch, {k: round(v["macro_f1"]*100, 5) for k, v in row["arms"].items()},
              flush=True)

    def step(self, k, args, y):
        net, opt = self.nets[k], self.opts[k]
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
            baseline = torch.cuda.memory_allocated(self.device)
        start = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        nll = loss(net(*args), y)
        nll.backward()
        norms = torch.stack([p.grad.detach().norm() for p in net.parameters() if p.grad is not None])
        check(torch.isfinite(nll.detach()) & torch.isfinite(norms).all(), k+" nonfinite loss or gradient")
        if self.updates < 3:
            probes = self.s["probes"][k]
            probes.append(gradient(net))
            if self.updates == 2:
                self.path_check(k, probes)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if cuda:
            torch.cuda.synchronize(self.device)
            self.s["peak"][k] = max(self.s["peak"][k], torch.cuda.max_memory_allocated(self.device)-baseline)
        self.s["time"][k] += time.perf_counter()-start
        self.s["total_loss"][k] += float(nll.detach())*len(y)

    def fit(self):
        s = self.s
        while s["epoch"] < self.epochs:
            for m in self.nets.values():
                m.train()
            if s["order"] is None:
                s["order"] = torch.randperm(self.train.size, generator=self.gen)
            while s["cursor"] < self.train.size:
                try:
                    self.stop()
                except InterruptedError:
                    self.save()
                    raise
                indices = s["order"][s["cursor"]:s["cursor"]+self.batch]
                args, y = self.train.batch(indices, self.device)
                check(torch.equal(y.cpu(), self.train.v["y"][indices]), "Pairing mismatch")
                for k in self.nets:
                    self.step(k, args, y)
                s["cursor"] += len(indices)
                count = math.ceil(s["cursor"]/self.batch)
                if count == math.ceil(self.batches/2) or count == self.batches:
                    self.save()
                if count % 50 == 0:
                    print("Completed paired batches", s["epoch"]+1, count, "/", self.batches, flush=True)
            self.validate(s["epoch"]+1)
            self.save()
        self.check_state()

    def replay(self, fresh):
        check(self.s["epoch"] == self.epochs and self.updates == self.batches*self.epochs, "Training incomplete")
        check(fresh.keys == self.val.keys and torch.equal(fresh.v["y"], self.val.v["y"]), "Fresh graph order")
        result = {}
        for k, net in self.nets.items():
            best = self.s["best"][k]
            result[k] = {}
            for tag, epoch, state in (("best", best["epoch"], best["state"]),
                                      ("last", self.epochs, cpu_state(net))):
                path = self.work/"models"/k/(tag+".pt")
                atomic(path, lambda f: torch.save(dict(state=state, arm=k, epoch=epoch,
                                                      binding=self.binding), f))
                new = self.model_factory(k, self.seed_value)
                obj = torch.load(path, map_location="cpu", weights_only=False)
                new.load_state_dict(obj["state"], strict=True)
                check(obj["binding"] == self.binding and digest(new.state_dict()) == digest(state)
                      and obj["arm"] == k and obj["epoch"] == epoch, "Model reload differs")
                p, nll = evaluate({k: new.to(self.device)}, fresh, self.device, self.stop)[k]
                check(torch.equal(p, self.s["predictions"][k][epoch])
                      and abs(nll-self.s["history"][epoch]["arms"][k]["val_nll"]) <= 1e-5,
                      k+" replay differs")
                result[k][tag] = dict(epoch=epoch, state_sha256=digest(state), nll=nll,
                                      predictions_sha256=hashlib.sha256(p.numpy().tobytes()).hexdigest())
        return result
