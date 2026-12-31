"""Passive per-step EMA, end-of-epoch snapshots and train-only BN recalibration."""
import gzip

import torch

import directional_joint_report as joint
from directional_joint_train import atomic, cpu_state, digest, evaluate, loss, order_sha
from dpti_replay import check, dump
from pair_final_design import ADAM, FinalRace, participation
from row_replication_report import INITIAL
from xgnid.paired_fusion import PairedOrdered

ARMS = {"M2": "M2", "Pair": "Pair"}
PARAMETERS = {k: 869000 for k in ARMS}
TRACES = {k: "validation/"+k+".u8.gz" for k in ARMS}
TAGS = ("last", "best", "ema", "swa")
SCORES = {(k, t): f"validation/{k}.{t}.logp.f32.gz" for k in ARMS for t in TAGS}


def verify_init(seed, init):
    check(seed == 42 and (init["common"], init["message"]) == INITIAL[42]
          and init["parameters"] == PARAMETERS, "Wrong M2/Pair starting state")


def params(net):
    return {n: p.detach() for n, p in net.named_parameters()}


class AverageRace(FinalRace):
    def __init__(self, work, cfg, train, val, device, stop):
        check(1 <= cfg["tail"] <= cfg["epochs"] and cfg["seed"] == 42
              and cfg["arms"] == ARMS and train is not val, "Invalid paired experiment")
        super().__init__(work/"seed42", cfg, train, val, device, stop, cfg["epochs"], cfg["batch"],
                         seed_value=42, arms=ARMS, model_factory=PairedOrdered)
        verify_init(42, self.init)

    @property
    def window(self):
        return range(self.epochs-self.binding["tail"]+1, self.epochs+1)

    def snapshot(self, k, epoch):
        return self.work/"tail"/k/f"{epoch:03d}.pt"

    def validate(self, epoch):
        super().validate(epoch)
        if not epoch:
            self.s["ema"] = {k: {n: p.clone() for n, p in params(m).items()} for k, m in self.nets.items()}
            self.s["ema_steps"] = dict.fromkeys(self.nets, 0)
        for k, net in self.nets.items():
            row = self.s["history"][-1]["arms"][k]
            row.update(ema_steps=self.s["ema_steps"][k], ema_sha256=digest(self.s["ema"][k]))
            if epoch in self.window:
                state = cpu_state(net)
                atomic(self.snapshot(k, epoch), lambda f: torch.save(state, f))
                row["tail_state_sha256"] = digest(state)

    def step(self, k, args, y):
        super().step(k, args, y)
        # Detached storage, no draws from the training RNG and no BN buffers.
        with torch.no_grad():
            for n, p in self.nets[k].named_parameters():
                self.s["ema"][k][n].lerp_(p, 1.-self.binding["ema_decay"])
        self.s["ema_steps"][k] += 1

    def check_state(self):
        super().check_state()
        for k, net in self.nets.items():
            ema = self.s["ema"][k]
            check(self.s["ema_steps"][k] == self.updates and list(ema) == list(params(net))
                  and all(ema[n].shape == p.shape and ema[n].dtype == p.dtype
                          for n, p in net.named_parameters()), "EMA recovery mismatch")
            if not self.s["cursor"]:
                check(digest(ema) == self.s["history"][-1]["arms"][k]["ema_sha256"], "EMA ledger drift")

    def resume(self):
        super().resume()
        for k, shadow in self.s["ema"].items():
            self.s["ema"][k] = {n: p.to(self.device) for n, p in shadow.items()}
            for epoch in self.window:
                if epoch <= self.s["epoch"]:
                    self.tail_state(k, epoch)

    def tail_state(self, k, epoch):
        state = torch.load(self.snapshot(k, epoch), map_location="cpu", weights_only=True)
        check(digest(state) == self.s["history"][epoch]["arms"][k]["tail_state_sha256"],
              "Damaged SWA source")
        return state

    def swa(self, k):
        # Reconstruct from committed epochs only. An interrupted validation can leave an uncommitted file.
        check(self.s["epoch"] == self.epochs, "Incomplete averaging window")
        result = {n: torch.zeros(p.shape, dtype=torch.float64) for n, p in self.nets[k].named_parameters()}
        for epoch in self.window:
            self.stop()
            state = self.tail_state(k, epoch)
            for n, total in result.items():
                total.add_(state[n])
        return {n: v.div_(len(self.window)).to(p.dtype)
                for (n, v), p in zip(result.items(), self.nets[k].parameters())}

    @torch.no_grad()
    def recalibrate(self, k, weights):
        model = self.model_factory(k, 42).to(self.device).eval()
        check(list(weights) == list(params(model)), "Averaging must exclude buffers")
        for n, p in model.named_parameters():
            p.copy_(weights[n])
        before = digest(weights)
        check(digest(params(model)) == before, "Average copy drift")
        layers = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm1d)]
        check(len(layers) == 8, "BN topology drift")
        for bn in layers:
            bn.reset_running_stats()
            bn.momentum = None
            bn.train()
        seen = []
        for start in range(0, self.train.size, self.batch):
            self.stop()
            indices = range(start, min(start+self.batch, self.train.size))
            args, _ = self.train.batch(indices, self.device)
            check(torch.isfinite(model(*args)).all(), "Nonfinite recalibration")
            seen.extend(indices)
        model.eval()
        counts = [int(bn.num_batches_tracked) for bn in layers]
        check(counts == [self.batches]*8 and seen == list(range(self.train.size))
              and all(torch.isfinite(bn.running_mean).all() and torch.isfinite(bn.running_var).all()
                      and (bn.running_var >= 0).all() for bn in layers)
              and digest(params(model)) == before, "BN calibration drift")
        proof = dict(partition="train", count=len(seen), order=order_sha(torch.tensor(seen)),
                     batches=counts, parameters_before=before, parameters_after=digest(params(model)),
                     buffers=digest(dict(model.named_buffers())), state_sha256=digest(model.state_dict()))
        return model, proof

    @torch.no_grad()
    def scores(self, k, tag, fresh, expected):
        obj = torch.load(self.work/"models"/k/(tag+".pt"), map_location="cpu", weights_only=False)
        net = self.model_factory(k, 42)
        net.load_state_dict(obj["state"], strict=True)
        check(obj["arm"] == k and obj["binding"] == self.binding and obj["epoch"] == expected["epoch"]
              and digest(net.state_dict()) == expected["state_sha256"], "Endpoint reload drift")
        net.to(self.device).eval()
        pieces = []
        bs = self.binding["eval_batch"]
        for i in range(0, fresh.size, bs):
            self.stop()
            args, _ = fresh.batch(range(i, min(i+bs, fresh.size)), self.device)
            pieces.append(net(*args).cpu())
        scores = torch.cat(pieces)
        check(scores.dtype == torch.float32 and scores.shape == (fresh.size, 8)
              and joint.sha(scores.argmax(1).byte().numpy().tobytes()) == expected["predictions_sha256"]
              and abs(float(loss(scores.double(), fresh.v["y"]))-expected["nll"]) <= 1e-5,
              "Reloaded validation predictions drift")
        return gzip.compress(scores.numpy().astype("<f4").tobytes(), mtime=0)

    def export(self, fresh, conditions, mark):
        mark("native_replay")
        refs = self.replay(fresh)
        files = joint.evidence(self, refs, conditions, self.binding["preparation_seconds"], traces=TRACES)
        proof = {}
        for k, net in self.nets.items():
            adam = participation(net, self.opts[k])
            check(adam == ADAM[k], "Unexpected parameter participation")
            proof[k] = dict(adam=adam, window=list(self.window))
            for tag in TAGS:
                mark(k+"_"+tag)
                if tag in ("last", "best"):
                    item = refs[k][tag]
                else:
                    weights = self.s["ema"][k] if tag == "ema" else self.swa(k)
                    new, item = self.recalibrate(k, weights)
                    pred, nll = evaluate({k: new}, self.val, self.device, self.stop)[k]
                    item.update(epoch=self.epochs, nll=nll, predictions_sha256=joint.sha(pred.numpy().tobytes()))
                    proof[k][tag] = item
                    state = cpu_state(new)
                    obj = dict(state=state, arm=k, epoch=self.epochs, binding=self.binding)
                    atomic(self.work/"models"/k/(tag+".pt"), lambda f: torch.save(obj, f))
                    del new, weights
                files[SCORES[k, tag]] = self.scores(k, tag, fresh, item)
            check(digest(net.state_dict()) == refs[k]["last"]["state_sha256"], "Live network changed")
        self.check_state()
        files["averages.json"] = dump(proof)
        return files
