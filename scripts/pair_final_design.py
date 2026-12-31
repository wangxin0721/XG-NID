"""Ablations of existing paths. No extra weights, losses or fitted gates."""
import torch

from directional_joint_train import Race
from dpti_replay import check
from row_replication_report import INITIAL, verify_updates
from xgnid.directional_joint import JointOrdered
from xgnid.fusion_gate_control import EqualFusionHead
from xgnid.paired_fusion import PairedHead, PairedOrdered

SEED = 42


def spec(residual="M2", readout="ordered", gate=True, z2=True):
    # "M2" is the original PairedHead bypass, independently of the Z2 switch.
    return dict(residual=residual, readout=readout, gate=gate, z2=z2)


ARMS = {
    "M0": spec(z2=False),
    "Equal": spec(readout="off", gate=False),
    "D32": spec(readout="off"),
    "M2": spec(),
    "Add": spec("Add"),
    "Row": spec("Row"),
    "Uniform": spec("Uniform"),
    "NoGate": spec("Uniform", gate=False),
    "NoOrder": spec("Pair", "off"),
    "Single": spec("Pair", "single"),
    "Point": spec("Pair", "pointwise"),
    "Pair": spec("Pair"),
}
CORE = ("M2", "Add", "Row", "Uniform")
CONTROLS = tuple(k for k in ARMS if k != "Pair")
PAIRS = tuple(("Pair", k) for k in CORE + tuple(k for k in CONTROLS if k not in CORE)) + (
    ("D32", "Equal"), ("M2", "D32"), ("M2", "M0"), ("Uniform", "NoGate"),
    ("NoOrder", "D32"), ("Single", "NoOrder"), ("Point", "Single"),
    ("Add", "M2"), ("Row", "M2"), ("Uniform", "M2"))
INTERACTION = "(Pair-M2)-(NoOrder-D32)"
PARAMETERS = {k: 869000 if s["z2"] else 867000 for k, s in ARMS.items()}


def expected(s):
    components = dict(message=2000 if s["z2"] else 0,
                      gate=1664 if s["gate"] else 0,
                      readout=dict(off=0, single=3200, pointwise=3728, ordered=3728)[s["readout"]],
                      residual=0 if s["residual"] == "M2" else 2304)
    return dict(total=840520-2000-1664-3728+sum(components.values()), **components)


ADAM = {k: expected(s) for k, s in ARMS.items()}


class EqualControl(PairedHead):
    """Use the historical half/half projections without evaluating the dynamic gate."""
    def inputs(self, flow, packet):
        f, p = self.flow_projection(flow), self.packet_projection(packet)
        return f, p, torch.full_like(f, .5), .5*f + .5*p

    def forward(self, flow, packet):
        if self.arm == "M2":
            return EqualFusionHead.forward(self, flow, packet)
        return super().forward(flow, packet)


def build_model(arm, seed):
    check(seed == SEED and arm in ARMS, "Unregistered arm or seed")
    s = ARMS[arm]
    if not s["gate"] or not s["z2"]:
        net = JointOrdered("M2" if s["z2"] else "M0", seed)
        head = PairedHead if s["gate"] else EqualControl
        net.fusion = head(net.fusion, s["residual"])
    else:
        net = PairedOrdered(s["residual"], seed)
    if s["readout"] == "off":
        net.skip_ordered = True
    elif s["readout"] != "ordered":
        net.readout.mode = s["readout"]
    return net


def verify_init(init):
    check((init["common"], init["message"]) == INITIAL[SEED]
          and init["parameters"] == PARAMETERS, "Unexpected S42 initialization or model size")


def verify_paths(k, probes):
    """The registered bypasses must remain inactive. Never fabricate positive gradients."""
    s = ARMS[k]
    check(len(probes) == 3, "Three paired probe steps required")
    for name in ("flow_encoder", "packet_encoder", "cross_layer", "packet_pool", "fusion", "readout"):
        live = name != "readout" or s["readout"] != "off"
        check(any(v[name]["nonzero"] > 0 for v in probes) == live, k+" bad path "+name)
    for name in ("flow_h1", "flow_h2", "packet_h1", "packet_h2", "ordered_edge", "ordered_context"):
        live = {"ordered_edge": s["readout"] != "off",
                "ordered_context": s["readout"] in ("ordered", "pointwise")}.get(name, True)
        check(any(v["depths"][name] > 0 for v in probes) == live, k+" bad gradient "+name)
    check(all(("message_paths" in v) == s["z2"] for v in probes), "Z2 presence")
    if s["z2"]:
        for name in ("output", "context", "sender", "query"):
            check(any(v["message_paths"][name] > 0 for v in probes), k+" Z2 gradient "+name)


def verify_probes(k, probes):
    verify_updates(ARMS[k]["residual"], probes)
    check(all((v["gate_write"] > 0) == ARMS[k]["gate"] for v in probes),
          k+" gate activity changed")


def participation(net, opt):
    def used(module):
        return 0 if module is None else sum(p.numel() for p in module.parameters() if p in opt.state)
    return dict(total=used(net), message=used(net.message), gate=used(net.fusion.gate),
                readout=used(net.readout), residual=used(net.fusion.residual))


class FinalRace(Race):
    path_check = staticmethod(verify_paths)

    def step(self, k, args, y):
        super().step(k, args, y)
        if self.updates < 3:
            head = self.nets[k].fusion
            module = head.residual
            probes = self.s["probes"][k]
            with torch.no_grad():
                probes[-1]["fusion_update"] = [int(t.count_nonzero()) for t in
                                               (module.write, *(module.scale-1), *module.offset)]
                probes[-1]["gate_write"] = sum(int(p.count_nonzero()) for p in head.gate[-1].parameters())
            if self.updates == 2:
                verify_probes(k, probes)
                check(participation(self.nets[k], self.opts[k]) == ADAM[k], k+" unexpected Adam paths")
