"""Raw-graph M0/M1/M2. The auxiliary head is called only by the training objective."""
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Batch

import flow_packet_node_training as training
import prepare_conditional_complement as sources
from xgnid.flow_packet_node_modulation import FlowPacketNodeClassifier
from xgnid.packet_pooling import ordered_mean_pool
from difficulty import ORDERED, projection, margins, score

raw, require = training.raw, training.require
ARMS = ("M0","M1","M2")
SETTINGS = {"epochs":20, "batch_size":512, "eval_batch_size":16, "sampling_seed":42, "workers":0,
            "packet_lr":1e-6, "aux_lr":1e-4, "aux_lambda":0.25}
LABELS = training.metrics.LABELS
DIRECTIONS = (("Benign","Spoofing"),("Spoofing","Benign"),("WebBased","Recon"),("Recon","WebBased"))


class Specialist(FlowPacketNodeClassifier):
    def __init__(self, source, ordered, name):
        super().__init__(source, ordered, "S0")
        for module in self.packet_relations():
            module.requires_grad_(True)
        self.aux = None
        if name != "M0":
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(42)
                self.aux = nn.Linear(64,8)

    def train(self, mode=True):
        # Updating selected weights uses autograd while keeping the locked inference path in eval mode.
        return super().train(False)

    def losses(self, batch, links):
        if self.aux is None:
            return F.nll_loss(self(batch,links), batch.y.view(-1)), None
        nodes = []
        hook = self.packet_encoder.register_forward_hook(lambda module, args, out: nodes.append(out["packet"]))
        try:
            scores = self(batch,links)
        finally:
            hook.remove()
        require(len(nodes) == 1, "Packet H2 extraction failed")
        summary = ordered_mean_pool(nodes[0], batch["packet"].batch, batch.num_graphs)
        y = batch.y.view(-1)
        return F.nll_loss(scores,y), F.cross_entropy(self.aux(summary),y,reduction="none")


def optimizer(model, settings):
    packet = [p for m in model.packet_relations() for p in m.parameters()]
    groups = [{"params":packet, "lr":settings["packet_lr"]}]
    if model.aux is not None:
        groups.append({"params":list(model.aux.parameters()), "lr":settings["aux_lr"]})
    require({id(p) for g in groups for p in g["params"]} ==
            {id(p) for p in model.parameters() if p.requires_grad}, "Optimizer scope differs")
    return torch.optim.Adam(groups, betas=(.9,.999), eps=1e-8, weight_decay=0.)


def objective(model, batch, links, weights=None):
    fused, aux = model.losses(batch,links)
    if aux is None:
        return fused
    if weights is not None:
        aux = aux * torch.as_tensor(weights, dtype=aux.dtype, device=aux.device)
    return fused + SETTINGS["aux_lambda"] * aux.mean()


def verify_probe(models, data, rows, weights, device):
    sample = rows[:16]
    batch = Batch.from_data_list([data.load(r) for r in sample])
    training.identity(batch,sample)
    links = training.topology(batch,device)
    batch = batch.to(device)
    result = {}
    for name, original in models.items():
        model = deepcopy(original).eval()
        fixed = training.frozen_digest(model)
        start = [p.detach().clone() for m in model.packet_relations() for p in m.parameters()]
        opt = optimizer(model,SETTINGS)
        fused, aux = model.losses(batch,links)
        loss = fused
        aux_gradient = None
        if aux is not None:
            w = torch.as_tensor(weights[:len(sample)], device=device, dtype=aux.dtype) if name=="M2" else 1.
            aux_loss = (w*aux).mean()
            params = [p for m in model.packet_relations() for p in m.parameters()]
            grad = torch.autograd.grad(aux_loss,params,retain_graph=True,allow_unused=True)
            aux_gradient = sum(float(g.detach().square().sum()) for g in grad if g is not None)**.5
            require(np.isfinite(aux_gradient) and aux_gradient > 0, "Auxiliary loss does not reach Packet H2")
            loss = loss + SETTINGS["aux_lambda"]*aux_loss
        loss.backward()
        opt.step()
        end = [p for m in model.packet_relations() for p in m.parameters()]
        delta = sum(float((p-q).detach().square().sum()) for p,q in zip(start,end))**.5
        require(np.isfinite(delta) and delta>0 and fixed==training.frozen_digest(model), "Probe scope/freeze differs")
        result[name] = {"packet_update_l2":delta, "aux_only_packet_gradient_l2":aux_gradient,
                        "trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad)}
    return result


def summarize(records):
    metrics = {n:training.metrics.metrics(records,n) for n in ("Ordered",*ARMS)}
    dirs = {n:{a+"->"+b:m["confusion_matrix"][LABELS.index(a)][LABELS.index(b)]
               for a,b in DIRECTIONS} for n,m in metrics.items()}
    pairs = {}
    for after,before in (("M2","M1"),("M1","M0"),("M2","M0"),*((n,"Ordered") for n in ARMS)):
        groups = {}
        for group in ("all","flow_wrong","low_margin_correct","confident_correct","hard"):
            selected = [r for r in records if group=="all" or r["flow_group"]==group or
                        (group=="hard" and r["flow_group"]!="confident_correct")]
            repaired = sum(r["predictions"][before]!=r["label"]==r["predictions"][after] for r in selected)
            regressed = sum(r["predictions"][before]==r["label"]!=r["predictions"][after] for r in selected)
            groups[group] = {"n":len(selected),"repaired":repaired,"regressed":regressed,"net":repaired-regressed}
        pairs[after+"-"+before] = {"delta_pp":100*(metrics[after]["macro_f1"]-metrics[before]["macro_f1"]),
                                   "groups":groups}
    drops = {c:100*(metrics["M2"]["per_class"][c]["f1-score"]-metrics["Ordered"]["per_class"][c]["f1-score"])
             for c in LABELS}
    passed = pairs["M2-M1"]["delta_pp"] >= .05 and metrics["M2"]["macro_f1"]>metrics["Ordered"]["macro_f1"] and min(drops.values())>=-.20
    return {"metrics":metrics,"directions":dirs,"pairs":pairs,"class_delta_M2_Ordered_pp":drops,
            "eligible_for_shuffled_control":passed}


def run(repo, graph_root, output, scratch, revision, train_rows, heads, preflight, dry):
    settings = raw.read(sources.CONFIG)
    spec = settings["validation_archive"]
    paths = [v["path"] for v in settings["seeds"]["42"]["checkpoints"].values()]
    known = {p:spec["inputs"][p] for p in paths}
    inputs = sources.archive.open_archive(repo,{**spec,"inputs":known},True)
    require(settings["seeds"]["42"]["checkpoints"]["joint_ordered"]["sha256"]==ORDERED and
            settings["seeds"]["42"]["checkpoints"]["joint_ordered"]["epoch"]==191,"Wrong Ordered")
    scratch.mkdir(parents=True,exist_ok=True)
    binding = {"revision":revision,"settings":SETTINGS,"teacher_source":"group_OOF_flow_32"}
    context = sources.context(repo,graph_root,scratch,settings,binding,inputs,42)
    _,source,refs,data,rows,device,_,original_files,lineage,before,guard = context
    require([(r["sample_id"],r["label"],r["group_id"]) for r in rows["train"]]==
            [(r["sample_id"],r["label"],r["group_id"]) for r in train_rows],"Train weights are misaligned")
    weights = np.array([r["weight"] for r in train_rows])
    ids,y,x,gold = projection(repo,"val")
    require(list(zip(ids,y.tolist()))==[(r["sample_id"],r["label"]) for r in rows["val"]],"Wrong validation order")
    val_prob = score(heads["diagnostic_only"],x)
    val_margin, val_pred = margins(val_prob,y), val_prob.argmax(1)
    models = {n:Specialist(source,refs["joint_ordered"],n).to(device).eval() for n in ARMS}
    fixed = {n:training.frozen_digest(m) for n,m in models.items()}
    require(raw.state_digest(models["M1"].state_dict())==raw.state_digest(models["M2"].state_dict()),
            "M1/M2 initial state differs")
    def verify_frozen():
        sources.locked.verify_frozen(source,refs,before)
        sources.frozen.evaluation.verify_inputs(original_files)
        require(guard["test"]==0 and all(training.frozen_digest(m)==fixed[n] for n,m in models.items()),
                "Frozen tensor or BN change, or test graph access")
    def evaluate(current, epoch):
        records, measured = training.evaluate(current,data,rows["val"],SETTINGS,device,output,"validation_"+str(epoch))
        if epoch==0:
            require(all([r["predictions"][n] for r in records]==gold for n in current),"Zero epoch differs")
        return records,measured
    if dry:
        evaluate(models,0)
        probe = verify_probe(models,data,rows["train"],weights,device)
        verify_frozen()
        raw.write(output/"preflight.json",{"passed":True,"validation_exact_each":len(ids),"gradient_probe":probe,
                  "frozen_digests":fixed,"formal_updates":0,"raw_graph_reads":guard})
        return

    def loss(name, model, batch, links, indices):
        return objective(model,batch,links,weights[indices] if name=="M2" else None)
    state = training.fit(models,data,rows,SETTINGS,{**binding,"source":lineage,"preflight":preflight},
                         device,output,optimizer_fn=optimizer,evaluate_fn=evaluate,loss_fn=loss)
    require(state["completed_epoch"]==20 and state["updates"]==4220,"Incomplete budget")
    for n,m in models.items():
        m.load_state_dict(state["best"][n]["state"])
    selected,_ = evaluate(models,"selected")
    for n in models:
        require([r["predictions"][n] for r in selected]==state["best"][n]["predictions"],"Best replay differs")
    for i,r in enumerate(selected):
        r["predictions"]["Ordered"] = int(gold[i])
        r.update(flow_pred=int(val_pred[i]),flow_margin=float(val_margin[i]),
                 flow_group=("flow_wrong" if val_pred[i]!=y[i] else
                             "low_margin_correct" if val_margin[i]<=.20 else "confident_correct"))
    verify_frozen()
    summary = summarize(selected)
    summary.update(best_epochs={n:state["best"][n]["epoch"] for n in ARMS},updates_each=state["updates"],
                   last=state["history"][-1]["validation"],raw_graph_reads=guard)
    raw.save_predictions(output/"selected_validation.jsonl.gz",selected)
    raw.write(output/"summary.json",summary)
    lines = ["# Flow 难例指导 Packet 的 seed42 验证", "", "| 模型 | 最佳轮 | Macro-F1 (%) |",
             "|---|---:|---:|"]
    for n,m in summary["metrics"].items():
        lines.append(f"| {n} | {summary['best_epochs'].get(n,0)} | {100*m['macro_f1']:.6f} |")
    main = summary["pairs"]["M2-M1"]
    lines.extend(["",f"M2−M1 为 {main['delta_pp']:+.6f} 个百分点。", "",
                  "| 验证分层 | 样本数 | 修复 | 退步 | 净变化 |","|---|---:|---:|---:|---:|"])
    for label,counts in main["groups"].items():
        lines.append(f"| {label} | {counts['n']} | {counts['repaired']} | {counts['regressed']} | {counts['net']} |")
    lines += ["", "类内打乱对照晋级判定为 "+str(summary["eligible_for_shuffled_control"])+"。"]
    (output/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
