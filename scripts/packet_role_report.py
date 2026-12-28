"""Rebuild coverage and count calibration from anonymous bag frequencies, never packet sequences."""
from collections import Counter
import json
import math

import numpy as np

from directional_cf_report import pack, unpack
from directional_joint_report import sha
from dpti_replay import check, dump, LABELS
from packet_role_data import META, EVENTS, READOUT, TABLE
from xgnid.packet_roles import ALL, FLAGS, probe, binomial_loss

SHARDS = [f"evidence/part{j:02}.npz" for j in range(8)]
INPUTS = ["config.json","mechanics.json","evidence/bags.npz"]+SHARDS
RESULT = INPUTS+["summary.json","report.md","audit.json"]
FIELDS = META+EVENTS+READOUT+["bad","present"]
SPLITS = ("A","B","C")


def export(flow, table):
    out = {"evidence/bags.npz":pack(dict(bags=table))}
    for name, ids in zip(SHARDS,np.array_split(np.arange(len(flow["n"])),len(SHARDS))):
        out[name] = pack({k:flow[k][ids] for k in FIELDS})
    return out


def validate(v, cfg, table):
    size = cfg["rows"]
    for k in FIELDS:
        x = v[k]
        shape = (size,8) if k in ("bad","present") else (size,)
        check(x.shape == shape and x.dtype.kind in "iub" and (x>=0).all(), "Illegal count "+k)
    y,g,t,n,h,d,status = [v[k].astype(int) for k in META[:7]]
    check(np.bincount(y).tolist() == cfg["class_counts"] and np.bincount(t).tolist() == cfg["fold_rows"]
          and np.unique(g).tolist() == list(range(cfg["groups"]))
          and [len(np.unique(g[t==s])) for s in range(3)] == cfg["fold_groups"]
          and len(np.unique(8*g+y)) == cfg["groups"], "Group, class or fold drift")
    check(n.min() >= 1 and n.max() <= 20 and n.sum() == cfg["packets"]
          and int((n-1).sum()) == cfg["edges"] and (h<=n).all() and (d<=1).all()
          and not ((d==1)&(n<2)).any() and status.max()<=4, "Flow range")
    ok = status == 2
    check(v["bad"].max()<=1 and v["present"].max()<=1 and not v["bad"][ok].any()
          and not v["present"][~ok].any() and v["bad"][status==3].any(1).all()
          and v["non_tcp_nonzero"].max()<=1 and not v["non_tcp_nonzero"][status!=1].any(),
          "Input quarantine drift")
    for k in EVENTS+READOUT:
        check(not v[k][~ok].any(), "Bypass "+k)
    for k in EVENTS:
        cap = (1+d)*(1 if k=="overlap_open" else 5)
        check((v[k]<=cap).all(), "Flag bag count "+k)
    check((v["collision"]<=v["repeated"]).all() and (v["forced"]<=v["unique"]).all()
          and (v["nonlinear"]<=v["varied"]).all() and (v["moved"]<=v["varied"]).all()
          and (v["interior"]<=v["mixed"]).all(), "Role subsets")
    for k in EVENTS[5:]:
        check(not v[k][t==0].any() and (v[k]<=v["mixed"]).all(), "Reference leakage")
    for prefix,source in (("","varied"),("beyond_","nonlinear")):
        for name,cap in (("edge",n-1),("pair",np.maximum(n-2,0)),("ordered",np.ones_like(n))):
            effect = v[prefix+name]
            check((effect<=cap).all() and not effect[v[source]==0].any(), "Readout counterexample drift")
    check(table.ndim==2 and table.shape[1]==len(TABLE) and table.dtype.kind in "iu"
          and (table>=0).all() and (table[:,-1]>0).all(), "Frequency table")
    for fold in range(3):
        mask = ok & (t==fold)
        for role in range(5):
            a = table[(table[:,0]==fold)&(table[:,2]==role)].astype("i8")
            check(a[:,-1].sum()==(1+d[mask]).sum() and (a[:,-1]*a[:,3]).sum()==n[mask].sum(),
                  "Directional denominators")


def scores(table, v):
    totals, packets, sums = Counter(), Counter(), {}
    for t,d,f,n,k,p,m,c,b,h,z,rep,col,w in table.tolist():
        check(t<3 and d<2 and f<5 and 1<=n<=20 and k<=n and p+m+c<=n and b+h+z<=n
              and col<=rep<=1 and (t!=0 or p+m+c+b+h+z==0), "Invalid sufficient statistics")
        if not t:
            totals[d,f,n] += w*k
            packets[d,f,n] += w*n

    def record(key, metrics, w):
        out = sums.setdefault(key,Counter())
        for name, value in metrics.items():
            out[name] += w*value

    for t,d,f,n,k,p,m,c,b,h,z,rep,col,w in table.tolist():
        mixed = int(0 < k < n)
        bag = dict(bags=1, packets=n, negatives=int(k==0), positives=int(k==n), mixed=mixed,
                   interior=int(2<=k<=n-2), single_choice=int(bool(mixed) and min(k,n-k)==1),
                   bits=math.log2(math.comb(n,k)), repeated=rep, collision=col)
        if t:
            base = (totals[d,f,n]+1)/(packets[d,f,n]+2)
            bag["base"] = binomial_loss(n,k,base)
            bag["missing_base"] = int(not packets[d,f,n])
            for prefix,u,l,x in (("layout_",p,m,c),("",b,h,z)):
                a = probe(n,k,u,l)
                details = dict(nll=a.nll, flat=a.flat_nll, conflict_packets=x,
                        extreme_packets=(1-mixed)*n, hits=(1-mixed)*(u+l),
                        errors=l if k==n else u if k==0 else 0, anchored=mixed*int(u+l>0),
                        contradiction=mixed*int(not a.compatible), unique=mixed*int(a.unique),
                        forced=mixed*int(a.forced), unresolved=mixed*int(a.compatible and not a.unique),
                        varied=int(a.varies), nonlinear=int(a.nonlinear), moved=int(a.moved),
                        max_abs_gap=a.gap, movable=mixed*int(n>2))
                bag.update({prefix+k0:x0 for k0,x0 in details.items()})
        scope = SPLITS[t]
        for where in ("all",FLAGS[f],str(d)+"/"+FLAGS[f]):
            record(scope+"/"+where,bag,w)
            if mixed:
                record(scope+"/mixed/"+where,bag,w)
    fields = ("mixed","interior","repeated","collision","contradiction","unique","forced",
              "layout_varied","varied","nonlinear","moved")
    for t,s in enumerate(SPLITS):
        row = sums.get(s+"/all",Counter())
        for k in fields:
            check(row[k]==int(v[k][v["fold"]==t].sum()), "Flow and bag evidence differ "+k)
    for k,row in sums.items():
        if "base" in row:
            for key in ("base","nll","flat","layout_nll","layout_flat","max_abs_gap","layout_max_abs_gap"):
                row["mean_"+key] = round(row.pop(key)/row["bags"],9)
        row["bits"] = round(row["bits"],7)
    return sums


def coverage(v):
    y,t,n,h,d,st = (v[k] for k in ("label","fold","n","filled","dual","status"))
    masks = dict(all=n>0,one=n==1,two=n==2,short34=(n>=3)&(n<5),mid59=(n>=5)&(n<=9),
                 ten=n==10,other=n!=10,long11_19=(n>10)&(n<20),twenty=n==20,
                 one_way=d==0,two_way=d==1,empty=h==0,partial=(h>0)&(h<n),full=h==n)
    masks.update({k:y==i for i,k in enumerate(LABELS)})
    result = {}
    for i,s in enumerate(SPLITS):
        for name,sel in masks.items():
            m = sel & (t==i)
            result[s+"/"+name] = dict(flows=int(m.sum()), groups=len(np.unique(v["group"][m])),
                valid_tcp=int((st[m]==2).sum()), packets=int(n[m].sum()),
                edges=int((n[m]-1).sum()), windows=int(np.maximum(n[m].astype(int)-2,0).sum()),
                flows_hit={k:int(np.count_nonzero(v[k][m])) for k in EVENTS+READOUT},
                units={k:int(v[k][m].sum()) for k in EVENTS+READOUT})
    return result


def summary(v, table, cfg):
    validate(v,cfg,table)
    freq = scores(table,v)
    cover = coverage(v)
    reason = {}
    for s in ("B","C"):
        r = cover[s+"/all"]["flows_hit"]
        reason[s] = next((label for k,label in (("mixed","no_mixed_bag"),("varied","uniform_only"),
            ("nonlinear","affine_only"),("beyond_pair","no_extra_continuous_response"))
            if not r[k]), "structural_response_only")
    return dict(interpretation=reason, packet_truth_available=False, automatic_followup=False,
                protocol_counts=np.bincount(v["status"].astype(int), minlength=5).tolist(),
                non_tcp_nonzero=int(v["non_tcp_nonzero"].sum()),
                flags={k:dict(out_of_range=int(v["bad"][:,i].sum()),tcp_positive=int(v["present"][:,i].sum()))
                       for i,k in enumerate(ALL)}, coverage=cover, bags=freq)


def render(s):
    lines=["# 第二十四阶段 · 流级计数约束下的报文角色预检","",
           "只使用训练图。A 建立参照，B、C 为反复使用的训练内部探索分区。无分类评估或训练。"
           "角色指单个 TCP 标志的潜在置位，不代表已恢复真实握手角色。",
           "", "协议未知、非 TCP、有效 TCP、计数隔离、协议非法的流数依次为 "+
           " / ".join(map(str,s["protocol_counts"]))+"。非 TCP 有非零标志 "+str(s["non_tcp_nonzero"])+" 条。",
           "", "## 位置可辨识性与编码覆盖", "",
           "每格按至少一次命中的流计。仿射外指超出逐袋局部分数最佳线性缩放的响应。",
           "", "|范围|全流|有效 TCP|混合|内部计数|同模板计数冲突|差异写入|非仿射|连续两步|仿射外两步|仿射外读出|",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name,row in s["coverage"].items():
        if name.split("/")[1] not in ("all","one","two","ten","other"):
            continue
        hits = row["flows_hit"]
        cells = [row["flows"],row["valid_tcp"]]+[hits[k] for k in
            ("mixed","interior","collision","varied","nonlinear","pair","beyond_pair","beyond_ordered")]
        lines.append("|"+name+"|"+"|".join(map(str,cells))+"|")
    lines += ["", "## 跨流锚点与袋计数", "",
        "每个非空方向每种标志计一袋。极端错误分母为命中锚点的包。后三列为平均计数负对数似然，越低越好。",
        "", "|范围|袋|混合|极端错误 / 命中|混合矛盾|假设下唯一|其中待定位包被强制|频率|粗键|细键|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for split in ("B","C"):
        for key in ("all","mixed/all",*FLAGS):
            name = split+"/"+key
            z = s["bags"].get(name)
            if z:
                ratio = f"{z['errors']} / {z['hits']}" if z["hits"] else "—"
                lines.append(f"|{name}|{z['bags']}|{z['mixed']}|{ratio}|{z['contradiction']}|{z['unique']}|"
                             f"{z['forced']}|{z['mean_base']:.5f}|{z['mean_layout_nll']:.5f}|{z['mean_nll']:.5f}|")
        z = s["bags"].get(split+"/all",{})
        if z.get("errors",0) or z.get("contradiction",0):
            lines.append(f"|{split} 锚点有反例，排除普遍确定性迁移|—|—|—|—|—|—|—|—|—|")
    lines += ["","## 解释",""]+[f"- {k} 组为 {v}。" for k,v in s["interpretation"].items()]
    lines += ["","方向总数不提供混合袋中的位置排序。位置置换保持似然，单阳性等价于 softmax。"
              "条件唯一依赖跨流锚点假设。计数预测、非仿射响应和下游分类价值须分别验证。"
              "完整类别、长度、方向、载荷、冲突与等均值二项对照见 summary.json。"]
    return ("\n".join(lines)+"\n").encode()


def rebuild(files,cfg):
    check(json.loads(files["config.json"])==cfg, "Config mismatch")
    chunks = [unpack(files[k]) for k in SHARDS]
    bags = unpack(files["evidence/bags.npz"])
    check(all(set(p)==set(FIELDS) for p in chunks) and set(bags)=={"bags"}, "Unexpected public fields")
    v = {k:np.concatenate([p[k] for p in chunks]) for k in FIELDS}
    s = summary(v,bags["bags"],cfg)
    out = {k:files[k] for k in INPUTS}
    out["summary.json"] = dump(s)
    out["report.md"] = render(s)
    out["audit.json"] = dump(dict(passed=True,source_commit=cfg["source_commit"],protocol=cfg["protocol"],
        prior_results=cfg["prior_results"],state_sha256=cfg["state_sha256"],train_rows=cfg["rows"],
        updates=0,validation_reads=0,test_reads=0,interpretation=s["interpretation"],
        sha256={k:sha(v) for k,v in out.items()}))
    return out
