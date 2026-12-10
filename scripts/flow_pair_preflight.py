"""Train-only, capped Flow-neighbour pairing for the frozen Ordered representation."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
import torch

from diagnose_ordered_packet_rescue import CONDITIONAL, PHASE, PRE, LABELS, TEMPORAL, snapshot, canonical_sha, require

OUT = 'flow_pair_preflight_v1'
ORDERED = '4d748e8aa315a171cb2f3ee5e5bc88b3b4696582fc35a2ae22acaad4ad417c2c'
COHORT = 'ff1a3154aefffe0987c4eb4ad325af34710d96b9e0a762609f2298fc0ce06755'
W, R = LABELS.index('WebBased'), LABELS.index('Recon')
CAP = 6
ROOT = Path(__file__).resolve().parents[1]


def load(repo):
    inputs = {}
    def read(rev, folder, *names):
        a = snapshot(repo, 'origin', rev, folder, names)
        inputs.update({rev+'/'+folder+'/'+k:v['sha256'] for k,v in a.verified.items()})
        return a

    a = read(CONDITIONAL, PHASE, 'projected_train.pt', 'projected_train_receipt.json')
    c = a.tensor('projected_train.pt')
    r = a.json('projected_train_receipt.json')
    ids, labels, binding = c['ids'], c['labels'], c['binding']
    require(len(set(ids)) == len(ids) == len(labels) == r['samples'] == 107621 and
            binding == r['binding'] and r['partition'] == 'train' and r['only_frozen_coordinates'] and
            r['source_projection_max_difference'] == 0 and r['sha256'] == a.verified['projected_train.pt']['sha256']
            and binding['backbone_seed'] == 42 and binding['source_weights']['joint_ordered'] == ORDERED and
            canonical_sha(list(zip(ids, labels))) == binding['sample_identity_sha256']['train'] == COHORT,
            'Training projection identity or provenance differs')
    g = read(PRE, 'flow_hard_packet_v1_preflight', 'train_oof.jsonl.gz')
    v = read(TEMPORAL, 'packet_temporal_specialization_v1', 'coverage/train.jsonl.gz','coverage/train_receipt.json')
    cov = v.json('coverage/train_receipt.json')
    require(cov['binding']['cohort_sha256'] == COHORT and cov['binding']['source']['source_weights']['joint_ordered'] == ORDERED
            and cov['sha256'] == v.verified['coverage/train.jsonl.gz']['sha256'], 'Window source mismatch')
    def align(rows):
        by_id = {row['sample_id']:row for row in rows}
        require(len(rows) == len(by_id) == len(ids) and set(ids) == set(by_id), 'Missing or repeated ID')
        require(all(by_id[s]['label'] == y for s,y in zip(ids,labels)), 'Label mismatch')
        return [by_id[s] for s in ids]
    group = [row['group_id'] for row in align(g.rows('train_oof.jsonl.gz'))]
    require(all(isinstance(x,str) and x.strip() for x in group), 'Empty group')
    rows = align(v.rows('coverage/train.jsonl.gz'))
    require(all(sum(t['segment_lengths']) == t['nodes'] and
                sum(max(0,n-1) for n in t['segment_lengths']) == t['valid_links'] for t in rows), 'Invalid window counts')
    features = {}
    for key in ('flow','packet'):
        x = c['features'][key].detach().cpu().numpy().astype(np.float64)
        require(x.shape == (len(ids),32) and np.isfinite(x).all(), 'Invalid '+key)
        scale = x.std(axis=0)
        features[key] = (x-x.mean(axis=0))/np.where(scale>0,scale,1.)
    return (ids,np.asarray(labels),np.asarray(group),np.array([t['valid_links'] for t in rows]),
            np.array([t['nodes'] for t in rows]),features,inputs)


def dist(x,a,b):
    return np.sqrt(np.mean((x[a]-x[b])**2,axis=-1))


def distribution(values):
    if not len(values):
        return {}
    return {k:round(float(v),8) for k,v in zip(('min','p25','median','p75','max','mean'),
               [*np.percentile(values,[0,25,50,75,100]),np.mean(values)])}


def nearest(ids,x,groups,anchors,targets,reverse,cap=CAP):
    # targets are in lexical sample_id order, so argmin breaks exact ties by ID.
    result = {}
    used = np.zeros(len(targets),dtype=int)
    target_groups = groups[targets]
    pos = {t:i for i,t in enumerate(targets)}
    for start in range(0,len(anchors),64):
        batch = anchors[start:start+64]
        distances = cdist(x[batch],x[targets],metric='sqeuclidean')
        for a,d in zip(batch,distances):
            d[(target_groups == groups[a]) | (used >= cap)] = np.inf
            for t in reverse.get(a,()):
                d[pos[t]] = np.inf
            j = int(np.argmin(d))
            if np.isfinite(d[j]):
                result[a] = int(targets[j])
                used[j] += 1
    return result


def controls(h, bucket, groups, reverse, rng):
    # Conditional randomization of the *same* partner slots. No Flow coordinates.
    strata = defaultdict(list)
    for a,t in h.items():
        strata[int(bucket[t])].append(a)
    c = {}
    def legal(a,t):
        return groups[a] != groups[t] and t not in reverse.get(a,())
    for anchors in strata.values():
        slots = np.array([h[a] for a in anchors])
        rng.shuffle(slots)
        for i,a in enumerate(anchors):
            if legal(a,slots[i]):
                continue
            for j in rng.permutation(len(slots)):
                if legal(a,slots[j]) and legal(anchors[j],slots[i]):
                    slots[i],slots[j] = slots[j],slots[i]
                    break
        for a,t in zip(anchors,slots):
            if legal(a,t):
                c[a] = int(t)
    return c


def rows_blob(rows):
    stream = io.BytesIO()
    with gzip.GzipFile(filename='',fileobj=stream,mode='wb',mtime=0) as f:
        for row in rows:
            f.write((json.dumps(row,separators=(',',':'),ensure_ascii=True)+'\n').encode())
    return stream.getvalue()


def histogram(values):
    return {str(k):int(v) for k,v in sorted(Counter(map(int,values)).items())}


def run(repo, reuse_caps=(CAP, CAP), min_partners=None):
    ids,y,groups,windows,nodes,features,inputs = load(repo)
    bucket = np.digitize(windows,[1,2,4,8])
    reverse = {arm:defaultdict(set) for arm in ('H','C')}
    counts = {arm:Counter() for arm in reverse}
    records,stats = [],{}
    for k,(source,target) in enumerate(((W,R),(R,W))):
        cap = reuse_caps[k]
        pool = sorted(np.flatnonzero(y==source),key=lambda i:ids[i])
        anchors = sorted(pool,key=lambda i:(hashlib.sha256(('42:'+ids[i]).encode()).digest(),ids[i]))
        targets = np.array(sorted(np.flatnonzero(y==target),key=lambda i:ids[i]))
        h = nearest(ids,features['flow'],groups,anchors,targets,reverse['H'],cap)
        c = controls(h,bucket,groups,reverse['C'],np.random.default_rng(42+k))
        active = [a for a in anchors if a in c]
        aa,hh,cc = [np.array(ix,dtype=int) for ix in (active,[h[a] for a in active],[c[a] for a in active])]
        key = LABELS[source]+' -> '+LABELS[target]
        pos_rng = np.random.default_rng(4200+k)
        require(len(set(groups[pool]))>1, 'No cross-group positive')
        positives = {}
        # Keep the seeded positive for each anchor fixed even if a negative is missing.
        for a in anchors:
            while True:
                t = pool[int(pos_rng.integers(len(pool)))]
                if groups[t]!=groups[a]:
                    positives[a] = t
                    break
        pp = [positives[a] for a in active]
        positive = dist(features['packet'],aa,np.array(pp,dtype=int))
        result = {}
        for arm,partners in [('H',hh),('C',cc)]:
            sim = 1/(1+dist(features['flow'],aa,partners))
            margin = dist(features['packet'],aa,partners)-positive
            uses = Counter(map(int,partners))
            effective = len(partners)**2/sum(v*v for v in uses.values()) if uses else 0
            require(max(uses.values(),default=0)<=cap and np.all(groups[aa]!=groups[partners]) and
                    np.all(y[partners]==target), 'Partner constraint failed')
            for a,t in zip(aa,partners):
                require(t not in reverse[arm][a], 'Duplicate unordered pair')
                reverse[arm][t].add(a)
            counts[arm].update(uses)
            result[arm] = dict(flow_similarity=distribution(sim),packet_margin=distribution(margin),
                packet_negative_closer=int((margin<0).sum()),distinct=len(uses),effective_partners=round(effective,2),
                reuse=histogram([uses[t] for t in targets]),max_reuse=max(uses.values(),default=0),
                top_one_percent_active_share=round(sum(sorted(uses.values(),reverse=True)[:int(np.ceil(len(uses)*.01))])/max(1,len(partners)),6),
                target_windows=histogram(windows[partners]),target_nodes=histogram(nodes[partners]))
        matched_slots = Counter(hh)==Counter(cc)
        balanced = matched_slots and np.array_equal(bucket[hh],bucket[cc])
        for a,t,u,p in zip(aa,hh,cc,pp):
            records.append(dict(direction=key,anchor=ids[a],H=ids[t],C=ids[u],positive=ids[p],
                                groups=[str(groups[i]) for i in (a,t,u,p)],windows=list(map(int,windows[[a,t,u]]))))
        coverage = len(active)/len(pool)
        minimum = min(len(pool),len(targets))/3 if min_partners is None else min_partners
        gates = dict(coverage=coverage>=.90, window_match=balanced, both_arms_have_all_H_matches=h.keys()==c.keys(),
                     H_closer=bool(len(active) and result['H']['flow_similarity']['mean']>result['C']['flow_similarity']['mean']),
                     sufficient_diversity=all(r['distinct']>=minimum for r in result.values()))
        stats[key] = dict(anchors=len(pool),target_pool=len(targets),paired=len(active),coverage=coverage,
                          unmatched_H=len(pool)-len(h),unmatched_control=len(h)-len(c),same_partner=int((hh==cc).sum()),
                          anchor_windows=histogram(windows[aa]),anchor_nodes=histogram(nodes[aa]),gates=gates,**result)
        if min_partners is not None:
            stats[key].update(reuse_cap=cap, min_distinct_partners=min_partners, same_anchor_ids=h.keys()==c.keys(),
                              same_partner_multiset=matched_slots, same_window_bucket_per_anchor=bool(np.array_equal(bucket[hh],bucket[cc])))
    reuse = [dict(sample_id=ids[i],label=LABELS[y[i]],H=counts['H'][i],C=counts['C'][i])
             for i in sorted(np.flatnonzero(np.isin(y,[W,R])),key=lambda i:ids[i])]
    passed = all(all(r['gates'].values()) for r in stats.values())
    summary = dict(seed=42,epoch=191,ordered_sha256=ORDERED,train_identity_sha256=COHORT,train_samples=len(ids),
                   labels=LABELS,source_sha256=inputs,internal_holdout=False,standardization='all training flows, population SD',
                   directions=stats,feasible=passed,model_updates=0,validation_reads=0,test_reads=0)
    return summary,records,reuse


def report(s):
    lines=['# Flow 引导的训练集难样本配对预检','',
           '固定 seed42 Ordered 第 191 轮，读取 107,621 条训练流的融合前 D32 Flow、Packet 投影。Packet 读出包含原 Ordered 上下文。全训练集逐维标准化，本轮未设内部留出。','',
           '| 锚点 → 对侧 | 可配 / 总数 | H 平均相似度 | C 平均相似度 | H / C 不同对侧流 | 最大复用 H / C | Packet 距离差中位数 H / C |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for k,d in s['directions'].items():
        a,b=d['H'],d['C']
        lines.append(f"| {k} | {d['paired']} / {d['anchors']} | {a['flow_similarity'].get('mean')} | {b['flow_similarity'].get('mean')} | {a['distinct']} / {b['distinct']} | {a['max_reuse']} / {b['max_reuse']} | {a['packet_margin'].get('median')} / {b['packet_margin'].get('median')} |")
    lines+=['','Flow 相似度为 1/(1+标准化坐标的均方根距离)。Packet 距离差为到跨类对侧的距离减去到共享同类正例的距离，较小表示更难区分。两种距离均在冻结投影上测量。','']
    for k,d in s['directions'].items():
        required = (min(d['anchors'],d['target_pool'])+2)//3
        h = d['H']
        lines.append(f"- {k} 覆盖 {d['coverage']:.2%}，H 无匹配 {d['unmatched_H']} 条，C 额外缺配 {d['unmatched_control']} 条，两臂取到相同伙伴 {d['same_partner']} 条。"
                     f"对侧共有 {d['target_pool']} 条，实际使用 {h['distinct']} 条，事前多样性下限为 {required} 条。"
                     f"H 使用频次最高的前 1% 已用伙伴承担 {h['top_one_percent_active_share']:.2%} 配对，按复用次数计算的有效伙伴数为 {h['effective_partners']:.2f}。")
    lines+=['','每个方向的相似度四分位数、窗口数和报文数分布、复用直方图见 summary.json。pairs.jsonl.gz 逐锚点记录 H、C 和共用正例，reuse.jsonl.gz 包含两类全部候选流的对侧复用次数。','',
            ('两个方向均达到配对门槛。后续最小对照可从同一冻结起点开放相同 Packet 层，固定分类与对比损失、共同正例和更新预算，仅替换 H/C 跨类伙伴。' if s['feasible'] else '至少一个方向未达到配对门槛，本版到此停止。'),
            '本轮模型更新、验证读取、测试读取均为 0。']
    return '\n'.join(lines)+'\n'


def audit_export(rows, reuse):
    # Audit the exported identities, independently of neighbour selection.
    require(len(set(r['anchor'] for r in rows))==len(rows),'Repeated anchor')
    for arm,field in [('H',1),('C',2)]:
        endpoints=Counter(r[arm] for r in rows)
        require(len({tuple(sorted((r['anchor'],r[arm]))) for r in rows})==len(rows) and
                all(r['groups'][0]!=r['groups'][field] and r['groups'][0]!=r['groups'][3] for r in rows) and
                all(r[arm]==endpoints[r['sample_id']] for r in reuse) and
                sum(endpoints.values())==sum(r[arm] for r in reuse),'Exported pair identities or reuse mismatch')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    s,rows,reuse=run(args.repo.resolve())
    audit_export(rows,reuse)
    def encode(value):
        return (json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()
    files={'summary.json':encode(s),'report.md':report(s).encode(),'pairs.jsonl.gz':rows_blob(rows),
           'reuse.jsonl.gz':rows_blob(reuse)}
    audit=dict(passed=True,paired_anchors=len(rows),per_sample_reuse_rows=len(reuse),inputs=s['source_sha256'],
               files_sha256={n:hashlib.sha256(b).hexdigest() for n,b in files.items()},
               code_sha256=hashlib.sha256(Path(__file__).read_bytes().replace(b'\r\n',b'\n')).hexdigest(),
               feasibility=s['feasible'],model_updates=0,validation_reads=0,test_reads=0)
    args.out.mkdir(parents=True,exist_ok=True)
    for name,blob in {**files,'audit.json':encode(audit)}.items():
        p=args.out/name
        if p.exists():
            existing=p.read_bytes()
            if not name.endswith('.gz'):
                existing=existing.replace(b'\r\n',b'\n')
            require(existing==blob,'Existing output differs: '+str(p))
        else:
            p.write_bytes(blob)
    print(report(s))


if __name__=='__main__':
    main()
