"""Rank the locked training disagreements without changing any prediction."""
import argparse
from bisect import bisect_right
from fractions import Fraction
import json
from pathlib import Path

import numpy as np
import torch

from ordered_selective_recon import (
    Inputs, ROOT, LABELS, W, R, canonical_sha, cohort_info, encoded, require, save, sha, take,
)

PRIOR = 'fade6285da31ce06023bcc511df55fb638be27e7'
OUT = 'ordered_recon_ranking_v1'
KS = (5, 10, 20)
RULES = {
    'pool': 'Ordered argmax = WebBased and teacher_packet argmax = Recon',
    'S1': 'descending -dO', 'S2': 'descending dP',
    'S3': 'mean(F_fit(-dO), F_fit(dP)); F_fit(x) = count(reference <= x)/869',
    'tie_break': 'ascending sample_id', 'positive': 'true Recon',
    'AP': 'mean of precision at each positive rank in the full tie-broken list',
    'gate': 'holdout top10 Recon count >= S1 + 2 and AP >= S1',
}


def ranks(pool, reference):
    ordered, packet = -pool['dO'], pool['dP']
    # Same denominator 2*N everywhere. Integer numerators preserve exact ties.
    combo = (np.searchsorted(reference[0], ordered, side='right') +
             np.searchsorted(reference[1], packet, side='right'))
    keys = {'S1': ordered, 'S2': packet, 'S3': combo}
    results = {}
    for method, key in keys.items():
        order = np.lexsort((pool['ids'], -key))
        labels = pool['y'][order]
        ids = pool['ids'][order].tolist()
        pos = (np.flatnonzero(labels == R) + 1).tolist()
        require(len(pos)>0 and len(labels)>=max(KS), 'Insufficient ranked cohort')
        ap = sum(Fraction(j, rank) for j,rank in enumerate(pos, 1))/len(pos)
        cutoffs = {}
        for k in KS:
            found = int((labels[:k] == R).sum())
            wrong = int((labels[:k] == W).sum())
            cutoffs[str(k)] = {'Recon': found, 'WebBased': wrong, 'other': k-found-wrong,
                               'precision': found/k}
        results[method] = {'AP':float(ap), 'AP_exact':str(ap), 'positive_ranks':pos,
                           'top':cutoffs,'top20_ids':ids[:20],'ranking_ids_sha256':canonical_sha(ids)}
    return results


def check_rankings(pool, reference, results):
    # Reconstruct in Python with scalar bisect and count precision from prefixes.
    ids = pool['ids'].tolist()
    for method,stats in results.items():
        scores = []
        for do,dp in zip(pool['dO'],pool['dP']):
            score = (-do if method=='S1' else dp if method=='S2' else
                     (bisect_right(reference[0],-do)+bisect_right(reference[1],dp)))
            scores.append(score)
        ix = sorted(range(len(ids)),key=lambda i:(-scores[i],ids[i]))
        require(canonical_sha([ids[i] for i in ix])==stats['ranking_ids_sha256'],'Rank replay mismatch')
        y = [int(pool['y'][i]) for i in ix]
        ap = sum(Fraction(y[:i].count(R),i) for i,label in enumerate(y,1) if label==R)/y.count(R)
        require(str(ap)==stats['AP_exact'],'AP replay mismatch')
        for k in KS:
            hit, web = y[:k].count(R),y[:k].count(W)
            require(stats['top'][str(k)]==dict(Recon=hit, WebBased=web, other=k-hit-web, precision=hit/k),
                    'Top-K replay mismatch')


def decision(scores):
    base = scores['S1']
    delta = {m:dict(extra_top10=scores[m]['top']['10']['Recon']-base['top']['10']['Recon'],
                    delta_AP=scores[m]['AP']-base['AP']) for m in ('S2','S3')}
    passed = {m:(delta[m]['extra_top10']>=2 and Fraction(scores[m]['AP_exact'])>=Fraction(base['AP_exact']))
              for m in delta}
    if passed['S3']:
        message = 'S3 达到相对 S1 的探索门槛，值得再研究如何使用 Packet 分数。'
        if (scores['S3']['top']['10']['Recon']<=scores['S2']['top']['10']['Recon'] or
                Fraction(scores['S3']['AP_exact'])<Fraction(scores['S2']['AP_exact'])):
            message += '本次比较不足以主张两路合用优于 Packet 单路排序。'
    elif passed['S2']:
        message = '只有 S2 达到相对 S1 的门槛，后续可关注 Packet 单路排序；当前等权组合没有达标。'
    else:
        message = 'S2、S3 均未达到相对 S1 的探索门槛。保留 Ordered，结束本版现成分差纠偏。'
    return dict(versus_S1=delta,passed=passed,recommendation=message)


def diagnose(repo):
    archive = ROOT/'outputs/ordered_selective_recon_v1'
    raw = (archive/'summary.json').read_bytes().replace(b'\r\n',b'\n')
    require(sha(raw)=='afd83b8851a446e101322febe35744634b3b0906750942979e798f5f2409e6ed','Wrong prior summary')
    old = json.loads(raw)
    source = Inputs(repo)
    train = source.partition('train')
    fit_mask, groups = source.groups(train)
    require(len(set(train['ids']))==107621 and old['labels']==LABELS and old['split_id']==source.split
            and old['ordered_sha256']==source.ordered and old['teacher_packet_checkpoint_sha256']==source.head_sha,
            'Label order, split or frozen checkpoint differs')
    overlap = set(groups[fit_mask]) & set(groups[~fit_mask])
    require(not overlap, 'Shared group_id: '+str(sorted(overlap)[:5]))
    pools, identity = {}, {}
    for name,mask in [('fit',fit_mask),('holdout',~fit_mask)]:
        full = take(train,mask)
        info = cohort_info(full,groups[mask])
        require(info==old[name],f'{name} alignment differs: observed {info}, expected {old[name]}')
        pool = take(full,full['candidate'])
        identity[name] = {**info,'candidate_ids_sha256':canonical_sha(pool['ids'].tolist()),
                          'candidate_ids_labels_sha256':canonical_sha(list(zip(pool['ids'].tolist(),pool['y'].tolist())))}
        pools[name] = pool
    require(identity['fit']['candidate_ids_sha256']==old['threshold_lock']['fit_candidate_ids_sha256']
            and [(identity[n]['candidates'],identity[n]['candidate_labels']['Recon']) for n in pools]==[(869,60),(212,12)],
            'Candidate alignment differs')
    ref = (np.sort(-pools['fit']['dO']),np.sort(pools['fit']['dP']))
    mapping = {'fit_candidate_ids_sha256':identity['fit']['candidate_ids_sha256'],'n':len(ref[0]),
               'weights':[0.5,0.5],'reference_sha256':[canonical_sha(x.tolist()) for x in ref]}
    results = {n:ranks(pool,ref) for n,pool in pools.items()}
    for n,pool in pools.items():
        check_rankings(pool,ref,results[n])
    return dict(previous_result=PRIOR,ordered_epoch=191,backbone_seed=42,ordered_sha256=source.ordered,
                packet_head='teacher_packet, fixed train-only epoch 20',packet_head_sha256=source.head_sha,
                score_source_commit=old['score_source_commit'],groups_source_commit=old['train_groups_source_commit'],
                split_id=source.split,labels=LABELS,groups_overlap=0,alignment=identity,rules=RULES,
                mapping=mapping,rankings=results,decision=decision(results['holdout']),
                actual_changes=0,model_updates=0,validation_evaluations=0,test_reads=0),source.used


def report(s):
    lines = ['# WebBased / Recon 分歧流排序诊断','',s['decision']['recommendation'],'',
             '候选仅取 Ordered 判 WebBased 且 Packet 判 Recon 的训练流。沿用旧 group_id 划分，拟合与留出无共同组。'
             '拟合有 869 条（真 Recon 60、真 WebBased 799、其他 10），留出有 212 条（真 Recon 12、真 WebBased 200）。',
             '','S1 按 −dO 降序，S2 按 dP 降序。S3 的两个经验分布只取 869 条拟合候选，百分位为小于等于当前分差的比例，等权平均。'
             '所有并列按 sample_id 升序。全排序 AP 是每个真 Recon 所在名次的前缀命中率的平均值。','',
             '表中各档为假如选取前 K 条时的真实类别计数；命中比例为真 Recon 数除以 K。']
    for name,title in [('holdout','训练内留出（主比较）'),('fit','规则拟合组（参考）')]:
        lines += ['', '## '+title,'','| 方法 | K | 真 Recon | 真 WebBased | 其他 | 命中比例 | 全排序 AP |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for method,stats in s['rankings'][name].items():
            for k,hit in stats['top'].items():
                ap = f"{stats['AP']:.6f}" if k=='5' else ''
                lines.append(f"| {method} | {k} | {hit['Recon']} | {hit['WebBased']} | {hit['other']} | {hit['precision']:.1%} | {ap} |")
    lines += ['','## 决策与适用范围','']
    for m,v in s['decision']['versus_S1'].items():
        lines.append(f"- {m} 相对 S1 的留出 Top-10 命中数变化为 {v['extra_top10']:+d}，AP 差为 {v['delta_AP']:+.6f}。")
    lines += ['','事前门槛要求多命中至少 2 条且 AP 不下降。留出只有 12 个正例，此诊断只描述这批流上的排序。'
              '分组隔离适用于规则，冻结主干和 Packet 头已见过训练流。实际改判、模型更新、验证评估和测试读取均为 0。','',
              '分数来自 seed42 Ordered 第 191 轮与同一冻结 teacher_packet。dO 为 Ordered 的 WebBased 减 Recon log-prob，'
              'dP 为 Packet 的 Recon 减 WebBased logit。归档提交与检查点、组和候选哈希、排序与逐名次审计见 summary.json 和 audit.json。']
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=ROOT)
    p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(1)
    summary,inputs=diagnose(args.repo.resolve())
    folder=ROOT/'outputs'/OUT
    folder.mkdir(parents=True,exist_ok=True)
    files={'report.md':report(summary).encode(),'summary.json':encoded(summary)}
    audit=dict(passed=True,input_sha256=inputs,output_sha256={k:sha(v) for k,v in files.items()},
               source_script_sha256=sha(Path(__file__).read_bytes().replace(b'\r\n',b'\n')),
               group_overlap=0,unique_train_ids=107621,train_predictions_and_labels_verified=107621,
               fit_candidates=869,holdout_candidates=212,heldout_positive_count=12,
               rank_and_metric_replay='scalar bisect and Python tuple sort; exact AP from rank prefixes',
               actual_changes=0,model_updates=0,validation_evaluations=0,test_reads=0)
    for name,blob in {**files,'audit.json':encoded(audit)}.items():
        save(folder/name,blob,args.verify)
    print(report(summary))
