"""One locked validation replay; only in-memory counterfactual decisions are changed."""
import argparse
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
import subprocess

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score
import ordered_recon_ranking as old
from ordered_selective_recon import (
    Inputs, ROOT, LABELS, W, R, canonical_sha, cohort_info, counts, encoded, metrics, require, save, sha, take,
)

PREVIOUS = 'e2b12c4ae134b8ec224113b7a90ec8548288a002'
OUT = 'ordered_recon_validation_replay_v1'
METHODS = ('S1','S2','S3')
K = 10


def reproduce(repo, source):
    archived = subprocess.check_output(['git','show',PREVIOUS+':outputs/'+old.OUT+'/summary.json'],cwd=repo)
    previous = json.loads(archived)
    require(previous['rules']==old.RULES and previous['labels']==LABELS
            and previous['ordered_sha256']==source.ordered and previous['packet_head_sha256']==source.head_sha,
            'Source or ranking rule differs')
    train = source.partition('train')
    fit,g = source.groups(train)
    require(not set(g[fit]).intersection(g[~fit]),'Training groups overlap')
    pools = {}
    for name,mask in [('fit',fit),('holdout',~fit)]:
        part = take(train,mask)
        pool = take(part,part['candidate'])
        identity = {**cohort_info(part,g[mask]),'candidate_ids_sha256':canonical_sha(pool['ids'].tolist()),
                    'candidate_ids_labels_sha256':canonical_sha(list(zip(pool['ids'].tolist(),pool['y'].tolist())))}
        require(identity==previous['alignment'][name],name+' cohort mismatch')
        pools[name]=pool
    ref = (np.sort(-pools['fit']['dO']),np.sort(pools['fit']['dP']))
    mapping = {'fit_candidate_ids_sha256':canonical_sha(pools['fit']['ids'].tolist()),'n':len(ref[0]),
               'weights':[.5,.5],'reference_sha256':[canonical_sha(x.tolist()) for x in ref]}
    require(mapping==previous['mapping'] and mapping['n']==869,'Fit percentile map mismatch')
    hold = old.ranks(pools['holdout'],ref)
    old.check_rankings(pools['holdout'],ref,hold)
    require(hold==previous['rankings']['holdout'] and [hold[m]['top']['10']['Recon'] for m in METHODS]==[3,1,6],
            'Holdout ranks, AP or cutoffs differ')
    return ref, mapping, hold, set(train['ids'])


def simulate(v, selected, original_cm):
    ix = np.flatnonzero(np.isin(v['ids'],selected))
    require(len(ix)==len(set(selected))==len(selected) and v['candidate'][ix].all(),'Invalid intervention set')
    simulated = v['o'].copy()
    simulated[ix] = R
    changed = simulated!=v['o']
    require(np.array_equal(np.flatnonzero(changed),ix),'Unexpected simulated change')
    s = counts(v['y'],changed)
    detail = [{'id':v['ids'][i],'true':LABELS[v['y'][i]],'from':LABELS[W],'to':LABELS[R]} for i in ix]
    cm = original_cm.copy()
    for i in ix:
        cm[v['y'][i],W] -= 1
        cm[v['y'][i],R] += 1
    met = metrics(v['y'],simulated)
    correct = int((simulated==v['y']).sum())
    require(correct==int(cm.trace())==int(original_cm.trace())+s['net'] and
            np.array_equal(cm,confusion_matrix(v['y'],simulated,labels=range(8))) and
            abs(met['macro_f1']-f1_score(v['y'],simulated,labels=range(8),average='macro'))<1e-12,
            'Paired count/metric replay differs')
    return {**s,**met,'correct':correct,'changes':detail,'confusion_matrix':cm.tolist(),
            'outside_selected_changes':0,'simulated_predictions_sha256':canonical_sha(simulated.tolist())}


def run(repo):
    source = Inputs(repo)
    ref,mapping,hold,train_ids = reproduce(repo,source)
    print('Holdout ranks, AP and fit map reproduced. Opening validation once.',flush=True)
    v = source.partition('val')
    pool = take(v,v['candidate'])
    cm = confusion_matrix(v['y'],v['o'],labels=range(8))
    require(len(v['ids'])==len(set(v['ids']))==13446 and not train_ids.intersection(v['ids']) and
            cm.trace()==13236 and round(100*metrics(v['y'],v['o'])['macro_f1'],6)==97.914033 and
            Counter(pool['y'])=={W:123,R:12,LABELS.index('Benign'):1},'Validation baseline or pool differs')
    ranks = old.ranks(pool,ref)
    old.check_rankings(pool,ref,ranks)
    sims = {'Ordered':simulate(v,[],cm)}
    for m,r in ranks.items():
        sims[m]=simulate(v,r['top20_ids'][:K],cm)
        h=r['top'][str(K)]
        require([sims[m][k] for k in ('repaired','regressed','wrong_to_wrong')]==[h['Recon'],h['WebBased'],h['other']],
                'Top-K composition differs from simulation')
    base,s1,s3 = sims['Ordered'],sims['S1'],sims['S3']
    main_delta = ranks['S3']['top']['10']['Recon']-ranks['S1']['top']['10']['Recon']
    rank_gate = main_delta>=2 and Fraction(ranks['S3']['AP_exact'])>=Fraction(ranks['S1']['AP_exact'])
    diffs = {c:100*(s3['per_class'][c]['f1']-base['per_class'][c]['f1']) for c in LABELS}
    utility = s3['net']>0 and s3['macro_f1']>base['macro_f1'] and min(diffs.values())>=-.20
    decision = {'top10_gain_vs_S1':main_delta,'AP_gain_vs_S1':ranks['S3']['AP']-ranks['S1']['AP'],
                'top10_gain_vs_S2':s3['repaired']-sims['S2']['repaired'],'AP_gain_vs_S2':ranks['S3']['AP']-ranks['S2']['AP'],
                'S3_minus_S1_macro_f1_pp':100*(s3['macro_f1']-s1['macro_f1']),
                'S3_minus_Ordered_macro_f1_pp':100*(s3['macro_f1']-base['macro_f1']),
                'S3_minus_Ordered_class_F1_pp':diffs,'classes_below_reference':[c for c in LABELS if diffs[c]<-.20],
                'ranking_gate':bool(rank_gate),'simulation_gate':bool(utility),'eligible_for_rule_design':bool(rank_gate and utility)}
    return dict(previous_ranking_commit=PREVIOUS,seed=42,ordered_epoch=191,ordered_checkpoint_sha256=source.ordered,
                teacher_packet_checkpoint_sha256=source.head_sha,split_id=source.split,labels=LABELS,
                holdout_replay=hold,rules=old.RULES,fit_mapping=mapping,
                validation_ids_labels_sha256=canonical_sha(list(zip(v['ids'].tolist(),v['y'].tolist()))),
                cohort_size=len(v['ids']),pool_size=len(pool['y']),candidate_labels={'Recon':12,'WebBased':123,'Benign':1},
                rankings=ranks,simulations=sims,decision=decision,validation_evaluations=1,
                formal_prediction_changes=0,model_updates=0,test_reads=0),source.used


def report(s):
    sim=s['simulations']
    d=s['decision']
    yes=lambda flag:'通过' if flag else '未通过'
    rows=['# WebBased / Recon 锁定验证回放','',
          f"排序验收{yes(d['ranking_gate'])}，离线纠偏验收{yes(d['simulation_gate'])}。"+
          ('仅进入逐条触发规则的设计阶段，正式模型继续使用 Ordered。' if d['eligible_for_rule_design'] else
           '保留 Ordered，本版到此结束。'),'',
          '旧训练留出组的完整排序摘要、AP、各档组成和 Top-20 ID 均与归档一致。三组 Top-10 依次命中 3、1、6 条。'
          'S3 百分位仍取自原 869 条拟合候选，等权平均，同分按 sample_id 升序。','',
          '验证集 13,446 条，Ordered 判错 210 条。136 条分歧流中真 Recon 12 条、真 WebBased 123 条、真 Benign 1 条。','',
          '| 排序 | Top-5 命中 | Top-10 命中 | Top-20 命中 | 全排序 AP |','|---|---:|---:|---:|---:|']
    for m,r in s['rankings'].items():
        rows.append(f"| {m} | {r['top']['5']['Recon']} | {r['top']['10']['Recon']} | {r['top']['20']['Recon']} | {r['AP']:.6f} |")
    rows+=['','S1 按 Ordered 的 WebBased−Recon 分差升序，S2 按 Packet 的 Recon−WebBased 分差降序。'
           '主指标为 Top-10 和全排序 AP，其他 K 仅供诊断。','',
           '| 方案 | 模拟改判 | 修复 | 退步 | 错到错 | 净增正确 | 全量 Macro-F1 (%) |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for m,r in sim.items():
        rows.append(f"| {m} | {r['interventions']} | {r['repaired']} | {r['regressed']} | {r['wrong_to_wrong']} | {r['net']:+d} | {100*r['macro_f1']:.6f} |")
    rows+=['','| 方案 | '+' | '.join(LABELS)+' |','|---|'+'---:|'*8]
    for m,r in sim.items():
        rows.append('| '+m+' | '+' | '.join(f"{100*r['per_class'][c]['f1']:.6f}" for c in LABELS)+' |')
    rows+=['','以上各类 F1 以百分比表示。','',
           '| 方案 | 类别 | 精确率 (%) | 召回率 (%) | F1 (%) | WebBased→Recon | Recon→WebBased |',
           '|---|---|---:|---:|---:|---:|---:|']
    for m,r in sim.items():
        for c in ['WebBased','Recon']:
            p=r['per_class'][c]
            rows.append(f"| {m} | {c} | {100*p['precision']:.6f} | {100*p['recall']:.6f} | {100*p['f1']:.6f} | {r['WebBased_to_Recon']} | {r['Recon_to_WebBased']} |")
    rows+=['',f"S3 相对 S1 的 Top-10 命中差为 {d['top10_gain_vs_S1']:+d}、AP 差为 {d['AP_gain_vs_S1']:+.6f}；相对 S2 分别为 {d['top10_gain_vs_S2']:+d}、{d['AP_gain_vs_S2']:+.6f}。",
           f"S3 相对 Ordered 的模拟 Macro-F1 变化为 {d['S3_minus_Ordered_macro_f1_pp']:+.6f} 个百分点，相对 S1 为 {d['S3_minus_S1_macro_f1_pp']:+.6f} 个百分点。相对 Ordered 回退超过 0.20 个百分点的类别：{', '.join(d['classes_below_reference']) or '无'}。",'',
           'Top-10 是本次固定批次的离线模拟预算。每组独立从同一 Ordered 原判开始，其余 13,436 条逐条不变。'
           '验证集评估一次；模型更新、正式预测变更和测试读取均为 0。','',
           f"锁定来源为 {PREVIOUS}、seed42 Ordered 第 191 轮与训练集拟合的冻结 teacher_packet。输入哈希、映射摘要、全排序摘要及各组模拟变更清单见 summary.json 和 audit.json。"]
    return '\n'.join(rows)+'\n'


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,default=ROOT)
    args=parser.parse_args()
    torch.set_num_threads(1)
    out=ROOT/'outputs'/OUT
    require(not (out/'audit.json').exists(),'Completed replay exists; read its sealed report')
    s,inputs=run(args.repo.resolve())
    out.mkdir(parents=True,exist_ok=True)
    files={'report.md':report(s).encode(),'summary.json':encoded(s)}
    audit={'passed':True,'input_sha256':inputs,'output_sha256':{k:sha(v) for k,v in files.items()},
           'prior_commit':PREVIOUS,'holdout_full_rank_reproduced':True,'fit_map_sha256':s['fit_mapping']['reference_sha256'],
           'unique_validation_ids_aligned':13446,'candidate_ids_count':136,'top10_budget_each':10,
           'cross_checks':['scalar rank and exact AP replay','per-ID baseline and branch prediction alignment',
                           'simulation vs incremental confusion matrix and independent Macro-F1'],
           'validation_evaluations':1,'formal_prediction_changes':0,'model_updates':0,'test_reads':0}
    for name,blob in {**files,'audit.json':encoded(audit)}.items():
        save(out/name,blob,False)
    print(report(s))
