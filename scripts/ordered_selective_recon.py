"""Frozen selective correction on one pre-registered disagreement direction."""
import argparse
from collections import Counter
import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix

from diagnose_ordered_packet_rescue import LABELS, CONDITIONAL, PHASE, SCREEN, PRE, FOLDER, snapshot, require, canonical_sha

ROOT = Path(__file__).resolve().parents[1]
OUT = 'ordered_selective_recon_v1'
PROTOCOL = '44e65fd6a111750f1ca535ab7ef39a2632f87438'
PRIOR = 'ad4bb36d68e2946ec4d6d9c111f34c81382f9b86'
W, R = LABELS.index('WebBased'), LABELS.index('Recon')


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n').encode()


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def save(path, blob, verify):
    if path.exists() or verify:
        require(path.read_bytes().replace(b'\r\n',b'\n') == blob, 'Sealed artifact differs: '+str(path))
    else:
        path.write_bytes(blob)


class Inputs:
    def __init__(self, repo):
        self.repo, self.used = repo, {}
        diag = json.loads((ROOT/'outputs/ordered_packet_rescue_v1/summary.json').read_bytes())
        self.ordered = diag['ordered_checkpoint']
        self.split = diag['split_id']
        self.cohort = diag['cohort_sha256']
        require(diag['labels']==LABELS and diag['packet_source']['commit']==CONDITIONAL,'Wrong reference')
        src = self.read(CONDITIONAL,PHASE,'preparation/selection.json','preparation/common/last.pt')
        self.head_sha = src.verified['preparation/common/last.pt']['sha256']
        self.head = src.tensor('preparation/common/last.pt')
        require(self.head_sha==diag['packet_source']['head_checkpoint_sha256'] and
                self.head['epoch']==src.json('preparation/selection.json')['selected_epoch']==20 and
                src.json('preparation/selection.json')['selection']=='fixed_final_epoch_no_validation_selection',
                'Wrong Packet head')

    def read(self, rev, folder, *names):
        archive = snapshot(self.repo,'origin',rev,folder,names)
        self.used.update({rev+'/'+folder+'/'+k:v['sha256'] for k,v in archive.verified.items()})
        return archive

    def partition(self, part):
        require(part in ('train','val'),'Development only')
        cache = 'projected_'+part
        diagnosis = 'preparation/'+part+'_diagnosis.jsonl.gz'
        v = self.read(CONDITIONAL,PHASE,cache+'.pt',cache+'_receipt.json',diagnosis)
        c = v.tensor(cache+'.pt')
        receipt = v.json(cache+'_receipt.json')
        ids = c['ids']
        y = np.asarray(c['labels'],dtype=int)
        pos = {sid:i for i,sid in enumerate(ids)}
        b = c['binding']
        require(len(pos)==len(ids)==len(y)==(107621 if part=='train' else 13446) and
                set(y)==set(range(8)) and canonical_sha(list(zip(ids,c['labels'])))==b['sample_identity_sha256'][part] and
                b['source_weights']['joint_ordered']==self.ordered and b['source']['split_id']==self.split and
                b['backbone_seed']==42 and receipt['binding']==b and receipt['partition']==part and
                receipt['only_frozen_coordinates'] and receipt['source_projection_max_difference']==0 and
                all(self.head['binding'][k]==val for k,val in b.items()) and
                self.head['binding']['cache_sha256'][part]==receipt['sha256']==v.verified[cache+'.pt']['sha256'],
                'Invalid projection provenance or cohort')
        ordered = c['features']['reference'].detach().double().numpy()
        with torch.inference_mode():
            state = self.head['state']
            packet = torch.nn.functional.linear(c['features']['packet'],state['teacher_packet.weight'],
                                                state['teacher_packet.bias']).double().numpy()
        require(ordered.shape==packet.shape==(len(y),8) and np.isfinite(ordered).all() and np.isfinite(packet).all(),
                'Invalid scores')
        o,p = ordered.argmax(1),packet.argmax(1)
        require(np.array_equal(o,c['reference_predictions']['joint_ordered']),'Ordered cache mismatch')
        seen = set()
        with gzip.GzipFile(fileobj=io.BytesIO(v.data(diagnosis))) as stream:
            for line in stream:
                row = json.loads(line)
                sid = row['sample_id']
                i = pos[sid]
                require(sid not in seen and row['label']==y[i] and row['predictions']['source_ordered']==o[i]
                        and row['teacher_predictions']['packet']==p[i], 'Archived predictions differ: '+sid)
                seen.add(sid)
        require(len(seen)==len(pos),'Missing archived predictions')
        if part=='val':
            lock = self.read(SCREEN,FOLDER,'selected_validation.jsonl.gz')
            rows = lock.rows('selected_validation.jsonl.gz')
            require(b['sample_identity_sha256']['val']==self.cohort and
                    {r['sample_id']:(r['label'],r['predictions']['Ordered']) for r in rows}
                    ==dict(zip(ids,zip(y,o))) and len(rows)==len(ids),'Prior validation differs')
        return {'ids':np.asarray(ids),'y':y,'o':o,'candidate':(o==W)&(p==R),
                'dO':ordered[:,W]-ordered[:,R],'dP':packet[:,R]-packet[:,W]}

    def groups(self, train):
        name = 'train_oof.jsonl.gz'
        rows = self.read(PRE,'flow_hard_packet_v1_preflight',name).rows(name)
        by_id = {r['sample_id']:r for r in rows}
        require(len(by_id)==len(rows)==len(train['ids']) and set(by_id)==set(train['ids']),'Train group IDs differ')
        fit,groups = [],[]
        for sid,y in zip(train['ids'],train['y']):
            r = by_id[sid]
            g = r['group_id']
            fold = int.from_bytes(hashlib.sha256(('42:'+g).encode()).digest()[:8],'big')%5
            require(g and r['label']==y and fold==r['fold'],'Group fold mismatch')
            fit.append(fold!=0)
            groups.append(g)
        return np.array(fit),np.array(groups)


def take(data, mask):
    return {key:vals[mask] for key,vals in data.items()}


def counts(y, mask):
    selected = y[mask]
    k = len(selected)
    fixed, lost = int((selected==R).sum()),int((selected==W).sum())
    return dict(interventions=k, repaired=fixed, regressed=lost, wrong_to_wrong=k-fixed-lost, net=fixed-lost)


def pick(fit):
    n = len(fit['y'])
    if not n:
        return None
    a_grid = np.unique(np.r_[0.,np.nextafter(fit['dO'],np.inf)])
    b_grid = np.unique(np.sort(fit['dP'])[[q*(n-1)//100 for q in (0,25,50,75,90,95)]])
    best = None
    single = []
    for a in a_grid:
        low = fit['dO']<a
        c = counts(fit['y'],low)
        single.append((float(a),c))
        for b in b_grid:
            c = counts(fit['y'],low & (fit['dP']>=b))
            rank = (-c['net'],c['interventions'],a,-b)
            if best is None or rank<best[0]:
                best = (rank,float(a),float(b),c)
    _,a2,b2,c2 = best
    a1,c1 = min(single,key=lambda item:(abs(item[1]['interventions']-c2['interventions']),
                                         -item[1]['net'],item[1]['interventions'],item[0]))
    return {'R1_a':a1,'R2_a':a2,'R2_b':b2,'fit_R1':c1,'fit_R2':c2,
            'fit_intervention_gap':abs(c1['interventions']-c2['interventions']),
            'fit_rate_R1':c1['interventions']/n,'fit_rate_R2':c2['interventions']/n,
            'unmatched_R1_best_net':max(c['net'] for a,c in single),
            'distinct_dO_thresholds':len(a_grid),'dP_grid':b_grid.tolist()}


def masks(data, rule):
    pool = data['candidate']
    return {'R0':np.zeros_like(pool),'R1':pool & (data['dO']<rule['R1_a']),
            'R2':pool & (data['dO']<rule['R2_a']) & (data['dP']>=rule['R2_b'])}


def pair(data, flags):
    y = data['y']
    return {k:{**counts(y,m),'ids':data['ids'][m].tolist()} for k,m in flags.items()}


def metrics(y, pred):
    cm = confusion_matrix(y,pred,labels=list(range(8)))
    def divide(a,b):
        return np.divide(a,b,out=np.zeros(8),where=b!=0)
    tp = cm.diagonal()
    pr,rec = divide(tp,cm.sum(0)),divide(tp,cm.sum(1))
    f1 = divide(2*tp,cm.sum(0)+cm.sum(1))
    return {'macro_f1':float(f1.mean()),'per_class':{name:{'precision':pr[i],'recall':rec[i],'f1':f1[i]}
            for i,name in enumerate(LABELS)},'WebBased_to_Recon':int(cm[W,R]),'Recon_to_WebBased':int(cm[R,W])}


def validate(v,rule):
    flags = masks(v,rule)
    pool = v['candidate']
    kinds = Counter(v['y'][pool])
    require(kinds=={R:12,W:123,0:1} and (v['o']!=v['y']).sum()==210,'Wrong validation replay')
    formal = pair(v,flags)
    for name,m in flags.items():
        pred = np.where(m,R,v['o'])
        require(np.array_equal(pred[~pool],v['o'][~pool]),'Candidate boundary violated')
        formal[name].update(metrics(v['y'],pred))
    zero,one,two = (formal[k] for k in ('R0','R1','R2'))
    require(round(100*zero['macro_f1'],6)==97.914033,'Baseline mismatch')
    control = None
    if one['interventions']!=two['interventions']:
        ix = np.flatnonzero(pool)
        order = np.lexsort((v['ids'][ix],v['dO'][ix]))
        m = np.zeros_like(pool)
        m[ix[order[:two['interventions']]]] = True
        control = {**counts(v['y'],m),'ids':v['ids'][m].tolist(),**metrics(v['y'],np.where(m,R,v['o']))}
    gain = 100*(two['macro_f1']-one['macro_f1'])
    drops = {k:100*(two['per_class'][k]['f1']-zero['per_class'][k]['f1']) for k in LABELS}
    gate = two['net']>0 and two['macro_f1']>zero['macro_f1'] and gain>=.05 and min(drops.values())>=-.20
    match = two['net']>(control or one)['net']
    return {'samples':len(pool),'candidate_counts':{LABELS[i]:n for i,n in kinds.items()},'formal':formal,
            'same_count_R1_diagnostic':control,'R2_minus_R1_pp':gain,
            'R2_minus_R0_per_class_pp':drops,'formal_gate':bool(gate),'matched_net_support':bool(match),
            'independent_benefit_supported':bool(gate and match),'outside_pool_changes':0}


def cohort_info(d,g):
    return {'flows':len(g),'groups':len(set(g)),'candidates':int(d['candidate'].sum()),
            'ids_sha256':canonical_sha(d['ids'].tolist()),'groups_sha256':canonical_sha(sorted(set(g))),
            'candidate_labels':{LABELS[k]:n for k,n in sorted(Counter(d['y'][d['candidate']]).items())}}


def run(repo,folder,verify=False):
    inp = Inputs(repo)
    train = inp.partition('train')
    idx,g = inp.groups(train)
    fit,hold = take(train,idx),take(train,~idx)
    overlap = set(g[idx]) & set(g[~idx])
    require(not overlap,'Group leakage')
    rule = pick(take(fit,fit['candidate']))
    lock = {'protocol_commit':PROTOCOL,'fit_ids_sha256':canonical_sha(fit['ids'].tolist()),
            'fit_candidate_ids_sha256':canonical_sha(fit['ids'][fit['candidate']].tolist()),'rule':rule}
    save(folder/'threshold_lock.json',encoded(lock),verify)
    held = pair(hold,masks(hold,rule)) if rule is not None else None
    info = cohort_info(hold,g[~idx])
    passed = bool(rule and info['candidates']>=20 and held['R2']['net']>0 and held['R2']['net']>held['R1']['net'])
    validation = validate(inp.partition('val'),rule) if passed else None
    return {'protocol_commit':PROTOCOL,'reference_diagnosis':PRIOR,'seed':42,'ordered_epoch':191,
            'ordered_sha256':inp.ordered,'teacher_packet_checkpoint_sha256':inp.head_sha,'labels':LABELS,
            'split_id':inp.split,'score_source_commit':CONDITIONAL,'train_groups_source_commit':PRE,
            'fit':cohort_info(fit,g[idx]),'holdout':info,'overlapping_group_ids':len(overlap),
            'threshold_lock':lock,'holdout_results':held,'holdout_pass':passed,
            'validation':validation,'validation_evaluations':int(passed),'formal_updates':0,'test_reads':0},inp.used

def render(s):
    fit,hold=s['fit'],s['holdout']
    rule=s['threshold_lock']['rule']
    val=s['validation']
    lines=['# WebBased → Recon 单方向选择性纠偏','']
    if val is None:
        lines.append('训练集内部留出未达到可行性条件，本轮在验证前停止，保留 Ordered。')
    else:
        lines.append('训练留出通过。正式验证结论：'+('支持 Packet 分差的独立收益。' if val['independent_benefit_supported']
                                                   else '未获得足以晋级的 Packet 分差独立收益，保留 Ordered。'))
    lines += ['', '| 训练内划分 | 流 | 原 group_id 数 | 候选 | 真 Recon | 真 WebBased | 其他 |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for name,c in [('拟合',fit),('留出',hold)]:
        r=c['candidate_labels'].get('Recon',0)
        w=c['candidate_labels'].get('WebBased',0)
        lines.append(f"| {name} | {c['flows']:,} | {c['groups']:,} | {c['candidates']} | {r} | {w} | {c['candidates']-r-w} |")
    lines += ['','拟合与留出共有 group_id 为 0。分组隔离适用于规则选择，冻结模型及 Packet 头已见过这些训练流。']
    if rule:
        lines += ['',f"锁定 R1 为 dO < {rule['R1_a']!r}；R2 为 dO < {rule['R2_a']!r} 且 dP ≥ {rule['R2_b']!r}。",
                  '', '| 阶段 | 规则 | 介入 | 修复 | 退步 | 错到错 | 净增正确 |','|---|---|---:|---:|---:|---:|---:|']
        def row(stage,arm,m):
            lines.append('| '+stage+' | '+arm+' | '+' | '.join(str(m[k]) for k in
                         ('interventions','repaired','regressed','wrong_to_wrong','net'))+' |')
        row('拟合','R0',counts(np.array([],int),np.array([],bool)))
        for n in ('R1','R2'):
            row('拟合',n,rule['fit_'+n])
        for n,m in s['holdout_results'].items():
            row('留出',n,m)
        if val:
            for n,m in val['formal'].items():
                row('验证',n,m)
            if val['same_count_R1_diagnostic'] is not None:
                row('验证，同量排序诊断','R1',val['same_count_R1_diagnostic'])
        lines += ['',f"拟合候选的实际介入率为 R1 {rule['fit_rate_R1']:.2%}、R2 {rule['fit_rate_R2']:.2%}。解除介入量匹配时，R1 在拟合组的最高净修复为 {rule['unmatched_R1_best_net']}。"]
    if val:
        lines += ['','验证候选共 136 条（真 Recon 12、WebBased 123、Benign 1）。候选外逐条保持 Ordered 判决。','',
                  '| 正式规则 | Macro-F1 (%) | '+' | '.join(LABELS)+' |','|---|'+'---:|'*9]
        for n,m in val['formal'].items():
            lines.append('| '+n+' | '+' | '.join(f'{100*x:.6f}' for x in
                         [m['macro_f1']]+[m['per_class'][k]['f1'] for k in LABELS])+' |')
        lines += ['','下表 P、R、F1 以百分比表示。','',
                  '| 规则 | 类别 | P | R | F1 | WebBased→Recon | Recon→WebBased |','|---|---|---:|---:|---:|---:|---:|']
        for n,m in val['formal'].items():
            for k in ('WebBased','Recon'):
                c=m['per_class'][k]
                lines.append(f"| {n} | {k} | {100*c['precision']:.4f} | {100*c['recall']:.4f} | {100*c['f1']:.4f} | {m['WebBased_to_Recon']} | {m['Recon_to_WebBased']} |")
        lines += ['',f"R2−R1 为 {val['R2_minus_R1_pp']:+.6f} 个百分点。正式晋级门槛通过：{val['formal_gate']}；同介入数量时 R2 净修复更多：{val['matched_net_support']}。"]
    else:
        lines += ['','本轮验证评估次数为 0。验证候选计数仅来自既有诊断，未用验证标签选阈值或计算 R1/R2 的验证表现。']
    lines += ['','输入为 seed42 第 191 轮 Ordered 的归档 log-prob，与同一条流的冻结 teacher_packet 线性头输出。两项分差分别在各自的八类分数内计算。训练分区对齐训练 ID、标签、类别顺序及两路归档判决。数据提交、文件哈希、组 ID 哈希、阈值锁和逐候选介入 ID 见随附 JSON。本轮模型更新和测试读取均为 0。']
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,default=ROOT)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1)
    out=ROOT/'outputs'/OUT
    out.mkdir(exist_ok=True,parents=True)
    summary,used=run(args.repo.resolve(),out,args.verify)
    files={'summary.json':encoded(summary),'report.md':render(summary).encode()}
    for name,blob in files.items():
        save(out/name,blob,args.verify)
    audit={'passed':True,'protocol_commit':PROTOCOL,'input_sha256':used,
           'source_script_sha256':sha(Path(__file__).read_bytes().replace(b'\r\n',b'\n')),
           'output_sha256':{k:sha(v) for k,v in files.items()},
           'threshold_lock_sha256':sha(encoded(summary['threshold_lock'])),
           'fit_holdout_group_overlap':summary['overlapping_group_ids'],
           'train_predictions_verified':summary['fit']['flows']+summary['holdout']['flows'],
           'validation_evaluations':summary['validation_evaluations'],
           'validation_predictions_verified':13446 if summary['holdout_pass'] else 0,
           'model_updates':0,'test_reads':0}
    save(out/'audit.json',encoded(audit),args.verify)
    print(render(summary))
