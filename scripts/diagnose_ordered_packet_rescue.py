"""Reproduce the seed42 validation-only Ordered/Packet paired diagnostic from pinned archives."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from class_candidate_evidence import CONDITIONAL, PHASE, snapshot
from fixed_transition_archive import canonical_sha, require
from ordered_error_overlap import TEMPORAL

SCREEN = '066179fc948b9fc746e43c9888735879400b9c02'
PRE = '47dcb43ddc8e2532d1c26b07766722667ffdc2fd'
FOLDER = 'flow_hard_packet_v1_screen'
OUTPUT = 'ordered_packet_rescue_v1'
LABELS = ['Benign','WebBased','Spoofing','Recon','Mirai','Dos','DDos','BruteForce']
DIRECTIONS = [(0,2),(2,0),(1,3),(3,1)]
CELLS = ['both_correct','ordered_wrong_packet_correct','ordered_correct_packet_wrong','both_wrong']
ROOT = Path(__file__).resolve().parents[1]


def index(rows):
    found = {r['sample_id']:r for r in rows}
    require(len(found)==len(rows)==13446, 'Missing or duplicate validation ID')
    return found


def table(rows):
    vals = Counter((r['o']==r['y'],r['p']==r['y']) for r in rows)
    return dict(zip(CELLS,[vals[True,True],vals[False,True],vals[True,False],vals[False,False]]))


def metric(rows, field):
    cm = np.zeros((8,8),dtype=int)
    for r in rows:
        cm[r['y'],r[field]] += 1
    return float(np.mean(2*cm.diagonal()/(cm.sum(0)+cm.sum(1)))), int(cm.trace())


def analyze(repo):
    hashes = {}
    def read(commit, folder, *names):
        view = snapshot(repo,'origin',commit,folder,names)
        hashes.update({commit+'/'+folder+'/'+k:v['sha256'] for k,v in view.verified.items()})
        return view
    base = read(SCREEN,FOLDER,'selected_validation.jsonl.gz','binding.json','publication/github_audit.json')
    require(base.json('publication/github_audit.json')['passed'] and base.json('binding.json')['preflight_commit']==PRE,
            'Screen binding differs')
    primary = index(base.rows('selected_validation.jsonl.gz'))
    src = read(CONDITIONAL,PHASE,'preparation/val_diagnosis.jsonl.gz','preparation/common/last.pt',
               'preparation/selection.json','projected_val.pt','projected_val_receipt.json')
    lock = read(CONDITIONAL,'conditional_complement_v1','source_lock.json').json('source_lock.json')
    ordered = lock['seeds']['42']['models']['joint_ordered']
    teacher = src.tensor('preparation/common/last.pt')
    selection = src.json('preparation/selection.json')
    value = src.tensor('projected_val.pt')
    binding = value['binding']
    require(ordered['epoch']==191 and ordered['labels']==lock['labels']==LABELS and
            binding['source_weights']['joint_ordered']==base.json('binding.json')['ordered_sha256']==ordered['sha256']
            and binding['backbone_seed']==42 and binding==src.json('projected_val_receipt.json')['binding']
            and teacher['binding']['cache_sha256']['val']==src.verified['projected_val.pt']['sha256']
            and all(teacher['binding'][k]==v for k,v in binding.items())
            and selection['selection']=='fixed_final_epoch_no_validation_selection'
            and teacher['epoch']==selection['selected_epoch']==20, 'Checkpoint or split mismatch')
    evidence = index(src.rows('preparation/val_diagnosis.jsonl.gz'))
    coverage = read(TEMPORAL,'packet_temporal_specialization_v1','coverage/val.jsonl.gz','coverage/val_receipt.json')
    windows = index(coverage.rows('coverage/val.jsonl.gz'))
    receipt = coverage.json('coverage/val_receipt.json')
    cohort = canonical_sha(list(zip(value['ids'],value['labels'])))
    require(cohort==lock['validation_cohort_sha256']==binding['sample_identity_sha256']['val']
            ==receipt['binding']['cohort_sha256'] and receipt['binding']['source']['source_weights']['joint_ordered']==ordered['sha256']
            and set(primary)==set(evidence)==set(windows)==set(value['ids']) and len(value['ids'])==13446,
            'Validation cohort mismatch')
    # The screen commit carries the same preflight blob; bind its original Git object ID.
    heads = read(SCREEN,'flow_hard_packet_v1_preflight','fold_heads.json').data('fold_heads.json')
    header = ('blob '+str(len(heads))+'\0').encode()
    require(hashlib.sha1(header+heads).hexdigest()=='7cb8c673fcd3a86bc0abeb0957dbf0dc9f771ef4','Wrong preflight heads')
    h = json.loads(heads)['diagnostic_only']
    x = value['features']['flow'].double().numpy()
    z = ((x-h['mean'])/h['scale']) @ np.array(h['coef']).T + h['intercept']
    prob = np.exp(z-z.max(1,keepdims=True))
    prob /= prob.sum(1,keepdims=True)
    with torch.no_grad():
        predictions = {key:torch.nn.functional.linear(value['features'][key],teacher['state']['teacher_'+key+'.weight'],
                       teacher['state']['teacher_'+key+'.bias']).argmax(1).tolist() for key in ('flow','packet')}
    rows = []
    for i,sid in enumerate(value['ids']):
        r,d,w = primary[sid],evidence[sid],windows[sid]
        y,o,p = r['label'],r['predictions']['Ordered'],predictions['packet'][i]
        f = int(prob[i].argmax())
        m = float(prob[i,y]-max(prob[i,j] for j in range(8) if j!=y))
        g = 'flow_wrong' if y!=f else 'low_margin_correct' if m<=.20 else 'confident_correct'
        n = w['valid_links']
        require(y==d['label']==w['label']==value['labels'][i] and o==d['predictions']['source_ordered']
                ==value['reference_predictions']['joint_ordered'][i] and predictions['flow'][i]==d['teacher_predictions']['flow']
                and p==d['teacher_predictions']['packet'] and f==r['flow_pred'] and g==r['flow_group']
                and abs(m-r['flow_margin'])<1e-9 and n>=0,'ID/label/prediction mismatch: '+sid)
        rows.append(dict(id=sid,y=y,o=o,p=p,g=g,w='0' if n==0 else '1' if n==1 else '2+',oracle=y if p==y else o))
    groups = {'all':rows,**{g:[r for r in rows if r['g']==g] for g in ('flow_wrong','low_margin_correct','confident_correct')}}
    require([len(s) for s in groups.values()]==[13446,900,214,12332],'Flow strata changed')
    cells = {g:table(s) for g,s in groups.items()}
    by_window = {w:table([r for r in rows if r['w']==w]) for w in ('0','1','2+')}
    directions = {}
    for y,o in DIRECTIONS:
        sub = [r for r in rows if (r['y'],r['o'])==(y,o)]
        def rescue(s):
            k = sum(r['p']==r['y'] for r in s)
            return {'errors':len(s),'rescued':k,'fraction':k/len(s) if s else None}
        directions[LABELS[y]+'→'+LABELS[o]] = {**rescue(sub),'by_window':{w:rescue([r for r in sub if r['w']==w]) for w in by_window}}
    harm = Counter(LABELS[r['y']]+'→'+LABELS[r['p']] for r in rows if r['y']==r['o']!=r['p'])
    scores = {k:dict(zip(('macro_f1','correct'),metric(rows,f))) for k,f in [('Ordered','o'),('Packet','p'),('oracle','oracle')]}
    require(scores['Ordered']['correct']==13236 and round(100*scores['Ordered']['macro_f1'],6)==97.914033,'Baseline mismatch')
    data = dict(coverage=13446,labels=LABELS,ordered_checkpoint=ordered['sha256'],ordered_checkpoint_commit=ordered['source_result_commit'],
                ordered_checkpoint_path=ordered['path'],split_id=binding['source']['split_id'],cohort_sha256=cohort,
                packet_source={'commit':CONDITIONAL,'directory':PHASE,'head':'preparation/common/last.pt:teacher_packet',
                               'fit':'train only, fixed epoch 20','head_checkpoint_sha256':src.verified['preparation/common/last.pt']['sha256']},
                flow_strata_source={'commit':PRE,'head':'fold_heads.json:diagnostic_only','fit':'all training samples; no validation fitting',
                                    'predictions_commit':SCREEN},window_source=TEMPORAL,four_cells=cells,windows=by_window,
                ordered_correct_in_flow_wrong=900-cells['flow_wrong'][CELLS[1]]-cells['flow_wrong'][CELLS[3]],
                directions=directions,packet_errors_on_ordered_correct=dict(harm.most_common()),metrics=scores,
                oracle_gain_pp=100*(scores['oracle']['macro_f1']-scores['Ordered']['macro_f1']),
                oracle_net_correct=scores['oracle']['correct']-scores['Ordered']['correct'],
                oracle_definition='Label-selected diagnostic upper bound for switching between these two decisions',
                formal_updates=0,test_reads=0)
    return data,hashes


def report(d):
    s = d['four_cells']['all']
    lines = ['# 锁定 Ordered 的 Packet 互补诊断','',
             f"验证集共 13,446 条。Ordered 的 210 条错例中，已有 Packet 分类头判对 {s[CELLS[1]]} 条（{s[CELLS[1]]/210:.2%}）。Ordered 正确而 Packet 判错的有 {s[CELLS[2]]} 条。",
             '', '| 分层 | 两者都对 | Ordered 错 / Packet 对 | Ordered 对 / Packet 错 | 两者都错 |','|---|---:|---:|---:|---:|']
    groups = {'all':'全体验证','flow_wrong':'Flow 判错','low_margin_correct':'Flow 低分差判对',
              'confident_correct':'Flow 其余判对'}
    for k,v in {**d['four_cells'],**{'窗口 '+w:s for w,s in d['windows'].items()}}.items():
        lines.append('| '+groups.get(k,k)+f'（{sum(v.values()):,}） | '+' | '.join(str(v[c]) for c in CELLS)+' |')
    lines.extend(['',f"900 条 Flow 错例中，Ordered 已判对 {d['ordered_correct_in_flow_wrong']} 条。",'',
                  '| Ordered 错分方向 | 可挽回 / 错分 | 比例 | 无窗口 | 单窗口 | 多窗口 |','|---|---:|---:|---:|---:|---:|'])
    for name,v in d['directions'].items():
        split = ' | '.join(f"{b['rescued']}/{b['errors']}" for b in v['by_window'].values())
        lines.append(f"| {name} | {v['rescued']}/{v['errors']} | {v['fraction']:.1%} | {split} |")
    lines.extend(['','Ordered 原判正确、Packet 改错最多的方向（真实类→Packet 判决）为 '+
                  '、'.join(f'{k} {v} 条' for k,v in list(d['packet_errors_on_ordered_correct'].items())[:6])+'。','',
        f"Ordered 验证 Macro-F1 为 {d['metrics']['Ordered']['macro_f1']:.6%}。用真实标签挑对样本的诊断上限为 Macro-F1 {d['metrics']['oracle']['macro_f1']:.6%}，相对 Ordered 提升 {d['oracle_gain_pp']:.6f} 个百分点，净增 {d['oracle_net_correct']} 条正确。部署时无法据真实标签选择分支。",'',
        d['recommendation'],'','## 来源与覆盖','',
        f"基线为 seed42 Ordered 第 191 轮，原八类顺序为 {', '.join(LABELS)}。主要归档为 {SCREEN}。按唯一 sample_id 对齐全部 13,446 条，逐条复核真实标签与 Ordered 判决，缺失和重复均为 0。",
        f"Packet 使用归档 {CONDITIONAL} 的训练集线性头 teacher_packet，第 20 轮固定选取。输入是已有 Ordered 转移残差加入报文向量后的冻结 D32 投影，路径中含 Flow 引导读出。原预测与同权重回放全部一致。",
        f"Flow 分层使用 {PRE} 的 diagnostic_only 头，全训练集拟合，验证分差采用已登记的 0.20。另回放旧 teacher_flow 核对历史预测，两头用途分别记录。有效一步窗口来自 {TEMPORAL} 的验证覆盖清单。",
        '本次优化器更新数和测试读取数均为 0。不可变源提交、检查点 SHA-256 和输入文件摘要见 summary.json 与 audit.json。'])
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo',type=Path,default=ROOT)
    parser.add_argument('--verify',action='store_true')
    args = parser.parse_args()
    d,inputs = analyze(args.repo.resolve())
    best = max(d['directions'], key=lambda k:d['directions'][k]['rescued'])
    v = d['directions'][best]
    true, mistaken = best.split('→')
    harmed = d['packet_errors_on_ordered_correct'].get(mistaken+'→'+true,0)
    d['recommendation'] = (f"四个重点方向中，{best} 可挽回条数最多（{v['rescued']}/{v['errors']}）。"
                           f"当 Ordered 判 {mistaken}、Packet 判 {true} 时，一律切换会修复 {v['rescued']} 条、"
                           f"改错 {harmed} 条。下一轮优先验证该方向何时允许 Packet 纠偏；纠偏条件须在训练集确定。")
    folder = ROOT/'outputs'/OUTPUT
    def encode(obj):
        return (json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode()
    files = {'summary.json':encode(d),'report.md':report(d).encode()}
    files['audit.json'] = encode(dict(passed=True,input_sha256=inputs,
        output_sha256={k:hashlib.sha256(v).hexdigest() for k,v in files.items()},matched_unique_ids=13446,
        ordered_mismatches=0,packet_replay_mismatches=0,flow_stratum_mismatches=0,formal_updates=0,test_reads=0))
    for name,blob in files.items():
        path = folder/name
        if args.verify:
            require(path.read_bytes().replace(b'\r\n',b'\n')==blob,'Artifact differs: '+name)
        else:
            folder.mkdir(parents=True,exist_ok=True)
            path.write_bytes(blob)
    print(report(d))
