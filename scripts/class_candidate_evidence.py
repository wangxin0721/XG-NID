"""Stage-0 Flow candidate and Packet availability audit on fixed validation archives."""
import argparse
from functools import partial
import json
import math
from pathlib import Path
import subprocess

import torch
from torch.nn import functional as F

import fixed_transition_archive as archive
import ordered_error_overlap as overlap
from launch_representation_diagnosis import publish_snapshot
from xgnid.fusion_dimension import FusionHead


OUTPUT = 'class_candidate_evidence_v1'
CONDITIONAL = '74a3299fd7d14932d97797f3379519d6057de30a'
DIAGNOSIS = '106b2126f8d72be16e65cd4717f12f64947ae4b9'
DIAGNOSIS_DATA = '9200c0a077c3b7588ffdb64339d38fbd2be5edd2'
PHASE = 'conditional_complement_v1/seed42'
REPRESENTATION = 'representation_diagnosis_v1'
ORDERED_PT = 'sources/source_checkpoints/seed42/joint_ordered.pt'
FLOW_PT = 'preparation/common/last.pt'
NAMES = {'none':'无转移','one_step_only':'有一步，无连续两步','two_step':'有连续两步'}
DIRECTIONS = (('Benign','Spoofing'),('Spoofing','Benign'))
require = overlap.require


def snapshot(repo, remote, commit, folder, names):
    env = archive.lfs_environment(repo)
    exists = subprocess.run(['git','cat-file','-e',commit+'^{commit}'],cwd=repo,env=env,capture_output=True)
    if exists.returncode:
        subprocess.run(['git','fetch','--depth=1','--no-tags',remote,commit],cwd=repo,env=env,check=True)
    manifest = json.loads(subprocess.check_output(['git','show',commit+':outputs-manifest.json'],cwd=repo,env=env))
    items = {name:manifest['files'][f'{folder}/{name}'] for name in names}
    require(not any(v.get('kind')=='symlink' for v in items.values()),'Expected ordinary archived artifacts')
    spec = {'source_result_commit':commit,'source_directory':'outputs/'+folder,'inputs':items}
    return archive.open_archive(repo,spec,True)


def scores_to_top_two(scores):
    require(scores.ndim==2 and scores.shape[1]==8 and torch.isfinite(scores).all().item(),
            'Expected finite eight-class Flow scores')
    # Stable descending sort ties by the registered integer class order.
    return scores.argsort(dim=1,descending=True,stable=True)[:,:2]


def locked_score_rows(aligned, labels):
    return [(row['sample_id'],labels.index(row['label']),labels.index(row['predictions']['Ordered'])) for row in aligned]


@torch.inference_mode()
def evaluate_frozen(aligned, source, conditional, diagnosis):
    """Run the unchanged Ordered D32 decision head and existing Flow-only linear head."""
    labels = source['class_order']
    locked = source['selected_checkpoints']['Ordered']
    gold = locked_score_rows(aligned,labels)
    ids = [(sid,label) for sid,label,_ in gold]
    require(locked['epoch']==191 and source['seed']==42 and len(gold)==13446,'Unexpected locked Ordered source')
    receipt = conditional.json('projected_val_receipt.json')
    provenance = conditional.json('provenance.json')
    cached = conditional.tensor('projected_val.pt')
    require(receipt['partition']=='val' and receipt['samples']==len(ids) and receipt['only_frozen_coordinates']
            and receipt['source_projection_max_difference']==cached['source_projection_max_difference']==0
            and receipt['sha256']==conditional.verified['projected_val.pt']['sha256']
            and cached['binding']==receipt['binding']==provenance
            and provenance['source']==source['source_binding']
            and provenance['source_weights']['joint_ordered']==locked['checkpoint_sha256']
            and provenance['sample_identity_sha256']['val']==source['cohort_sha256'],
            'Frozen validation cache provenance differs from Ordered')
    require(list(zip(cached['ids'],cached['labels']))==ids,'Projected validation IDs, labels or order differ')
    checkpoint = diagnosis.tensor(ORDERED_PT)
    require(diagnosis.verified[ORDERED_PT]['sha256']==locked['checkpoint_sha256'] and checkpoint['epoch']==191
            and checkpoint.get('source_binding',checkpoint.get('binding',{}).get('source'))==source['source_binding'],
            'Ordered checkpoint epoch, byte hash or source differs')
    names = ('flow_projection','packet_projection','gate_hidden','gate_output','head_hidden','head_output')
    head = FusionHead(32,dict.fromkeys(names,42)).requires_grad_(False).eval()
    head.load_state_dict({k.removeprefix('fusion.'):v for k,v in checkpoint['state'].items() if k.startswith('fusion.')},strict=True)
    features = cached['features']
    for name,width in (('flow',32),('packet',32),('statistics',69),('reference',8)):
        require(features[name].shape==(len(ids),width) and torch.isfinite(features[name]).all().item(),
                'Invalid frozen coordinate: '+name)
    require(torch.equal(features['statistics'][:,:32],features['flow'])
            and torch.equal(features['statistics'][:,32:64],features['packet']), 'Cached D32 gate inputs disagree with projections')
    alpha = head.gate(features['statistics']).sigmoid()
    recomputed = F.log_softmax(head.shared_head(alpha*features['flow']+(1-alpha)*features['packet']),dim=-1)
    require(torch.isfinite(recomputed).all().item(),'Nonfinite Ordered decision head')
    raw_replay = diagnosis.rows('ordered_validation_replay.jsonl.gz')
    raw_verification = diagnosis.json('final_verification.json')
    raw_audit = diagnosis.json('publication/github_audit.json')
    require(raw_verification['passed'] and raw_verification['test_graph_loads']==0
            and raw_verification['full_validation_predictions_reproduced']==len(ids)
            and raw_audit['passed'] and raw_audit['raw_graph_replay_server_receipt_verified']
            and raw_audit['result_commit']==DIAGNOSIS_DATA,'Missing previous ordered raw-graph replay proof')
    raw_gold = [(r['sample_id'],r['label'],r['prediction']) for r in raw_replay]
    yhat = [p for _,_,p in gold]
    require(raw_gold==gold and features['reference'].argmax(-1).tolist()==yhat
            and recomputed.argmax(-1).tolist()==yhat and cached['reference_predictions']['joint_ordered']==yhat,
            'Locked Ordered validation predictions differ')
    replay = {'passed':True,'samples':len(gold),'source_epoch':locked['epoch'],'seed':42,
              'new_replay_stage':'locked D32 fusion and classifier on archived CUDA projections',
              'prediction_mismatches':0,'cached_ordered_equal':True,'archived_raw_graph_replay_equal':True,
              'new_raw_graph_forwards':0,'max_abs_log_probability_difference_vs_projected_archive':
                  float((recomputed-features['reference']).abs().max()),
              'ordered_checkpoint_sha256':locked['checkpoint_sha256']}

    fit = conditional.json('preparation/selection.json')
    teacher = conditional.tensor(FLOW_PT)
    train_cache = conditional.json('projected_train_receipt.json')
    require(train_cache['partition']=='train' and train_cache['samples']==107621 and train_cache['binding']==provenance
            and train_cache['only_frozen_coordinates'], 'Flow teacher training cache receipt differs')
    teacher_binding = {**provenance,'stage':'common_preparation',
                       'cache_sha256':{'train':train_cache['sha256'],'val':receipt['sha256']}}
    require(fit['selection']=='fixed_final_epoch_no_validation_selection' and fit['selected_epoch']==20
            and fit['updates']==teacher['updates']==4220 and teacher['epoch']==20
            and teacher['binding']==teacher_binding
            and archive.raw.state_digest(teacher['state'])==fit['state_sha256'],'Flow teacher selection or binding differs')
    w,b = (teacher['state'][key] for key in ('teacher_flow.weight','teacher_flow.bias'))
    require(w.shape==(8,32) and b.shape==(8,), 'Flow teacher is not the eight-class Flow-only head')
    scores = F.linear(features['flow'],w,b)
    top_two = scores_to_top_two(scores)
    previous = conditional.rows('preparation/val_diagnosis.jsonl.gz')
    require([(r['sample_id'],r['label']) for r in previous]==ids
            and [r['teacher_predictions']['flow'] for r in previous]==top_two[:,0].tolist(),
            'Flow head Top-1 differs from the archived inference')
    head_info = {'input':'Ordered pre-fusion 32-dimensional Flow projection','output_classes':8,
                 'weights_sha256':conditional.verified[FLOW_PT]['sha256'],'fit_selection':fit['selection'],
                 'fit_epoch':fit['selected_epoch'],'archive_top1_mismatches':0,'new_fit_updates':0}
    return scores,top_two,replay,head_info


def inspect_packet_cache(aligned, source, diagnosis):
    """Check actual node tensor coverage and alignment on cached subsets."""
    verified = diagnosis.json('final_verification.json')
    cache = diagnosis.tensor('representations.pt')
    binding = cache['binding']
    require(verified['features_sha256']==diagnosis.verified['representations.pt']['sha256']
            and verified['initial_state_sha256']==binding['initial_state_sha256']
            and binding['source']==diagnosis.json('provenance.json')
            and binding['source']['source']==source['source_binding']
            and binding['source']['sample_identity_sha256']['val']==source['cohort_sha256']
            and binding['source']['source_weights']['joint_ordered']==source['selected_checkpoints']['Ordered']['checkpoint_sha256'],
            'Packet cache provenance differs from Ordered')
    identities = {r['sample_id']:r for r in aligned}
    selection = diagnosis.json('selection.json')
    # Legacy cache stores the full validated replay and input profiles with the node subsets.
    cached_replay = cache['ordered_predictions']
    require(cached_replay==diagnosis.rows('ordered_validation_replay.jsonl.gz'),'Cached raw replay differs')
    val_profiles = cache['input_profiles'][len(cache['train']):]
    require(len(val_profiles)==len(aligned),'Missing complete validation input profiles')
    for profile,row in zip(val_profiles,aligned):
        require(profile['sample_id']==row['sample_id'] and source['class_order'][profile['label']]==row['label']
                and profile['packet_count']==row['packet']['packet_count']
                and profile['segment_lengths']==row['packet']['segment_lengths']
                and profile['valid_edges']==row['packet']['valid_adjacent_edges'],
                'Packet segment coverage disagrees with the original-graph profile')
    train_ids = [r['sample_id'] for r in cache['train']]
    query_ids = [r['sample_id'] for r in cache['queries']]
    require(train_ids==selection['train_reference_ids'] and len(set(train_ids))==len(train_ids)==1024
            and len(set(query_ids))==len(query_ids)==649 and sorted(query_ids)==selection['query_ids']
            and set(train_ids).isdisjoint(identities),'Packet cache subset coverage differs')

    def verify_nodes(row, packet_count):
        f = row['features']
        for key in ('h1.packet','h2.packet'):
            require(f[key].shape==(packet_count,64) and torch.isfinite(f[key]).all().item(),
                    'Packet node row count or values differ: '+key)
        require(f['cross.packet'].shape==(1,64) and torch.isfinite(f['cross.packet']).all().item(),
                'Expected the existing flow-level cross-layer Packet vector')

    for row,profile in zip(cache['train'],cache['input_profiles'][:len(train_ids)]):
        require(row['sample_id']==profile['sample_id'] and row['label']==profile['label'],'Train node reference identity differs')
        verify_nodes(row,profile['packet_count'])
    for row in cache['queries']:
        original = identities[row['sample_id']]
        require(source['class_order'][row['label']]==original['label'],'Validation node cache label differs')
        verify_nodes(row,original['packet']['packet_count'])
    return set(query_ids),{'train_reference_node_graphs':len(train_ids),'validation_node_graphs':len(query_ids),
            'validation_structural_profiles':len(val_profiles),'aligned_node_sources':['h1.packet','h2.packet'],
            'cross_layer_source':'one aggregate vector per graph, unavailable as a per-transition token cache',
            'cached_edge_metadata':'aggregate graph profiles and segment lengths; no per-edge time/payload values in this cache',
            'full_train_validation_node_cache_available':False,'payload_vectors_exported':False}


def group_stats(rows):
    errors = [r for r in rows if r['true_class']!=r['ordered_prediction']]
    hits = sum(r['flow_top2_true_hit'] for r in rows)
    dual = sum(r['ordered_error_pair_in_top2'] for r in errors)
    return {'samples':len(rows),'true_top2_hits':hits,'true_top2_hit_rate':hits/len(rows) if rows else None,
            'ordered_errors':len(errors),'dual_class_hits':dual,'dual_class_hit_rate':dual/len(errors) if errors else None,
            'valid_step_graphs':sum(r['one_step_windows']>0 for r in rows),
            'cached_node_graphs':sum(r['h1_h2_cached'] for r in rows),
            'dual_class_with_valid_step':sum(r['one_step_windows']>0 and r['ordered_error_pair_in_top2'] is True for r in rows)}


def build_rows(aligned, labels, scores, candidates, cached_ids):
    result = []
    for original,score,top2 in zip(aligned,scores.tolist(),candidates.tolist()):
        yes,no = original['label'],original['predictions']['Ordered']
        wrong = yes!=no
        shared = wrong and all(p!=yes for p in original['predictions'].values())
        choices = [labels[i] for i in top2]
        packet = original['packet']
        one,two = packet['valid_adjacent_edges'],packet['true_two_step_contexts']
        result.append({'sample_id':original['sample_id'],'true_class':yes,'ordered_prediction':no,
            'flow_class_scores':score,'flow_top2':choices,'flow_top2_true_hit':yes in choices,
            'ordered_error_pair_in_top2':yes in choices and no in choices if wrong else None,
            'common_error':shared,'focus_common_error':shared and (yes,no) in DIRECTIONS,
            'packet_nodes':packet['packet_count'],'segment_lengths':packet['segment_lengths'],
            'one_step_windows':one,'two_step_windows':two,
            'transition_group':'two_step' if two else 'one_step_only' if one else 'none',
            'h1_h2_cached':original['sample_id'] in cached_ids})
    return result


def summarize(rows):
    focus = [r for r in rows if r['focus_common_error']]
    require(len(focus)==72 and all(r['h1_h2_cached'] for r in focus)
            and sum(r['common_error'] for r in rows)==173,'Focus cohort or packet feature coverage differs')
    groups = {'全验证集':rows,'Ordered全部错例':[r for r in rows if r['ordered_error_pair_in_top2'] is not None],
              '72例共同错分':focus}
    for yes,no in DIRECTIONS:
        key = f'{yes}→{no}'
        groups['Ordered '+key] = [r for r in rows if (r['true_class'],r['ordered_prediction'])==(yes,no)]
        groups['共同错分 '+key] = [r for r in focus if (r['true_class'],r['ordered_prediction'])==(yes,no)]
    return {name:{'all':group_stats(group),
                  'by_transition':{kind:group_stats([r for r in group if r['transition_group']==kind]) for kind in NAMES}}
            for name,group in groups.items()}


def render(summary):
    def ratio(hits,total):
        return f'{hits}/{total} ({100*hits/total:.2f}%)' if total else '—'
    lines = ['# 冻结 Flow 候选及报文证据可用性', '',
        'seed42 Ordered 第191轮。用已存冻结投影重新执行 D32 和原分类头，13,446条预测逐条复现锁定结果。',
        'Flow 候选来自既有训练集拟合的八分类头。双类入围率只在 Ordered 错例中计算，其中两类是实际标签和 Ordered 错分类。', '',
        '|范围|转移分层|样本数|真实类 Top-2|双类入围|双类入围且有一步|H1/H2 缓存覆盖|',
        '|---|---|---:|---:|---:|---:|---:|']
    for group,entry in summary['coverage'].items():
        for kind,s in [('全部',entry['all']),*((NAMES[k],entry['by_transition'][k]) for k in NAMES)]:
            lines.append(f"|{group}|{kind}|{s['samples']}|{ratio(s['true_top2_hits'],s['samples'])}|"
                         f"{ratio(s['dual_class_hits'],s['ordered_errors'])}|{s['dual_class_with_valid_step']}|{s['cached_node_graphs']}|")
    lines += ['', '一步是至少一个有效相邻转移。两步要求同一片段存在共享中间节点的连续转移。',
        '已有 H1 和 H2 节点张量覆盖全部72例重点错例，也覆盖固定训练参照与验证监测子集。',
        '原 cross-layer 报文缓存每图一个汇总向量。逐边时间及载荷字段和完整 train/val 节点张量需要另行准备。',
        '这些统计衡量候选覆盖与可用证据，实际纠错能力由后续匹配检索对照检验。全部诊断为既有权重的前向与统计。']
    return ('\n'.join(lines)+'\n').encode()


def compute(repo, remote):
    torch.set_num_threads(1)
    aligned,source,metrics = overlap.load_inputs(repo,remote)
    overlap.calculate(aligned,source['class_order'],metrics)
    conditional = snapshot(repo,remote,CONDITIONAL,PHASE,('provenance.json','projected_train_receipt.json',
                           'projected_val_receipt.json','projected_val.pt',FLOW_PT,
                           'preparation/selection.json','preparation/val_diagnosis.jsonl.gz'))
    diagnosis = snapshot(repo,remote,DIAGNOSIS,REPRESENTATION,('provenance.json','representations.pt','selection.json',ORDERED_PT,
                         'ordered_validation_replay.jsonl.gz','final_verification.json','publication/github_audit.json'))
    logit, top2, replay, head = evaluate_frozen(aligned,source,conditional,diagnosis)
    packet_ids,packet = inspect_packet_cache(aligned,source,diagnosis)
    rows = build_rows(aligned,source['class_order'],logit,top2,packet_ids)
    summary = {'schema':'xgnid.candidate-evidence.v1','coverage':summarize(rows),'ordered_replay':replay,'flow_head':head,
               'packet_cache':packet,'labels':source['class_order'],'new_optimizer_updates':0,'test_access':False}
    code = Path(__file__).resolve()
    sources = {'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=code.parents[1],text=True).strip(),
               'runner_sha256':overlap.digest(code.read_bytes().replace(b'\r\n',b'\n')),
               'ordered_and_error_cohorts':source,'conditional_commit':CONDITIONAL,'conditional_inputs':conditional.verified,
               'representation_commit':DIAGNOSIS,'representation_inputs':diagnosis.verified}
    return {'summary.json':overlap.json_bytes(summary),'report.md':render(summary),
            'sources.json':overlap.json_bytes(sources),'validation_candidates.jsonl':overlap.jsonl_bytes(rows),
            'focus72.jsonl':overlap.jsonl_bytes([r for r in rows if r['focus_common_error']])}


def audit(repo, remote, commit):
    expected = compute(repo,remote)
    published = snapshot(repo,remote,commit,OUTPUT,tuple(expected))
    for name,payload in expected.items():
        actual = published.data(name)
        if name.endswith('.jsonl'):
            stored = [json.loads(line) for line in actual.splitlines()]
            recomputed = [json.loads(line) for line in payload.splitlines()]
            require(len(stored)==len(recomputed),'Readback row count differs: '+name)
            for a,b in zip(stored,recomputed):
                values_a,values_b = a.pop('flow_class_scores'),b.pop('flow_class_scores')
                require(a==b and len(values_a)==len(values_b)==8 and all(
                        math.isclose(x,y,rel_tol=1e-6,abs_tol=1e-5) for x,y in zip(values_a,values_b)),
                        'Readback candidate row differs: '+a['sample_id'])
        elif name=='summary.json':
            stored,recomputed = json.loads(actual),json.loads(payload)
            metric = 'max_abs_log_probability_difference_vs_projected_archive'
            a = stored['ordered_replay'].pop(metric)
            b = recomputed['ordered_replay'].pop(metric)
            require(stored==recomputed and math.isclose(a,b,rel_tol=0,abs_tol=1e-5),
                    'Readback coverage or Ordered replay differs')
        else:
            require(actual==payload,'Readback recomputation differs: '+name)
    return {'passed':True,'result_commit':commit,'files_recomputed':list(expected),'test_access':False,
            'new_optimizer_updates':0,'validation_samples':13446,'focus_errors':72}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=Path.cwd())
    p.add_argument('--remote',default='origin')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--publish',action='store_true')
    mode.add_argument('--audit',metavar='COMMIT')
    args = p.parse_args()
    repo = args.repo.resolve()
    remote = args.remote
    if args.audit:
        print(json.dumps(audit(repo,remote,args.audit)))
        return
    output = repo/'outputs'/OUTPUT
    output.mkdir(parents=True,exist_ok=True)
    files = compute(repo,remote)
    for name,payload in files.items():
        (output/name).write_bytes(payload)
    if args.publish:
        receipts = output/'publication'
        receipts.mkdir(exist_ok=True)
        (repo/'tmp').mkdir(exist_ok=True)
        # The isolated publisher has no access to the source checkout's remote aliases.
        lookup = subprocess.run(['git','remote','get-url',remote],cwd=repo,capture_output=True,text=True)
        publish_remote = lookup.stdout.strip() if lookup.returncode==0 else remote
        publish = partial(publish_snapshot,Path(__file__).resolve().parents[1],repo,receipts,
                          archive.lfs_environment(repo),publish_remote,output_name=OUTPUT)
        commit = publish('snapshot')
        (receipts/'github_audit.json').write_bytes(overlap.json_bytes(audit(repo,remote,commit)))
        receipt_commit = publish('audit_receipt')
        print(receipt_commit)
    else:
        print(output/'report.md')


if __name__=='__main__':
    main()
