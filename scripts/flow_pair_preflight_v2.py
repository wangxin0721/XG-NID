"""Compare the registered Flow-pair v2 with the sealed v1 training-only results."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

import torch

import flow_pair_preflight as base

OUT = 'flow_pair_preflight_v2'
V1 = '833b2c315661afedc303065c89a084b23b66b1bc'
CAPS = (3, 6)
MIN_PARTNERS = 1453
SUMMARY_SHA256 = 'c0a7559ae124beada37b297886abf5a9a619635722e00aca225ef03600c40916'
PAIRS_SHA256 = '3972dfae1c480d2b2bb9cbbf6d1cb2c3da4d2048f37793cb5bd59a277e567813'
PROTOCOL = base.ROOT / 'docs/flow_pair_preflight_v2.md'


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def old_blob(repo, name, expected):
    spec = f'{V1}:outputs/{base.OUT}/{name}'
    data = subprocess.check_output(['git', '-C', str(repo), 'show', spec])
    base.require(digest(data) == expected, 'v1 artifact hash differs: '+name)
    return data


def comparable(result):
    arms = ('H', 'C')
    means = {arm:result[arm]['flow_similarity'].get('mean') for arm in arms}
    both = all(value is not None for value in means.values())
    return {
        'paired': result['paired'],
        'target_pool': result['target_pool'],
        'distinct_partners': {arm:result[arm]['distinct'] for arm in arms},
        'effective_partners': {arm:result[arm]['effective_partners'] for arm in arms},
        'max_reuse': {arm:result[arm]['max_reuse'] for arm in arms},
        'reuse_histogram': {arm:result[arm]['reuse'] for arm in arms},
        'flow_mean': means,
        'H_minus_C_flow_mean': round(means['H']-means['C'],8) if both else None,
        'packet_margin_median': {arm:result[arm]['packet_margin'].get('median') for arm in arms},
        'packet_negative_closer': {arm:result[arm]['packet_negative_closer'] for arm in arms},
    }


def audit_pairs(rows, reuse, results, old_pairs):
    base.audit_export(rows, reuse)
    old = {row['anchor']:row for row in map(json.loads, gzip.decompress(old_pairs).splitlines())}
    base.require(len(old)==22583, 'Unexpected v1 anchor count')
    labels = {row['sample_id']:row['label'] for row in reuse}
    for row in rows:
        previous = old[row['anchor']]
        source, target = row['direction'].split(' -> ')
        base.require(row['direction']==previous['direction'] and row['positive']==previous['positive'] and
                     row['groups'][0]==previous['groups'][0] and row['groups'][3]==previous['groups'][3]
                     and row['windows'][0]==previous['windows'][0]
                     and labels[row['anchor']]==labels[row['positive']]==source
                     and labels[row['H']]==labels[row['C']]==target, 'Anchor, class or shared positive mismatch')
    for direction, result in results.items():
        pairs = [row for row in rows if row['direction']==direction]
        h, c = (Counter(row[arm] for row in pairs) for arm in ('H','C'))
        same_bucket = all(sum(row['windows'][1]>=b for b in (1,2,4,8))==
                          sum(row['windows'][2]>=b for b in (1,2,4,8)) for row in pairs)
        base.require(len(pairs)==result['paired'] and (h==c)==result['same_partner_multiset'] and
                     same_bucket==result['same_window_bucket_per_anchor'] and
                     all(max(arm.values(),default=0)<=result['reuse_cap'] for arm in (h,c)),
                     'Pairing export differs from summary')


def make_report(summary):
    directions = summary['directions']
    lines = ['# Flow 难样本配对预检 v2','',
             'WebBased→Recon 的伙伴复用上限为 3，Recon→WebBased 为 6。配对沿用 v1 的冻结训练表示和随机种子。','',
             '| 方向 | 版本 | 成功配对 | 不同伙伴 H / C | 有效伙伴 H / C | Flow 均值 H / C | H−C |',
             '|---|---|---:|---:|---:|---:|---:|']
    def pair(item):
        return f"{item['H']} / {item['C']}"
    for direction, versions in summary['comparison'].items():
        for version, stats in versions.items():
            lines.append(f"| {direction} | {version} | {stats['paired']:,} | {pair(stats['distinct_partners'])} | "
                         f"{pair(stats['effective_partners'])} | {pair(stats['flow_mean'])} | {stats['H_minus_C_flow_mean']} |")
    lines += ['', '## 伙伴复用', '',
              '两臂共用同一批对侧槽位，表中每格为 H / C 的伙伴数。0 次计入对侧候选池。','',
              '| 方向 | 版本 | 0 次 | 1 次 | 2 次 | 3 次 | 4 次 | 5 次 | 6 次 |',
              '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for direction, versions in summary['comparison'].items():
        for version, stats in versions.items():
            counts = [pair({arm:stats['reuse_histogram'][arm].get(str(n),0) for arm in ('H','C')}) for n in range(7)]
            lines.append(f"| {direction} | {version} | "+" | ".join(counts)+" |")
    lines += ['', '## 冻结 Packet 距离', '',
              '距离差为到跨类伙伴的距离减去到共享同类正例的距离。差越小，当前表示下越难区分。','',
              '| 方向 | 版本 | 距离差中位数 H / C | 跨类伙伴更近的锚点数 H / C |',
              '|---|---|---:|---:|']
    for direction, versions in summary['comparison'].items():
        for version, stats in versions.items():
            lines.append(f"| {direction} | {version} | {pair(stats['packet_margin_median'])} | {pair(stats['packet_negative_closer'])} |")
    lines += ['', '## 验收', '']
    gate_names = {'coverage':'覆盖率', 'window_match':'伙伴多重集及逐锚点窗口桶',
                  'both_arms_have_all_H_matches':'锚点一致和 C 无额外缺配', 'H_closer':'H 平均相似度',
                  'sufficient_diversity':'1,453 个不同伙伴'}
    for direction, result in directions.items():
        failed = [gate_names[k] for k, passed in result['gates'].items() if not passed]
        verdict = '各项验收通过' if not failed else '未通过'+'、'.join(failed)
        lines.append(f"- {direction} 覆盖 {result['coverage']:.2%}，H 缺配 {result['unmatched_H']} 条，"
                     f"C 额外缺配 {result['unmatched_control']} 条，{verdict}。")
    decision = ('配对清单可用于下一轮同一起点、损失和预算的对照，届时只替换 H/C 配对关系。'
                if summary['feasible'] else 'v2 到此结束，失败项见上述验收。')
    lines += ['', decision, '模型更新、验证读取、测试读取均为 0。']
    return '\n'.join(lines)+'\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    previous = json.loads(old_blob(args.repo, 'summary.json', SUMMARY_SHA256))
    old_pairs = old_blob(args.repo, 'pairs.jsonl.gz', PAIRS_SHA256)
    summary, rows, reuse = base.run(args.repo.resolve(), reuse_caps=CAPS, min_partners=MIN_PARTNERS)
    base.require(summary['source_sha256']==previous['source_sha256'],'Training inputs differ from v1')
    audit_pairs(rows, reuse, summary['directions'], old_pairs)
    summary.update(version=2, v1_commit=V1, min_distinct_partners=MIN_PARTNERS,
                   comparison={direction:{'v1':comparable(previous['directions'][direction]),'v2':comparable(result)}
                               for direction,result in summary['directions'].items()})
    def encode(value):
        return (json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()
    files = {'summary.json':encode(summary),'report.md':make_report(summary).encode(),
             'pairs.jsonl.gz':base.rows_blob(rows),'reuse.jsonl.gz':base.rows_blob(reuse)}
    audit = {'passed':True,'feasibility':summary['feasible'],'paired_anchors':len(rows),'reuse_rows':len(reuse),
             'v1_commit':V1,'v1_summary_sha256':SUMMARY_SHA256,'v1_pairs_sha256':PAIRS_SHA256,
             'same_v1_shared_positives':len(rows),'inputs':summary['source_sha256'],
             'code_and_protocol_sha256':{str(path.relative_to(base.ROOT).as_posix()):
                 digest(path.read_bytes().replace(b'\r\n',b'\n'))
                 for path in (Path(__file__).resolve(),Path(base.__file__).resolve(),PROTOCOL)},
             'files_sha256':{name:digest(data) for name,data in files.items()},
             'model_updates':0,'validation_reads':0,'test_reads':0}
    args.out.mkdir(parents=True, exist_ok=True)
    for name, blob in {**files,'audit.json':encode(audit)}.items():
        path = args.out/name
        if path.exists():
            existing = path.read_bytes()
            if not name.endswith('.gz'):
                existing = existing.replace(b'\r\n',b'\n')
            base.require(existing==blob,'Existing output differs: '+str(path))
        else:
            path.write_bytes(blob)
    print(make_report(summary))


if __name__=='__main__':
    main()
