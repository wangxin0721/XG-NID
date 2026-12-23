"""Second implementation for archived counts. Standard library only, no graphs or torch."""
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import sys


def require(ok, key):
    if not ok:
        raise ValueError('Z independent recount: '+key)


def recount(blob, summary):
    sums = Counter()
    group_parts = {}
    by_class = defaultdict(Counter)
    classes = 'Benign WebBased Spoofing Recon Mirai Dos DDos BruteForce'.split()
    cells = {k:defaultdict(Counter) for k in ('layout','clean','content')}
    empty = Counter()
    with gzip.open(io.BytesIO(blob), 'rt', encoding='ascii', newline='') as f:
        stream = csv.reader(f)
        header = next(stream)
        names = ('group','part','label','n','filled','layout','clean','hist','message_Z5',
                 'Z5_step','Z5_pair','remote_Z5_pair','swap_Z5_pair','remote_support','swap_support',
                 'vs_rebuild','vs_adjacent','vs_Z4','dual','mixed')
        indices = [header.index(k) for k in names]
        for row in stream:
            (g, p, y, n, payload, layout, clean, hist, msg, step, pair, far, swap, far_n, swap_n,
             rebuild, neighbor, direction, dual, mixed) = (int(row[j]) for j in indices)
            require(group_parts.setdefault(g,p) == p and p in (0,1,2) and 0 <= y < 8, 'group/label')
            require(1 <= n <= 20 and 0 <= payload <= n and 0 <= msg <= (n if n > 1 else 0) and
                    0 <= step <= n-1 and 0 <= pair <= max(0,n-2), 'support')
            require(far_n == int(n >= 6) and 0 <= far <= far_n and 0 <= swap <= swap_n <= far_n
                    and not rebuild and (n > 2 or not neighbor) and (dual or not direction), 'control')
            s = by_class[classes[y]]
            s['n'] += 1
            s['covered'] += n > 1
            s['one'] += step
            s['two'] += pair
            s['continuous'] += max(0,n-2)
            sums[p] += 1
            sums['packets'] += n
            sums['empty'] += n-payload
            sums['continuous'] += max(0,n-2)
            sums['remote_Z5_pair'] += far
            sums['swap_Z5_pair'] += swap
            sums['mixed'] += mixed
            if p == 2 and n == 2:
                if y == 3 and not payload:
                    empty[layout,clean,hist] += 1
                if payload and y in (1,3):
                    cells['layout'][layout][y] += 1
                    cells['clean'][layout,clean][y] += 1
                    cells['content'][layout,clean,hist][y] += 1
    require([sums[j] for j in range(3)] == [64658,21323,21640] and len(group_parts) == 107575
            and sums['packets'] == 1170720 and sums['empty'] == 568466 and sums['continuous'] == 970669,
            'training totals')
    for name in classes:
        row = summary['panels'][name]
        got = by_class[name]
        require(row['flows'] == got['n'] and row['structure']['hits'] == got['covered'] and
                row['step']['hits'] == got['one'] and row['pair']['hits'] == got['two'] and
                row['pair']['total'] == got['continuous'], name)
    for key in ('remote_Z5_pair','swap_Z5_pair','mixed'):
        require(summary['counts'][key] == sums[key], key)
    for key, counts in cells.items():
        row = summary['collisions']['wr'][key]
        require(row['minority'] == sum(min(v[1],v[3]) for v in counts.values()) and
                row['rows'] == sum(sum(v.values()) for v in counts.values()), key)
    require(sorted(empty.values(),reverse=True)[:5] == summary['collisions']['empty']['content']['largest'],
            'empty Recon')
    return dict(flows=sum(sums[i] for i in range(3)), groups=len(group_parts),
                remote_pairs=sums['remote_Z5_pair'], fixed_total_pairs=sums['swap_Z5_pair'])


def verify_directory(folder):
    receipt = json.loads((folder/'publication/github_audit.json').read_bytes())
    require(receipt['passed'] and receipt['recomputed'] and receipt['passes'] == 2 and
            all(receipt[k] == 0 for k in ('validation_reads','test_reads','model_updates')), 'receipt')
    names = ('config.json','audit.json','evidence.csv.gz','mechanics.json','summary.json','report.md','timing.json')
    require(set(receipt['sha256']) == set(names), 'inventory')
    files = {k:(folder/k).read_bytes() for k in names}
    require(all(sha256(v).hexdigest() == receipt['sha256'][k] for k,v in files.items()), 'file digests')
    cfg, audit = (json.loads(files[k+'.json']) for k in ('config','audit'))
    require(audit['passed'] and cfg['partitions'] == ['train'] and
            cfg['source_commit'] == audit['source_commit'] == receipt['source_commit'] and
            cfg['protocol'] == audit['protocol'] == receipt['protocol'] and
            audit['files'] == {k:receipt['sha256'][k] for k in names if k not in ('audit.json','timing.json')},
            'source binding')
    return recount(files['evidence.csv.gz'], json.loads(files['summary.json']))


if __name__ == '__main__':
    print(json.dumps(verify_directory(Path(sys.argv[1])), indent=2))
