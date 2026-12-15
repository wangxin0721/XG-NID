"""Reconstruct the train-only protocol, then apply its fixed transforms to validation."""
import json
import re
import torch

import conditional_pair_checks as checks
import conditional_pair_preflight as pf
import conditional_pair_inputs as inp
import dpti_screen as ds
from dpti_replay import check, snapshot, verify_frozen
from conditional_pair_inputs import sha
from grouped_graphs import FrozenGraphs
from xgnid.conditional_pair import Correction

PREFLIGHT = '3876acfb0cba2d9d44de232dc8c9dda56b609d5f'
SOURCE = 'cb55eeaf53e287cac2ef7cda8c50ae9d095a1337'
RECEIPT = 'publication/github_audit.json'
PAIRS_SHA = '82f2983319190bc87460d60511216a326fde99dfe5ff181222150223473b7475'


def checked_snapshot(repo):
    view = snapshot(repo, 'origin', PREFLIGHT, 'conditional_pair_preflight_v1_r1', pf.FILES+[RECEIPT])
    receipt, audit = view.json(RECEIPT), view.json('audit.json')
    check(receipt['passed'] and receipt['recomputed'] and receipt['mechanism_supported']
          and receipt['source_commit'] == SOURCE and receipt['protocol'] == pf.LOCK
          and receipt['result_commit'] == 'fc5cd6f92f8fce7410ca01a1190245030bbd3e25'
          and receipt['validation_reads'] == receipt['test_reads'] == receipt['model_updates'] == 0
          and receipt['retained_pairs'] == 42923 and receipt['sha256']['pairs.jsonl.gz'] == PAIRS_SHA
          and receipt['sha256'] == {n: sha(view.data(n)) for n in pf.FILES}, 'Invalid preflight receipt')
    check(audit['passed'] and audit['frozen'] and audit['source_commit'] == SOURCE
          and audit['train_graph_reads'] == 107621 and audit['mechanism_supported']
          and view.json('config.json') == json.loads(pf.dump(pf.configuration(SOURCE))), 'Preflight binding')
    return view


class ValidationGraphs(FrozenGraphs):
    def __init__(self, repo, tr, ids, y):
        self.root = tr.root
        self.reads = 0
        raw = (repo/'data/processed/ciciot2023_grouped_input_v1/samples.jsonl').read_bytes()
        check(sha(raw) == inp.MANIFEST, 'Validation index')
        self.rows = [json.loads(line) for line in raw.splitlines() if b'"partition": "val"' in line]
        check(len(self.rows) == len(set(ids)) == len(ids) == len(y) == 13446 and
              [(r['sample_id'], r['label']) for r in self.rows] == list(zip(ids, y.tolist())), 'Val order')
        for key in ('sample_id', 'group_id', 'path'):
            check({r[key] for r in self.rows}.isdisjoint(r[key] for r in tr.rows), 'Overlap '+key)
        check(len({r['path'] for r in self.rows}) == 13446 and
              all(r['partition'] == 'val' and r['container_offset'] == 0 and
                  re.fullmatch(r'data_(?:test_)?[0-9]+\.pt', r['path']) and
                  r['sample_id'] == 'edge_sha256:'+r['edge_hash'] and
                  r['group_id'] == 'node_sha256:'+r['node_hash'] for r in self.rows), 'Invalid val shard')

    def load(self, row):
        check(row['partition'] == 'val', 'Only validation graphs allowed')
        graph = super().load(row)
        self.reads += 1
        return graph


def transform(train, val, stats):
    scale, mu = torch.std_mean(train, dim=0, unbiased=False)
    std = torch.where(scale < 1e-8, torch.ones_like(scale), scale)
    check(sha(torch.stack((mu, std)).numpy().tobytes()) == stats['stats_sha256'], 'Training statistics')
    check(torch.isfinite(val).all(), 'Invalid validation projection')
    return ((val-mu)/std).clamp(-8, 8)


def validation(repo, graphs, train, raw, weights, model, summary):
    name = 'frozen_val_features.pt'
    src = snapshot(repo, 'origin', inp.REV, 'transition_pair_shuffle_s42_v1', [name])
    check(src.verified[name]['sha256'] == ds.HASHES[name], 'Validation cache hash')
    cache = src.tensor(name)
    source = cache['binding']['source']
    check(source['split_id'] == inp.SPLIT and source['backbone_seed'] == 42
          and source['frozen_c_sha256'] == inp.FROZEN, 'Validation source')
    gold_name = 'validation.jsonl.gz'
    view = snapshot(repo, 'origin', ds.PF, 'dpti_preflight_v1', [RECEIPT, gold_name])
    audit = view.json(RECEIPT)
    check(audit['passed'] and audit['recomputed'] and audit['test_reads'] == 0
          and audit['sha256'][gold_name] == sha(view.data(gold_name)), 'Ordered reference')
    gold = list(view.rows(gold_name))
    f = cache['features']
    f.update(ids=cache['ids'], y=torch.as_tensor(cache['labels'], dtype=torch.long))
    vg = ValidationGraphs(repo, graphs, f['ids'], f['y'])
    check([(r['sample_id'], r['label']) for r in gold] ==
          list(zip(f['ids'], f['y'].tolist())), 'Ordered reference rows')
    n = f['lengths']
    check([int((n==0).sum()), int((n==1).sum()), int((n>1).sum())] == [1898,3211,8337], 'Coverage')
    f['offsets'] = n.cumsum(0)-n
    inp.layout(f['transitions'], n)
    print('Checking validation graphs and frozen training transforms', flush=True)
    vf, vp = inp.extract(vg, f, weights)
    stats = summary['standardization']
    f['clean_flow'] = transform(raw[0], vf, stats['flow'])
    f['clean_x'] = transform(torch.cat((raw[1], train['transitions'][:,64:70]), 1),
                             torch.cat((vp, f['transitions'][:,64:70]), 1), stats['packet'])
    f['base'] = checks.ordered_base(model, f)
    proof = checks.zero_check(model, f, Correction())
    proof['exact_val_matches'] = proof.pop('exact_train_matches')
    ref = torch.tensor([r['logp']['B0'] for r in gold])
    with torch.no_grad():
        z = torch.cat([model.fusion(f['flow'][i], f['base'][i])[0] for i in torch.arange(len(n)).split(512)])
    check(z.argmax(1).tolist() == [r['reference'] for r in gold] and
          torch.allclose(z, ref, atol=2e-4, rtol=2e-5), 'Ordered validation replay')
    base = ds.metrics(f['y'], z)
    check(base['errors'] == 210 and round(100*base['macro'],6) == 97.914033, 'Ordered metric drift')
    proof.update(baseline=base, archived_max_error=float((z-ref).abs().max()), atol=2e-4, rtol=2e-5,
                 validation_reads=vg.reads, group_overlap=0, sample_overlap=0, test_reads=0,
                 projections=[sha(t.numpy().tobytes()) for t in (vf, vp)])
    return f, proof


def load(repo):
    view = checked_snapshot(repo)
    audit = view.json('audit.json')
    rows, tr, weights, models, digests = inp.load(repo)
    model = models['pair_true']
    check(audit['digests'] == digests, 'Frozen model drift')
    plan = pf.legacy_plan(rows, tr)
    graphs = inp.TrainingGraphs(repo, rows)
    raw = inp.extract(graphs, tr, weights)
    check([sha(t.numpy().tobytes()) for t in raw] == audit['projected_sha256'], 'Train projections')
    records, summary = pf.evaluate(rows, tr, model, plan, *raw)
    expected = view.json('summary.json')
    actual = json.loads(pf.dump(summary))
    different = sorted(k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k))
    check(summary['mechanism_supported'] and actual == expected, 'Preflight replay drift '+str(different))
    check(sha(pf.pack(records)) == PAIRS_SHA, 'Pair file mismatch')
    keep = [i for i, r in enumerate(records) if r['kept']]
    q, basis = checks.basis(model, tr, rows)
    check(len(keep) == 42923 and basis == summary['fixed_direction'], 'Pair directions')
    tr.update(y=torch.tensor([r[2] for r in rows]), q=q, pairs=plan[0][keep],
              signs=torch.tensor([records[k]['sign'] for k in keep]))
    val, proof = validation(repo, graphs, tr, raw, weights, model, summary)
    verify_frozen(models, digests)
    proof.update(pairs_sha256=PAIRS_SHA, pairs=len(keep), train_graph_reads=graphs.reads,
                 model_digests=digests, train_zero=summary['zero'], gradients=summary['gradient'],
                 basis=basis, normalization=summary['standardization'], train_recomputed=True)
    return tr, val, models, digests, proof
