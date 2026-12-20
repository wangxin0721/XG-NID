"""Fifth-stage train-only J1 diagnostic. No neural checkpoint, optimizer or deployment path."""
import argparse
from pathlib import Path

import torch

import flow_mean_preflight as prev
import flow_mean_stats
import flow_permutation_stats as stats
from conditional_pair_inputs import sha, TrainingGraphs
from conditional_pair_preflight import pack
from dpti_replay import check, dump, snapshot, LABELS
from xgnid import flow_permutation as k

OUT = 'flow_permutation_preflight_v1'
LOCK = 'd2499aaa2057534d68878432c59e7eb969920b0c'
BASE = '201843353fd9c27eb31b861e55c15794e3a1c618'
REF = '15d2b490d1059fda356ec77d75e565a9716500ec'
RECEIPT_SHA = '14202c90562d69e2493da5b5aef5fc5010f9c768c96f496261a7fe3e517bb144'
FILES, RECEIPT = prev.FILES, prev.RECEIPT
RECON_COUNTS = (3608, 395, 2674, 41, 498, 539, 0)


class CountedGraphs(TrainingGraphs):
    def __init__(self, repo, rows):
        super().__init__(repo, rows)
        self.packets = []

    def load(self, row):
        graph = super().load(row)
        self.packets.append(int(graph['packet'].x.shape[0]))
        return graph


def configuration(rev):
    return dict(source_commit=rev, protocol=LOCK, prior_results=REF, prior_source=BASE,
                prior_receipt_sha256=RECEIPT_SHA, first_results=prev.history.REF,
                first_receipt_sha256=prev.history.RECEIPT_SHA, dataset=prev.first.configuration(rev),
                roles=dict(A='label-free references',B='diagnostic ridge',C='repeated holdout'),
                channels=list(k.b.CHANNELS), primary='no_mu', secondary='given_mu',
                input_width=k.j.WIDTH, local_width=33, rank_relative_tolerance=k.CUT,
                arms=stats.NAMES, controls=list(k.CONTROLS), comparisons=list(map(list,stats.PAIRS)),
                signed_only=['K2','K8'], fixed_K1=list(k.SWAPS), decisions=list(k.DECISIONS),
                ridge=k.b.RIDGE, compact_check='sqrt(2) after standardizing identical pairs',
                exact_replay='both tables K0=J0 and K1=J1, all matched C',
                uncertainty=dict(seed=42, draws=stats.DRAWS, groups='receiver', fixed_donors=True),
                descriptive_activity=k.edge.ACTIVE, tolerance=k.edge.TOL,
                train_only=True, repeated_training_holdout=True, automatic_training=False)


def prior_run(repo):
    view = snapshot(repo,'origin',REF,prev.OUT,FILES+[RECEIPT])
    check(sha(view.data(RECEIPT))==RECEIPT_SHA, 'Stage four receipt changed')
    cfg, audit, summary, seal = (view.json(f) for f in ('config.json','audit.json','summary.json',RECEIPT))
    expected = prev.configuration(BASE)
    expected['dataset']['torch'] = cfg['dataset']['torch']
    check(cfg==expected and seal['source_commit']==audit['source_commit']==BASE
          and seal['protocol']==audit['protocol']==prev.LOCK and seal['passes']==2
          and seal['passed'] and seal['recomputed'] and audit['passed'] and audit['prior_reproduced']
          and seal['sha256']=={f:sha(view.data(f)) for f in FILES}
          and audit['files']=={f:sha(view.data(f)) for f in FILES if f!='audit.json'}
          and audit['cohort_sha256']==prev.first.inp.COHORT and audit['train_graph_reads']==107621
          and audit['group_overlap']==audit['ordered_forward_calls']==audit['model_updates']
          ==audit['validation_reads']==audit['test_reads']==0
          and summary['class_order']==LABELS, 'Unexpected J0-J4 archive')
    records = view.rows('held_train.jsonl.gz')
    flow_mean_stats.verify(records)
    check(len(records)==21640 and sum(r['pred'] is not None for r in records)==13432, 'C coverage drift')
    return audit,summary,records


def load_cache(repo):
    first,ref,prior = prev.history.previous(repo)
    old,summary,archive = prior_run(repo)
    rows,n,meta = prev.first.read_train(repo)
    check(sha(meta.numpy().tobytes())==old['metadata_sha256']==first['metadata_sha256']
          and old['flow_sha256']==first['flow_sha256'], 'Prior sample binding')
    return first,ref,prior,summary,archive,rows,n,meta


def check_recon(data):
    r = data['Recon']
    check(tuple(r[key] for key in ('total','zero','one','two','at_least_three','matched','unpaired'))
          == RECON_COUNTS, 'Recon denominator drift')


def reference_predictions(rows):
    return {m:{a:[r['pred'][m]['J'+a[-1]] for r in rows if r['pred'] is not None]
               for a in ('K0','K1')} for m in k.j.WIDTH}


def diagnose(flow, n, packets, meta, complete, inputs, prior, archive):
    _,_,labels,folds,mapping,_,actual,null,valid = inputs
    target = actual-null
    mu,length,_,missing,_ = k.b.fit_behavior(flow,n,target,valid,folds)
    match = mapping>=0
    check(not missing[match].any(), 'Missing A reference')
    errors = prev.check_estimates(inputs,n,complete,mu,length,prior,archive)
    print('Training C identifiers, donors, masks and prior behavior estimates verified.', flush=True)
    local,peaks,gaps,checks = k.construct(n,meta,complete,inputs)
    coverage = stats.coverage_splits(inputs,n,packets,complete,peaks)
    check_recon(coverage['C'])
    print('Recon in held training groups:', coverage['C']['Recon'],flush=True)
    fit,held = folds[match]==3, folds[match]==4
    public = k.j.public_inputs(flow[match],n[match],valid[match],null[match],target[match],mu[match])
    pred,diag = k.probe(public,local,fit,held,torch.as_tensor(labels)[match][fit],reference_predictions(archive))
    print('Both tables reproduced all matched J0/J1 decisions. Closed-form controls finished.',flush=True)
    checks.update(prior_errors=errors,diagnostics=diag,replayed_per_arm=int(held.sum()),fit_rows=int(fit.sum()))
    predictions = {m:p.tolist() for m,p in pred.items()}
    moved = gaps[held].tolist()
    active = peaks[folds==4].tolist()
    masks = valid[folds==4].tolist()
    counts = packets[folds==4].tolist()
    records, cursor = [],0
    for i,r in enumerate(archive):
        row = {field:r[field] for field in prev.IDENTITY}
        row.update(packets=counts[i],peak=[v if ok else None for ok,v in zip(masks[i],active[i])],
                   pred=None, gap=None)
        if r['donor'] is not None:
            row['pred'] = {m:dict(zip(k.DECISIONS,p[cursor])) for m,p in predictions.items()}
            row['gap'] = dict(zip(k.SWAPS,moved[cursor]))
            cursor += 1
        records.append(row)
    check(cursor==int(held.sum()), 'Unconsumed predictions')
    return records,checks,coverage


def compute(repo, rev):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    first,ref,prior,summary4,archive,rows,n,meta = load_cache(repo)
    graphs = CountedGraphs(repo,rows)
    flow,complete,topology = prev.first.original(graphs,n,meta)
    packets = torch.tensor(graphs.packets)
    check(graphs.reads==len(rows)==len(packets) and sha(flow.numpy().tobytes())==first['flow_sha256']
          and topology==ref['relation_in_degrees'], 'Graph scan or Flow82 drift')
    inputs = prev.history.identity(rows,n,meta,complete,first,ref)
    check(inputs[5]==summary4['splits'], 'J0-J4 partition drift')
    records,technical,coverage = diagnose(flow,n,packets,meta,complete,inputs,prior,archive)
    held = stats.summarize(records)
    check(held['coverage']==coverage['C'], 'Published C coverage drift')
    for mode in k.j.WIDTH:
        for arm in ('0','1'):
            old = summary4['held']['tables'][mode]['all']['metrics']['J'+arm]
            new = held['tables'][mode]['all']['metrics']['K'+arm]
            check(all(old[t]==new[t] for t in old), 'Prior classification matrix or macro changed')
    summary = dict(splits=inputs[5],class_order=LABELS,coverage=coverage,structure=technical,held=held)
    files = {'config.json':dump(configuration(rev)), 'held_train.jsonl.gz':pack(records),
             'summary.json':dump(summary), 'report.md':stats.report(summary).encode('utf-8')}
    files['audit.json'] = dump(dict(source_commit=rev,protocol=LOCK,prior_reproduced=True,passed=True,
        prior_receipt_sha256=RECEIPT_SHA,first_receipt_sha256=prev.history.RECEIPT_SHA,
        train_graph_reads=graphs.reads,flow_sha256=first['flow_sha256'],metadata_sha256=first['metadata_sha256'],
        cohort_sha256=prev.first.inp.COHORT,group_overlap=0,packet_counts_checked=len(packets),
        recon_C=coverage['C']['Recon'],replayed_J0_J1_per_table=2*technical['replayed_per_arm'],
        expectation_ridge_fits=3,diagnostic_ridge_fits=len(k.j.WIDTH)*len(k.ARMS),
        compact_equivalence_fits=len(k.j.WIDTH),fixed_replays=len(k.j.WIDTH)*len(k.SWAPS),
        ordered_forward_calls=0,model_updates=0,formal_predictions_changed=0,validation_reads=0,test_reads=0,
        automatic_training=False,files={name:sha(data) for name,data in files.items()}))
    return files


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('repo', type=Path)
    parser.add_argument('rev')
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    payload = compute(args.repo,args.rev)
    args.out.mkdir()
    for filename,content in payload.items():
        (args.out/filename).write_bytes(content)
