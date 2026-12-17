"""J0-J4. Only the pinned training cohort, metadata, and Flow82 before message passing."""
import argparse
from pathlib import Path
import torch

import flow_behavior_preflight as first
import flow_edge_deviation as history
import flow_edge_message as stage3
from flow_edge_message_stats import verify as verify_previous
from conditional_pair_inputs import sha, TrainingGraphs
from conditional_pair_preflight import pack
from dpti_replay import check, dump, snapshot
from xgnid import flow_behavior as b, flow_edge_deviation as edge, flow_mean as j

OUT = 'flow_mean_preflight_v1'
LOCK = '6178a8a6139e32842c0b2e956ac9c229df316777'
BASE = '5ab526ebc22f30e139bd03d26866e9c8d8960869'
REF = 'c4c0d28e442546d3751967945ad8fdf977c4274e'
RECEIPT_SHA = '6cc46122c378b62f7010b2ea8032292121e8f48f9c5635c7e7a91bd202bf09c4'
FILES, RECEIPT = history.FILES, history.RECEIPT
IDENTITY = ('sample_id', 'group_id', 'label', 'complete', 'windows', 'donor', 'seen')


def configuration(rev):
    return dict(source_commit=rev, protocol=LOCK, prior_results=REF, prior_source=BASE,
                prior_receipt_sha256=RECEIPT_SHA, first_results=history.REF,
                first_receipt_sha256=history.RECEIPT_SHA, dataset=first.configuration(rev),
                channels=list(b.CHANNELS), roles=dict(A='reference',B='ridge',C='describe'),
                local_width=33, input_width=j.WIDTH, primary='no_mu', attribution='given_mu',
                offsets=dict(J0='observed',J1='permutation residual',J2='length + template',
                             J3='donor + template',J4='own + template'),
                decisions=list(j.DECISIONS), controls=list(j.CONTROLS), ridge=b.RIDGE,
                uncertainty=dict(seed=42, draws=1000, groups='receiver', fixed_donors=True),
                exact_replay='given_mu.J4 == stage3.local.template', descriptive_difference=edge.ACTIVE,
                tolerance=edge.TOL, repeated_training_holdout=True, train_only=True, automatic_training=False)


def previous(repo):
    view = snapshot(repo, 'origin', REF, stage3.OUT, FILES+[RECEIPT])
    check(sha(view.data(RECEIPT)) == RECEIPT_SHA, 'Stage three receipt changed')
    receipt = view.json(RECEIPT)
    config, audit, summary = (view.json(k+'.json') for k in ('config','audit','summary'))
    check(receipt['passed'] and receipt['recomputed'] and receipt['passes'] == 2
          and receipt['source_commit'] == config['source_commit'] == audit['source_commit'] == BASE
          and receipt['protocol'] == config['protocol'] == audit['protocol'] == stage3.LOCK
          and receipt['sha256'] == {k:sha(view.data(k)) for k in FILES}
          and audit['files'] == {k:sha(view.data(k)) for k in FILES if k != 'audit.json'}
          and audit['passed'] and audit['prior_reproduced'] and audit['train_graph_reads'] == 107621
          and audit['model_updates'] == audit['group_overlap'] == audit['validation_reads'] ==
          audit['test_reads'] == 0, 'Unexpected stage three archive')
    rows = view.rows('held_train.jsonl.gz')
    verify_previous(rows)
    check(len(rows)==21640 and sum(r['pred'] is not None for r in rows)==13432, 'Prior counts')
    metric = summary['held']['subsets']['all']['metrics']['local.template']
    check(abs(metric['macro']-0.8384376034497434)<1e-12, 'Stage three reference score')
    return audit, summary['splits'], rows, metric


def verify_cohort(inputs, n, complete, first_rows, old):
    ids, groups, labels, folds, mapping, plan, _, _, valid = inputs
    index = torch.where(folds==4)[0].tolist()
    check(len(index) == len(first_rows) == len(old) == plan['C']['n'], 'C count drift')
    for i, a, z in zip(index, first_rows, old):
        partner = int(mapping[i])
        row = (ids[i],groups[i],labels[i],bool(complete[i]),int(n[i]),
               ids[partner] if partner>=0 else None,a['seen'])
        check(row == tuple(a[k] for k in IDENTITY) == tuple(z[k] for k in IDENTITY)
              and ((partner>=0) == (z['pred'] is not None))
              and valid[i].tolist() == [v is not None for v in a['expected']], 'Archived C identity or mask')
    return index


def check_estimates(inputs, n, complete, mu, length, prior, archived):
    _, _, _, folds, mapping, _, actual, null, valid = inputs
    verify_cohort(inputs,n,complete,prior,archived)
    errors = {}
    for key, matrix in (('observed',actual),('null',null),('expected',mu),('length',length),
                        ('wrong',mu[mapping.clamp_min(0)])):
        selected = folds==4
        rows = prior
        if key == 'wrong':
            selected = selected & (mapping>=0)
            rows = [r for r in prior if r['donor'] is not None]
        target = torch.tensor([[float('nan') if v is None else v for v in r[key]]
                               for r in rows],dtype=torch.double)
        check(torch.equal(target.isnan(),~valid[selected]), 'Mask drift '+key)
        edge.record_max(errors,key,matrix[selected]-target.nan_to_num())
    return errors


def diagnose(flow, n, meta, complete, inputs, prior, archived):
    _, _, labels, folds, mapping, _, actual, null, valid = inputs
    target = actual-null
    mu, length, _, missing, _ = b.fit_behavior(flow,n,target,valid,folds)
    match = mapping>=0
    check(not missing[match].any(), 'Missing A length reference')
    errors = check_estimates(inputs,n,complete,mu,length,prior,archived)
    print('C identities, channel masks, donor and earlier mean estimates reproduced.',flush=True)
    features, levels, movement, checks = j.construct(n,meta,complete,folds,mapping,mu,length,valid)
    fit, held = folds[match]==3, folds[match]==4
    shared = j.public_inputs(flow[match],n[match],valid[match],null[match],target[match],mu[match])
    pred = j.probes(shared,features,fit,held,torch.as_tensor(labels)[match][fit])
    check(pred['given_mu'][:,4].tolist() ==
          [r['pred']['local.template'] for r in archived if r['pred'] is not None],
          'J4 does not reproduce the prior template')
    checks.update(prior_errors=errors, prior_decisions=int(held.sum()), fit_rows=int(fit.sum()),
                  tolerance=edge.TOL, signed_coordinates_identical=True)
    print('Reproduced every prior local.template decision with given_mu.J4.',flush=True)
    mse = (levels[held]-target[match][held,:,None]).square()
    mask = valid[match][held].tolist()
    decisions = {k:p.tolist() for k,p in pred.items()}
    moved = movement[held].tolist()
    values = mse.tolist()
    result, i = [], 0
    for old in archived:
        row = {k:old[k] for k in IDENTITY}
        row.update(pred=None, mse=None, movement=None)
        if old['donor'] is not None:
            row.update(pred={name:dict(zip(j.DECISIONS,p[i])) for name,p in decisions.items()},
                       mse=[v if ok else None for v,ok in zip(values[i],mask[i])],
                       movement=dict(zip(j.CONTROLS,moved[i])))
            i += 1
        result.append(row)
    check(i == int(held.sum()), 'Unconsumed predictions')
    return result, checks


def compute(repo, rev):
    from flow_mean_stats import summarize, report
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    audit, reference, prior = history.previous(repo)
    old_audit, plan, archived, metric = previous(repo)
    rows,n,meta = first.read_train(repo)
    graphs = TrainingGraphs(repo,rows)
    flow,complete,topology = first.original(graphs,n,meta)
    check(sha(flow.numpy().tobytes()) == audit['flow_sha256'] == old_audit['flow_sha256']
          and sha(meta.numpy().tobytes()) == old_audit['metadata_sha256']
          and topology == reference['relation_in_degrees'], 'Input drift')
    inputs = history.identity(rows,n,meta,complete,audit,reference)
    check(inputs[5] == plan, 'Third stage splits changed')
    records, technical = diagnose(flow,n,meta,complete,inputs,prior,archived)
    held = summarize(records)
    check(held['tables']['given_mu']['all']['metrics']['J4'] == metric, 'Prior matrix or score drift')
    summary = dict(splits=plan, structure=technical, held=held, class_order=first.LABELS)
    files = {'config.json':dump(configuration(rev)), 'held_train.jsonl.gz':pack(records),
             'summary.json':dump(summary),'report.md':report(summary).encode()}
    receipt = dict(source_commit=rev,protocol=LOCK,passed=True,prior_reproduced=True,
                   prior_receipt_sha256=RECEIPT_SHA,first_receipt_sha256=history.RECEIPT_SHA,
                   train_graph_reads=graphs.reads,cohort_sha256=first.inp.COHORT,group_overlap=0,
                   flow_sha256=audit['flow_sha256'],metadata_sha256=audit['metadata_sha256'],
                   replayed_template_decisions=technical['prior_decisions'],
                   expectation_ridge_fits=3,classification_ridge_fits=10,fixed_replays=4,
                   ordered_forward_calls=0,model_updates=0,formal_predictions_changed=0,
                   validation_reads=0,test_reads=0,automatic_training=False,
                   files={k:sha(v) for k,v in files.items()})
    files['audit.json'] = dump(receipt)
    return files


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('repo',type=Path)
    parser.add_argument('rev')
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    payload = compute(args.repo,args.rev)
    args.out.mkdir()
    for k,v in payload.items():
        (args.out/k).write_bytes(v)
