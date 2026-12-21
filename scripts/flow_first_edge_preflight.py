"""L0-L6 training-only preflight with historical predictions as replay checks."""
import argparse
from pathlib import Path

import torch

import flow_permutation_preflight as prior
import flow_first_edge_stats as stats
import flow_first_trace as trace
from conditional_pair_inputs import sha
from conditional_pair_preflight import pack
from dpti_replay import check, dump, snapshot, LABELS
from xgnid import flow_first_edge as l
from xgnid import flow_permutation as k

OUT = 'flow_first_edge_preflight_v1'
LOCK = '0588515cdaae265e739a19d6420c9a263427254b'
BASE = '628e5349613a65eb550b916f16cb187cb37a82f1'
REF = 'ab087ea8a1b9b08ab0f9ad690d991db2028a6b67'
RECEIPT_SHA = '5f984e3b7a38c661d39e0dd658bf50c49d4c071221fb45e32b16be2b7e1b59bc'
FILES, RECEIPT = prior.FILES, prior.RECEIPT
first = prior.prev.first
history = prior.prev.history


def configuration(rev):
    return dict(source_commit=rev, protocol=LOCK, prior_results=REF, prior_source=BASE,
                prior_receipt_sha256=RECEIPT_SHA, first_results=history.REF,
                first_receipt_sha256=history.RECEIPT_SHA, dataset=first.configuration(rev),
                roles=dict(A='unlabelled reference',B='diagnostic ridge and length vote',C='repeated holdout'),
                arms=stats.NAMES,controls=list(l.CONTROLS),contrasts=list(map(list,stats.PAIRS)),
                primary='no_mu.L1-L3',replay=l.PRIOR,modes=list(l.MODES),input_width=l.WIDTH,
                first_fields=['direction','log_payload','switch','abs_log_payload_change'],
                same_coefficients='L2 uses L1',rank_relative_tolerance=k.CUT,local_width=33,
                ridge=k.b.RIDGE,tolerance=k.edge.TOL,descriptive_activity=k.edge.ACTIVE,
                candidate_flow_columns_zero_based=trace.COLUMNS,
                uncertainty=dict(seed=42,draws=stats.DRAWS,groups='receiver',fixed_donors=True),
                train_only=True,repeated_training_holdout=True,automatic_training=False)


def previous(repo):
    view = snapshot(repo,'origin',REF,prior.OUT,FILES+[RECEIPT])
    check(sha(view.data(RECEIPT))==RECEIPT_SHA, 'K receipt hash drift')
    cfg,audit,summary,seal = (view.json(x) for x in ('config.json','audit.json','summary.json',RECEIPT))
    expected = prior.configuration(BASE)
    expected['dataset']['torch'] = cfg['dataset']['torch']
    check(cfg==expected and seal['source_commit']==audit['source_commit']==BASE
          and seal['protocol']==audit['protocol']==prior.LOCK and seal['passes']==2
          and seal['passed'] and seal['recomputed'] and audit['passed'] and audit['prior_reproduced']
          and seal['sha256']=={f:sha(view.data(f)) for f in FILES}
          and audit['files']=={f:sha(view.data(f)) for f in FILES if f!='audit.json'}
          and audit['cohort_sha256']==first.inp.COHORT and audit['train_graph_reads']==107621
          and audit['group_overlap']==audit['ordered_forward_calls']==audit['model_updates']
          ==audit['validation_reads']==audit['test_reads']==audit['formal_predictions_changed']==0
          and not audit['automatic_training'] and summary['class_order']==LABELS,'Unexpected K archive')
    archive = view.rows('held_train.jsonl.gz')
    check(len(archive)==21640 and prior.stats.validate(archive)==summary['coverage']['C']
          and summary['coverage']['C']['Recon']['windows_0_to_19'][9]==414,
          'K identities, coverage or 9-window count drift')
    prior.check_recon(summary['coverage']['C'])
    return audit,summary,archive


def load_cache(repo):
    audit,summary,archive = previous(repo)
    old,ref,estimates = history.previous(repo)
    rows,n,meta = first.read_train(repo)
    check(sha(meta.numpy().tobytes())==audit['metadata_sha256']==old['metadata_sha256']
          and audit['flow_sha256']==old['flow_sha256'], 'Historical training hash drift')
    return old,ref,estimates,summary,archive,rows,n,meta


def verify_support(inputs,n,meta,complete,packets,estimates,summary,archive):
    check(inputs[5]==summary['splits'], 'K split drift')
    index = prior.prev.verify_cohort(inputs,n,complete,estimates,archive)
    local,peaks,activity,checks = l.construct(n,meta,complete,inputs)
    counts = prior.stats.coverage_splits(inputs,n,packets,complete,peaks)
    check(counts==summary['coverage'], 'Historical coverage changed')
    prior.check_recon(counts['C'])
    baseline = torch.tensor([[v or 0. for v in r['peak']] for r in archive],dtype=torch.double)
    k.edge.record_max(checks['max_abs_error'],'K_peaks',peaks[index]-baseline)
    check(packets[index].tolist()==[r['packets'] for r in archive], 'Packet count changed')
    return local,activity,checks,counts


def targets(archive):
    return {m:{old:[r['pred'][m][old] for r in archive if r['pred'] is not None]
               for old in l.PRIOR.values()} for m in k.j.WIDTH}


def length_vote(train_lengths,train_labels):
    counts = torch.bincount(8*train_lengths+train_labels,minlength=160).reshape(20,8)
    return {str(i):int(row.argmax()) for i,row in enumerate(counts) if row.sum()>0}


def diagnose(flow,n,meta,complete,packets,graph_trace,inputs,estimates,summary,archive):
    _,_,labels,folds,mapping,_,actual,null,valid = inputs
    local,activity,technical,counts = verify_support(
        inputs,n,meta,complete,packets,estimates,summary,archive)
    print('K support and direct first-edge identity checked',technical['max_abs_error'],flush=True)
    match = mapping>=0
    fit,held = folds[match]==3,folds[match]==4
    target = actual-null
    mu,length,_,missing,_ = k.b.fit_behavior(flow,n,target,valid,folds)
    check(not missing[match].any(),'Missing A reference')
    technical['prior_errors'] = prior.prev.check_estimates(inputs,n,complete,mu,length,estimates,archive)
    public = k.j.public_inputs(flow[match],n[match],valid[match],null[match],target[match],mu[match])
    public['first'] = torch.cat((public['no_mu'],trace.first_fields(graph_trace,n,meta,match)),1)
    fitting_labels = torch.as_tensor(labels)[match][fit]
    pred,diag = l.probe(public,local,fit,held,fitting_labels,targets(archive))
    vote = length_vote(n[match][fit],fitting_labels)
    technical.update(diagnostics=diag,replayed_per_arm=int(held.sum()),fit_rows=int(fit.sum()),
                     length_votes=vote)
    print('K3, K9 and K1 replayed in both tables. L1 and L2 decisions identical.',flush=True)
    predictions = {m:p.tolist() for m,p in pred.items()}
    active = (activity[match][held]>k.edge.ACTIVE).tolist()
    rows,idx = [],0
    for r in archive:
        row = {f:r[f] for f in (*prior.prev.IDENTITY,'packets','peak')}
        row.update(pred=None,active=None,length_vote=None)
        if r['donor'] is not None:
            row.update(pred={m:dict(zip(l.ARMS,p[idx])) for m,p in predictions.items()},
                       active=active[idx],length_vote=vote[str(r['windows'])])
            idx += 1
        rows.append(row)
    check(idx==int(held.sum()),'C decision count')
    return rows,technical,counts


def compute(repo,rev):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    old,ref,estimates,summary5,archive,rows,n,meta = load_cache(repo)
    graphs = trace.Graphs(repo,rows)
    flow,complete,topology = first.original(graphs,n,meta)
    packets = torch.tensor([t.nodes for t in graphs.trace])
    check(graphs.reads==len(rows)==len(packets) and sha(flow.numpy().tobytes())==old['flow_sha256']
          and topology==ref['relation_in_degrees'], 'Original train scan drift')
    inputs = history.identity(rows,n,meta,complete,old,ref)
    evidence = trace.length_trace(graphs.trace,flow,n,meta,inputs)
    records,structure,coverage = diagnose(flow,n,meta,complete,packets,graphs.trace,
                                         inputs,estimates,summary5,archive)
    held = stats.summarize(records)
    check(held['coverage']==coverage['C'],'C coverage recount')
    for mode in k.j.WIDTH:
        for arm,orig in l.PRIOR.items():
            old_scores = summary5['held']['tables'][mode]['all']['metrics'][orig]
            check(old_scores==held['tables'][mode]['all']['metrics'][arm],'Historical metric drift')
    summary = dict(splits=inputs[5],class_order=LABELS,coverage=coverage,structure=structure,
                   trace=evidence,held=held)
    files = {'config.json':dump(configuration(rev)), 'held_train.jsonl.gz':pack(records),
             'summary.json':dump(summary), 'report.md':stats.report(summary).encode('utf-8')}
    files['audit.json'] = dump(dict(source_commit=rev,protocol=LOCK,prior_reproduced=True,passed=True,
        prior_receipt_sha256=RECEIPT_SHA,first_receipt_sha256=history.RECEIPT_SHA,
        train_graph_reads=graphs.reads,flow_sha256=old['flow_sha256'],metadata_sha256=old['metadata_sha256'],
        cohort_sha256=first.inp.COHORT,group_overlap=0,packet_counts_checked=len(packets),
        recon_C=coverage['C']['Recon'],replayed_K_decisions=6*structure['replayed_per_arm'],
        expectation_ridge_fits=3,diagnostic_ridge_fits=len(l.MODES)*len(l.FITTED),
        fixed_L2_replays=len(l.MODES),ordered_forward_calls=0,model_updates=0,
        formal_predictions_changed=0,validation_reads=0,test_reads=0,automatic_training=False,
        files={name:sha(data) for name,data in files.items()}))
    return files


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('repo',type=Path)
    parser.add_argument('rev')
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    payload = compute(args.repo,args.rev)
    args.out.mkdir()
    for filename,content in payload.items():
        (args.out/filename).write_bytes(content)
