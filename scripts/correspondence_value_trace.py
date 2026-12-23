"""Y1. Decompose the fixed X flow message by coordinate without excluding any case."""
from pathlib import Path
import json

import numpy as np
import torch

from conditional_pair_inputs import sha
from dpti_replay import check, LABELS
from xgnid import residual_evidence as x

LOCKED = {
    9182:(14,'27501d3902f0ed796b381d2658d2df32fb67cb19e4fa25fb30d7e8aba4cf5723'),
    10520:(19,'04390e5d8e5488b71f017fc8096345f16b4bdc6a3adb00a01e86f87f72c31521')}
NAMES = Path(__file__).resolve().parents[1]/'docs'/'flow_context_source_preflight_v1_columns.json'
COLUMN_SHA = '76c91ddb6f8e68e129f445e22ad861f124179dcfcf087949d4be2e695873da58'


def identify(rows):
    for i,(w,digest) in LOCKED.items():
        r = rows[i]
        check(r['windows']==w and r['label']==3 and not r['filled']
              and sha(r['sample_id'].encode())==digest,'Recon identity or source drift')
    check(len({rows[i]['group_id'] for i in LOCKED})==len(LOCKED),'Recon source drift')


def outcome(target,score):
    return dict(pred=LABELS[int(score.argmax())],sse=float((target-score).square().sum()))


def sensitivity(labels,q,z,indices):
    gain = (np.square(np.eye(8)[labels]-q)-np.square(np.eye(8)[labels]-z)).sum(1)
    hurt = np.maximum(-gain,0.)
    keep = np.ones(len(labels),bool)
    keep[list(indices)] = False
    return dict(n=len(labels),mean_gain=float(gain.mean()),gross_harm=float(hurt.sum()),
                focal_harm=float(hurt[~keep].sum()),
                harm_share=float(hurt[~keep].sum()/hurt.sum()) if hurt.sum()>0 else None,
                remaining=int(keep.sum()),without_focal=float(gain[keep].mean()) if keep.any() else None)


@torch.no_grad()
def trace(table,b,c,scores,indices=None):
    if indices is None:
        indices = tuple(LOCKED)
    names = json.loads(NAMES.read_bytes())
    check(sha('|'.join(names).encode())==COLUMN_SHA,'Column checksum mismatch')
    ids = [{k:r[k] for k in ('group_id','sample_id')} for r in b+c]
    n = len(b)
    y = torch.tensor([r['label'] for r in b])
    target = torch.nn.functional.one_hot(y,8).double()
    folds,_ = x.plan(ids,y)
    raw,seen = x.planes(table)
    s,r = raw['X'],table['DLP']
    sd,mu = torch.std_mean(s[:n],0,unbiased=False)
    lo,hi = s[:n].amin(0),s[:n].amax(0)
    nonzero = (s[:n]!=0).sum(0)
    output = {}
    for k,family in enumerate(x.FAMILIES):
        fitted,_,valid,_,_ = x.cross(table,'X',s,seen['X'],folds,family)
        q = r.new_zeros((len(r),8))
        for a,h in folds:
            q[h] = x.forecast(r[a],target[a],r[h],family)
        residual = torch.where(valid,s-fitted,0.)
        hits = valid[:n].sum(0)
        rms = (residual[:n].square().sum(0)/hits.clamp_min(1)).sqrt()
        scale = torch.where(rms>1e-10,1/rms.clamp_min(1e-10),0.)
        z = torch.where(rms>1e-10,residual/rms.clamp_min(1e-10),0.)
        beta = x.u.b.ridge(z[:n],target-q[:n])
        pred = q[n:]+z[n:]@beta
        ref = scores[:,k,list(x.PATHS).index('flow')]
        check(np.allclose(ref[:,0],q[n:].numpy(),atol=1e-9,rtol=0)
              and np.allclose(ref[:,1],pred.numpy(),atol=1e-9,rtol=0),'Y1 message drift')
        cases = []
        for i in indices:
            row = i+n
            parts = z[row,:,None]*beta
            err = float((parts.sum(0)+q[row]-pred[i]).abs().max())
            check(err<1e-9,'Y1 sum of 33 coordinates')
            norm = parts.norm(dim=1)
            dev = torch.where(sd>1e-10,(s[row]-mu)/sd.clamp_min(1e-10),0.)
            truth = torch.eye(8,dtype=torch.double)[c[i]['label']]
            def describe(j):
                col = x.u.XCOLS[j]
                return dict(index=col,name=names[col],b_visible=n,b_nonzero=int(nonzero[j]),
                    oof_valid=int(hits[j]),oof_nonzero=int(((s[:n,j]!=0)&valid[:n,j]).sum()),
                    oof_residual_nonzero=int((residual[:n,j]!=0).sum()),
                    mean=float(mu[j]),sd=float(sd[j]),valid=bool(valid[row,j]),
                    outside_b=bool(s[row,j]<lo[j] or s[row,j]>hi[j]),
                    standard_deviations=float(dev[j]) if sd[j]>1e-10 else None,
                    rms=float(rms[j]),multiplier=float(scale[j]),normalized_residual=float(z[row,j]),
                    max_abs_oof=float(z[:n,j].abs().max()),beta_norm=float(beta[j].norm()),
                    message_norm=float(norm[j]),message=parts[j].tolist(),
                    without=outcome(truth,pred[i]-parts[j]))
            top = np.argsort(-norm.numpy(),kind='stable')[:3].tolist()
            cases.append(dict(i=i,windows=c[i]['windows'],filled=c[i]['filled'],sum_error=err,
                receiver=outcome(truth,q[row]),full=outcome(truth,pred[i]),
                no_flags=outcome(truth,pred[i]-parts[16:32].sum(0)),
                top=[describe(j) for j in top],most_extreme=describe(int(dev.abs().argmax()))))
        output[family] = dict(cases=cases,sensitivity=sensitivity(
            np.array([r['label'] for r in c]),ref[:,0],ref[:,1],indices))
    return output
