"""Group-out-of-fold Flow scores. Only the held-out classifier head is cross-fitted."""
import hashlib
import json
import warnings

import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from class_candidate_evidence import CONDITIONAL, PHASE, snapshot
from fixed_transition_archive import canonical_sha, require

ORDERED = "4d748e8aa315a171cb2f3ee5e5bc88b3b4696582fc35a2ae22acaad4ad417c2c"
CACHE = {"train": "c82d900ecd6f4a1dcb60706e28b836d1956bd0bcacac613ee426105a68a41578",
         "val": "000e0c8aedd5d717686c8324318eb19bd0d0bad751a9920e0558edb588ab7ca2"}
COUNTS = {"train": 107621, "val": 13446}
MANIFEST = "b8e9b0810471d0c2b52033488fab640625c3731315afd5d2add1571bd2518827"


def projection(repo, part):
    filename = "projected_" + part
    snap = snapshot(repo, "origin", CONDITIONAL, PHASE, (filename+".pt", filename+"_receipt.json"))
    value, receipt = snap.tensor(filename+".pt"), snap.json(filename+"_receipt.json")
    ids, y, binding = value["ids"], value["labels"], value["binding"]
    x = value["features"]["flow"].numpy().astype(np.float64)
    require(receipt["partition"] == part and receipt["sha256"] == CACHE[part] == snap.verified[filename+".pt"]["sha256"]
            and receipt["only_frozen_coordinates"] and receipt["binding"] == binding
            and binding["source_weights"]["joint_ordered"] == ORDERED
            and binding["source"]["manifest_sha256"] == MANIFEST
            and canonical_sha(list(zip(ids, y))) == binding["sample_identity_sha256"][part]
            and len(set(ids)) == len(y) == COUNTS[part] and x.shape == (len(ids), 32)
            and np.isfinite(x).all(), "Frozen projection, cohort or checkpoint differs: "+part)
    return ids, np.asarray(y, dtype=int), x, value["reference_predictions"]["joint_ordered"]


def train_groups(repo, ids, y):
    path = repo/"data/processed/ciciot2023_grouped_input_v1/samples.jsonl"
    h, selected = hashlib.sha256(), {}
    with path.open("rb") as stream:
        for line in stream:
            h.update(line)
            row = json.loads(line)
            if row["partition"] == "train":
                require(row["sample_id"] not in selected and row["group_id"], "Duplicate ID or empty group")
                selected[row["sample_id"]] = (row["label"], row["group_id"])
    require(h.hexdigest() == MANIFEST and set(ids) == set(selected)
            and all(selected[k][0] == label for k, label in zip(ids, y)), "Train manifest differs")
    return [selected[k][1] for k in ids]


def folds_for(groups):
    mapping = {g: int.from_bytes(hashlib.sha256(("42:"+g).encode()).digest()[:8], "big") % 5
               for g in set(groups)}
    return np.asarray([mapping[g] for g in groups])


def fit_head(x, y):
    require(set(y.tolist()) == set(range(8)), "Training fold lacks a class")
    scaler = StandardScaler().fit(x)
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("error", ConvergenceWarning)
        model = LogisticRegression(C=1., solver="lbfgs", max_iter=1000, tol=1e-6, random_state=42)
        model.fit(scaler.transform(x), y)
    return {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
            "coef": model.coef_.tolist(), "intercept": model.intercept_.tolist()}


def score(head, x):
    with threadpool_limits(limits=1):
        z = ((x - head["mean"]) / head["scale"]) @ np.asarray(head["coef"]).T + head["intercept"]
    p = np.exp(z - z.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True)


def margins(p, y):
    other = p.copy()
    other[np.arange(len(y)), y] = -np.inf
    return p[np.arange(len(y)), y] - other.max(axis=1)


def table(ids, y, x, groups, heads):
    folds = folds_for(groups)
    p = np.empty((len(ids), 8))
    for k in range(5):
        held = folds == k
        require(set(y[held].tolist()) == set(range(8)), "Held-out fold lacks a class")
        p[held] = score(heads["folds"][k], x[held])
    margin = margins(p, y)
    raw = 1. + (1. - margin)/2.
    weight = raw.copy()
    masses = []
    for label in range(8):
        ix = y == label
        weight[ix] /= raw[ix].mean()
        require(abs(weight[ix].sum()-ix.sum()) < 1e-7, "Per-class mass differs")
        masses.append({"class": label, "samples": int(ix.sum()), "weight_sum": float(weight[ix].sum()),
                       "min": float(weight[ix].min()), "max": float(weight[ix].max()),
                       "flow_errors": int((p[ix].argmax(1) != y[ix]).sum())})
    require(np.isfinite(weight).all() and weight.min() >= .5 and weight.max() <= 2., "Invalid weights")
    pred = p.argmax(1)
    rows = [{"sample_id": sid, "group_id": g, "label": int(label), "fold": int(k),
             "flow_pred": int(guess), "margin": float(m), "weight": float(w)}
            for sid,g,label,k,guess,m,w in zip(ids,groups,y,folds,pred,margin,weight)]
    return rows, masses


def fit_tables(ids,y,x,groups):
    folds = folds_for(groups)
    heads = {"folds": [], "sklearn": sklearn.__version__}
    for k in range(5):
        fit = folds != k
        heads["folds"].append(fit_head(x[fit],y[fit]))
        print("OOF Flow head", k+1, "/ 5", flush=True)
    rows, masses = table(ids,y,x,groups,heads)
    heads["diagnostic_only"] = fit_head(x,y)
    return heads, rows, masses


def prepare(repo):
    ids,y,x,_ = projection(repo,"train")
    return fit_tables(ids,y,x,train_groups(repo,ids,y))
