"""Frozen context experiment. Run from the audit directory after fair.py.

The readout consumes only cached region features. Scores of held-out rings
are never used for standardization, fitting, or choosing the stopping step.
"""
from pathlib import Path
import argparse
import itertools
import json
import numpy as np
import torch
from torch.nn import functional as F
from challenge import features
from paired import summarize

STEPS = (5, 10, 20, 40, 80)
FEATURES = ("counts", "local", "whole", "both", "residual")
OBJECTIVES = ("point", "paired", "joint")


def standardized(mat, train):
    mu = mat[train].mean(0)
    sd = mat[train].std(0).clip(1e-6)
    return (mat - mu) / sd


def make_design(counts, local, whole, train):
    c, l, h = [standardized(m.astype(float), train) for m in (counts, local, whole)]
    # Remove predictable linear local context. Fitted on training rows only.
    x = np.c_[c, l]
    beta = np.linalg.solve(x[train].T @ x[train] / train.sum() + np.eye(x.shape[1]),
                           x[train].T @ h[train] / train.sum())
    res = standardized(h - x @ beta, train)
    def join(*blocks):
        # Each block has equal average squared norm on the training set.
        return np.column_stack([m / np.sqrt(len(blocks) * m.shape[1]) for m in blocks])
    return dict(counts=join(c), local=join(c, l), whole=join(c, h),
                both=join(c, l, h), residual=join(c, l, res))


def assignment_table(pairs, ids, y):
    pos = {tuple(row): num for num, row in enumerate(ids)}
    records = []
    for pid, (r, i, j) in enumerate(pairs):
        a, b = pos[r, i], pos[r, j]
        left = np.flatnonzero(y[a] > y[b])
        right = np.flatnonzero(y[b] > y[a])
        assert len(left) and len(right)
        for p, q in itertools.product(left, right):
            records.append((a, b, p, q, pid, r))
    return np.asarray(records).T


def comparison(z, index):
    a, b, p, q = index[:4]
    return (z[a, p] - z[b, p]) - (z[a, q] - z[b, q])


def weights(index):
    pid, rid = index[4:]
    _, first, per_pair = np.unique(pid, return_index=True, return_counts=True)
    n_pairs = np.bincount(rid[first])
    mass = 1 / (np.repeat(per_pair, per_pair) * n_pairs[rid])
    assert np.all(np.diff(pid) >= 0)
    return mass / mass.sum()


def train_arm(design, labels, train, valid, test, table, obj, device):
    tensor = lambda x: torch.as_tensor(x, device=device, dtype=torch.float32)
    x, y = tensor(design), tensor(labels)
    ix = torch.tensor(table, device=device)
    tr, va, te = [torch.as_tensor(m, device=device) for m in (train, valid, test)]
    train_tab = ix[:, tr[ix[0]]]
    val_tab = ix[:, va[ix[0]]]
    wt = tensor(weights(table[:, train[table[0]]]))
    wv = tensor(weights(table[:, valid[table[0]]]))
    w = torch.zeros((x.shape[1], y.shape[1]), device=device, requires_grad=True)
    bias = torch.zeros(y.shape[1], device=device, requires_grad=True)
    opt = torch.optim.AdamW([w, bias], lr=.08, weight_decay=.01)
    best, predictions, trail = -np.inf, None, []
    # Point loss operates on the released interval annotations. Unlisted
    # proteins are unlabeled in the biological sense, counted as 0 here.
    for step in range(1, max(STEPS)+1):
        opt.zero_grad(set_to_none=True)
        scores = x @ w + bias
        loss = 0.
        if obj != "paired":
            loss = loss + F.binary_cross_entropy_with_logits(scores[tr], y[tr])
        if obj != "point":
            loss = loss + (wt * F.softplus(-comparison(scores, train_tab))).sum()
        loss.backward()
        opt.step()
        if step in STEPS:
            with torch.no_grad():
                z = x @ w + bias
                ok = .5 + .5 * comparison(z, val_tab).sign()
                acc = float((wv * ok).sum())
                trail.append(acc)
                if acc > best:
                    best, best_step = acc, step
                    predictions = z[te].cpu().numpy().copy()
    assert predictions is not None and np.isfinite(predictions).all()
    return predictions, {"validation_accuracy": trail, "chosen_step": best_step}


def run(root, device, out):
    torch.set_num_threads(2)
    if device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(.03)
    torch.manual_seed(42)
    rows = json.loads((root/"work/dataset.json").read_text())
    emb = np.load(root/"work/emb.npz")
    ann = np.load(root/"work/cluster_predictions.npz")
    prior = np.load(root/"results/fair_pairs.npz")
    ids, y, pairs = ann["ids"], ann["truth"], prior["ids"]
    assert np.array_equal(ids, emb["index"])
    codes = []
    for i, j in ids:
        a, b, _ = rows[i]["clusters"][j]
        codes.append(features(rows[i]["x"], a, b)[0])
    table = assignment_table(pairs, ids, y)
    assert table.shape == (6, 306034)
    fold = np.asarray([rows[i]["fold"] for i in ids[:, 0]])
    assert np.array_equal(fold[table[0]], fold[table[1]])
    scores, selections = {}, {}
    for f in range(5):
        train = (fold != f) & (fold != (f+1)%5)
        valid, test = fold == (f+1)%5, fold == f
        sets = [{rows[i]["host"] for i in ids[part,0]} for part in [train, valid, test]]
        assert all(a.isdisjoint(b) for a,b in itertools.combinations(sets, 2))
        designs = make_design(np.asarray(codes), emb["segment"], emb["raw"], train)
        for name in FEATURES:
            for obj in OBJECTIVES:
                key = name + "_" + obj
                z, log = train_arm(designs[name], y, train, valid, test, table, obj, device)
                scores.setdefault(key, np.full_like(y, np.nan))[test] = z
                selections.setdefault(key, []).append(log)
        print("completed fold", f, flush=True)
    ref_names = ["kmer3_raw", "kmer3_segment_within", "kmer4", "H4"]
    per_pair = {k: prior["scores"][:,list(prior["cols"]).index(k)] for k in ref_names}
    for key, s in scores.items():
        assert np.isfinite(s).all()
        v = .5 + .5 * np.sign(comparison(s, table))
        per_pair[key] = np.bincount(table[4], weights=v) / np.bincount(table[4])
    cols = list(per_pair)
    values = np.column_stack(list(per_pair.values()))
    ring, inv, cnt = np.unique(pairs[:,0], return_inverse=True, return_counts=True)
    rscore = np.zeros((len(ring), len(cols)))
    np.add.at(rscore, inv, values)
    rscore /= cnt[:,None]
    hosts = [rows[i]["host"] for i in ring]
    report = {"steps":STEPS, "selection":selections, "order":cols}
    for ref in ["kmer3_raw", "local_joint", "whole_joint", "both_joint", "residual_joint"]:
        names = [ref]+[k for k in cols if k!=ref]
        result = summarize(rscore[:,[cols.index(k) for k in names]], hosts, names)
        for d in result["scores"].values():
            d["reference_minus_method"] = d.pop("raw_minus")
        report[ref] = result
    for k,m in zip(cols,rscore.mean(0)):
        print(k,round(m,6))
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/"assignment_pairs.npz", ids=pairs, cols=cols, scores=values)
    (out/"assignment.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=Path("."))
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out",type=Path,default=Path("results"))
    args = parser.parse_args()
    run(args.root, args.device, args.out)
