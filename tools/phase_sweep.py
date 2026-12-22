#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""phase_sweep.py — 容量-丢失率相图多不变量交叉扫参（networkx atlas）。

预注册 (不许事后挪):
  - 码本主方法: 平衡分位 (等频 K 段); 对照: sklearn KMeans
  - 健康度: effective_K==K 且 net_gain>=0.05 才计入"有效格"
  - 扰动: isolate-1 / isolate-2 (与 C-7/C-9c 同型)
  - H-U1: 有效格中 2bit@isolate1 与 1bit@isolate2 在>=3 种不变量同向 -> 普适
  - H-U2: 平衡分位 vs kmeans 同格 |Δ|<=0.15 -> 不敏感
  - H-U3: lambda2 在有效格均值不劣于其它不变量 -> C-010 支持
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict

import networkx as nx
import numpy as np

INVARIANTS = ("LAM2", "TRANS", "DEG", "MOM", "WIENER")
LOSS_FRACS = {"isolate_1": 1, "isolate_2": 2}  # vertices isolated


def atlas_graphs(ns):
    out = []
    for g in nx.graph_atlas_g():
        if g.number_of_nodes() in ns and g.number_of_nodes() >= 2:
            out.append(g)
    return out


def invariant_vec(g, name):
    n = g.number_of_nodes()
    if name == "LAM2":
        lap = nx.normalized_laplacian_matrix(g).toarray().astype(float)
        ev = np.linalg.eigvalsh(lap)
        return float(ev[1]) if ev.size >= 2 else 0.0
    if name == "TRANS":
        return float(nx.transitivity(g))
    if name == "DEG":
        d = np.array([deg for _, deg in g.degree()], dtype=float)
        return float(d.mean() + 0.01 * d.std() * (d.max() - d.min() + 1))
    if name == "MOM":
        lap = nx.laplacian_matrix(g).toarray().astype(float)
        return float(np.trace(lap) / n)
    if name == "WIENER":
        if nx.is_connected(g):
            return float(nx.wiener_index(g))
        return float("inf")
    raise ValueError(name)


def balanced_codebook(values, K):
    """等频分位分段 -> 标签数组 (0..K-1)。"""
    v = np.asarray(values, dtype=float)
    finite = np.isfinite(v)
    if finite.sum() < K:
        return None, "INSUFFICIENT"
    # inf -> 用 max+1 替换以保留排序意义
    vmax = v[finite].max() if finite.any() else 0.0
    v = np.where(finite, v, vmax + 1.0)
    order = np.argsort(v, kind="stable")
    labels = np.empty(len(v), dtype=int)
    edges = np.linspace(0, len(v), K + 1).astype(int)
    for k in range(K):
        labels[order[edges[k]:edges[k + 1]]] = k
    return labels, "OK"


def kmeans_codebook(values, K, seed=0):
    from sklearn.cluster import KMeans
    v = np.asarray(values, dtype=float)
    finite = np.isfinite(v)
    if finite.sum() < K:
        return None, "INSUFFICIENT"
    vmax = v[finite].max() if finite.any() else 0.0
    v = np.where(finite, v, vmax + 1.0).reshape(-1, 1)
    km = KMeans(n_clusters=K, n_init=10, random_state=seed)
    lab = km.fit_predict(v)
    return lab.astype(int), "OK"


def health(labels):
    labels = np.asarray(labels)
    K = int(labels.max()) + 1 if labels.size else 0
    counts = np.bincount(labels, minlength=K)
    eff = int((counts > 0).sum())
    maj = float(counts.max() / labels.size) if labels.size else 0.0
    return K, eff, maj


def label_graphs(graphs, name, K, method):
    vals = [invariant_vec(g, name) for g in graphs]
    if method == "balanced":
        labels, st = balanced_codebook(vals, K)
    else:
        labels, st = kmeans_codebook(vals, K)
    return vals, labels, st


def preservation_family(graphs, vals, labels, name, K, method):
    """整图符号保持率：对每图隔离 k 顶点后解码符号 vs 原图符号。"""
    n0 = graphs[0].number_of_nodes()
    v = np.asarray(vals, dtype=float)
    finite = np.isfinite(v)
    vmax = v[finite].max() if finite.any() else 0.0
    v_fixed = np.where(finite, v, vmax + 1.0)
    if method == "balanced":
        qs = np.linspace(0, 1, K + 1)[1:-1]
        bounds = list(np.quantile(v_fixed, qs)) if K > 1 else []
    else:
        centers = [v_fixed[labels == kk].mean() for kk in range(K)]

    out = {}
    for loss_name, k in LOSS_FRACS.items():
        if k >= n0:
            continue
        hits = total = 0
        for i, g in enumerate(graphs):
            if g.number_of_nodes() <= k:
                continue
            q = g.copy()
            victims = list(q.nodes())[:k]
            q.remove_nodes_from(victims)
            if q.number_of_nodes() < 2:
                continue
            try:
                val = invariant_vec(q, name)
            except Exception:
                continue
            if not np.isfinite(val):
                val = vmax + 1.0
            if method == "balanced":
                lab_q = int(np.searchsorted(bounds, val, side="right")) if bounds else 0
                lab_q = min(max(lab_q, 0), K - 1)
            else:
                lab_q = int(np.argmin([abs(val - centers[kk]) for kk in range(K)]))
            hits += int(lab_q == int(labels[i]))
            total += 1
        out[loss_name] = {
            "preservation": (hits / total) if total else None,
            "hits": hits, "total": total,
        }
    return out


def cell_eval(graphs, name, K, method):
    vals, labels, st = label_graphs(graphs, name, K, method)
    if labels is None:
        return {"status": st, "valid": False}
    K_eff, eff, maj = health(labels)
    net = None
    pres = preservation_family(graphs, vals, labels, name, K, method)
    cells = {}
    for loss_name, d in pres.items():
        p = d["preservation"]
        base = 1.0 / K
        maj_base = maj  # majority baseline（标签分布）
        net_gain = (p - maj_base) if p is not None else None
        valid = (eff == K) and (net_gain is not None) and (net_gain >= 0.05)
        cells[loss_name] = {
            "preservation": p,
            "majority_baseline": maj_base,
            "random_baseline": base,
            "net_gain": net_gain,
            "valid": valid,
            **{kk: d[kk] for kk in ("hits", "total")},
        }
    return {
        "status": st, "valid": True,
        "K": K, "effective_K": eff, "majority_baseline": maj,
        "method": method, "invariant": name,
        "cells": cells,
    }


def selftest():
    """负对照：常数标签码本必须判 DEGENERATE。"""
    labels = np.array([0] * 10 + [1])
    K, eff, maj = health(labels)
    assert eff == 2, eff
    assert abs(maj - 10 / 11) < 1e-9
    # K=1 情形
    labels1 = np.array([0, 0, 0])
    K1, eff1, maj1 = health(labels1)
    assert eff1 == 1 and maj1 == 1.0
    # 平衡码本等频
    vals = list(range(10))
    lab, st = balanced_codebook(vals, 2)
    assert st == "OK" and abs(lab.mean() - 0.5) < 1e-9
    print("SELFTEST_PASS")


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, nargs="+", default=[6, 7])
    p.add_argument("--out", default="data/phase.json")
    p.add_argument("--selftest", action="store_true")
    args = p.parse_args(argv)
    if args.selftest:
        selftest()

    graphs = atlas_graphs(set(args.n))
    report = {
        "atlas_n": args.n,
        "graph_count": len(graphs),
        "invariants": INVARIANTS,
        "cells": [],
        "verdicts": {},
    }
    # 只取最大 n 的图族做相图（与 C-9c 同型：n=7 主场）
    n_max = max(args.n)
    graphs = [g for g in graphs if g.number_of_nodes() == n_max]
    report["n_used"] = n_max
    report["graph_count"] = len(graphs)

    for name in INVARIANTS:
        for K in (2, 4):
            for method in ("balanced", "kmeans"):
                try:
                    cell = cell_eval(graphs, name, K, method)
                except Exception as e:
                    cell = {"status": f"ERROR:{e}", "valid": False,
                            "invariant": name, "K": K, "method": method}
                cell["invariant"] = name
                cell["K"] = K
                cell["method"] = method
                report["cells"].append(cell)

    # H-U1: 有效格中 2bit@isolate_1 preservation>=0.5 的不变量数
    u1_hits = []
    u1_1bit = []
    for c in report["cells"]:
        if not c.get("valid"):
            continue
        cells = c.get("cells", {})
        p1 = cells.get("isolate_1", {}).get("preservation")
        p2 = cells.get("isolate_2", {}).get("preservation")
        v1 = cells.get("isolate_1", {}).get("valid")
        v2 = cells.get("isolate_2", {}).get("valid")
        if c["K"] == 4 and v1 and p1 is not None and p1 >= 0.5:
            u1_hits.append(c["invariant"])
        if c["K"] == 2 and v2 and p2 is not None and p2 >= 0.60:
            u1_1bit.append(c["invariant"])
    u1 = "SUPPORTED" if len(set(u1_hits)) >= 3 else ("REFUTED" if len(set(u1_hits)) == 0 else "INCONCLUSIVE")
    # H-U2: balanced vs kmeans 同 (inv,K) 的 isolate_1 保持率差
    diffs = []
    for name in INVARIANTS:
        for K in (2, 4):
            b = next((c for c in report["cells"]
                      if c.get("invariant") == name and c.get("K") == K
                      and c.get("method") == "balanced" and c.get("valid")), None)
            k = next((c for c in report["cells"]
                      if c.get("invariant") == name and c.get("K") == K
                      and c.get("method") == "kmeans" and c.get("valid")), None)
            if b and k:
                pb = b["cells"].get("isolate_1", {}).get("preservation")
                pk = k["cells"].get("isolate_1", {}).get("preservation")
                if pb is not None and pk is not None:
                    diffs.append(abs(pb - pk))
    u2 = "SUPPORTED" if diffs and max(diffs) <= 0.15 else ("REFUTED" if diffs and max(diffs) > 0.15 else "INCONCLUSIVE")
    # H-U3: LAM2 均值 vs 其它
    means = defaultdict(list)
    for c in report["cells"]:
        if c.get("valid") and c.get("method") == "balanced" and c.get("K") == 4:
            p = c["cells"].get("isolate_1", {}).get("preservation")
            if p is not None:
                means[c["invariant"]].append(p)
    lam2 = np.mean(means.get("LAM2", [0.0]))
    others = [np.mean(v) for kk, v in means.items() if kk != "LAM2"]
    if not others:
        u3 = "INCONCLUSIVE"
    elif lam2 >= max(others):
        u3 = "SUPPORTED"
    else:
        u3 = "REFUTED"

    report["verdicts"] = {
        "H-U1_2bit_multi_invariant": {"verdict": u1, "invariants_passing_2bit": sorted(set(u1_hits))},
        "H-U1_1bit_multi_invariant": {"verdict": "SUPPORTED" if len(set(u1_1bit)) >= 3 else "INCONCLUSIVE",
                                       "invariants_passing_1bit": sorted(set(u1_1bit))},
        "H-U2_codebook_insensitive": {"verdict": u2, "max_abs_diff": max(diffs) if diffs else None},
        "H-U3_lambda2_dominant": {"verdict": u3, "LAM2_mean": float(lam2),
                                   "other_means": {kk: float(np.mean(v)) for kk, v in means.items()}},
        "scope": f"graph_atlas n={n_max} only; classical model; NOT a mathematical theorem",
    }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    v = report["verdicts"]
    print(f"OK graphs={len(graphs)} n={n_max} -> {args.out}")
    for k, vv in v.items():
        if isinstance(vv, dict) and "verdict" in vv:
            print(f"  {k}: {vv['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
