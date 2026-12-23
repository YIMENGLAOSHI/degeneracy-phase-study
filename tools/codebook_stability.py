#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""codebook_stability.py — C-011 码本边界稳定性扩展（S9-21）。

背景：degeneracy-phase-study H-U2 REFUTED（同格最大差 0.164 > 0.15）→ C-011
「相图数值边界依赖码本」。本工具把「依赖」量化成方差分解：

预注册 (不许事后挪):
  - H-S1: kmeans 随机初始化种子间波动 max spread <= 0.05（同方法内稳定）
  - H-S2: 跨方法（平衡分位 vs kmeans）差 > 种子间差（C-011：方法选择主导边界）
  - H-S3: LAM2 的 2bit@isolate-1 在所有码本变体下仍优于 TRANS（H-U3 稳健性）
  - 健康度门禁同 phase_sweep：effective_K==K 且 net_gain>=0.05 才计有效格
  - 负对照: 打乱不变量值后重建码本 -> net_gain 应 < 0.05（信号消失）
"""
from __future__ import annotations

import argparse
import json
import math
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("\\", 1)[0].rsplit("/", 1)[0])
from phase_sweep import (  # noqa: E402
    LOSS_FRACS,
    atlas_graphs,
    balanced_codebook,
    health,
    invariant_vec,
    kmeans_codebook,
    preservation_family,
)


def cell_metric(graphs, name, K, method, seed=0):
    """返回 dict(valid, p1, effective_K, net_gain)。method: balanced|kmeans。"""
    vals = [invariant_vec(g, name) for g in graphs]
    vmax = max((v for v in vals if math.isfinite(v)), default=0.0)
    v_fixed = np.asarray([v if math.isfinite(v) else vmax + 1.0 for v in vals], dtype=float)
    if method == "balanced":
        labels, st = balanced_codebook(v_fixed, K)
    else:
        labels, st = kmeans_codebook(v_fixed, K, seed=seed)
    if labels is None:
        return dict(valid=False, p1=None, effective_K=0, net_gain=None, status=st)
    K_eff, eff, maj = health(labels)
    pf = preservation_family(graphs, v_fixed, labels, name, K, method)
    d = pf.get("isolate_1")
    if not d or d["preservation"] is None:
        return dict(valid=False, p1=None, effective_K=eff, net_gain=None, status="no_data")
    p1 = d["preservation"]
    net = p1 - maj
    valid = (eff == K) and net >= 0.05
    return dict(valid=valid, p1=p1, effective_K=eff, net_gain=net, majority=maj, status="ok")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[7])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out", default="data/codebook_stability.json")
    args = ap.parse_args(argv)

    graphs = atlas_graphs(set(args.n))
    K = 4
    variants = []
    for inv in ("LAM2", "TRANS"):
        r = cell_metric(graphs, inv, K, "balanced", seed=0)
        variants.append(dict(method="balanced", seed=0, invariant=inv, **r))
        for s in range(args.seeds):
            r = cell_metric(graphs, inv, K, "kmeans", seed=s)
            variants.append(dict(method="kmeans", seed=s, invariant=inv, **r))

    out = {"n": args.n, "K": K, "graphs": len(graphs), "variants": variants}

    sp = {}
    for inv in ("LAM2", "TRANS"):
        ps = [v["p1"] for v in variants if v["method"] == "kmeans" and v["invariant"] == inv and v["p1"] is not None]
        sp[inv] = round(max(ps) - min(ps), 4) if ps else None
    h_s1 = all(v is not None and v <= 0.05 for v in sp.values())
    out["H_S1"] = {"seed_spread": sp, "verdict": "SUPPORTED" if h_s1 else "REFUTED"}

    gaps = {}
    for inv in ("LAM2", "TRANS"):
        bal = next((v["p1"] for v in variants if v["method"] == "balanced" and v["invariant"] == inv), None)
        ps = [v["p1"] for v in variants if v["method"] == "kmeans" and v["invariant"] == inv and v["p1"] is not None]
        if bal is not None and ps:
            gaps[inv] = {"method_gap": round(abs(bal - sum(ps) / len(ps)), 4),
                         "seed_spread": sp[inv]}
    h_s2 = bool(gaps) and all(g["method_gap"] > (g["seed_spread"] or 0) for g in gaps.values())
    out["H_S2"] = {"gaps": gaps, "verdict": "SUPPORTED" if h_s2 else "REFUTED"}

    means = {}
    for inv in ("LAM2", "TRANS"):
        ps = [v["p1"] for v in variants if v["invariant"] == inv and v["p1"] is not None]
        means[inv] = round(sum(ps) / len(ps), 4) if ps else None
    h_s3 = (means.get("LAM2") or 0) > (means.get("TRANS") or 0)
    out["H_S3"] = {"means": means, "verdict": "SUPPORTED" if h_s3 else "REFUTED"}

    rng = np.random.default_rng(20261223)
    vals = [invariant_vec(g, "LAM2") for g in graphs]
    vmax = max((v for v in vals if math.isfinite(v)), default=0.0)
    v_fixed = np.asarray([v if math.isfinite(v) else vmax + 1.0 for v in vals], dtype=float)
    v_shuf = v_fixed.copy()
    rng.shuffle(v_shuf)
    labels, st = balanced_codebook(v_shuf, K)
    K_eff, eff, maj = health(labels)
    pf = preservation_family(graphs, v_shuf, labels, "LAM2", K, "balanced")
    d = pf.get("isolate_1")
    p1 = d["preservation"] if d else None
    nc_net = (p1 - maj) if p1 is not None else None
    out["negative_control"] = {"p1": p1, "majority": maj, "net_gain": nc_net,
                               "verdict": "PASS" if (nc_net is not None and nc_net < 0.05) else "FAIL"}

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    print("graphs:", len(graphs), "K:", K, "n:", args.n)
    print("H-S1 seed spread:", sp, "->", out["H_S1"]["verdict"])
    print("H-S2 method vs seed gap:", gaps, "->", out["H_S2"]["verdict"])
    print("H-S3 means:", means, "->", out["H_S3"]["verdict"])
    print("negative control net_gain:", nc_net, "->", out["negative_control"]["verdict"])
    print("saved:", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
