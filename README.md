# degeneracy-phase-study — 简并相变普适性研究（research-os S9 · 编号 21）

> 🏠 [账户主页](https://github.com/YIMENGLAOSHI) ｜ 🗂 [全目录 garden-index](https://github.com/YIMENGLAOSHI/garden-index) ｜ 📜 [运营登记 garden-registry](https://github.com/YIMENGLAOSHI/garden-registry)

> 来源：C-1b「容量—鲁棒性相变」与 C-9c 校正后相图 · 关联猜想 C-010（相图由代数连通度决定）
> 状态：`RUNNING`（零硬件，标准库方法）· 2026-12-23
> 纪律：结论限经典图模型；不得外推为数学定理；不申请专利、不持权益。

## 一句话

「≤14% 丢失存 2 比特、≤33% 丢失存 1 比特」是**普适相变**还是**某不变量的伪影**？
用同一 atlas 数据 × 多不变量 × 多码本 × 多 n 交叉扫参，画出相图并检验普适性。

## 核心问题（预注册）

| 假设 | 陈述 | 证伪条件 |
|---|---|---|
| H-U1 | 相图形态（2bit@1loss / 1bit@2loss）在多种不变量上同向 | ≥2 种不变量给出相反边界 |
| H-U2 | 相变边界对码本构造（平衡分位 vs kmeans）不敏感 | 两法边界差 >0.15 保持率 |
| H-U3 | λ₂（代数连通度）是主序参量（C-010） | 存在非 λ₂ 不变量在全部工况优于 λ₂ |

## 一键复现

```bash
python tools/phase_sweep.py --n 6 7 --out data/phase.json
python tools/phase_sweep.py --n 6 7 --out data/phase.json --selftest
python -m unittest discover tests
```

依赖：`networkx==3.7`（graph_atlas + 三角形/度序列），`numpy`，`scikit-learn`（kmeans 对照）。
版本锁定见 `requirements.txt`。

## 方法（文献标准件）

- 图集：networkx `graph_atlas` 全部 n≤7 非同构图（与 C-9 同源）
- 不变量：LAM2（λ₂，Fiedler/Chung）、TRANS（传递性/聚类）、DEG（度数矩）、MOM（tr(L)/n）、WIENER（Wiener 指数）
- 码本：**平衡分位**（主）+ sklearn KMeans（对照）
- 扰动：隔离 1 顶点 / 隔离 2 顶点（与 C-7/C-9c 同型）
- 健康度：effective_K / majority_baseline / net_gain 强制报告（C-009）

## 目录

- `tools/phase_sweep.py` — 相图扫参主程序
- `data/phase.json` — 生成的相图数据
- `docs/方法.md` / `docs/RESULTS.md`
- `tests/` — 单元测试（含负对照与健康度断言）

## 边界

- 限 n≤7 atlas；n≥8 稀疏几何族是 FTS 决策备忘录 P1，不在本仓。
- 「普适性」指多不变量同向，不是数学定理；真平台仍 `EXTERNAL_NOT_RUN`。
