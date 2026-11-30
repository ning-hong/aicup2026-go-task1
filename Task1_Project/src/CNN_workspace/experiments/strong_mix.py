"""11/24：不管門檻，用手上所有分數表找最強合併（只評估，交叉擬合：兩份學、第三份打分）。

和 make_sub_sid.py 的 group_sep 同一套 conditional logit，多了：
  - L2 可調（成分多時防止學壞）
  - 依題目盤數（1/2/3/5）的權重偏移：w_eff(n) = w + d_n，d_n 另外有 L2（--l2d）
  - 把一群 sid 先 zrow 平均成一個特徵（--groups）
用法（Task1_Project/ 底下）：
  python3 src/CNN_workspace/experiments/strong_mix.py
"""
import os, sys
import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(_HERE)))
from make_sub_sid import load, EXAMS
from stack_feats import exam_score, m_weights

torch.set_default_dtype(torch.float64)
SIZES = [1, 2, 3, 5]
U = ["sid_d20b", "sid_m10", "sid_d20c", "opencol6", "sid_r20_ogs", "sid_r20_ogs2",
     "sid_r20_ogs_top1", "sid_r20_ogsall"]
ALL_RUNS = U + ["sid_r20_ogs10", "sid_r20_ogs10b", "sid_r20_ogs10b_top1", "sid_r20_ogsall_top1",
                "sid_r20_ogs10_top1", "sid_r20_ogs2_top1", "sid_d20_top1", "sid_d20c_top1",
                "sid_d20og", "opencol16"]


def feats(d, runs, groups=None):
    """[題, 候選人, F]；groups = {名稱: [run…]} 時同組先平均。"""
    names = ["sid_d20"] + runs
    cols = {n: d["sids"][:, :, i] for i, n in enumerate(names)}
    F, fn = [], []
    used = set()
    for g, members in (groups or {}).items():
        F.append(np.mean([cols[m] for m in members], 0)); fn.append(g); used |= set(members)
    for n in names:
        if n not in used:
            F.append(cols[n]); fn.append(n)
    F += [d["oth"], d["nb"], d["rk"]]; fn += ["其他", "nb", "棋力"]
    return np.stack(F, 2), fn


def fit(Xs, ys, ns, l2, l2d=None):
    X = torch.tensor(np.concatenate(Xs)); y = torch.tensor(np.concatenate(ys))
    n = np.concatenate(ns)
    oh = torch.tensor(np.stack([n == s for s in SIZES], 1).astype(float))   # [Q, 4]
    F = X.shape[2]
    w = torch.zeros(F, requires_grad=True)
    dlt = torch.zeros(len(SIZES), F, requires_grad=l2d is not None)
    params = [w] + ([dlt] if l2d is not None else [])
    opt = torch.optim.LBFGS(params, lr=1, max_iter=500, tolerance_grad=1e-9, tolerance_change=1e-12,
                            history_size=50, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        weff = w[None] + oh @ dlt                                           # [Q, F]
        logits = torch.einsum("qcf,qf->qc", X, weff)
        loss = torch.nn.functional.cross_entropy(logits, y) + 0.5 * l2 * (w ** 2).sum()
        if l2d is not None:
            loss = loss + 0.5 * l2d * (dlt ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy(), dlt.detach().numpy()


def score(d, X, w, dlt):
    oh = np.stack([d["n"] == s for s in SIZES], 1).astype(float)
    weff = w[None] + oh @ dlt
    return exam_score(np.einsum("qcf,qf->qc", X, weff), d["y"])


def run(tag, data, runs, l2=1e-3, l2d=None, groups=None, ref=None, show_w=False):
    per, diff, bysz = [], [], {s: [] for s in SIZES}
    Xs = {ex: feats(data[ex], runs, groups) for ex in EXAMS}
    for ex in EXAMS:
        tr = [e for e in EXAMS if e != ex]
        w, dlt = fit([Xs[e][0] for e in tr], [data[e]["y"] for e in tr], [data[e]["n"] for e in tr], l2, l2d)
        v = score(data[ex], Xs[ex][0], w, dlt)
        per.append(v.mean())
        if ref is not None:
            diff.append(v - ref[ex])
        for s in SIZES:
            bysz[s].append(v[data[ex]["n"] == s].mean())
    msg = f"{tag:<44} " + " ".join(f"{p:.4f}" for p in per) + f"  平均 {np.mean(per):.4f}"
    if ref is not None:
        dd = np.concatenate(diff)
        wins = sum(np.mean(x) > 0 for x in diff)
        msg += f"  比U {dd.mean():+.4f}±{dd.std() / np.sqrt(len(dd)):.4f}（{wins}/3）"
    msg += "  | " + " ".join(f"n{s} {np.mean(bysz[s]):.3f}" for s in SIZES)
    print(msg, flush=True)
    if show_w:
        print("      權重（最後一折）：" + "  ".join(f"{k} {x:+.2f}" for k, x in zip(Xs[EXAMS[0]][1], w)))
    return {ex: None for ex in EXAMS}


def per_q(data, runs, l2=1e-3, l2d=None, groups=None):
    out = {}
    Xs = {ex: feats(data[ex], runs, groups) for ex in EXAMS}
    for ex in EXAMS:
        tr = [e for e in EXAMS if e != ex]
        w, dlt = fit([Xs[e][0] for e in tr], [data[e]["y"] for e in tr], [data[e]["n"] for e in tr], l2, l2d)
        out[ex] = score(data[ex], Xs[ex][0], w, dlt)
    return out


def main():
    data = {ex: load(ex, ALL_RUNS) for ex in EXAMS}
    for d in data.values():
        d["sids_all"] = d["sids"]

    def sub(runs):
        idx = [0] + [ALL_RUNS.index(r) + 1 for r in runs]
        for d in data.values():
            d["sids"] = d["sids_all"][:, :, idx]
        return runs

    sub(U)
    ref = per_q(data, U)
    print("U 重現（應 0.7436 0.7358 0.7273）：", " ".join(f"{ref[e].mean():.4f}" for e in EXAMS))
    print("\n=== A. 成分與 L2 ===")
    for runs, nm in [(U, "U"), (U + ["sid_r20_ogs10", "sid_r20_ogs10b"], "U+ogs10+ogs10b"),
                     (U + ["sid_r20_ogs10b", "sid_r20_ogs10b_top1"], "U+ogs10b+top1"),
                     (U + ["sid_r20_ogs10", "sid_r20_ogs10b", "sid_r20_ogs10b_top1", "sid_r20_ogsall_top1"], "U+全部OGS+top1"),
                     (ALL_RUNS, "全部 17 顆")]:
        sub(runs)
        for l2 in [1e-3, 1e-2, 3e-2, 1e-1]:
            run(f"{nm}  L2={l2:g}", data, runs, l2=l2, ref=ref)

    print("\n=== B. OGS 系先平均成一個特徵 ===")
    ogs_full = ["sid_r20_ogs", "sid_r20_ogs2", "sid_r20_ogsall", "sid_r20_ogs10", "sid_r20_ogs10b"]
    runs = sub(U + ["sid_r20_ogs10", "sid_r20_ogs10b"])
    for l2 in [1e-3, 1e-2]:
        run(f"OGS 5 顆平均  L2={l2:g}", data, runs, l2=l2, groups={"OGS平均": ogs_full}, ref=ref, show_w=l2 == 1e-3)
        run(f"OGS 5 顆平均 + 非OGS sid 平均  L2={l2:g}", data, runs, l2=l2,
            groups={"OGS平均": ogs_full, "sid平均": ["sid_d20", "sid_d20b", "sid_d20c", "sid_m10"]}, ref=ref,
            show_w=l2 == 1e-3)

    print("\n=== C. 依盤數的權重偏移（共用 + 每種盤數偏移，偏移另有 L2） ===")
    for runs, nm, groups in [(U, "U", None),
                             (U + ["sid_r20_ogs10", "sid_r20_ogs10b"], "U+ogs10+ogs10b", None),
                             (U + ["sid_r20_ogs10", "sid_r20_ogs10b"], "OGS平均+sid平均",
                              {"OGS平均": ogs_full, "sid平均": ["sid_d20", "sid_d20b", "sid_d20c", "sid_m10"]})]:
        sub(runs)
        for l2d in [1e-2, 1e-1, 1.0]:
            run(f"{nm}  偏移L2={l2d:g}", data, runs, l2=1e-3, l2d=l2d, groups=groups, ref=ref)


if __name__ == "__main__":
    main()
