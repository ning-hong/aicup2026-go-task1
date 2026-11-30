"""stacker v2：在 4 參數版（group：sid／其他 7 顆平均／NB／棋力）上加新特徵，看能不能贏過 M 版。

stacker.py 的結論：現有分數的線性重新加權已被 M 版榨乾（最好的 group +0.0025 ± 0.0038）。
這裡加的是「看情況調整」的特徵（都只從現有分數表算，不需要新模型）：
  rank  ：名次 −log(1 + 名次)，分別在 sid、其他 7 顆平均、M 版總分裡（0 = 第 1 名）
  conf  ：把握度 × 分數。m = 這題 sid 第 1、2 名的分差（跨題標準化）；特徵 m × sid、m × 其他
  agree ：兩派一致度。a = sid 前 10 名和其他平均前 10 名重疊幾個（跨題標準化）；特徵 a × sid、a × 其他，
          再加「sid 和其他都排在前 5」的 0/1 指標
每題只有一個數字的東西（m、a 本身）在 softmax 裡會被消掉，所以一定要乘上候選人的分數才有作用。

評估：和 stacker.py 相同的交叉擬合（兩份學、第三份打分），和 M 版逐題配對比較。
  注意：這裡一次比好幾組特徵，挑最好的那組本身就有一點樂觀；要採用必須明顯超過 0.01。

用法（在 Task1_Project/ 底下，先跑過 stack_feats.py）：
  python3 src/CNN_workspace/stacker2.py
  python3 src/CNN_workspace/stacker2.py --sets group group+rank      # 只跑指定的組合
"""
import argparse, os, sys
import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)
from stack_feats import NAMES, m_weights, exam_score
from stacker import load, EXAMS, SIZES

torch.set_default_dtype(torch.float64)
L2 = 1e-3                                                     # 一點點 L2，讓互相很像的特徵不要亂跳

SETS = {
    "group": [],
    "group+rank": ["rank"],
    "group+conf": ["conf"],
    "group+agree": ["agree"],
    "group+all": ["rank", "conf", "agree"],
}


def ranks(S):
    """每一列的名次（0 = 分數最高）。"""
    r = np.empty_like(S, dtype=np.int64)
    np.put_along_axis(r, np.argsort(-S, axis=1), np.arange(S.shape[1])[None].repeat(len(S), 0), axis=1)
    return r


def zq(v):
    """每題一個數字 → 跨題標準化（用這份考卷自己的平均和標準差；不看答案）。"""
    return (v - v.mean()) / (v.std() + 1e-12)


def derive(d, extra):
    X = d["X"].astype(np.float64)
    i_sid = NAMES.index("sid_d20")
    others = [i for i, k in enumerate(NAMES) if k not in ("sid_d20", "nb", "rank")]
    sid, oth = X[:, :, i_sid], X[:, :, others].mean(2)
    nb, rk = X[:, :, NAMES.index("nb")], X[:, :, NAMES.index("rank")]
    feats, names = [sid, oth, nb, rk], ["sid", "其他", "nb", "棋力"]
    r_sid, r_oth = ranks(sid), ranks(oth)
    if "rank" in extra:
        r_m = ranks(X @ m_weights())
        feats += [-np.log1p(r_sid), -np.log1p(r_oth), -np.log1p(r_m)]
        names += ["名次sid", "名次其他", "名次M"]
    if "conf" in extra:
        top2 = -np.sort(-sid, axis=1)[:, :2]
        m = zq(top2[:, 0] - top2[:, 1])[:, None]
        feats += [m * sid, m * oth]
        names += ["把握×sid", "把握×其他"]
    if "agree" in extra:
        a = np.array([len(set(np.where(rs < 10)[0]) & set(np.where(ro < 10)[0])) for rs, ro in zip(r_sid, r_oth)], float)
        a = zq(a)[:, None]
        feats += [a * sid, a * oth, ((r_sid < 5) & (r_oth < 5)).astype(float)]
        names += ["一致×sid", "一致×其他", "都前5"]
    return np.stack(feats, 2), names


def fit(Xs, ys):
    X = torch.tensor(np.concatenate(Xs)); y = torch.tensor(np.concatenate(ys))
    w = torch.zeros(X.shape[2], requires_grad=True)
    opt = torch.optim.LBFGS([w], lr=1, max_iter=500, tolerance_grad=1e-9, tolerance_change=1e-12,
                            history_size=50, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(torch.einsum("qcf,f->qc", X, w), y) + 0.5 * L2 * (w ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=list(SETS))
    a = ap.parse_args()
    data = {ex: load(ex) for ex in EXAMS}
    ref = {ex: exam_score(d["X"].astype(np.float64) @ m_weights(), d["y"]) for ex, d in data.items()}
    print("M 版：" + "  ".join(f"{ex} {v.mean():.4f}" for ex, v in ref.items())
          + f"  平均 {np.mean([v.mean() for v in ref.values()]):.4f}")
    summary = []
    for name in a.sets:
        D = {ex: derive(d, SETS[name]) for ex, d in data.items()}
        names = D[EXAMS[0]][1]
        print(f"\n=== {name}（{len(names)} 個權重）")
        per, diff, by_n = [], [], {k: [] for k in SIZES}
        for ex in EXAMS:
            tr = [e for e in EXAMS if e != ex]
            w = fit([D[e][0] for e in tr], [data[e]["y"] for e in tr])
            v = exam_score(D[ex][0] @ w, data[ex]["y"])
            per.append(v.mean()); diff.append(v - ref[ex])
            for k in SIZES:
                by_n[k].append((v - ref[ex])[data[ex]["n"] == k])
            print(f"  測 {ex}：{v.mean():.4f}（{v.mean() - ref[ex].mean():+.4f}）  權重：" + "  ".join(f"{k} {x:+.2f}" for k, x in zip(names, w)))
        dd = np.concatenate(diff)
        se = dd.std() / np.sqrt(len(dd))
        wins = sum(p > r.mean() for p, r in zip(per, ref.values()))
        print(f"  → 平均 {np.mean(per):.4f}，比 M {dd.mean():+.4f} ± {se:.4f}（{wins}/3 份進步）；依盤數："
              + "、".join(f"n{k} {np.concatenate(by_n[k]).mean():+.4f}" for k in SIZES))
        summary.append((name, len(names), per, dd.mean(), se, wins))
    print("\n總表（交叉擬合，比 M 版）")
    for name, k, per, m, se, wins in summary:
        print(f"  {name:<12} {k:>2} 權重  " + " ".join(f"{p:.4f}" for p in per) + f"  平均 {np.mean(per):.4f}  {m:+.4f} ± {se:.4f}  {wins}/3")


if __name__ == "__main__":
    main()
