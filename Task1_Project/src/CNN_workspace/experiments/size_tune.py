"""實驗：依題目盤數（1／2／3／5 盤）各自挑設定（新增測試集用）。

【結果（11/16，3 份 t2 假考卷）：沒有採用】
  1 盤、5 盤的題目：挑到的就是 H 版設定（w2 0.9、lam 0.5）。
  2 盤挑到 w2 1.0、lam 0.5；3 盤挑到 w2 0.85、lam 1.0。
  用 seed0、seed1 挑：seed0 +0.0070 ± 0.0049、seed1 +0.0021 ± 0.0065；
  只確認用的 seed2：0.5764 → 0.5786（+0.0021 ± 0.0057），在誤差內。
  結論：每個盤數的表都很平，H 版設定已經在最好的區域，分盤數挑只是在追雜訊。

想驗證什麼：
  H 版對所有題目用同一組設定（NB 比重 1 − w2 = 0.1、棋力一致比重 lam = 0.5）。
  但 1 盤的題目和 5 盤的題目資訊量差很多（H 版 1 盤 0.34、5 盤 0.81），最適合的比重可能不同：
  例如題目只有 1 盤時棋力推不準，lam 也許該小一點。

做法：
  分數 = w2 × 模型平均 +（1 − w2）× NB + lam × 棋力一致分（和 rank_mix.py 的 H 版完全相同的算法），
  只是 w2、lam 依題目盤數各挑一組。
  防止過擬合：只用 t2_seed0、t2_seed1 挑；t2_seed2 只拿來確認。

用法（在 Task1_Project/ 底下、已啟用 .venv）：
  python3 src/CNN_workspace/experiments/size_tune.py
"""
import argparse, os, sys
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_CNN = os.path.dirname(_HERE)
sys.path.insert(0, os.path.dirname(_CNN))
sys.path.insert(0, _CNN)
import rank_mix as rm
from ensemble import nb_scores, cnn_scores, zrow
from score import load_answers

PTS = np.array([1, np.exp(-1), np.exp(-2), np.exp(-3), np.exp(-4)])
SIZES = [1, 2, 3, 5]


def perq(S, t):
    """每題得分：正解排第 r 名得 e^-(r-1)，第 6 名以後 0 分。"""
    r = (S > S[np.arange(len(t)), t][:, None]).sum(1)
    return np.where(r < 5, PTS[np.minimum(r, 4)], 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["run4", "seq1", "hybrid1", "hybrid2"])
    ap.add_argument("--pick", nargs="+", default=["t2_seed0", "t2_seed1"], help="用來挑設定的考卷")
    ap.add_argument("--check", nargs="+", default=["t2_seed2"], help="只拿來確認的考卷")
    ap.add_argument("--w2s", type=float, nargs="+", default=[0.8, 0.85, 0.9, 0.95, 1.0])
    ap.add_argument("--lams", type=float, nargs="+", default=[0, 0.25, 0.5, 0.75, 1.0, 1.5])
    a = ap.parse_args()

    rm.OPP = True
    F, y, _ = rm.load_calib()
    cal = rm.Calibrator().fit(F, y)
    data = {}
    for ex in a.pick + a.check:
        d = os.path.join(rm.ROOT, "val", ex)
        nb, cands, qids = nb_scores(ex, os.path.join(d, "gallery.csv"), os.path.join(d, "questions.csv"))
        M = np.mean([zrow(cnn_scores(r, ex, cands, qids)) for r in a.runs], axis=0)
        B, _, _ = rm.bonus(*rm.group_probs(cal, ex, 0.25, (), 0.0, 1.0, 0.5, 0.7), cands, qids)   # H 版的棋力設定
        ans, ng = load_answers(d)
        ci = {c: i for i, c in enumerate(cands)}
        data[ex] = dict(M=M, NB=zrow(nb), B=B, t=np.array([ci[ans[q]] for q in qids]), n=np.array([ng[q] for q in qids]))

    def score(ex, w2, lam):
        e = data[ex]
        return perq(w2 * e["M"] + (1 - w2) * e["NB"] + lam * e["B"], e["t"])

    grid = [(w2, lam) for w2 in a.w2s for lam in a.lams]
    V = {ex: {g: score(ex, *g) for g in grid} for ex in data}
    H = (0.9, 0.5)
    print("H 版（w2 0.9、lam 0.5）：" + "  ".join(f"{ex} {V[ex][H].mean():.4f}" for ex in data)
          + f"  平均 {np.mean([V[ex][H].mean() for ex in data]):.4f}")

    chosen = {}
    for s in SIZES:
        avg = {g: np.mean([V[ex][g][data[ex]["n"] == s].mean() for ex in a.pick]) for g in grid}
        chosen[s] = max(avg, key=avg.get)
        print(f"\n[{s} 盤的題目] {' + '.join(a.pick)} 的平均（列 = w2，欄 = lam）")
        print("  w2\\lam " + "".join(f"{l:>8g}" for l in a.lams))
        for w2 in a.w2s:
            print(f"  {w2:<7g}" + "".join(f"{avg[w2, l]:8.4f}" for l in a.lams))
        print(f"  最好：w2 = {chosen[s][0]}、lam = {chosen[s][1]}（{avg[chosen[s]]:.4f}；H 版設定 {avg[H]:.4f}）")

    print("\n=== 依盤數各自用挑到的設定，和 H 版逐題比較 ===")
    for name, exams in (("挑設定用的", a.pick), ("只確認用的", a.check)):
        for ex in exams:
            e = data[ex]
            new = np.zeros(len(e["t"]))
            for s in SIZES:
                new[e["n"] == s] = V[ex][chosen[s]][e["n"] == s]
            diff = new - V[ex][H]
            by = "  ".join(f"{s}盤 {diff[e['n'] == s].mean():+.4f}" for s in SIZES)
            print(f"  {name} {ex}：{V[ex][H].mean():.4f} → {new.mean():.4f}（差 {diff.mean():+.4f} ± {diff.std() / np.sqrt(len(diff)):.4f}）｜{by}")


if __name__ == "__main__":
    main()
