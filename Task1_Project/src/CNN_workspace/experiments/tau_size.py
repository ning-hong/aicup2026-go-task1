"""實驗：棋力機率的「打折」（tau）依盤數調整（新增測試集用）。

【結果（11/16，3 份 t2 假考卷）：沒有採用】
  用 seed0、seed1 從 180 組裡挑到 tau_c 0.25、t1 0.4、p 0.5、lam 0.75：
    seed0 0.5547 → 0.5600（+0.0053 ± 0.0048）、seed1 0.5800 → 0.5786（−0.0014 ± 0.0047）
    只確認用的 seed2 0.5764 → 0.5829（+0.0064 ± 0.0046）；三份平均 +0.0034
  方向一致（p = 0.5 略好於 p = 0 和 p = 1），但幅度小於 0.01 的採用門檻，也沒有 3 份都進步。
  結論：棋力一致這一項怎麼合成，已經調不出東西；和 size_tune.py 的結果一致。

想驗證什麼：
  H 版把同一個人每盤棋的棋力對數機率加起來，再乘 tau = 0.25 打折（同一人的幾盤棋不獨立，全乘會太有把握）。
  候選人（10 盤）和題目（1～5 盤）都用同一個 0.25。
  但只有 1 盤的題目沒有「幾盤棋不獨立」的問題，還乘 0.25 等於把它僅有的棋力資訊壓到很平。
  所以改成：候選人用 tau_c；題目用 tau_q = t1 × 盤數^(−p)（p = 0 就是 H 版的做法，p = 1 等於取平均）。

做法：
  每盤的對數機率和 H 版完全相同（KataGo 本人 + 對手 + 讓子，加 run4 認對手 × 0.5、w 0.7），只改合成時的打折。
  防止過擬合：只用 t2_seed0、t2_seed1 挑；t2_seed2 只拿來確認。

用法（在 Task1_Project/ 底下、已啟用 .venv）：
  python3 src/CNN_workspace/experiments/tau_size.py
"""
import argparse, itertools, os, sys
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_CNN = os.path.dirname(_HERE)
sys.path.insert(0, os.path.dirname(_CNN))
sys.path.insert(0, _CNN)
import rank_mix as rm
from score import load_answers
from size_tune import perq, SIZES


def game_logp(cal, exam, beta=0.5, w=0.7):
    """每盤棋的 10 級對數機率（和 rank_mix.group_probs 的 H 版設定相同），以及 KataGo 的 npz。"""
    F, ok, d = rm.exam_feats(exam)
    lp = np.zeros((len(ok), 10)); lp[ok] = cal.logp(F[ok])
    P = rm.r4_opp_probs(exam)
    K = np.exp(-np.abs(np.arange(10)[:, None] - np.arange(10)[None]) / w); K /= K.sum(0, keepdims=True)
    lo = np.log(P @ K.T + 1e-9); lo -= lo.mean(1, keepdims=True)
    return lp + beta * lo, d


def soft(L):
    L = L - L.max(1, keepdims=True); P = np.exp(L); return P / P.sum(1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["run4", "seq1", "hybrid1", "hybrid2"])
    ap.add_argument("--pick", nargs="+", default=["t2_seed0", "t2_seed1"])
    ap.add_argument("--check", nargs="+", default=["t2_seed2"])
    ap.add_argument("--tau-cs", type=float, nargs="+", default=[0.15, 0.25, 0.4, 0.6])
    ap.add_argument("--t1s", type=float, nargs="+", default=[0.25, 0.4, 0.6, 0.8, 1.0])
    ap.add_argument("--ps", type=float, nargs="+", default=[0, 0.5, 1.0])
    ap.add_argument("--lams", type=float, nargs="+", default=[0.5, 0.75, 1.0])
    a = ap.parse_args()

    rm.OPP = True
    F, y, _ = rm.load_calib()
    cal = rm.Calibrator().fit(F, y)
    data = {}
    for ex in a.pick + a.check:
        dd = os.path.join(rm.ROOT, "val", ex)
        base, cands, qids = rm.base_scores(a.runs, 0.9, ex, os.path.join(dd, "gallery.csv"), os.path.join(dd, "questions.csv"))
        lp, d = game_logp(cal, ex)
        assert list(d["cands"]) == list(cands) and list(d["qids"]) == list(qids)
        sums = []
        for is_q, N in ((False, len(cands)), (True, len(qids))):
            m = d["is_q"] == is_q
            L = np.zeros((N, 10)); np.add.at(L, d["owner"][m], lp[m]); sums.append(L)
        ans, ng = load_answers(dd)
        ci = {c: i for i, c in enumerate(cands)}
        data[ex] = dict(base=base, Lc=sums[0], Lq=sums[1], t=np.array([ci[ans[q]] for q in qids]),
                        n=np.array([ng[q] for q in qids], dtype=float))

    def score(ex, tau_c, t1, p, lam):
        e = data[ex]
        C = soft(tau_c * e["Lc"]); Q = soft((t1 * e["n"] ** -p)[:, None] * e["Lq"])
        return perq(e["base"] + lam * np.log(Q @ C.T + 1e-6), e["t"])

    H = (0.25, 0.25, 0.0, 0.5)
    ref = {ex: score(ex, *H) for ex in data}
    print("H 版（tau_c 0.25、t1 0.25、p 0、lam 0.5）：" + "  ".join(f"{ex} {ref[ex].mean():.4f}" for ex in data)
          + f"  平均 {np.mean([v.mean() for v in ref.values()]):.4f}")

    rows = []
    for g in itertools.product(a.tau_cs, a.t1s, a.ps, a.lams):
        rows.append((np.mean([score(ex, *g).mean() for ex in a.pick]), g))
    rows.sort(reverse=True)
    href = np.mean([ref[ex].mean() for ex in a.pick])
    print(f"\n用 {' + '.join(a.pick)} 挑（H 版在這兩份平均 {href:.4f}）。前 12 名：")
    print("   平均    tau_c   t1     p    lam   " + "  ".join(a.pick + a.check))
    for m, g in rows[:12]:
        print(f"  {m:.4f}  {g[0]:<6g} {g[1]:<6g} {g[2]:<4g} {g[3]:<5g} " + "  ".join(f"{score(ex, *g).mean():.4f}" for ex in data))
    print("\n每個 p 各自最好的一組（看 p 有沒有差）：")
    for p in a.ps:
        m, g = max(r for r in rows if r[1][2] == p)
        print(f"  p = {p:<4g} {m:.4f}  tau_c {g[0]}、t1 {g[1]}、lam {g[3]}｜" + "  ".join(f"{ex} {score(ex, *g).mean():.4f}" for ex in data))

    best = rows[0][1]
    print(f"\n=== 挑到的設定 tau_c {best[0]}、t1 {best[1]}、p {best[2]}、lam {best[3]}，和 H 版逐題比較 ===")
    for name, exams in (("挑設定用的", a.pick), ("只確認用的", a.check)):
        for ex in exams:
            v = score(ex, *best); diff = v - ref[ex]; n = data[ex]["n"]
            by = "  ".join(f"{s}盤 {diff[n == s].mean():+.4f}" for s in SIZES)
            print(f"  {name} {ex}：{ref[ex].mean():.4f} → {v.mean():.4f}（差 {diff.mean():+.4f} ± {diff.std() / np.sqrt(len(diff)):.4f}）｜{by}")


if __name__ == "__main__":
    main()
