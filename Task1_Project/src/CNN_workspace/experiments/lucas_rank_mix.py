"""K 版的「棋力一致」層換成：我們的棋力機率 × lucas（任務二管線）的棋力機率。只能用在官方新增測試集。

lucas 的檔案（results/lucas_rank/，說明在同資料夾的 README）：
  task1_test2_rank_probs_full.csv  = 版本 B（堆疊 × 對手證據，任務二 S018 的最終管線）
  task1_test2_rank_probs_stack.csv = 版本 A（只有堆疊；B 已經包含 A，不要兩個一起乘）
只有 pub2／priv2 的 600 位候選人與 400 題，**沒有我們假考卷的版本**（而且 lucas 的模型看過假考卷的玩家），
所以這一層沒辦法在假考卷上評分或調參數。11/18 用「不需要答案的檢查」選設定：
  拿不含棋力的合併分數裡第 1、2 名差距最大的前 25% 題（假考卷上這群的第 1 名準確率 0.93）當近似答案，
  看各棋力來源的「同一級分數」把它排在 600 人的前幾 %（越小越好）：
    我們 18.8%／17.7%、lucas A 15.5%／16.5%、lucas B 14.0%／16.5%、
    我們 × lucas B（lucas 先攤平 p^0.5）14.1%／15.1%（public2／private2）← 這裡用的設定
攤平：lucas 的 README 說 1～3 盤的題目過度自信、B 要乘約 0.69 才校準，所以 lucas 的對數機率先乘 --flat 再正規化。
lam：相乘後的機率比我們原本的尖。為了只換「更準的棋力資訊」而不改這一層在合併裡的份量，
     lam 自動調成「棋力分數在每題 600 人之間的平均標準差」和 K 版相同（--lam-mode match）；
     --lam-mode fixed 則直接用 --lam。

用法（在 Task1_Project/ 底下）：
  python3 src/CNN_workspace/experiments/lucas_rank_mix.py --base results/submission_K.csv --out results/submission_L.csv
原測試集的列照抄 --base；新增測試集重算（模型組合 = K 版）。
"""
import argparse, csv, os, sys
import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_WS = os.path.dirname(_HERE)
sys.path[:0] = [_WS, os.path.dirname(_WS)]
import rank_mix as R
from ensemble import TESTS, OFFICIAL_SETS, rank_top5, HEADER
from common import ROOT

K_RUNS = "run4 seq1_top1 hybrid1 hybrid2 hybrid3 hybrid4 seqp_big_top1".split()
RK = ["p_" + r for r in R.RANKS]


def flat(P, t):
    X = np.log(np.clip(P, 1e-12, 1)) * t
    X -= X.max(1, keepdims=True); E = np.exp(X)
    return E / E.sum(1, keepdims=True)


def norm(X):
    return X / X.sum(1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(ROOT, "results", "submission_K.csv"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "submission_L.csv"))
    ap.add_argument("--runs", nargs="+", default=K_RUNS)
    ap.add_argument("--version", default="full", choices=["full", "stack"], help="full = 版本 B、stack = 版本 A")
    ap.add_argument("--flat", type=float, default=0.5, help="lucas 的機率先取 p^flat 再正規化")
    ap.add_argument("--lam-mode", default="match", choices=["match", "fixed"])
    ap.add_argument("--lam", type=float, default=0.5, help="K 版的 lam；match 模式下用來算 K 版的棋力分數起伏")
    # K 版棋力一致的設定（和 submission_K.csv 相同）
    ap.add_argument("--tau", type=float, default=0.25)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--w", type=float, default=0.7)
    a = ap.parse_args()
    R.OPP = True
    cal = R.check_calib(*R.load_calib())
    L = pd.read_csv(os.path.join(ROOT, "results", "lucas_rank", f"task1_test2_rank_probs_{a.version}.csv")).set_index("id")

    keep = {}
    with open(a.base, encoding="utf-8") as f:
        for r in csv.reader(f):
            if r[0] != "question_id" and not r[0].startswith(("pub2_", "priv2_")):
                keep[r[0]] = r[1:]
    rows = [[q] + t for q, t in keep.items()]
    sets = []
    for kind, prefix, cf, tf, is_new in OFFICIAL_SETS:
        if not is_new:
            continue
        name = f"official_{kind}"
        base, cands, qids = R.base_scores(a.runs, 0.9, name, os.path.join(TESTS, f"player_identification_{cf}.csv"),
                                          os.path.join(TESTS, f"player_identification_{tf}.csv"))
        Pc, Pq = R.group_probs(cal, name, a.tau, (), 1.0, 1.0, a.beta, a.w)
        Co = np.stack([Pc[c] for c in cands]); Qo = np.stack([Pq[q] for q in qids])
        assert L.loc[cands].shape[0] == len(cands) and L.loc[qids].shape[0] == len(qids)
        Cl = flat(L.loc[cands, RK].to_numpy(), a.flat); Ql = flat(L.loc[qids, RK].to_numpy(), a.flat)
        B_old = np.log(Qo @ Co.T + 1e-6)
        B_new = np.log(norm(Qo * Ql) @ norm(Co * Cl).T + 1e-6)
        sets.append((kind, prefix, base, cands, qids, B_old, B_new))
    sd = lambda B: np.mean([b.std(1).mean() for b in B])
    sd_old = sd([s[5] for s in sets]); sd_new = sd([s[6] for s in sets])
    lam = a.lam * sd_old / sd_new if a.lam_mode == "match" else a.lam
    print(f"棋力分數每題的平均標準差：K 版 {sd_old:.3f}、新 {sd_new:.3f} → lam = {lam:.3f}（K 版 {a.lam}）")
    for kind, prefix, base, cands, qids, B_old, B_new in sets:
        S_k = base + a.lam * B_old
        S = base + lam * B_new
        pred = rank_top5(S, cands, False)
        pool = set(cands)
        for q, t in zip(qids, pred):
            assert q.startswith(prefix) and len(set(t)) == 5 and all(p in pool and p.startswith(prefix) for p in t)
        print(f"[{kind}] 第 1 名和 K 版不同 {np.mean(S.argmax(1) != S_k.argmax(1)):.1%}；"
              f"因棋力而改變（相對不含棋力）{np.mean(S.argmax(1) != base.argmax(1)):.1%}（K 版 {np.mean(S_k.argmax(1) != base.argmax(1)):.1%}）")
        rows += [[q] + t for q, t in zip(qids, pred)]
    assert len(rows) == 1600 and len({r[0] for r in rows}) == 1600
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(HEADER); w.writerows(rows)
    print(f"已寫出 {a.out}（原測試集 800 題照抄 {os.path.basename(a.base)}）")


if __name__ == "__main__":
    main()
