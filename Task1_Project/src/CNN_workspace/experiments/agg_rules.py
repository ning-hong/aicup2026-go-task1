"""多盤題的聚合規則：題目的每一盤各自對 600 位候選人算分，再怎麼合成一題的分數？

現在的做法（`cnn_predict.py`／`seq_predict.py`）：題目幾盤的向量先平均 → 和候選人比 cosine。

【先證明一件事】「每盤分數 ÷ 溫度 T → softmax → log 機率相加」**和現在的做法排名完全相同**：
  log softmax_c(s_g/T) = s_g(c)/T − log Z_g，而 log Z_g 只跟「第 g 盤」有關、跟候選人 c 無關，
  所以 Σ_g log softmax = (1/T)·Σ_g s_g(c) − 常數 → 排名 = 「每盤分數相加」，T 不影響排名。
  而「向量先平均再 cosine」= Σ_g s_g(c) / ‖Σ_g q_g‖，分母也和 c 無關 → 兩者同一個排名。
  連進 ensemble.py 也一樣：它的 zrow() 是逐題 z 標準化，正係數的線性變換會被抹平。
  `--verify` 就是把這件事實測出來（應該 0 題不同）。

  （對照任務二 rank-003 的「log 機率平均 > 機率平均」：那裡 softmax 的 10 個類別就是要比較的對象，
   歸一化常數不會抵消；這裡 softmax 做在候選人上、要比較的也是候選人 → 抵消。）

【真的不一樣的規則】要讓聚合變成非線性才會改變排名：
  sum       Σ_g s_g                                （= 現狀，等於機率的幾何平均）
  meanprob  (1/G)·Σ_g softmax(s_g/T)_c              「只要有一盤很像就算」，T 有作用
  powmean   ((1/G)·Σ_g p_g^ρ)^(1/ρ)                 ρ→0 是現狀、ρ=1 是 meanprob，可連續掃
  topm      每盤只留前 m 名的機率（其餘歸零）再平均    「這盤誰都不像」的盤自動降權
  wsum      Σ_g s_g / sd_c(s_g)                     分辨力低的盤少算一點
  max       max_g s_g                               最像的那一盤決定

候選人那一邊有兩種表示法（和現有程式一致）：
  --cand mean  候選人 10 盤的向量平均（cnn_predict／seq_predict 的做法）
  --cand pair  盤對盤、每位候選人留最像的 k 盤（pair_pool.py 的做法，J／K／M 版用在 seq1 上）

結果（11/19）：零改動已實測確認；非線性版本單一模型最多 +0.008（未達門檻），
放進合併 ±0.000。**這一族已結案**，細節在 _notes_ning/2026-11-19.md。

每盤向量直接讀現成快取，不會重算模型（run4 讀 emb_<考卷>.npz 的 "all"，
序列／混合模型讀 emb_seq_／emb_game_<考卷>.npz）。快取不在就直接報錯，不自己跑模型。

用法（在 Task1_Project/ 底下、已啟用 .venv）：
  python3 src/CNN_workspace/experiments/agg_rules.py --runs seq1 run4 --verify
  python3 src/CNN_workspace/experiments/agg_rules.py --runs seq1 --cand pair --k 1 --sweep
  python3 src/CNN_workspace/experiments/agg_rules.py --runs seq1 --cand pair --k 1 --rule meanprob --T 0.5 --save seq1_mp
"""
import argparse, os, sys
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_CNN = os.path.dirname(_HERE)
sys.path.insert(0, os.path.dirname(_CNN)); sys.path.insert(0, _CNN)
from common import ROOT
from explore_t2 import load_exam
from score import score_predictions, load_answers

EXAMS = ["t2_seed0", "t2_seed1", "t2_seed2"]


def load_cache(run, exam):
    """只讀現成的每盤向量快取。"""
    d = os.path.join(ROOT, "results", "cnn", run)
    for fn, key in ((f"emb_seq_{exam}.npz", "E"), (f"emb_game_{exam}.npz", "E"),
                    (f"emb_{exam}.npz", "all")):
        p = os.path.join(d, fn)
        if os.path.exists(p):
            z = np.load(p)
            if key in z.files:
                return z[key], fn
    raise SystemExit(f"{run} / {exam}：找不到每盤向量快取（emb_seq_／emb_game_／emb_*.npz）。"
                     f"\n  序列／混合模型請先跑 experiments/pair_pool.py，CNN 請先跑 explore_t2.py。")


def norm(M):
    return M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)


def per_game(E, owner, is_q, nc, cand_mode, k):
    """回傳（題目每一盤 × 候選人）的分數矩陣 P、每盤屬於哪一題 oq、現在做法的分數表 S_cur。"""
    G, Q, og, oq = norm(E[~is_q]), norm(E[is_q]), owner[~is_q], owner[is_q]
    Cg = norm(np.stack([G[og == i].sum(0) for i in range(nc)]))
    if cand_mode == "mean":
        P = Q @ Cg.T
    else:                                                   # 盤對盤：每位候選人留最像的 k 盤
        R = Q @ G.T
        P = np.zeros((len(Q), nc), dtype=np.float32)
        for c in range(nc):
            cols = np.sort(R[:, og == c], axis=1)[:, ::-1]
            P[:, c] = cols[:, :k].mean(1)
    nq = oq.max() + 1
    S_cur = np.stack([P[oq == i].mean(0) for i in range(nq)])  # = 現狀（和 ÷‖Σq‖ 同一個排名）
    return P.astype(np.float64), oq, S_cur.astype(np.float64)


def softmax(X, T):
    Z = X / T
    Z -= Z.max(1, keepdims=True)
    np.exp(Z, out=Z)
    Z /= Z.sum(1, keepdims=True)
    return Z


def aggregate(P, oq, nq, rule, T=0.02, rho=1.0, m=20):
    S = np.zeros((nq, P.shape[1]))
    for i in range(nq):
        X = P[oq == i]
        if rule == "sum":
            S[i] = X.mean(0)
        elif rule == "logsum":                              # 應該和 sum 同排名
            S[i] = np.log(softmax(X, T) + 1e-300).mean(0)
        elif rule == "meanprob":
            S[i] = softmax(X, T).mean(0)
        elif rule == "powmean":
            Pr = softmax(X, T)
            S[i] = (Pr ** rho).mean(0) ** (1.0 / rho) if rho > 0 else np.exp(np.log(Pr + 1e-300).mean(0))
        elif rule == "topm":
            Pr = softmax(X, T)
            cut = np.sort(Pr, axis=1)[:, -m][:, None]
            S[i] = np.where(Pr >= cut, Pr, 0.0).mean(0)
        elif rule == "wsum":
            w = 1.0 / (X.std(1) + 1e-12)
            S[i] = (X * w[:, None]).sum(0) / w.sum()
        elif rule == "max":
            S[i] = X.max(0)
        else:
            raise SystemExit(f"不認識的規則 {rule}")
    return S


def exam_score(S, cands, qids, answers, ng):
    order = np.argsort(-S, axis=1)[:, :5]
    pred = {q: [cands[j] for j in order[i]] for i, q in enumerate(qids)}
    return score_predictions(pred, answers, ng)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--exams", nargs="+", default=EXAMS)
    ap.add_argument("--cand", choices=["mean", "pair"], default="mean")
    ap.add_argument("--k", type=int, default=1, help="--cand pair 時每位候選人留最像的幾盤")
    ap.add_argument("--verify", action="store_true", help="實測「softmax + log 相加」是不是零改動")
    ap.add_argument("--sweep", action="store_true", help="掃非線性規則的 T／rho")
    ap.add_argument("--rule", default="")
    ap.add_argument("--T", type=float, default=0.02)
    ap.add_argument("--rho", type=float, default=1.0)
    ap.add_argument("--m", type=int, default=20)
    ap.add_argument("--log", action="store_true", help="--save 時存 log(分數)（排名不變，但尺度和其他模型相容）")
    ap.add_argument("--save", default="", help="存成 results/cnn/<名稱>/S_<考卷>.npz 給 rank_mix.py 用")
    a = ap.parse_args()

    for run in a.runs:
        print(f"\n########## {run}（候選人表示法 {a.cand}"
              f"{f'、k={a.k}' if a.cand == 'pair' else ''}） ##########", flush=True)
        for ex in a.exams:
            cands, qids, games, owner, colors, is_q = load_exam(ex)
            E, fn = load_cache(run, ex)
            assert len(E) == len(games), f"{run}/{ex}：快取 {len(E)} 盤 ≠ 考卷 {len(games)} 盤"
            P, oq, S_cur = per_game(E, np.asarray(owner), np.asarray(is_q), len(cands), a.cand, a.k)
            nq = len(qids)
            fake = not ex.startswith("official")
            ans, ng = load_answers(os.path.join(ROOT, "val", ex)) if fake else (None, None)
            sz = np.array([(oq == i).sum() for i in range(nq)])

            def sc(S):
                return exam_score(S, cands, qids, ans, ng)["overall"] if fake else float("nan")

            base = sc(S_cur)
            print(f"[{ex}] 快取 {fn}；現狀規則 {base:.4f}", flush=True)

            if a.verify:
                for T in (0.5, 0.1, 0.02, 0.005):
                    S = aggregate(P, oq, nq, "logsum", T=T)
                    o1, o2 = np.argsort(-S_cur, 1)[:, :5], np.argsort(-S, 1)[:, :5]
                    diff1 = int((o1[:, 0] != o2[:, 0]).sum())
                    diff5 = int((o1 != o2).any(1).sum())
                    rho = float(np.mean([np.corrcoef(S_cur[i], S[i])[0, 1] for i in range(nq)]))
                    print(f"    logsum T={T:<6}：分數 {sc(S):.4f}（差 {sc(S) - base:+.4f}）、"
                          f"第 1 名不同 {diff1}/{nq} 題、前 5 名不同 {diff5}/{nq} 題、逐題相關 {rho:.6f}")
                S1 = aggregate(P, oq, nq, "sum")
                print(f"    sum（每盤分數平均）：{sc(S1):.4f}、第 1 名和現狀不同 "
                      f"{int((np.argsort(-S_cur, 1)[:, 0] != np.argsort(-S1, 1)[:, 0]).sum())}/{nq} 題")

            if a.sweep:
                rows = []
                for T in (10.0, 5.0, 2.0, 1.0, 0.5, 0.3, 0.2, 0.1, 0.05, 0.02):
                    for rule, kw in [("meanprob", {}), ("powmean", {"rho": 0.5}),
                                     ("powmean", {"rho": 0.25}), ("powmean", {"rho": 2.0}),
                                     ("topm", {"m": 20}), ("topm", {"m": 5})]:
                        S = aggregate(P, oq, nq, rule, T=T, **kw)
                        rows.append((f"{rule}{kw if kw else ''} T={T}", sc(S)))
                for rule in ("wsum", "max"):
                    rows.append((rule, sc(aggregate(P, oq, nq, rule))))
                for name, v in rows:
                    flag = " ***" if v - base >= 0.01 else (" *" if v > base else "")
                    print(f"    {name:<30}{v:.4f}（{v - base:+.4f}）{flag}")
                best = sorted(rows, key=lambda r: -r[1])[:3]
                print(f"    最好三個：" + "、".join(f"{n} {v:.4f}" for n, v in best))

            if a.rule:
                S = aggregate(P, oq, nq, a.rule, T=a.T, rho=a.rho, m=a.m)
                print(f"    {a.rule}（T={a.T}、rho={a.rho}、m={a.m}）：{sc(S):.4f}（{sc(S) - base:+.4f}）")
                for g in (1, 2, 3, 5):
                    m_ = sz == g
                    if m_.sum() and fake:
                        q2 = [qids[i] for i in np.where(m_)[0]]
                        r0 = exam_score(S_cur[m_], cands, q2, ans, ng)["overall"]
                        r1 = exam_score(S[m_], cands, q2, ans, ng)["overall"]
                        print(f"      {g} 盤題（{m_.sum()} 題）：現狀 {r0:.4f} → {r1:.4f}（{r1 - r0:+.4f}）")
                if a.save:
                    out = os.path.join(ROOT, "results", "cnn", a.save)
                    os.makedirs(out, exist_ok=True)
                    # 進合併一定要用 log 尺度：zrow() 只做 z 標準化，機率分布太偏斜會壓掉其他模型
                    V = np.log(S + 1e-300) if a.log else S
                    np.savez(os.path.join(out, f"S_{ex}.npz"), S=V.astype(np.float32),
                             cands=np.array(cands), qids=np.array(qids))
                    print(f"      已存 {out}/S_{ex}.npz{'（log 尺度）' if a.log else ''}")


if __name__ == "__main__":
    main()
