"""實驗：用「同一人不同盤之間的晃動」重新加權棋風向量（WCCN／LDA／PLDA），不用訓練。

和 center_check.py（去中心化，結果變差）的差別：
  去中心化壓掉的是「所有棋」變化最大的方向——那正是人與人之間的差異，所以丟掉了認人的線索。
  這裡壓掉的是「同一個人換一盤棋就會晃」的方向（對手不同、執黑執白、棋局長短造成的雜訊），
  保留「人與人之間不同」的方向。這是語者辨識（認聲音是誰）的標準做法。

統計資料從哪來：訓練資料裡玩家的「監測棋」（每位訓練玩家約 5% 的棋，CNN 訓練時沒看過）。
  只用訓練資料，不碰官方考題，也不碰假考卷的考生。
  每位玩家至少 --min-games 盤監測棋，最多取 --per-player 盤，最多 --players 位。

三種做法（每種都套用在 D 版的四個模型上：run2、run3、run4、seq1）：
  WCCN λ    每盤向量 − 訓練平均，再乘上 (W + λ·平均特徵值·I)^(−1/2)，W = 同一人內的共變異
            → 同一人晃動大的方向被縮小。λ 越大越保守（λ → ∞ 等於只做去中心）
  LDA k     只保留「人與人之間差異 ÷ 同一人內晃動」最大的 k 個方向
  PLDA      同時考慮人與人之間的差異、同一人內的晃動、以及題目和候選人各有幾盤棋，
            算「題目和候選人是同一人」的對數機率（Fable 建議的 B 版公式）

結果：
  [1] 每個模型單獨考
  [2] D 版合併（run2+3+4+seq1 + NB，w=0.9），每個模型都套用同一種做法；
      「差 ± 誤差」用 1,200 題逐題配對比較（和原本相比），|差 / 誤差| > 2 才算真的不同

每盤向量的快取：訓練監測棋存成 results/cnn/<模型>/emb_wccn_train.npz；
              假考卷沿用 center_check.py 的快取（CNN：emb_<考卷>.npz；序列模型：emb_seq_<考卷>.npz）。

用法（在 Task1_Project/ 底下、已啟用 .venv）：
  python3 src/CNN_workspace/experiments/wccn_check.py
第一次要算 4 個模型在監測棋上的向量（CNN 每個約 2～3 分鐘），之後幾十秒。
"""
import argparse, math, os, sys, time
import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))     # CNN_workspace/experiments/
_WS = os.path.dirname(_HERE)                           # CNN_workspace/
sys.path.insert(0, os.path.dirname(_WS))               # src/：common.py、score.py
sys.path.insert(0, _WS)                                # dataset.py、model.py、explore_t2.py…
sys.path.insert(0, _HERE)
from common import ROOT, DATA, load_moves
from model import pick_device
from explore_t2 import load_exam
from ensemble import nb_scores, zrow, blend, rank_top5
from score import score_predictions, load_answers
from center_check import cnn_embeddings, seq_embeddings, is_seq

POINTS = [math.exp(-k) for k in range(5)]


def norm(M):
    return M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)


# ---------------------------------------------------------------- 訓練監測棋
def monitor_sample(min_games, per_player, n_players, seed=0):
    from dataset import build_splits
    sp = build_splits()
    rows, lab = sp["monitor_rows"], sp["monitor_labels"]
    cnt = pd.Series(lab).value_counts()
    ok = cnt[cnt >= min_games].index.values
    rng = np.random.default_rng(seed)
    chosen = rng.choice(ok, size=min(n_players, len(ok)), replace=False)
    idx = pd.read_csv(os.path.join(DATA, "index.csv"), usecols=["start", "n_moves", "color"])
    moves = load_moves()
    games, owner = [], []
    for k, p in enumerate(sorted(chosen)):
        r = rows[lab == p][:per_player]
        for x in r:
            s, n = idx.start.values[x], idx.n_moves.values[x]
            games.append((np.asarray(moves[s:s + n], dtype=np.int64), idx.color.values[x]))
            owner.append(k)
    return games, np.array(owner)


def train_embeddings(run, games, owner, dev):
    cache = os.path.join(ROOT, "results", "cnn", run, "emb_wccn_train.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        if len(z["E"]) == len(games) and np.array_equal(z["owner"], owner):
            return z["E"]
    print(f"    {run}：算 {len(games):,} 盤監測棋的向量…", flush=True)
    t0 = time.time()
    if is_seq(run):
        from seq_model import load_seq_model, embed_games_seq
        E, _ = embed_games_seq(load_seq_model(os.path.join(ROOT, "results", "cnn", run, "best.pt"), dev)[0], games, dev)
    else:
        from explore_t2 import embed
        from cnn_predict import load_model
        model, ck = load_model(os.path.join(ROOT, "results", "cnn", run, "best.pt"), dev)
        model.fv = ck["args"].get("features", 1)
        E = embed(model, games, "all", dev)
    np.savez(cache, E=E, owner=owner)
    print(f"    完成（{time.time() - t0:.0f} 秒）", flush=True)
    return E


# ---------------------------------------------------------------- 統計與轉換
def fit_stats(E, owner):
    """回傳 (訓練平均 μ, 同一人內共變異 W, 人與人之間共變異 B)。"""
    ok = np.abs(E).sum(1) > 0
    E, owner = E[ok].astype(np.float64), owner[ok]
    mu = E.mean(0)
    n_cls = owner.max() + 1
    means = np.zeros((n_cls, E.shape[1])); np.add.at(means, owner, E)
    cnt = np.bincount(owner, minlength=n_cls)
    means /= np.maximum(cnt, 1)[:, None]
    R = E - means[owner]
    W = R.T @ R / max(1, len(E) - n_cls)
    M = means[cnt > 0] - mu
    B = M.T @ M / max(1, len(M) - 1)
    return mu, W, B


def inv_sqrt(W, lam):
    w, V = np.linalg.eigh(W)
    w = np.maximum(w, 0) + lam * max(w.mean(), 1e-12)
    return (V / np.sqrt(w)) @ V.T


VARIANTS = ["原本", "WCCN λ=0.1", "WCCN λ=0.3", "WCCN λ=1", "LDA k=64", "LDA k=128", "PLDA"]


def make_scorer(variant, mu, W, B):
    """回傳 f(E_題目棋, owner_題目, n題, E_候選棋, owner_候選, n候選) → 分數表 S（題 × 候選人）。"""
    def cos_scorer(T):
        def f(Eq, oq, nq, Eg, og, ng):
            def cent(E, o, n):
                ok = np.abs(E).sum(1) > 0
                X = T(E[ok]); m = np.zeros((n, X.shape[1])); np.add.at(m, o[ok], X)
                return norm(m)
            return cent(Eq, oq, nq) @ cent(Eg, og, ng).T
        return f

    if variant == "原本":
        return cos_scorer(lambda X: X)
    if variant.startswith("WCCN"):
        A = inv_sqrt(W, float(variant.split("=")[1]))
        return cos_scorer(lambda X: norm((X - mu) @ A))
    A = inv_sqrt(W, 0.1)
    w, V = np.linalg.eigh(A @ B @ A)                      # 白化空間裡「人與人之間」的變異
    order = np.argsort(-w); w, V = np.maximum(w[order], 1e-6), V[:, order]
    P = A @ V                                             # 投影：同一人內 ≈ 單位、人與人之間 = 對角 w
    if variant.startswith("LDA"):
        k = int(variant.split("=")[1])
        return cos_scorer(lambda X: norm((X - mu) @ P[:, :k]))

    def plda(Eq, oq, nq, Eg, og, ng):                     # 兩共變異模型的同一人對數機率（只差常數）
        def means(E, o, n):
            ok = np.abs(E).sum(1) > 0
            Y = (E[ok] - mu) @ P
            m = np.zeros((n, Y.shape[1])); np.add.at(m, o[ok], Y)
            c = np.bincount(o[ok], minlength=n).astype(float)
            return m / np.maximum(c, 1)[:, None], np.maximum(c, 1)
        mq, cq = means(Eq, oq, nq)
        mc, cc = means(Eg, og, ng)
        s = cc[:, None] * w / (cc[:, None] * w + 1)          # (候選, D)：候選人平均往 0 縮的比例
        base = w / (cc[:, None] * w + 1)                     # (候選, D)：縮完後還剩的不確定
        S = np.zeros((nq, ng))
        for i in range(nq):
            v = base + 1.0 / cq[i]
            d = mq[i] - s * mc
            S[i] = -0.5 * ((d * d) / v + np.log(v)).sum(1)
        return S
    return plda


# ---------------------------------------------------------------- 主程式
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["run2", "run3", "run4", "seq1"])
    ap.add_argument("--w", type=float, default=0.9)
    ap.add_argument("--exams", nargs="+", default=["t2_seed0", "t2_seed1", "t2_seed2"])
    ap.add_argument("--min-games", type=int, default=5, help="監測棋至少幾盤的玩家才拿來算統計")
    ap.add_argument("--per-player", type=int, default=8)
    ap.add_argument("--players", type=int, default=1500)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    dev = pick_device(a.device)
    t0 = time.time()
    games, owner = monitor_sample(a.min_games, a.per_player, a.players)
    print(f"裝置：{dev}；模型：{' '.join(a.runs)}；統計用訓練玩家的監測棋：{owner.max() + 1:,} 人、{len(games):,} 盤")

    stats = {}
    for r in a.runs:
        E = train_embeddings(r, games, owner, dev)
        stats[r] = fit_stats(E, owner)
        mu, W, B = stats[r]
        print(f"    {r}：同一人內的變異 {np.trace(W):.3f}、人與人之間 {np.trace(B):.3f}"
              f"（人與人之間 ÷ 同一人內 = {np.trace(B) / np.trace(W):.2f}）")

    alone = {(r, v): [] for r in a.runs for v in VARIANTS}
    perq = {v: [] for v in VARIANTS}
    for ex in a.exams:
        d = os.path.join(ROOT, "val", ex)
        cands, qids, egames, eowner, colors, is_q = load_exam(ex)
        nb, nb_c, nb_q = nb_scores(ex, os.path.join(d, "gallery.csv"), os.path.join(d, "questions.csv"))
        ci, qi = [cands.index(c) for c in nb_c], [qids.index(x) for x in nb_q]
        answers, ng = load_answers(d)
        g, q = ~is_q, is_q
        embs = {r: (seq_embeddings(r, ex, egames, dev) if is_seq(r) else cnn_embeddings(r, ex, egames, dev))
                for r in a.runs}
        for v in VARIANTS:
            tabs = []
            for r in a.runs:
                f = make_scorer(v, *stats[r])
                E = embs[r]
                S = f(E[q], eowner[q], len(qids), E[g], eowner[g], len(cands))[np.ix_(qi, ci)]
                tabs.append(S)
                pred = dict(zip(nb_q, rank_top5(S, nb_c, False)))
                alone[r, v].append(score_predictions(pred, answers, ng)["overall"])
            top = rank_top5(blend(nb, tabs, a.w), nb_c, False)
            perq[v] += [POINTS[t.index(answers[x])] if answers[x] in t else 0.0 for x, t in zip(nb_q, top)]

    n = len(a.exams)
    print(f"\n[1] 每個模型單獨考（只看分數表、不加 Naive Bayes；{n} 份假考卷平均）")
    print(f"  {'做法':14s}" + "".join(f"{r:>9s}" for r in a.runs))
    for v in VARIANTS:
        print(f"  {v:14s}" + "".join(f"{np.mean(alone[r, v]):9.4f}" for r in a.runs))

    base = np.array(perq["原本"])
    print(f"\n[2] D 版合併（{'+'.join(a.runs)} + NB，w={a.w}；{len(base)} 題逐題配對比較）")
    print(f"  {'做法':14s}   總分        差 ±   誤差   差/誤差")
    for v in VARIANTS:
        x = np.array(perq[v])
        dlt = x - base
        se = dlt.std(ddof=1) / math.sqrt(len(dlt)) if v != "原本" else 0.0
        z = dlt.mean() / se if se > 0 else 0.0
        print(f"  {v:14s} {x.mean():.4f}   {dlt.mean():+.4f} ± {se:.4f}   {z:+6.2f}")
    print("\n（「原本」應該是 0.5350 = D 版；差/誤差 > +2 才算真的進步）")
    print(f"共 {time.time() - t0:.0f} 秒")


if __name__ == "__main__":
    main()
