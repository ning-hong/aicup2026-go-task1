"""檢查：新增測試集的 600 位候選人，和原測試集的 400 位候選人，有沒有同一個人？

如果有，那個人在原測試集有 100 盤棋。拿那 100 盤當他的參考，新增測試集裡他的題目會準很多。

做法（用 run4 的棋風向量；不用訓練）：
  每位「新候選人」（10 盤，只用執黑的棋；原測試集只有執黑）取平均向量，
  和原測試集 400 位候選人（各 100 盤）的平均向量比 cosine。
  看最像的那位「突出幾個標準差」（z = (第 1 名 − 400 位的平均) / 400 位的標準差），
  以及第 1 名比第 2 名高多少（差距）。

只看數字不知道多突出才算同一人，所以放兩組對照：
  正對照（確定是同一人）：原測試集候選人自己的棋拿 5 盤出來當「新候選人」，
                         剩下 95 盤留在他原本的位置 → 真的同一人時 z 有多高
  負對照（確定不是同一人）：假考卷 t2_seed0 的候選人（訓練資料裡的玩家，不可能在官方考題裡），
                         同樣只用執黑的棋 → 陌生人的 z 最高到哪裡
官方新增測試集的候選人如果有一群落在正對照的範圍、遠高於負對照，就是重疊了。

原測試集候選棋的向量第一次要算（兩份各 40,000 盤，約 3～4 分鐘），存在
results/cnn/run4/emb_official_{public,private}_gallery.npz，第二次起直接讀。

用法（在 Task1_Project/ 底下、已啟用 .venv）：
  python3 src/CNN_workspace/experiments/overlap_check.py
疑似重疊的名單會存成 results/overlap_suspects.csv。
"""
import argparse, csv, os, sys, time
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))     # CNN_workspace/experiments/
_WS = os.path.dirname(_HERE)                           # CNN_workspace/
sys.path.insert(0, os.path.dirname(_WS))               # src/：common.py、score.py
sys.path.insert(0, _WS)                                # dataset.py、model.py、explore_t2.py…
sys.path.insert(0, _HERE)
from common import ROOT, read_gallery
from model import pick_device
from explore_t2 import embed, load_exam

TESTS = os.path.join(ROOT, "..", "Go_Dataset", "task1_tests")


def norm(M):
    return M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)


def get_model(run, dev, box={}):
    if "m" not in box:
        from cnn_predict import load_model
        model, ck = load_model(os.path.join(ROOT, "results", "cnn", run, "best.pt"), dev)
        model.fv = ck["args"].get("features", 1)
        box["m"] = model
    return box["m"]


def original_gallery(run, kind, dev):
    """原測試集候選人：(候選人名單, 每盤向量, 每盤屬於誰)。"""
    gal = read_gallery(os.path.join(TESTS, f"player_identification_candidates_{kind}.csv"))
    cands = list(gal)
    games, owner = [], []
    for i, c in enumerate(cands):
        games += gal[c]; owner += [i] * len(gal[c])
    cache = os.path.join(ROOT, "results", "cnn", run, f"emb_official_{kind}_gallery.npz")
    if os.path.exists(cache) and len(np.load(cache)["E"]) == len(games):
        E = np.load(cache)["E"]
    else:
        print(f"  算原測試集（{kind}）{len(games):,} 盤候選棋的向量…", flush=True)
        t0 = time.time()
        E = embed(get_model(run, dev), games, "all", dev)
        np.savez(cache, E=E)
        print(f"  完成（{time.time() - t0:.0f} 秒）", flush=True)
    return cands, E, np.array(owner)


def exam_gallery(run, exam, dev):
    """新增測試集（或假考卷）的候選人：(名單, 每盤向量, 每盤屬於誰, 每盤執色)。只取候選棋。"""
    cands, qids, games, owner, colors, is_q = load_exam(exam)
    cache = os.path.join(ROOT, "results", "cnn", run, f"emb_{exam}.npz")
    E = None
    if os.path.exists(cache):
        z = np.load(cache)
        if "all" in z.files and len(z["all"]) == len(games):
            E = z["all"]
    if E is None:
        print(f"  算 {exam} 的向量…", flush=True)
        E = embed(get_model(run, dev), games, "all", dev)
    g = ~is_q
    return cands, E[g], owner[g], colors[g]


def centroids(E, owner, n):
    m = np.zeros((n, E.shape[1]))
    np.add.at(m, owner, E)
    return norm(m)


def stats(S):
    """S：(查詢人數, 400)。回傳每位查詢者的 (z, 差距, 第 1 名的編號)。"""
    order = np.argsort(-S, axis=1)
    top1, top2 = S[np.arange(len(S)), order[:, 0]], S[np.arange(len(S)), order[:, 1]]
    z = (top1 - S.mean(1)) / (S.std(1) + 1e-12)
    return z, top1 - top2, order[:, 0]


def black_centroids(E, owner, colors, n):
    """每人只用執黑的棋；沒有執黑的棋就用全部（並記下來）。"""
    black = colors == "B"
    Cb = centroids(E[black], owner[black], n)
    has_b = np.zeros(n, bool); has_b[np.unique(owner[black])] = True
    Ca = centroids(E, owner, n)
    return np.where(has_b[:, None], Cb, Ca), has_b, np.bincount(owner[black], minlength=n)


def describe(name, z, gap):
    q = np.percentile(z, [50, 90, 99, 100])
    print(f"  {name:34s} 人數 {len(z):4d}｜z 中位數 {q[0]:5.2f}、90% {q[1]:5.2f}、99% {q[2]:5.2f}、最高 {q[3]:5.2f}"
          f"｜差距中位數 {np.median(gap):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="run4")
    ap.add_argument("--k-pos", type=int, default=5, help="正對照每人拿幾盤當「新候選人」（新候選人平均約 5 盤執黑）")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    dev = pick_device(a.device)
    print(f"裝置：{dev}；用 {a.run} 的棋風向量")
    rng = np.random.default_rng(0)

    orig = {k: original_gallery(a.run, k, dev) for k in ("public", "private")}
    C_orig = {k: centroids(E, o, len(c)) for k, (c, E, o) in orig.items()}

    print("\n[1] 「最像的那位原測試集候選人」突出幾個標準差（z）")

    # 正對照：原測試集 public 的候選人，拿 k 盤出來
    cands, E, owner = orig["public"]
    n = len(cands)
    take = np.zeros(len(owner), bool)
    for i in range(n):
        idx = np.flatnonzero(owner == i)
        take[rng.choice(idx, size=min(a.k_pos, len(idx) - 1), replace=False)] = True
    Q = centroids(E[take], owner[take], n)
    G = centroids(E[~take], owner[~take], n)
    S = Q @ G.T
    z_pos, gap_pos, best = stats(S)
    describe(f"正對照（同一人，{a.k_pos} 盤 vs 95 盤）", z_pos, gap_pos)
    print(f"  {'':34s} 第 1 名就是本人的比例：{(best == np.arange(n)).mean():.1%}")

    # 負對照：假考卷候選人（訓練資料裡的玩家）
    c_neg, E_neg, o_neg, col_neg = exam_gallery(a.run, "t2_seed0", dev)
    Cn, _, _ = black_centroids(E_neg, o_neg, col_neg, len(c_neg))
    z_neg, gap_neg, _ = stats(Cn @ C_orig["public"].T)
    describe("負對照（陌生人，假考卷候選人）", z_neg, gap_neg)
    thr = max(np.percentile(z_neg, 99.5), np.percentile(z_pos, 5))
    print(f"\n  判斷門檻：z ≥ {thr:.2f}（負對照的 99.5% 和正對照的 5% 取較高者）")
    print(f"  負對照超過門檻的比例：{(z_neg >= thr).mean():.1%}（應接近 0）；正對照超過門檻的比例：{(z_pos >= thr).mean():.1%}")

    print("\n[2] 官方新增測試集的候選人 vs 原測試集的候選人")
    rows = []
    for new in ("public2", "private2"):
        c_new, E_new, o_new, col_new = exam_gallery(a.run, f"official_{new}", dev)
        Cnew, has_b, n_b = black_centroids(E_new, o_new, col_new, len(c_new))
        for kind in ("public", "private"):
            z, gap, best = stats(Cnew @ C_orig[kind].T)
            describe(f"新 {new} vs 原 {kind}", z, gap)
            hit = z >= thr
            print(f"  {'':34s} 超過門檻：{hit.sum()} 位（{hit.mean():.1%}）；"
                  f"其中沒有執黑棋、只能用執白比的：{(hit & ~has_b).sum()} 位")
            for i in np.flatnonzero(hit):
                rows.append([new, c_new[i], kind, orig[kind][0][best[i]], f"{z[i]:.2f}", f"{gap[i]:.3f}", int(n_b[i])])

    out = os.path.join(ROOT, "results", "overlap_suspects.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["new_set", "new_player", "orig_set", "orig_player", "z", "gap", "new_black_games"])
        w.writerows(rows)
    print(f"\n疑似重疊的名單：{out}（{len(rows)} 筆）")
    print("怎麼看：如果「超過門檻」的比例和負對照差不多（接近 0）→ 沒有重疊；"
          "如果有一群人（例如幾十位以上）超過、而且 z 和正對照一樣高 → 有重疊。")


if __name__ == "__main__":
    main()
