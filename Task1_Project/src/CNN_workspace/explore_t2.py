"""探索：新增測試集（陌生人、每人 10 盤、題目 1～5 盤）怎麼比對比較準。不用重新訓練。

現在的做法：每盤棋「整盤平均間隔取 32 手」→ 一個向量 → 同一人／同一題平均 → cosine。
這支程式試其他「取手方式」和「比對方式」：

  取手方式（每盤棋各算一個向量）：
    all   整盤平均間隔取 32 手（現在的做法）
    open  只取這個人的前 32 手（開局）——Naive Bayes 證明開局是最強的棋風線索
    mid   只取中間三分之一
    end   只取最後三分之一

  比對方式：
    單一取手方式
    幾種取手方式的分數相加（例如 all + open）
    黑白分開：題目的黑棋只和候選人的黑棋比、白棋只和白棋比（執黑、執白的開局習慣不同）

結果用好幾份假考卷平均，降低運氣的影響（每份 400 題的誤差約 ±0.02）。
每盤棋的向量會存在 results/cnn/<run>/emb_<考卷>.npz，第二次起直接讀，只算比對。

用法（在 Task1_Project/ 底下、已啟用 .venv）：
  python3 src/CNN_workspace/explore_t2.py --run run2 --exams t2_seed0 t2_seed1 t2_seed2
  # 只算 all、open 兩種取手方式，並把「(all+open) 混合」的分數表存起來給 ensemble.py 用
  #（--official 會連官方新增測試集 public2、private2 一起算）：
  python3 src/CNN_workspace/explore_t2.py --run run4 --exams t2_seed0 t2_seed1 t2_seed2 --views all open --save-mix --official
"""
import argparse, os, sys, time
import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)
from common import ROOT, read_gallery, read_questions
from dataset import own_move_indices, encode_fv
from model import pick_device
from cnn_predict import load_model
from score import score_predictions, load_answers

VIEWS = ["all", "open", "mid", "end"]
TESTS = os.path.join(ROOT, "..", "Go_Dataset", "task1_tests")
OFFICIAL_NEW = {"official_public2": ("candidates2_public", "test2_public"),
                "official_private2": ("candidates2_private", "test2_private")}
K = 32


def view_picks(n_moves, color, view, k=K):
    """依取手方式，從這個人自己下的手裡選 k 手（平均間隔；不夠 k 手會重複取）。"""
    own = own_move_indices(n_moves, color)
    L = len(own)
    if view == "all":
        seg = own
    elif view == "open":
        seg = own[:k]
    elif view == "mid":
        seg = own[L // 3: max(L // 3 + 1, 2 * L // 3)]
    else:
        seg = own[2 * L // 3:]
    if len(seg) == 0:
        seg = own
    return seg[np.linspace(0, len(seg) - 1, k).round().astype(int)]


@torch.no_grad()
def embed(model, games, view, dev, batch=64):
    out = np.zeros((len(games), 256), dtype=np.float32)
    buf, idx = [], []

    def flush():
        e = model.embed(torch.from_numpy(np.stack(buf)).to(dev))
        out[idx] = torch.nn.functional.normalize(e, dim=1).cpu().numpy()
        buf.clear(); idx.clear()

    for i, (mv, color) in enumerate(games):
        mv = np.asarray(mv, dtype=np.int64)
        if len(own_move_indices(len(mv), color)) == 0:
            continue
        buf.append(encode_fv(mv, color, view_picks(len(mv), color, view), model.fv))
        idx.append(i)
        if len(buf) == batch:
            flush()
    if buf:
        flush()
    return out


def load_exam(exam):
    if exam in OFFICIAL_NEW:                                  # 官方新增測試集（沒有答案，只拿來存分數表）
        cf, tf = OFFICIAL_NEW[exam]
        gal = read_gallery(os.path.join(TESTS, f"player_identification_{cf}.csv"))
        qs = read_questions(os.path.join(TESTS, f"player_identification_{tf}.csv"))
    else:
        d = os.path.join(ROOT, "val", exam)
        gal = read_gallery(os.path.join(d, "gallery.csv"))
        qs = read_questions(os.path.join(d, "questions.csv"))
    cands = list(gal)
    games, owner, colors, is_q = [], [], [], []
    for ci, c in enumerate(cands):
        for mv, col in gal[c]:
            games.append((mv, col)); owner.append(ci); colors.append(col); is_q.append(False)
    for qi, (_, gs) in enumerate(qs):
        for mv, col in gs:
            games.append((mv, col)); owner.append(qi); colors.append(col); is_q.append(True)
    return cands, [q for q, _ in qs], games, np.array(owner), np.array(colors), np.array(is_q)


def get_embeddings(run, exam, model, dev, views):
    """算（或讀快取）每盤棋在各取手方式下的向量；快取裡缺的取手方式才補算。"""
    cache = os.path.join(ROOT, "results", "cnn", run, f"emb_{exam}.npz")
    cands, qids, games, owner, colors, is_q = load_exam(exam)
    E = {}
    if os.path.exists(cache):
        z = np.load(cache)
        E = {v: z[v] for v in z.files if len(z[v]) == len(games)}
    t0, added = time.time(), False
    for v in views:
        if v not in E:
            E[v] = embed(model, games, v, dev)
            added = True
            print(f"    {exam} 取手方式 {v:4s} 完成（{len(games):,} 盤，累計 {time.time() - t0:.0f} 秒）", flush=True)
    if added:
        np.savez(cache, **E)
    return cands, qids, owner, colors, is_q, {v: E[v] for v in views}


def norm(M):
    return M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)


def centroids(E, owner, n, mask=None):
    m = np.zeros((n, E.shape[1]))
    sel = np.ones(len(E), bool) if mask is None else mask
    np.add.at(m, owner[sel], E[sel])
    return norm(m)


def strategies(cands, qids, owner, colors, is_q, E):
    """回傳 {策略名稱: 分數表 S（題 × 候選人）}。"""
    g, q = ~is_q, is_q
    nc, nq = len(cands), len(qids)
    S = {}
    simple = {}
    for v in E:
        G = centroids(E[v][g], owner[g], nc)
        Q = centroids(E[v][q], owner[q], nq)
        simple[v] = Q @ G.T
        S[f"只用 {v}"] = simple[v]
    if {"all", "open"} <= set(E):
        S["all + open"] = simple["all"] + simple["open"]
        S["all + open×2"] = simple["all"] + 2 * simple["open"]
    if set(VIEWS) <= set(E):
        S["open + mid + end"] = simple["open"] + simple["mid"] + simple["end"]
        S["all + open + mid + end"] = sum(simple.values())

    # 黑白分開：題目每一盤，只和候選人「同顏色」的棋的平均比；候選人沒有那個顏色的棋，就用全部的平均
    for v in [x for x in ("all", "open") if x in E]:
        Eg, Eq = E[v][g], E[v][q]
        Gall = centroids(Eg, owner[g], nc)
        Gc = {}
        for col in ("B", "W"):
            Gm = centroids(Eg, owner[g], nc, colors[g] == col)
            has = np.zeros(nc, bool); has[np.unique(owner[g][colors[g] == col])] = True
            Gc[col] = np.where(has[:, None], Gm, Gall)
        per_game_same = np.zeros((nq, nc)); per_game_all = np.zeros((nq, nc)); cnt = np.zeros(nq)
        for e, o, col in zip(Eq, owner[q], colors[q]):
            per_game_same[o] += Gc[col] @ e
            per_game_all[o] += Gall @ e
            cnt[o] += 1
        same, allc = per_game_same / cnt[:, None], per_game_all / cnt[:, None]
        S[f"{v}：逐盤平均（對照）"] = allc
        S[f"{v}：黑白分開"] = same
        S[f"{v}：黑白分開 + 不分開"] = same + allc
    if {"all", "open"} <= set(E):
        S["黑白分開(all) + 黑白分開(open)"] = S["all：黑白分開"] + S["open：黑白分開"]
        S[MIX] = S["all：黑白分開 + 不分開"] + S["open：黑白分開 + 不分開"]
    return S


MIX = "(all+open) 兩種都混合"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="run2")
    ap.add_argument("--exams", nargs="+", default=["t2_seed0"])
    ap.add_argument("--views", nargs="+", default=VIEWS, choices=VIEWS, help="要算哪幾種取手方式")
    ap.add_argument("--save-mix", action="store_true",
                    help="把「(all+open) 兩種都混合」的分數表存成 S_<考卷>_mix.npz（ensemble.py --tag mix 會讀）")
    ap.add_argument("--official", action="store_true", help="也算官方新增測試集（public2、private2），只存分數表")
    a = ap.parse_args()
    if a.save_mix and not {"all", "open"} <= set(a.views):
        raise SystemExit("--save-mix 需要 --views 包含 all 和 open")
    dev = pick_device("auto")
    model, ck = load_model(os.path.join(ROOT, "results", "cnn", a.run, "best.pt"), dev)
    model.fv = ck["args"].get("features", 1)
    print(f"裝置：{dev}；模型：{a.run}（特徵第 {model.fv} 版）；假考卷：{' '.join(a.exams)}")

    run_dir = os.path.join(ROOT, "results", "cnn", a.run)

    def save_mix(ex, S, cands, qids):
        path = os.path.join(run_dir, f"S_{ex}_mix.npz")
        np.savez(path, S=S, cands=np.array(cands), qids=np.array(qids))
        print(f"    已存 {path}")

    if a.official:
        for ex in OFFICIAL_NEW:
            cands, qids, owner, colors, is_q, E = get_embeddings(a.run, ex, model, dev, a.views)
            if a.save_mix:
                save_mix(ex, strategies(cands, qids, owner, colors, is_q, E)[MIX], cands, qids)

    table = {}
    for ex in a.exams:
        cands, qids, owner, colors, is_q, E = get_embeddings(a.run, ex, model, dev, a.views)
        answers, ng = load_answers(os.path.join(ROOT, "val", ex))
        st = strategies(cands, qids, owner, colors, is_q, E)
        if a.save_mix:
            save_mix(ex, st[MIX], cands, qids)
        for name, S in st.items():
            order = np.argsort(-S, axis=1)[:, :5]
            pred = {qids[i]: [cands[j] for j in order[i]] for i in range(len(qids))}
            table.setdefault(name, []).append(score_predictions(pred, answers, ng))

    base = np.mean([r["overall"] for r in table["只用 all"]])
    print(f"\n只看分數表（不做一對一配對）；{len(a.exams)} 份假考卷的平均。「差」= 和現在的做法（只用 all）相比")
    print(f"  {'策略':32s}   總分      差      n1      n2      n3      n5")
    for name, rs in sorted(table.items(), key=lambda kv: -np.mean([r["overall"] for r in kv[1]])):
        m = {k: np.mean([r[k] for r in rs]) for k in ("overall", "n1", "n2", "n3", "n5")}
        print(f"  {name:32s} {m['overall']:.4f} {m['overall'] - base:+.4f}  {m['n1']:.4f}  {m['n2']:.4f}  {m['n3']:.4f}  {m['n5']:.4f}")
    if len(a.exams) > 1:
        print(f"\n（每份假考卷 400 題；{len(a.exams)} 份平均後，差距大約要超過 ±{0.02 / np.sqrt(len(a.exams)):.3f} 才比較可信）")


if __name__ == "__main__":
    main()
