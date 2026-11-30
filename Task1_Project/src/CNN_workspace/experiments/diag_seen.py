"""診斷：官方考題的候選人，是不是其實就在 5,762 位訓練玩家裡？

想法：把一位候選人的每一盤棋丟進模型的「分類層」，看模型猜它是 5,762 位訓練玩家中的誰。
  - 如果候選人是模型「認識」的訓練玩家 → 他的好幾盤棋會一致地指向同一位訓練玩家
  - 如果候選人是陌生人 → 每盤棋指向的人很分散
拿兩組「答案已知」的對照組來比：
  - 已知「認識」：訓練玩家沒拿來訓練的棋（監測組），每人 10 盤
  - 已知「陌生」：t2_seed0 假考卷的候選人（seed0 驗證玩家等，訓練時排除）
官方候選人的數字比較像哪一組，就知道答案。

用法（在 Task1_Project/ 底下、已啟用 .venv）：
  python3 src/CNN_workspace/experiments/diag_seen.py --run run2
"""
import argparse, collections, os, sys, time
import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))     # CNN_workspace/experiments/
_WS = os.path.dirname(_HERE)                           # CNN_workspace/
sys.path.insert(0, os.path.dirname(_WS))               # src/：common.py、score.py
sys.path.insert(0, _WS)                                # dataset.py、model.py、explore_t2.py…
sys.path.insert(0, _HERE)
from common import ROOT, read_gallery, load_moves
from dataset import build_splits, pick_moves, encode_fv, own_move_indices
from model import pick_device
from cnn_predict import load_model

TESTS = os.path.join(ROOT, "..", "Go_Dataset", "task1_tests")


@torch.no_grad()
def classify(model, games, k, dev, batch=64):
    """每盤棋 → (模型猜的訓練玩家編號, 機率)。"""
    top_i, top_p, buf = [], [], []

    def flush():
        x = torch.from_numpy(np.stack(buf)).to(dev)
        out = model(x).float()
        p = torch.softmax(out * (30.0 if model.head == "cosine" else 1.0), dim=1)
        v, i = p.max(1)
        top_i.extend(i.cpu().tolist()); top_p.extend(v.cpu().tolist())
        buf.clear()

    for mv, color in games:
        mv = np.asarray(mv, dtype=np.int64)
        if len(own_move_indices(len(mv), color)) == 0:
            top_i.append(-1); top_p.append(0.0)       # 不會發生在正常棋譜；保持位置對齊
            continue
        buf.append(encode_fv(mv, color, pick_moves(len(mv), color, k), model.fv))
        if len(buf) == batch:
            flush()
    if buf:
        flush()
    return np.array(top_i), np.array(top_p)


def summarize(name, groups, top_i, top_p):
    """groups: 每位候選人的棋在 games 裡的位置。回傳並印出這組的統計。"""
    mode_share, n_conf = [], 0
    for g in groups:
        c = collections.Counter(top_i[g])
        who, cnt = c.most_common(1)[0]
        mode_share.append(cnt / len(g))
        n_conf += cnt >= max(3, len(g) * 0.3)
    ms = np.array(mode_share)
    print(f"  {name:28s} 候選人 {len(groups):4d} 位｜同一位訓練玩家佔幾成（平均）{ms.mean():6.1%}｜"
          f"至少 3 盤指向同一人的候選人 {n_conf / len(groups):6.1%}｜單盤最高機率（平均）{np.mean(top_p):.3f}")
    return ms.mean()


def gallery_games(path, per=10):
    gal = read_gallery(path)
    games, groups = [], []
    for c, gs in gal.items():
        gs = gs[:per]
        groups.append(list(range(len(games), len(games) + len(gs))))
        games += gs
    return games, groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="run2")
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--n-seen", type=int, default=300, help="「認識」對照組要幾位訓練玩家")
    ap.add_argument("--per-seen", type=int, default=10, help="「認識」對照組每人幾盤（和候選人一樣取 10 盤）")
    ap.add_argument("--with-original", action="store_true", help="也檢查原測試集（每人取前 10 盤，比較慢）")
    a = ap.parse_args()
    dev = pick_device("auto")
    model, ck = load_model(os.path.join(ROOT, "results", "cnn", a.run, "best.pt"), dev)
    model.fv = ck["args"].get("features", 1)
    print(f"裝置：{dev}；模型：{a.run}（{len(ck['players'])} 位訓練玩家）；每盤 {a.k} 手")
    t0 = time.time()

    # 對照組 1：「認識」的訓練玩家（監測組的棋，訓練時沒看過這些棋，但看過這些人）
    import pandas as pd
    from common import DATA
    sp = build_splits()
    idx = pd.read_csv(os.path.join(DATA, "index.csv"), usecols=["start", "n_moves", "color"])
    moves = load_moves()
    mo_rows, mo_lab = sp["monitor_rows"], sp["monitor_labels"]
    cnt = collections.Counter(mo_lab.tolist())
    rng = np.random.default_rng(0)
    pool = [p for p, n in cnt.items() if n >= a.per_seen]
    if not pool:
        raise SystemExit("監測組裡沒有棋夠多的訓練玩家可以當對照組")
    chosen = rng.choice(pool, size=min(a.n_seen, len(pool)), replace=False)
    games, groups = [], []
    for p in chosen:
        rows = mo_rows[mo_lab == p][:a.per_seen]
        groups.append(list(range(len(games), len(games) + len(rows))))
        games += [(np.asarray(moves[idx.start[r]:idx.start[r] + idx.n_moves[r]]), idx.color[r]) for r in rows]
    sets = [("對照：認識的訓練玩家", games, groups)]

    # 對照組 2：「陌生」的玩家（t2_seed0 假考卷的候選人）
    g, gr = gallery_games(os.path.join(ROOT, "val", "t2_seed0", "gallery.csv"))
    sets.append(("對照：陌生玩家（t2_seed0）", g, gr))

    # 官方考題的候選人
    for kind in ("candidates2_public", "candidates2_private") + (("candidates_public", "candidates_private") if a.with_original else ()):
        g, gr = gallery_games(os.path.join(TESTS, f"player_identification_{kind}.csv"))
        sets.append((f"官方：{kind}", g, gr))

    print("\n結果（每位候選人取 10 盤）：")
    res = {}
    for name, games, groups in sets:
        ti, tp = classify(model, games, a.k, dev)
        res[name] = summarize(name, groups, ti, tp)
    print(f"\n共 {time.time() - t0:.0f} 秒")
    seen, unseen = res["對照：認識的訓練玩家"], res["對照：陌生玩家（t2_seed0）"]
    print("\n怎麼看：官方候選人的「同一位訓練玩家佔幾成」，")
    print(f"  接近 {seen:.1%}（認識）→ 考生很可能就在訓練資料裡；接近 {unseen:.1%}（陌生）→ 考生是陌生人。")


if __name__ == "__main__":
    main()
