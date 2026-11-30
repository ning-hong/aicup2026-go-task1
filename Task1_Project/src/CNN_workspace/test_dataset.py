"""第 2 關的驗證：訓練資料是不是我們想要的樣子。

檢查項目：
  1. 資料切分：驗證玩家、讓子棋有沒有被排除；訓練組和監測組不重疊
  2. 平面內容：在 2,000 筆隨機樣本上檢查一定要成立的規則（見 check_planes）
  3. 印出一筆樣本的 7 張平面，和第 1 關的文字棋盤對照，讓你親眼看
  4. 評估模式要固定：同一盤棋做兩次，結果完全一樣
  5. 速度：DataLoader 每秒能準備多少手

用法（在 Task1_Project/ 底下、已啟用 .venv）：
  python3 src/CNN_workspace/test_dataset.py                 # 全部檢查
  python3 src/CNN_workspace/test_dataset.py --workers 6     # 指定 DataLoader 工人數（Mac 可以開多一點）
"""
import argparse, os, sys, time
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))   # 上一層 src/：common.py、sgf_utils.py
sys.path.insert(0, _HERE)                    # 同一層 CNN_workspace/：go_board.py、dataset.py
from common import ROOT, DATA, load_moves
from go_board import replay, to_ascii, PASS
from dataset import (build_splits, encode, pick_moves, own_move_indices, GameDataset,
                     N_PLANES, PLANE_NAMES)


def check(name, cond):
    print(("  通過 " if cond else "  失敗 ") + name)
    if not cond:
        raise SystemExit(1)


def test_splits(sp, hd):
    import pandas as pd
    print("[1] 資料切分")
    idx = pd.read_csv(os.path.join(DATA, "index.csv"), usecols=["row_id", "player_id"])
    val = set(open(os.path.join(ROOT, "val", "seed0", "val_players.txt")).read().split())
    tr, mo = sp["train_rows"], sp["monitor_rows"]
    pid = idx.player_id.values
    print(f"  分類對象 {len(sp['players'])} 位玩家；訓練 {len(tr):,} 盤、監測 {len(mo):,} 盤；"
          f"排除讓子棋 {sp['excluded_hd_games']:,} 盤")
    check("驗證玩家（seed0 的 400 人）一盤都不在訓練組或監測組",
          not (set(pid[tr]) & val) and not (set(pid[mo]) & val))
    check("沒有讓 2 子以上的棋", hd[tr].max() <= 1 and hd[mo].max() <= 1)
    check("訓練組和監測組沒有重疊", len(set(tr) & set(mo)) == 0)
    check("標籤範圍正確", sp["train_labels"].min() == 0
          and sp["train_labels"].max() == len(sp["players"]) - 1)
    check("每位玩家在訓練組都至少有 1 盤",
          len(np.unique(sp["train_labels"])) == len(sp["players"]))


def check_planes(x, mv, color, picks):
    """回傳違反規則的描述；空 list 代表全部正確。

    一定要成立的規則：
      - 平面 0（自己）和 1（對手）不能重疊
      - 平面 2 全是 1
      - 平面 5（這手）剛好一個 1，而且那個點在盤面上是空的（棋只能下在空點）
      - 平面 3（對手上一手）那個點一定是對手的子（剛下的子還不可能被提掉）
      - 平面 0、1 和第 1 關 replay 的盤面完全一致
      - 平面 6 = 手數 / 300
    """
    errs = []
    snaps = replay(mv, picks)
    me = 1 if color == "B" else 2
    for i, k in enumerate(picks):
        k = int(k)
        p = x[i].reshape(N_PLANES, -1)
        b = snaps[k]
        if (p[0] * p[1]).sum() != 0:
            errs.append("自己和對手的子重疊")
        if not np.all(p[2] == 1):
            errs.append("平面 2 不是全 1")
        if p[5].sum() != 1 or p[0, mv[k]] or p[1, mv[k]]:
            errs.append("這手不是剛好下在一個空點")
        if k >= 1 and p[1, mv[k - 1]] != 1:
            errs.append("對手上一手的點不是對手的子")
        if not (np.array_equal(p[0] == 1, b == me) and np.array_equal(p[1] == 1, (b != 0) & (b != me))):
            errs.append("平面 0/1 和 replay 的盤面不一致")
        if abs(p[6, 0] - min(k / 300, 1)) > 1e-6:
            errs.append("平面 6 數值錯誤")
        if (k % 2 == 0) != (color == "B"):
            errs.append("抽到的不是這個人自己下的手")
    return errs


def test_planes(sp, n=2000):
    print(f"[2] 平面內容（{n} 筆隨機樣本，每筆 32 手）")
    import pandas as pd
    idx = pd.read_csv(os.path.join(DATA, "index.csv"), usecols=["start", "n_moves", "color"])
    moves = load_moves()
    rng = np.random.default_rng(0)
    rows = rng.choice(sp["train_rows"], size=n, replace=False)
    bad = 0
    for r in rows:
        s, L, c = idx.start.values[r], idx.n_moves.values[r], idx.color.values[r]
        mv = np.asarray(moves[s:s + L], dtype=np.int64)
        picks = pick_moves(L, c, 32, rng)
        x = encode(mv, c, picks)
        if x.shape != (32, N_PLANES, 19, 19):
            raise SystemExit(f"形狀錯誤：{x.shape}")
        bad += bool(check_planes(x, mv, c, picks))
    check(f"{n} 筆樣本、{n * 32:,} 手全部符合規則（違規 {bad} 筆）", bad == 0)


def show_sample(sp):
    print("[3] 一筆樣本長什麼樣（和第 1 關的文字棋盤對照）")
    import pandas as pd
    idx = pd.read_csv(os.path.join(DATA, "index.csv"), usecols=["start", "n_moves", "color"])
    moves = load_moves()
    r = sp["train_rows"][123]
    s, L, c = idx.start.values[r], idx.n_moves.values[r], idx.color.values[r]
    mv = np.asarray(moves[s:s + L], dtype=np.int64)
    own = own_move_indices(L, c)
    k = int(own[len(own) // 2])                       # 取這個人中盤的一手
    x = encode(mv, c, [k])[0]
    print(f"  這盤棋他執{'黑' if c == 'B' else '白'}，看第 {k} 手。第 1 關的盤面（★ = 他這手下的位置）：")
    print("\n".join("    " + line for line in to_ascii(replay(mv, [k])[k], mark=int(mv[k])).split("\n")))
    print("  同一手做成的平面（只畫 0～5；1 = ■、0 = ·）：")
    letters = "abcdefghijklmnopqrs"
    for j in range(6):
        print(f"    平面 {j}：{PLANE_NAMES[j]}")
        for y in range(19):
            print("      " + letters[y] + " " + " ".join("■" if x[j, y, xx] else "·" for xx in range(19)))
    print(f"    平面 6：{PLANE_NAMES[6]}，整層都是 {x[6, 0, 0]:.3f}（= {k} / 300）")


def test_eval_deterministic(sp):
    print("[4] 評估模式固定")
    ds = GameDataset(sp["monitor_rows"][:5], sp["monitor_labels"][:5], k=32, train=False)
    a, la = ds[3]
    b, lb = ds[3]
    check("同一盤棋做兩次，平面完全一樣", bool((a == b).all()) and la == lb)
    ds_tr = GameDataset(sp["train_rows"][:5], sp["train_labels"][:5], k=32, train=True)
    c1, _ = ds_tr[0]
    c2, _ = ds_tr[0]
    check("訓練模式則每次抽到不同的手（資料擴增）", not bool((c1 == c2).all()))


def test_speed(sp, workers, batches=30, batch_size=64):
    import torch
    from torch.utils.data import DataLoader
    print(f"[5] 速度（DataLoader，{workers} 個工人，每批 {batch_size} 盤 × 32 手）")
    ds = GameDataset(sp["train_rows"], sp["train_labels"], k=32, train=True)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=workers,
                    persistent_workers=workers > 0)
    it = iter(dl)
    xb, yb = next(it)                                     # 第一批含啟動工人的時間，不計
    print(f"  一批的形狀：x {tuple(xb.shape)}，y {tuple(yb.shape)}")
    t0 = time.time()
    for _ in range(batches):
        xb, yb = next(it)
    dt = time.time() - t0
    pos = batches * batch_size * 32 / dt
    print(f"  每秒 {batches * batch_size / dt:,.0f} 盤 = {pos:,.0f} 手")
    check("每秒至少 1,000 手（GPU 不會一直等資料）", pos >= 1000)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--no-show", action="store_true")
    a = ap.parse_args()
    import pandas as pd
    hd = pd.read_csv(os.path.join(DATA, "index.csv"), usecols=["hd"]).hd.values
    sp = build_splits()
    test_splits(sp, hd)
    test_planes(sp)
    if not a.no_show:
        show_sample(sp)
    test_eval_deterministic(sp)
    test_speed(sp, a.workers)
    print("\n第 2 關全部通過。")
