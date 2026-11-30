"""第 2 版特徵（20 張平面）的驗證。

檢查項目：
  1. 氣的計算：手寫小案例 + 和「慢但一看就懂」的版本在大量真實局面上逐點比對
  2. 第 1 版（7 張）完全沒變：舊模型（run1～run3）照樣能用
  3. 20 張平面在 2,000 筆隨機樣本上，每條一定要成立的規則都成立
  4. 速度：資料準備夠不夠快（訓練時 GPU 每秒約吃 2,200 手）

用法（在 Task1_Project/ 底下、已啟用 .venv）：
  python3 src/CNN_workspace/test_features_v2.py
"""
import os, sys, time
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))   # 上一層 src/：common.py、sgf_utils.py
sys.path.insert(0, _HERE)
from common import DATA, load_moves
from sgf_utils import sgf_to_pt
from go_board import liberties, liberties_slow, replay, replay_pairs, NPTS, PASS, EMPTY, BLACK, WHITE
from dataset import encode, encode_fv, encode_v2, pick_moves, N_PLANES_V2, PLANE_NAMES_V2


def check(name, cond):
    print(("  通過 " if cond else "  失敗 ") + name)
    if not cond:
        raise SystemExit(1)


def board_from(stones):
    b = np.zeros(NPTS, dtype=np.int8)
    for s, c in stones:
        b[sgf_to_pt(s)] = c
    return b


def test_liberty_cases():
    print("[1] 氣的手寫小案例")
    P = sgf_to_pt
    libs, _ = liberties(board_from([("jj", BLACK)]))
    check("中間一顆子 4 口氣", libs[P("jj")] == 4)
    libs, _ = liberties(board_from([("ja", BLACK)]))
    check("邊上一顆子 3 口氣", libs[P("ja")] == 3)
    libs, _ = liberties(board_from([("aa", BLACK)]))
    check("角上一顆子 2 口氣", libs[P("aa")] == 2)
    libs, _ = liberties(board_from([("jj", BLACK), ("kj", BLACK)]))
    check("兩顆相連的子共 6 口氣，兩顆都標 6", libs[P("jj")] == 6 and libs[P("kj")] == 6)
    # L 形三顆：jj、kj、kk。kj 的下方 kk 是自己的子；jk 同時貼著 jj 和 kk，只能算一次
    libs, _ = liberties(board_from([("jj", BLACK), ("kj", BLACK), ("kk", BLACK)]))
    check("L 形三顆：共用的空點只算一次（7 口氣）", libs[P("jj")] == 7)
    b = board_from([("jj", WHITE), ("ij", BLACK), ("kj", BLACK), ("ji", BLACK)])
    libs, _ = liberties(b)
    check("被三面包圍的白子只剩 1 口氣（打吃）", libs[P("jj")] == 1)
    check("空點的氣數是 0", libs[P("aa")] == 0)
    b = board_from([("jj", BLACK), ("kk", BLACK)])
    _, lab = liberties(b)
    check("斜對角不算相連（分成兩塊）", lab[BLACK][P("jj")] != lab[BLACK][P("kk")])


def load_games(n, seed):
    import pandas as pd
    idx = pd.read_csv(os.path.join(DATA, "index.csv"), usecols=["start", "n_moves", "color", "hd"])
    idx = idx[idx.hd <= 1].reset_index(drop=True)
    mv = load_moves()
    rng = np.random.default_rng(seed)
    rows = rng.choice(len(idx), size=n, replace=False)
    return [(np.asarray(mv[idx.start[r]:idx.start[r] + idx.n_moves[r]], dtype=np.int64), idx.color[r]) for r in rows]


def test_liberty_real(n_games=300):
    print(f"[2] 氣：和慢速版本在真實局面上逐點比對（{n_games} 盤，每盤 10 個局面）")
    games = load_games(n_games, seed=1)
    rng = np.random.default_rng(1)
    bad = total = atari = 0
    for mv, _ in games:
        ks = rng.choice(len(mv), size=10, replace=False)
        for k, (b, a) in replay_pairs(mv, ks).items():
            for board in (b, a):
                fast, _ = liberties(board)
                bad += not np.array_equal(fast, liberties_slow(board))
                atari += int(((fast == 1) & (board != EMPTY)).any())
                total += 1
    print(f"  {total:,} 個局面裡，有被打吃棋塊的局面：{atari:,}")
    check(f"{total:,} 個局面的氣數完全一致（不一致 {bad}）", bad == 0)


def test_v1_unchanged(n=200):
    print("[3] 第 1 版（7 張）沒有被改到")
    games = load_games(n, seed=2)
    same = all(np.array_equal(encode(mv, c, pick_moves(len(mv), c, 32)),
                              encode_fv(mv, c, pick_moves(len(mv), c, 32), 1)) for mv, c in games)
    check(f"{n} 盤：encode_fv(版本 1) 和原本的 encode 完全相同", same)


def check_v2(x, mv, color, picks):
    """回傳違反的規則；空 list = 全部正確。"""
    errs = []
    v1 = encode(mv, color, picks)
    pairs = replay_pairs(mv, picks)
    for i, k in enumerate(picks):
        k = int(k)
        p = x[i].reshape(N_PLANES_V2, -1)
        if not (np.array_equal(p[0], v1[i, 0].reshape(-1)) and np.array_equal(p[1], v1[i, 1].reshape(-1))):
            errs.append("平面 0、1 和第 1 版不同")
        if not np.array_equal(p[3] + p[4] + p[5], p[0]):
            errs.append("自己的子沒有剛好分到一種氣數")
        if not np.array_equal(p[6] + p[7] + p[8], p[1]):
            errs.append("對手的子沒有剛好分到一種氣數")
        for j in list(range(9, 15)):
            if p[j].sum() > 1:
                errs.append(f"歷史平面 {j} 不只一個點")
        m = int(mv[k])
        if m != PASS:
            if p[15].sum() != 1 or p[15, m] != 1 or p[0, m] or p[1, m]:
                errs.append("這手不是剛好下在一個空點")
            # 被提掉的子：下之前一定是對手的子，而且一定只剩 1 口氣，而且這手就下在它唯一的氣上
            if (p[16] * (1 - p[6])).sum() != 0:
                errs.append("被提掉的子下之前不是只剩 1 口氣")
            b, a = pairs[k]
            if p[16].sum() != ((b != EMPTY) & (b != (BLACK if color == "B" else WHITE)) & (a == EMPTY)).sum():
                errs.append("被提子數不符")
            if not (0 < p[17, m] <= 1):
                errs.append("這手所在棋塊的氣不在 (0, 1]")
            if (p[17] * (1 - p[0])).sum() != p[17, m]:
                errs.append("這手所在棋塊標到了不是自己的子")
            if (p[18] * p[6]).sum() != 0 or (p[18] * p[16]).sum() != 0 or (p[18] * (1 - p[1])).sum() != 0:
                errs.append("被打吃的子：必須是對手原本就有、原本不只 1 口氣、沒被提掉的子")
        else:
            if p[15:19].sum() != 0:
                errs.append("PASS 卻有這手的資訊")
        if abs(p[19, 0] - min(k / 300, 1)) > 1e-6:
            errs.append("手數平面錯誤")
    return errs


def test_v2_rules(n=2000):
    print(f"[4] 第 2 版 20 張平面的規則（{n} 盤 × 8 手）")
    games = load_games(n, seed=3)
    rng = np.random.default_rng(3)
    bad, counts = 0, np.zeros(N_PLANES_V2)
    for mv, c in games:
        picks = pick_moves(len(mv), c, 8, rng)
        x = encode_v2(mv, c, picks)
        if x.shape != (8, N_PLANES_V2, 19, 19):
            raise SystemExit(f"形狀錯誤：{x.shape}")
        e = check_v2(x, mv, c, picks)
        if e and bad < 3:
            print("   例：", e)
        bad += bool(e)
        counts += (x.reshape(8, N_PLANES_V2, -1) > 0).any(2).sum(0)
    print("  每張平面「有東西」的比例（看看各種情況多常出現）：")
    for j in (3, 6, 16, 17, 18):
        print(f"    {j:>2} {PLANE_NAMES_V2[j]}：{counts[j] / (n * 8):.1%}")
    check(f"{n * 8:,} 手全部符合規則（違規 {bad} 盤）", bad == 0)


def test_speed(n=300):
    print("[5] 速度（單一行程；訓練時有 4 個工人）")
    games = load_games(n, seed=4)
    rng = np.random.default_rng(4)
    t0 = time.time()
    for mv, c in games:
        encode_v2(mv, c, pick_moves(len(mv), c, 8, rng))
    dt = time.time() - t0
    pos = n * 8 / dt
    print(f"  第 2 版：每秒 {pos:,.0f} 手（單一行程）；4 個工人約 {pos * 4:,.0f} 手")
    check("4 個工人每秒超過 4,000 手（訓練時 GPU 每秒約吃 2,200 手，不會等資料）", pos * 4 > 4000)


if __name__ == "__main__":
    test_liberty_cases()
    test_liberty_real()
    test_v1_unchanged()
    test_v2_rules()
    test_speed()
    print("\n第 2 版特徵全部通過。")
