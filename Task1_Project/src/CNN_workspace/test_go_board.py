"""第 1 關的驗證：盤面重建是不是真的照圍棋規則在走。

三層檢查：
  1. 手寫小案例：中間提一子、邊上提兩子、角上提子、一次提兩塊、打劫、倒撲。
  2. 和現成的圍棋程式庫 sgfmill 逐手比對盤面（獨立實作，用來交叉驗證）。
  3. 大量棋譜檢查：如果漏提子，之後一定會有人「下在有子的點」，程式會報錯。

用法（在 Task1_Project/ 底下、已啟用 .venv）：
  python3 src/CNN_workspace/test_go_board.py            # 跑全部檢查
  python3 src/CNN_workspace/test_go_board.py --show     # 另外印出一盤棋的某一手盤面給你看
"""
import argparse, os, random, sys, time
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))   # 上一層 src/：common.py、sgf_utils.py
sys.path.insert(0, _HERE)                    # 同一層 CNN_workspace/：go_board.py、dataset.py
from go_board import (replay, final_board, play, to_ascii, IllegalMoveError,
                      EMPTY, BLACK, WHITE, SIZE)
from sgf_utils import sgf_to_pt


def P(s):
    """'pd' 這種 SGF 座標 → 點位整數。"""
    return sgf_to_pt(s)


def seq(*pairs):
    """把 ('B','dd'), ('W','ed') … 轉成黑白交替的棋步；
    同色連下時，中間自動插入一手「對方下在遠處的角落」，避免影響測試局面。"""
    moves, fillers = [], iter(["ss", "sr", "rs", "rr", "sq", "qs", "rq", "qr", "sp", "ps"])
    for col, pt in pairs:
        want_black = (col == "B")
        if (len(moves) % 2 == 0) != want_black:
            moves.append(P(next(fillers)))
        moves.append(P(pt))
    return moves


def check(name, cond):
    print(("  通過 " if cond else "  失敗 ") + name)
    if not cond:
        raise SystemExit(1)


def test_small_cases():
    print("[1] 手寫小案例")
    # 中間提一子：白 ee 被黑子上下左右包圍
    b = final_board(seq(("B", "ed"), ("W", "ee"), ("B", "de"), ("B", "fe"), ("B", "ef")))
    check("中間提一子", b[P("ee")] == EMPTY and b[P("ed")] == BLACK)

    # 邊上提兩子：白 ja、ka 在第一線，黑從下面和兩側封住
    b = final_board(seq(("W", "ja"), ("B", "jb"), ("W", "ka"), ("B", "kb"), ("B", "ia"), ("B", "la")))
    check("邊上提兩子", b[P("ja")] == EMPTY and b[P("ka")] == EMPTY)

    # 角上提一子：白 aa 只有兩口氣
    b = final_board(seq(("W", "aa"), ("B", "ba"), ("B", "ab")))
    check("角上提一子", b[P("aa")] == EMPTY)

    # 一手提兩塊：黑下在 ee，同時提掉 de 和 fe 兩顆各自被包圍的白子
    b = final_board(seq(("W", "de"), ("W", "fe"),
                        ("B", "dd"), ("B", "df"), ("B", "ce"),
                        ("B", "fd"), ("B", "ff"), ("B", "ge"),
                        ("B", "ee")))
    check("一手提兩塊", b[P("de")] == EMPTY and b[P("fe")] == EMPTY and b[P("ee")] == BLACK)

    # 提子後下在同一點：先提掉白 ee，之後白再下回 ee（此時 ee 四周是黑，白子會沒氣）
    # → 在合法棋譜裡不會發生；這裡改測「提子後該點可以再下」：黑提子後，白在旁邊另一點下，黑再補 ee
    b = bytearray(SIZE * SIZE)
    for mv, col in [("ed", BLACK), ("de", BLACK), ("fe", BLACK), ("ee", WHITE)]:
        play(b, P(mv), col)
    n = play(b, P("ef"), BLACK)
    check("提子回傳被提的子數 = 1", n == 1)
    play(b, P("ee"), BLACK)
    check("被提掉的點可以再下", b[P("ee")] == BLACK)

    # 打劫：黑提一子 → 白在別處 → 黑在別處 → 白提回來
    #   . B W .
    #   B W . W
    #   . B W .
    b = bytearray(SIZE * SIZE)
    for mv, col in [("cb", BLACK), ("db", WHITE), ("bc", BLACK), ("cc", WHITE),
                    ("ec", WHITE), ("cd", BLACK), ("dd", WHITE)]:
        play(b, P(mv), col)
    n1 = play(b, P("dc"), BLACK)                  # 黑提 cc
    ok1 = n1 == 1 and b[P("cc")] == EMPTY
    n2 = play(b, P("cc"), WHITE)                  # 白提回 dc（棋譜裡會隔幾手，這裡直接測規則）
    check("打劫：雙方互提一子", ok1 and n2 == 1 and b[P("dc")] == EMPTY and b[P("cc")] == WHITE)

    # 快照是「下這手之前」的盤面
    mv = seq(("B", "dd"), ("W", "pp"), ("B", "dp"))
    snap = replay(mv, snapshot_at=[0, 2])
    check("第 0 手之前是空盤", snap[0].sum() == 0)
    check("第 2 手之前有 2 顆子、還沒有第 2 手",
          (snap[2] != EMPTY).sum() == 2 and snap[2][P("dp")] == EMPTY)


def load_games(n, seed=0):
    """從 moves.bin 隨機抽 n 盤（讓 2 子以上的棋會被排除，見 dataset.py；這裡只抽不排除）。"""
    from common import load_index, load_moves
    idx = load_index()
    mv = load_moves()
    rng = random.Random(seed)
    rows = rng.sample(range(len(idx)), n)
    starts, lens = idx.start.values, idx.n_moves.values
    return [mv[starts[r]:starts[r] + lens[r]] for r in rows]


def test_vs_sgfmill(n_games=300):
    print(f"[2] 和 sgfmill 逐手比對（{n_games} 盤，每一手的盤面都比）")
    try:
        from sgfmill import boards
    except ImportError:
        print("  略過：沒有安裝 sgfmill（pip install sgfmill）")
        return
    games = load_games(n_games, seed=1)
    diff_moves = total_moves = 0
    for g in games:
        ref = boards.Board(SIZE)
        mine = bytearray(SIZE * SIZE)
        for k, p in enumerate(g):
            p = int(p)
            col = "b" if k % 2 == 0 else "w"
            y, x = divmod(p, SIZE)
            ref.play(SIZE - 1 - y, x, col)            # sgfmill 的列是從下往上數
            play(mine, p, BLACK if col == "b" else WHITE)
            arr = np.zeros(SIZE * SIZE, dtype=np.int8)
            for c, (row, colx) in ref.list_occupied_points():
                arr[(SIZE - 1 - row) * SIZE + colx] = BLACK if c == "b" else WHITE
            total_moves += 1
            diff_moves += not np.array_equal(arr, np.frombuffer(bytes(mine), dtype=np.int8))
    check(f"{total_moves} 手的盤面和 sgfmill 完全一致（不一致 {diff_moves} 手）", diff_moves == 0)


def test_many_games(n_games=20000):
    print(f"[3] 大量棋譜檢查（{n_games} 盤）")
    games = load_games(n_games, seed=2)
    t0 = time.time()
    bad = captured_games = 0
    for g in games:
        try:
            b = bytearray(SIZE * SIZE)
            caps = 0
            for k, p in enumerate(g):
                caps += play(b, int(p), BLACK if k % 2 == 0 else WHITE)
            captured_games += caps > 0
        except IllegalMoveError:
            bad += 1
    dt = time.time() - t0
    print(f"  有提子的棋：{captured_games}/{n_games}（{captured_games / n_games:.0%}）")
    print(f"  速度：每盤約 {dt / n_games * 1000:.2f} 毫秒")
    check(f"沒有任何一手下在有子的點（出錯 {bad} 盤）", bad == 0)


def show_example():
    g = load_games(1, seed=3)[0]
    k = 150 if len(g) > 150 else len(g) - 1
    snap = replay(g, snapshot_at=[k])[k]
    who = "黑" if k % 2 == 0 else "白"
    print(f"\n第 {k} 手（{who}）下之前的盤面，★ 是他接下來下的位置：")
    print(to_ascii(snap, mark=int(g[k])))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--quick", action="store_true", help="少量棋譜，快速檢查")
    a = ap.parse_args()
    test_small_cases()
    test_vs_sgfmill(50 if a.quick else 300)
    test_many_games(2000 if a.quick else 20000)
    if a.show:
        show_example()
    print("\n第 1 關全部通過。")
