"""從 data/moves.bin + data/index.csv 算出 sid 需要的 cap 陣列（每一手那顆子在第幾手被提掉）。

為什麼需要：lucas 的輸入（sid_common.Renderer）要知道每張盤面上哪些子還在，
「第 i 手的子在第 t 手後還在」⇔ i < t ≤ cap[i]。moves.bin 本身就是 lucas 的 train_moves 格式
（int16、y*19+x、PASS = 361、一盤接一盤；lucas 的 preprocess.py check 驗證過兩者相同），只缺 cap。

輸出：int16 陣列，長度和 moves.bin 相同（221,894,008），cap 是「盤內」的手數編號。
只寫到 --out（預設 /tmp/aicup_cap.npy），不寫進 data/。
速度：Mac 單核約 3 分鐘；用 --workers 個行程平行算。

用法（在 Task1_Project/ 底下）：
  python3 src/CNN_workspace/sid/build_cap.py --out /tmp/aicup_cap.npy
train_sid.py 在 --cap 的檔案不存在時，會自己呼叫 build()。
"""
import argparse, os, sys, time
from multiprocessing import Pool

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(_HERE)))          # src/：common.py
from common import DATA
from sid_common import PASS, game_cap

_MV = None


def _init(path):
    global _MV
    _MV = np.memmap(path, dtype=np.int16, mode="r")


def _chunk(args):
    starts, ns = args
    out = []
    for s, n in zip(starts, ns):
        out.append(np.asarray(game_cap(_MV[s:s + n].tolist()), np.int16))
    return out


def build(out, workers=None, data_dir=DATA):
    t0 = time.time()
    mv_path = os.path.join(data_dir, "moves.bin")
    moves = np.memmap(mv_path, dtype=np.int16, mode="r")
    idx = pd.read_csv(os.path.join(data_dir, "index.csv"), usecols=["start", "n_moves", "alternating", "has_setup"])
    assert (idx.alternating == 1).all() and (idx.has_setup == 0).all(), "有不是黑先交替的棋，Renderer 的黑白判斷會錯"
    st, nm = idx.start.to_numpy(np.int64), idx.n_moves.to_numpy(np.int64)
    assert st[0] == 0 and (st[1:] == st[:-1] + nm[:-1]).all() and st[-1] + nm[-1] == len(moves), "index.csv 和 moves.bin 對不上"
    assert nm.max() <= 448, f"有超過 LMAX 的長棋：{nm.max()}"
    cap = np.empty(len(moves), np.int16)
    step = 5000
    jobs = [(st[i:i + step], nm[i:i + step]) for i in range(0, len(st), step)]
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    with Pool(workers, initializer=_init, initargs=(mv_path,)) as pool:
        for j, res in enumerate(pool.imap(_chunk, jobs)):
            for k, c in enumerate(res):
                g = j * step + k
                cap[st[g]:st[g] + nm[g]] = c
    check(moves, cap, st, nm)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    np.save(out, cap)
    print(f"[cap] {len(st):,} 盤、{len(cap):,} 手，{workers} 個行程，{time.time() - t0:.0f} 秒 → {out}", flush=True)
    return cap


def check(moves, cap, st, nm, n_check=2000, seed=0):
    """抽 n_check 盤：PASS 的 cap 等於自己；其他 i < cap[i] ≤ n，或 cap[i] == i（自殺）；
    再用另一份獨立的寫法重播，確認最後盤面的子數一致。"""
    rng = np.random.default_rng(seed)
    for g in rng.choice(len(st), size=min(n_check, len(st)), replace=False):
        s, n = st[g], nm[g]
        m = np.asarray(moves[s:s + n]); c = cap[s:s + n].astype(np.int64); i = np.arange(n)
        assert (c[m == PASS] == i[m == PASS]).all(), f"第 {g} 盤：PASS 的 cap 不是自己"
        ok = (c == i) | ((c > i) & (c <= n))
        assert ok.all(), f"第 {g} 盤：cap 超出範圍"
        alive = int(((c == n) & (m != PASS)).sum())
        assert alive == _count_final(m), f"第 {g} 盤：最後盤面的子數不一致"
    print(f"[cap] 自我檢查通過（抽 {min(n_check, len(st))} 盤）", flush=True)


def _count_final(m):
    """獨立的簡單重播（每手後檢查四鄰對手的棋串是否無氣），回傳最後盤面上的子數。"""
    board = {}
    def group(p):
        col, seen, stack, libs = board[p], {p}, [p], False
        while stack:
            q = stack.pop(); y, x = divmod(q, 19)
            for r, okk in ((q - 19, y > 0), (q + 19, y < 18), (q - 1, x > 0), (q + 1, x < 18)):
                if not okk:
                    continue
                if r not in board:
                    libs = True
                elif board[r] == col and r not in seen:
                    seen.add(r); stack.append(r)
        return seen, libs
    for i, p in enumerate(m.tolist()):
        if p == PASS:
            continue
        board[p] = i % 2
        y, x = divmod(p, 19); took = False
        for r, okk in ((p - 19, y > 0), (p + 19, y < 18), (p - 1, x > 0), (p + 1, x < 18)):
            if okk and r in board and board[r] != i % 2:
                g, libs = group(r)
                if not libs:
                    for q in g:
                        del board[q]
                    took = True
        if not took:
            g, libs = group(p)
            if not libs:
                for q in g:
                    del board[q]
    return len(board)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/aicup_cap.npy")
    ap.add_argument("--workers", type=int, default=0)
    a = ap.parse_args()
    build(a.out, a.workers or None)
