"""防洩漏檢查：OGS 的棋（data/ogs/）有沒有和比賽的棋重複。只讀，不寫任何資料檔。

比對對象：官方訓練集 100 萬盤（data/moves.bin，假考卷 t2 的棋都出自這裡）、原測試集候選庫（data/oldgal/），
以及 Go_Dataset/task1_tests/ 的 8 個 CSV（原／新增測試集 × Public／Private × 題目／候選人）。
比對方式：每盤的完整手順，以及只看前 60 手，各算 md5（同一盤棋就算來自不同平台，手順也會相同）。
用法（在 Task1_Project/ 底下）：python3 src/check_ogs_overlap.py [OGS 資料夾，預設 data/ogs]
"""
import glob, hashlib, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from sgf_utils import parse_sgf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS = os.path.join(os.path.dirname(ROOT), "Go_Dataset", "task1_tests")
K = 60


def h(a):
    return hashlib.md5(np.asarray(a, np.int16).tobytes()).digest()


def from_bin(d):
    mv = np.fromfile(os.path.join(d, "moves.bin"), dtype=np.int16)
    idx = pd.read_csv(os.path.join(d, "index.csv"), usecols=["start", "n_moves"])
    full, pre = set(), set()
    for s, n in zip(idx.start.to_numpy(), idx.n_moves.to_numpy()):
        g = mv[s:s + n]
        full.add(h(g)); pre.add(h(g[:K]))
    return full, pre, len(idx)


def from_csv(path):
    df = pd.read_csv(path)
    cols = [c for c in df.columns if c == "sgf_content" or c.startswith("sgf_")]
    full, pre, n = set(), set(), 0
    for c in cols:
        for sgf in df[c].dropna():
            pts = parse_sgf(sgf)[0]
            full.add(h(pts)); pre.add(h(pts[:K])); n += 1
    return full, pre, n


def main():
    of, op, on = from_bin(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "ogs"))
    print(f"OGS：{on:,} 筆 → 不同的棋 {len(of):,} 盤（同一盤的黑白兩方各算一筆）")
    targets = [("官方訓練集 data/", lambda: from_bin(os.path.join(ROOT, "data"))),
               ("原測試集候選庫 data/oldgal/", lambda: from_bin(os.path.join(ROOT, "data", "oldgal")))]
    targets += [(os.path.basename(p), (lambda p=p: from_csv(p)))
                for p in sorted(glob.glob(os.path.join(TESTS, "player_identification_*.csv")))]
    bad = 0
    for name, fn in targets:
        tf, tp, tn = fn()
        a, b = len(of & tf), len(op & tp)
        bad += a
        print(f"  {name:55s} {tn:>9,} 盤：完整手順相同 {a}、前 {K} 手相同 {b}")
    print("結論：", "沒有任何一盤完整重複 ✅" if bad == 0 else f"有 {bad} 盤完整重複 ❌（要先排除再訓練）")


if __name__ == "__main__":
    main()
