"""步驟 1：把 100 萬盤 SGF 轉成整數陣列，並建立索引表。

輸入：../Go_Dataset/training/train_*.csv（只讀；需為 v1.1，才有讓子資訊 HD）
輸出：
  data/moves.bin     所有棋步，int16，一盤接一盤串在一起
  data/index.csv     每盤一列：row_id, player_id, rank, game_id, color,
                     start（在 moves.bin 的起點）, n_moves, n_pass, has_setup, alternating, size,
                     hd（讓子數；HD[0] 沒讓子、HD[1] 讓先、HD[2]～[9] 讓 2～9 子）
  data/build_report.txt  異常檢查結果
讀取某盤棋：np.memmap('data/moves.bin', dtype=np.int16)[start:start+n_moves]

2026-11-08 更新：index.csv 多一欄 hd（從 v1.1 的 HD[n] 讀出）。
  其他欄位與 moves.bin 的內容和舊版完全相同；讀不到 HD（例如用 v1.0 資料）時 hd 記為 -1。
"""
import csv, os, re, sys, array, collections, time
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from sgf_utils import parse_sgf, PASS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_DIR = os.path.join(ROOT, "..", "Go_Dataset", "training")
RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]  # 由弱到強
HD_RE = re.compile(r"HD\[(\d+)\]")
csv.field_size_limit(10**8)


def main():
    out_bin = open(os.path.join(ROOT, "data", "moves.bin"), "wb")
    rows, start, stats = [], 0, collections.Counter()
    hd_count = collections.Counter()
    t0 = time.time()
    for rank in RANKS:
        path = os.path.join(TRAIN_DIR, f"train_{rank}.csv")
        buf = array.array("h")
        with open(path, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                sgf = r["sgf_content"]
                pts, cols, info = parse_sgf(sgf)
                m = HD_RE.search(sgf, 0, 40)               # HD 在 SGF 開頭，只搜前 40 個字元
                hd = int(m.group(1)) if m else -1
                hd_count[hd] += 1
                n = len(pts)
                n_pass = sum(1 for p in pts if p == PASS)
                buf.extend(pts)
                rows.append((len(rows), r["player_id"], r["rank"], r["game_id"], r["color"],
                             start, n, n_pass, int(info["has_setup"]),
                             int(info["alternating"]), info["size"], hd))
                start += n
                stats["games"] += 1
                stats["setup"] += info["has_setup"]
                stats["not_alternating"] += not info["alternating"]
                stats["first_not_B"] += info["first"] != "B"
                stats["size_not_19"] += info["size"] != 19
                stats["has_pass"] += n_pass > 0
                stats["rank_mismatch"] += r["rank"] != rank
                stats["hd_missing"] += hd < 0
        buf.tofile(out_bin)
        print(f"{rank}: done, {len(rows)} games, {time.time()-t0:.0f}s", flush=True)
    out_bin.close()
    cols = ["row_id", "player_id", "rank", "game_id", "color", "start", "n_moves",
            "n_pass", "has_setup", "alternating", "size", "hd"]
    df = pd.DataFrame(rows, columns=cols)
    df.to_csv(os.path.join(ROOT, "data", "index.csv"), index=False)
    lines = [f"{k}: {v}" for k, v in sorted(stats.items())]
    lines.append(f"total moves: {start}")
    lines.append(f"n_moves min/median/max: {df.n_moves.min()} / {df.n_moves.median()} / {df.n_moves.max()}")
    lines.append("hd distribution: " + ", ".join(f"{k}: {v}" for k, v in sorted(hd_count.items())))
    open(os.path.join(ROOT, "data", "build_report.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    if stats["hd_missing"]:
        print(f"注意：有 {stats['hd_missing']} 盤沒有 HD 資訊（hd = -1），請確認訓練集是 v1.1。")


if __name__ == "__main__":
    main()
