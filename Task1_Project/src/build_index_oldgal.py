"""把原測試集的候選庫（pub_／priv_，各 400 人 × 100 盤、只有執黑）轉成和 data/moves.bin 相同的格式，
當作 sid 的額外訓練類別（train_sid.py --add-old-gallery）。

為什麼可以用：候選庫的 player_id 是官方公開給所有隊伍的資料，不是答案；這 800 人不在訓練集、
也和新增測試集（pub2_／priv2_）的候選人沒有重疊。只用候選庫，不用原測試集的題目棋（那需要拿我們的預測當標籤）。
最終報告要揭露：「sid 訓練加入原測試集候選庫 800 人 × 100 盤」。

輸入（只讀）：../Go_Dataset/task1_tests/player_identification_candidates_{public,private}.csv
輸出：
  data/oldgal/moves.bin   int16，一盤接一盤（格式同 build_index.py）
  data/oldgal/index.csv   欄位同 data/index.csv；row_id 從 0 起算（train_sid.py 會再加位移），rank 記為 "?"
  data/oldgal/cap.npy     sid 需要的 cap（build_cap.build，盤內手數編號）

用法（在 Task1_Project/ 底下）：python3 src/build_index_oldgal.py
"""
import array, csv, os, re, sys, collections
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "CNN_workspace", "sid"))
from sgf_utils import parse_sgf, PASS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS = os.path.join(ROOT, "..", "Go_Dataset", "task1_tests")
OUT = os.path.join(ROOT, "data", "oldgal")
HD_RE = re.compile(r"HD\[(\d+)\]")
csv.field_size_limit(10**8)


def main():
    os.makedirs(OUT, exist_ok=True)
    buf, rows, start, stats = array.array("h"), [], 0, collections.Counter()
    for part in ["public", "private"]:
        with open(os.path.join(TESTS, f"player_identification_candidates_{part}.csv"), newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                sgf = r["sgf_content"]
                pts, cols, info = parse_sgf(sgf)
                m = HD_RE.search(sgf, 0, 40)
                hd = int(m.group(1)) if m else -1
                n = len(pts)
                buf.extend(pts)
                rows.append((len(rows), r["player_id"], "?", r["game_id"], r["color"], start, n,
                             sum(1 for p in pts if p == PASS), int(info["has_setup"]),
                             int(info["alternating"]), info["size"], hd))
                start += n
                stats["games"] += 1
                stats["not_alternating"] += not info["alternating"]
                stats["first_not_B"] += info["first"] != "B"
                stats["size_not_19"] += info["size"] != 19
                stats["setup"] += info["has_setup"]
                stats[f"hd{hd}"] += 1
    with open(os.path.join(OUT, "moves.bin"), "wb") as f:
        buf.tofile(f)
    cols = ["row_id", "player_id", "rank", "game_id", "color", "start", "n_moves",
            "n_pass", "has_setup", "alternating", "size", "hd"]
    df = pd.DataFrame(rows, columns=cols)
    df.to_csv(os.path.join(OUT, "index.csv"), index=False)
    print(dict(stats), "players", df.player_id.nunique(), "moves", start,
          "n_moves median", df.n_moves.median())
    from build_cap import build
    build(os.path.join(OUT, "cap.npy"), data_dir=OUT)


if __name__ == "__main__":
    main()
