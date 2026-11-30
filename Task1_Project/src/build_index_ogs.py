"""把 OGS（online-go.com）的公開棋譜轉成和 data/moves.bin 相同的格式，當作 sid 的額外訓練類別（外部資料）。

來源：https://archive.org/details/ogs2021 的 sgfs-by-date.tar.gz（2,700 萬盤，2005-11 ～ 2021-08）。
授權：readme 寫「distributed with permission of OGS」；整理者 za3k 放進公有領域；OGS 代表 anoek 說研究可用
（https://forums.online-go.com/t/can-we-get-an-sgf-database-dump/38837）。最終報告必須揭露來源與貢獻。

做法：串流讀 tar.gz（不解壓，硬碟放不下 ~90 GB 的 2,700 萬個小檔），每盤 SGF 篩選後拆成兩筆
（黑方的一筆、白方的一筆，各自標上自己的帳號；比賽資料也是「一筆 = 某位玩家的一盤棋」）。
原本的 data/moves.bin、data/index.csv **完全不會被打開**。

篩選（每盤）：SZ[19]；HA ≤ 1、沒有 AB/AW/AE 擺子；不是通信棋（GC 含 correspondence）；RE 有結果（不是 Void／?）；
  50 ～ 448 手（LMAX）；黑先、黑白交替；重下一遍是合法的（OGS 有少數棋譜會下在有子的點上）。
篩選（每一筆，也就是每一方）：帳號不像 bot；本人棋力 ≥ --min-rank（預設 5k；SGF 的棋力是被抓取時的，可能不準）。
篩選（每人）：保留 ≥ --min-games 筆的玩家；每人最多 --cap-games 筆（依時間順序取最早的）。

輸出（data/ogs/）：
  moves.bin   int16，一盤接一盤（同 build_index.py）
  index.csv   欄位同 data/index.csv；player_id = "ogs:" + 帳號、rank = 本人的 OGS 棋力字串、game_id = OGS 的對局編號
  cap.npy     sid 需要的 cap（build_cap.build）
  report.txt  篩選統計

用法（在 Task1_Project/ 底下）：
  python3 src/build_index_ogs.py --tar data/ogs/sgfs-by-date.tar.gz            # 全部（約 1 小時）
  python3 src/build_index_ogs.py --tar <部分檔> --limit 200000 --out /tmp/ogs_test   # 小測試
"""
import argparse, array, collections, os, re, sys, tarfile, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "CNN_workspace", "sid"))
from sgf_utils import parse_sgf, PASS
from sid_common import game_cap, IllegalMove

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LMAX = 448
PROP = {k: re.compile(k + r"\[([^\]]*)\]") for k in ("PB", "PW", "BR", "WR", "SZ", "HA", "GC", "RE")}
SETUP_RE = re.compile(r"\b(AB|AW|AE)\[")
BOT_RE = re.compile(r"bot|gnugo|gnu_go|fuego|spectral|katago|leela|kugutsu|darkgo|elotest|amybot|ellington|pachi|"
                    r"\bzen|crazystone|golaxy|alphago|sai_|minigo|phoenixgo|elf_|^ai[-_]", re.I)
RANK_RE = re.compile(r"^\s*(\d+)\s*([kdp])", re.I)


def rank_value(s):
    """OGS 棋力字串 → 數值（越大越強）：30k = 0、1k = 29、1d = 30、9d = 38、職業 p 視為 39+。看不懂回傳 None。"""
    m = RANK_RE.match(s or "")
    if not m:
        return None
    n, t = int(m.group(1)), m.group(2).lower()
    return 30 - n if t == "k" else (29 + n if t == "d" else 38 + n)


def prop(sgf, k):
    m = PROP[k].search(sgf, 0, 2000)          # 標頭都在開頭
    return m.group(1) if m else ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tar", required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "ogs"))
    ap.add_argument("--min-rank", default="5k", help="本人棋力下限（OGS 字串，例如 5k、1d）")
    ap.add_argument("--min-games", type=int, default=20)
    ap.add_argument("--cap-games", type=int, default=500)
    ap.add_argument("--limit", type=int, default=0, help="只讀前幾個 tar 成員（測試用）")
    ap.add_argument("--keep-correspondence", action="store_true", help="不排除通信棋（只給測試用：2005～2008 全是通信棋）")
    ap.add_argument("--allow-truncated", action="store_true", help="tar 檔還沒下載完也照讀，讀到尾端就停（只給測試用）")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    min_rank = rank_value(a.min_rank)
    t0 = time.time()

    # ---- 第一遍：串流讀 tar，通過「每盤」篩選的棋寫進暫存 moves，記下每一方的候選筆
    tmp_path = os.path.join(a.out, "moves_all.tmp")
    tmp = open(tmp_path, "wb")
    C = collections.Counter()
    rows = []                                   # (player, rank_str, game_id, colour, start, n, hd)
    start = 0
    with tarfile.open(a.tar, "r|gz") as tf:
        for i, m in enumerate(tf):
            tf.members = []                     # 串流模式下 tarfile 會把每個讀過的檔案資訊留在 members：2,700 萬個會吃掉幾十 GB，清掉
            if a.limit and i >= a.limit:
                break
            if not m.isfile() or not m.name.endswith(".sgf"):
                continue
            C["sgf"] += 1
            if C["sgf"] % 1_000_000 == 0:
                print(f"  {C['sgf']:,} 盤、{len(rows):,} 筆候選、{time.time() - t0:.0f} 秒", flush=True)
            try:
                raw = tf.extractfile(m).read()
            except tarfile.ReadError:
                if not a.allow_truncated:
                    raise
                print("  （檔案還沒下載完，讀到這裡為止）", flush=True)
                break
            if b"SZ[19]" not in raw[:2000]:
                C["not19"] += 1; continue
            sgf = raw.decode("utf-8", "replace")
            if "correspondence" in prop(sgf, "GC") and not a.keep_correspondence:
                C["correspondence"] += 1; continue
            ha = prop(sgf, "HA")
            hd = int(ha) if ha.isdigit() else 0
            if hd >= 2 or SETUP_RE.search(sgf):
                C["handicap_or_setup"] += 1; continue
            re_ = prop(sgf, "RE")
            if not re_ or re_[0] not in "BW":
                C["no_result"] += 1; continue
            pts, cols, info = parse_sgf(sgf)
            n = len(pts)
            if n < 50 or n > LMAX:
                C["length"] += 1; continue
            if not info["alternating"] or info["first"] != "B":
                C["not_alternating"] += 1; continue
            try:
                game_cap(pts)                       # 和 build_cap 同一套規則重下一遍；OGS 有少數不合法的棋譜
            except IllegalMove:
                C["illegal"] += 1; continue
            C["game_ok"] += 1
            game_id = m.name.rsplit("/", 1)[-1].split("-", 1)[0]
            wrote = False
            for colour, pk, rk in (("B", "PB", "BR"), ("W", "PW", "WR")):
                name, rstr = prop(sgf, pk), prop(sgf, rk)
                if not name or BOT_RE.search(name):
                    C["side_bot_or_noname"] += 1; continue
                rv = rank_value(rstr)
                if rv is None or rv < min_rank:
                    C["side_weak_or_norank"] += 1; continue
                if not wrote:
                    array.array("h", pts).tofile(tmp)
                    s0 = start; start += n; wrote = True
                rows.append(("ogs:" + name, rstr, game_id, colour, s0, n, min(hd, 1)))
                C["side_ok"] += 1
    tmp.close()
    print(f"第一遍完成：{C['sgf']:,} 盤 → {C['game_ok']:,} 盤通過、{len(rows):,} 筆候選（{time.time() - t0:.0f} 秒）", flush=True)

    # ---- 第二遍：每人篩選（≥ min-games、最多 cap-games 筆），重寫成連續的 moves.bin
    df = pd.DataFrame(rows, columns=["player_id", "rank", "game_id", "color", "src_start", "n_moves", "hd"])
    del rows
    df["order"] = np.arange(len(df))
    df = df.sort_values(["player_id", "order"])
    df = df[df.groupby("player_id").cumcount() < a.cap_games]
    cnt = df.groupby("player_id")["order"].transform("size")
    df = df[cnt >= a.min_games].sort_values("order").reset_index(drop=True)
    src = np.memmap(tmp_path, dtype=np.int16, mode="r")
    out = open(os.path.join(a.out, "moves.bin"), "wb")
    starts, s = [], 0
    for st, n in zip(df["src_start"].to_numpy(), df["n_moves"].to_numpy()):
        src[st:st + n].tofile(out)
        starts.append(s); s += n
    out.close()
    del src
    os.remove(tmp_path)
    df["start"] = starts
    df["row_id"] = np.arange(len(df))
    mv = np.fromfile(os.path.join(a.out, "moves.bin"), dtype=np.int16)
    df["n_pass"] = [int((mv[st:st + n] == PASS).sum()) for st, n in zip(df["start"], df["n_moves"])]
    del mv
    df["has_setup"], df["alternating"], df["size"] = 0, 1, 19
    cols = ["row_id", "player_id", "rank", "game_id", "color", "start", "n_moves", "n_pass", "has_setup", "alternating", "size", "hd"]
    df[cols].to_csv(os.path.join(a.out, "index.csv"), index=False)

    g = df.groupby("player_id").size()
    rv = df["rank"].map(rank_value)
    lines = [f"{k}: {v:,}" for k, v in sorted(C.items())]
    lines += [f"final rows: {len(df):,}", f"final players: {len(g):,}",
              f"rows/player p10/p50/p90/max: {np.percentile(g, [10, 50, 90]).round().tolist()} / {g.max()}",
              f"moves: {s:,}",
              "rank of rows: " + ", ".join(f"{lab} {((rv >= lo) & (rv < hi)).mean():.3f}" for lab, lo, hi in
                                           [("5k-1k", 25, 30), ("1d-3d", 30, 33), ("4d-6d", 33, 36), ("7d+", 36, 99)]),
              f"seconds: {time.time() - t0:.0f}"]
    open(os.path.join(a.out, "report.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    from build_cap import build
    build(os.path.join(a.out, "cap.npy"), data_dir=a.out)


if __name__ == "__main__":
    main()
