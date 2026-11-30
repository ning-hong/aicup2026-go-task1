"""t2 假考卷 vs 官方新增測試集：基本統計對照（唯讀，不訓練、不產生上傳檔）。

為什麼要做：假考卷（val/t2_seed*）是我們唯一能算分數的尺。如果它的組成和官方
新增測試集（pub2_／priv2_）在「讓子、執色、棋局長度、題目盤數」這些地方就對不上，
那假考卷上的進步本來就不該全數反映到官方 —— 這份程式就是把兩邊逐項量出來。

每一項都附標準誤。棋是「一位候選人 10 盤」「一題幾盤」綁在一起出現的，
同一人的 10 盤不獨立，所以標準誤用**依擁有者分群的 bootstrap**
（重抽候選人／重抽題目，不是重抽單盤棋），中位數也一樣用 bootstrap。
差距用 2 × 兩邊標準誤的平方和開根號當門檻，超過就標 *。

HD 的來源：
  官方   SGF 裡有 HD[n]，直接 regex 讀。
  假考卷 make_val_exam_t2.py 用 moves_to_sgf() 寫檔，HD 被丟掉了 → 回查 data/index.csv。
         候選棋的 game_id 是 "vg{row_id}" 可直接對；題目的棋沒有 game_id，
         用「(手數, 前 6 手)」當鑰匙回查該玩家的棋（先在候選棋上驗證這把鑰匙對得準）。

結果（11/19）：題目結構全部對得上，但「最後一手是本人」「棋局長度」「HD1 比例」三項對不上，
而且訓練資料和原測試集一致、只有新增測試集偏掉。細節在 _notes_ning/2026-11-19.md。

用法（在 Task1_Project/ 底下、已啟用 .venv）：
  python3 src/CNN_workspace/experiments/exam_stats.py
  python3 src/CNN_workspace/experiments/exam_stats.py --boot 2000 --json /tmp/exam_stats.json
"""
import argparse, csv, json, os, re, sys
import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_CNN = os.path.dirname(_HERE)
sys.path.insert(0, os.path.dirname(_CNN)); sys.path.insert(0, _CNN)
from common import ROOT, DATA, load_moves, load_index

csv.field_size_limit(10**8)
TESTS = os.path.join(ROOT, "..", "Go_Dataset", "task1_tests")
MOVE_RE = re.compile(r";([BW])\[([a-t]{0,2})\]")
HD_RE = re.compile(r"HD\[(\d+)\]")
LETTERS = "abcdefghijklmnopqrs"
_L2I = {c: i for i, c in enumerate(LETTERS)}
T2 = ["t2_seed0", "t2_seed1", "t2_seed2"]
OFFICIAL = {"official_public2": ("candidates2_public", "test2_public"),
            "official_private2": ("candidates2_private", "test2_private")}


def pts_of(sgf, k=6):
    """回傳 (手數, 第一手顏色, 是否黑白交替, 前 k 手的點位)。只掃一次字串。"""
    pairs = MOVE_RE.findall(sgf)
    cols = [c for c, _ in pairs]
    alt = all(cols[i] != cols[i + 1] for i in range(len(cols) - 1))
    first6 = []
    for _, s in pairs[:k]:
        first6.append(361 if s in ("", "tt") else _L2I[s[1]] * 19 + _L2I[s[0]])
    return len(pairs), (cols[0] if cols else None), alt, tuple(first6)


class Games:
    """一份考卷的一邊（候選棋或題目棋）：每盤一列。"""
    def __init__(self):
        self.owner, self.n_moves, self.color, self.hd = [], [], [], []
        self.first_b = 0; self.alt = 0; self.n = 0

    def add(self, owner, sgf, color, hd):
        n, first, alt, f6 = pts_of(sgf)
        self.owner.append(owner); self.n_moves.append(n)
        self.color.append(color); self.hd.append(hd)
        self.first_b += (first == "B"); self.alt += alt; self.n += 1
        return n, f6

    def arrays(self):
        return (np.array(self.owner), np.array(self.n_moves), np.array(self.color),
                np.array(self.hd, dtype=float))


def read_official(name):
    cf, tf = OFFICIAL[name]
    gal, qs, sizes = Games(), Games(), []
    for r in csv.DictReader(open(os.path.join(TESTS, f"player_identification_{cf}.csv"),
                                 newline="", encoding="utf-8")):
        m = HD_RE.search(r["sgf_content"], 0, 40)
        gal.add(r["player_id"], r["sgf_content"], r["color"], int(m.group(1)) if m else -1)
    for r in csv.DictReader(open(os.path.join(TESTS, f"player_identification_{tf}.csv"),
                                 newline="", encoding="utf-8")):
        k = int(r["num_games"]); sizes.append(k)
        for i in range(1, k + 1):
            s = r[f"sgf_{i}"]
            m = HD_RE.search(s, 0, 40)
            qs.add(r["question_id"], s, r.get(f"color_{i}") or "B", int(m.group(1)) if m else -1)
    return gal, qs, np.array(sizes), {}


def read_t2(name, idx, moves):
    """假考卷：HD 回查 index.csv。回報鑰匙對得準不準。"""
    d = os.path.join(ROOT, "val", name)
    ans = {r["question_id"]: r["player_id"]
           for r in csv.DictReader(open(os.path.join(d, "answers.csv"), newline="", encoding="utf-8"))}
    gal_rows = list(csv.DictReader(open(os.path.join(d, "gallery.csv"), newline="", encoding="utf-8")))
    cands = sorted({r["player_id"] for r in gal_rows})

    sub = idx[idx.player_id.isin(cands)]
    hd_by_row = dict(zip(sub.row_id.values, sub.hd.values))
    key2hd = {}                                              # (玩家, 手數, 前 6 手) -> hd（有衝突就記 None）
    for p, n, st, hd in zip(sub.player_id.values, sub.n_moves.values, sub.start.values, sub.hd.values):
        k = (p, int(n), tuple(int(x) for x in moves[st:st + 6]))
        key2hd[k] = hd if k not in key2hd or key2hd[k] == hd else None

    gal = Games()
    chk = {"gal_key_hit": 0, "gal_key_agree": 0, "q_key_hit": 0}
    for r in gal_rows:
        row_id = int(r["game_id"][2:])                        # "vg12345"
        hd = hd_by_row[row_id]
        n, f6 = gal.add(r["player_id"], r["sgf_content"], r["color"], hd)
        k = (r["player_id"], n, f6)                           # 用同一把鑰匙驗證
        if k in key2hd and key2hd[k] is not None:
            chk["gal_key_hit"] += 1
            chk["gal_key_agree"] += int(key2hd[k] == hd)

    qsg, sizes = Games(), []
    for r in csv.DictReader(open(os.path.join(d, "questions.csv"), newline="", encoding="utf-8")):
        k = int(r["num_games"]); sizes.append(k)
        p = ans[r["question_id"]]
        for i in range(1, k + 1):
            s = r[f"sgf_{i}"]
            n, _, _, f6 = pts_of(s)
            hd = key2hd.get((p, n, f6))
            chk["q_key_hit"] += hd is not None
            qsg.add(r["question_id"], s, r.get(f"color_{i}") or "B",
                    hd if hd is not None else np.nan)
    chk["gal_n"], chk["q_n"] = gal.n, qsg.n
    return gal, qsg, np.array(sizes), chk


# ---- 統計量（都吃「每盤一列」的陣列，回傳一個數字）----
def metrics(owner, n_moves, color, hd):
    own_last = (n_moves % 2 == 1) == (color == "B")           # 黑先交替：手數奇數 → 最後一手是黑
    return {
        "HD1 比例": np.nanmean(hd == 1),
        "本人執黑比例": np.mean(color == "B"),
        "棋局長度中位數": np.median(n_moves),
        "棋局長度平均": np.mean(n_moves),
        "長度 p10": np.percentile(n_moves, 10),
        "長度 p25": np.percentile(n_moves, 25),
        "長度 p75": np.percentile(n_moves, 75),
        "長度 p90": np.percentile(n_moves, 90),
        "最後一手是本人比例": np.mean(own_last),
    }


def boot(owner, n_moves, color, hd, n_boot, rng):
    """依擁有者分群重抽（同一人／同一題的棋整組抽），回傳每個統計量的標準誤。"""
    uo, inv = np.unique(owner, return_inverse=True)
    groups = [np.where(inv == i)[0] for i in range(len(uo))]
    keys = list(metrics(owner, n_moves, color, hd))
    acc = {k: [] for k in keys}
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        sel = np.concatenate([groups[i] for i in pick])
        m = metrics(owner[sel], n_moves[sel], color[sel], hd[sel])
        for k in keys:
            acc[k].append(m[k])
    return {k: float(np.std(v, ddof=1)) for k, v in acc.items()}


def cand_mix(owner, color):
    """候選人層級：每人 10 盤裡執黑幾盤 → 分布、黑白都有的比例。"""
    df = pd.DataFrame({"p": owner, "b": (color == "B").astype(int)})
    g = df.groupby("p").b.agg(["sum", "size"])
    return g["sum"].values, g["size"].values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    print("讀 index.csv / moves.bin（假考卷的 HD 要回查）…", flush=True)
    idx = load_index()[["row_id", "player_id", "color", "start", "n_moves", "hd"]]
    moves = load_moves()

    out = {}
    for name in T2 + list(OFFICIAL):
        gal, qs, sizes, chk = (read_t2(name, idx, moves) if name in T2 else read_official(name))
        rec = {"chk": chk, "n_cand_games": gal.n, "n_q_games": qs.n,
               "n_cands": len(set(gal.owner)), "n_qs": len(set(qs.owner)),
               "first_B_all": gal.first_b == gal.n and qs.first_b == qs.n,
               "alternating_all": gal.alt == gal.n and qs.alt == qs.n,
               "題目盤數分布": {int(k): int(v) for k, v in zip(*np.unique(sizes, return_counts=True))}}
        for side, G in (("cand", gal), ("q", qs)):
            o, n, c, h = G.arrays()
            rec[side] = {"m": {k: float(v) for k, v in metrics(o, n, c, h).items()},
                         "se": boot(o, n, c, h, a.boot, rng)}
            rec[side]["m"]["HD 全部 <=1"] = float(np.nanmax(h) <= 1)
        nb, sz = cand_mix(np.array(gal.owner), np.array(gal.color))
        rec["候選人每人盤數"] = {int(k): int(v) for k, v in zip(*np.unique(sz, return_counts=True))}
        rec["候選人執黑盤數分布"] = {int(k): int(v) for k, v in zip(*np.unique(nb, return_counts=True))}
        rec["候選人黑白都有比例"] = float(np.mean((nb > 0) & (nb < sz)))
        rec["候選人黑白都有 se"] = float(np.sqrt(rec["候選人黑白都有比例"] *
                                                 (1 - rec["候選人黑白都有比例"]) / len(nb)))
        out[name] = rec
        print(f"  {name}：候選 {rec['n_cands']} 人 / {gal.n} 盤、題目 {rec['n_qs']} 題 / {qs.n} 盤"
              f"{'（HD 回查：' + str(chk) + '）' if chk else ''}", flush=True)

    # ---- 列印對照表 ----
    keys = list(out["t2_seed0"]["cand"]["m"])
    for side, label in (("cand", "候選人的棋"), ("q", "題目的棋")):
        print(f"\n===== {label} =====")
        cols = T2 + list(OFFICIAL)
        print(f"{'項目':<22}" + "".join(f"{c.replace('official_',''):>20}" for c in cols))
        for k in keys:
            line = f"{k:<22}"
            for c in cols:
                m = out[c][side]["m"][k]
                se = out[c][side]["se"].get(k)
                line += (f"{m:>12.4f}±{se:<7.4f}" if se is not None else f"{m:>20.4f}")
            print(line)
        print(f"\n--- 差距（t2 − 官方），* = 超過 2 個標準誤 ---")
        for k in keys:
            if out["t2_seed0"][side]["se"].get(k) is None:
                continue
            parts = []
            for t in T2:
                for o in OFFICIAL:
                    d = out[t][side]["m"][k] - out[o][side]["m"][k]
                    s = np.hypot(out[t][side]["se"][k], out[o][side]["se"][k])
                    parts.append(f"{t[-5:]}-{o.replace('official_','')}: {d:+.4f}"
                                 f"({d / s:+.1f}σ){'*' if abs(d) > 2 * s else ' '}")
            print(f"  {k:<22}" + "  ".join(parts))

    print("\n===== 題目盤數分布 =====")
    for c in T2 + list(OFFICIAL):
        print(f"  {c:<20}{out[c]['題目盤數分布']}")
    print("\n===== 候選人黑白混合 =====")
    for c in T2 + list(OFFICIAL):
        print(f"  {c:<20}每人盤數 {out[c]['候選人每人盤數']}、黑白都有 "
              f"{out[c]['候選人黑白都有比例']:.4f}±{out[c]['候選人黑白都有 se']:.4f}")
        print(f"  {'':<20}執黑盤數分布 {out[c]['候選人執黑盤數分布']}")
    print("\n===== 格式檢查 =====")
    for c in T2 + list(OFFICIAL):
        print(f"  {c:<20}全部黑先 {out[c]['first_B_all']}、全部交替 {out[c]['alternating_all']}、"
              f"HD 全 <=1 候選 {out[c]['cand']['m']['HD 全部 <=1']:.0f} 題目 {out[c]['q']['m']['HD 全部 <=1']:.0f}")
    if a.json:
        json.dump(out, open(a.json, "w"), ensure_ascii=False, indent=1)
        print(f"\n已寫出 {a.json}")


if __name__ == "__main__":
    main()
