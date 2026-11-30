"""做一份模仿「新增測試集」（pub2_／priv2_）的假考卷：val/t2_seed0/。

官方新增測試集的樣子（README_player_identification_v2.md）：
  - 候選人 600 位，每人 10 盤，黑白都有（color 欄寫這位玩家執黑或執白）
  - 題目 400 題，每題 1、2、3、5 盤各 100 題，黑白都有
  - 同一位玩家可能對應好幾題，也有候選人不對應任何題目 → 不是一人一題
  - 只有 HD[0]、HD[1]（沒有讓 2 子以上的棋）

這份假考卷照同樣規則出題，而且只用 CNN 訓練時「沒看過」的玩家：
  - seed0 的 400 位驗證玩家（訓練時刻意排除）
  - 可用棋不到 20 盤、所以沒被拿去訓練的玩家（至少 15 盤的才用）
題目的出題者從 600 位候選人裡隨機抽（可以重複抽到同一人），所以會自然出現
「一人多題」和「沒有題目的候選人」。

用法（在 Task1_Project/ 底下、已啟用 .venv）：
  python3 src/CNN_workspace/make_val_exam_t2.py
"""
import argparse, csv, os, sys
import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))   # 上一層 src/：common.py
sys.path.insert(0, _HERE)
from common import ROOT, DATA, load_moves, moves_to_sgf

N_CAND, N_GAL, N_Q = 600, 10, 400
Q_SIZES = [1, 2, 3, 5]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="t2_seed0")
    ap.add_argument("--n-cand", type=int, default=N_CAND, help="候選人數（官方 600）")
    ap.add_argument("--n-q", type=int, default=N_Q, help="題數（官方 400，要是 4 的倍數）")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = os.path.join(ROOT, "val", a.name)
    os.makedirs(out, exist_ok=True)

    idx = pd.read_csv(os.path.join(DATA, "index.csv"),
                      usecols=["row_id", "player_id", "color", "start", "n_moves", "hd"])
    idx = idx[idx.hd <= 1]                                   # 官方新增測試集只有 HD 0、1
    val = sorted(set(open(os.path.join(ROOT, "val", "seed0", "val_players.txt")).read().split()))
    cnt = idx.groupby("player_id").size()
    need = N_GAL + 5                                         # 至少要能出一題 5 盤
    pool_val = [p for p in val if cnt.get(p, 0) >= need]
    unseen = cnt[(cnt < 20) & (cnt >= need) & ~cnt.index.isin(val)].index   # CNN 沒訓練過（< 20 盤）
    pool_val = pool_val[:a.n_cand]
    n_extra = a.n_cand - len(pool_val)
    extra = sorted(rng.choice(sorted(unseen), size=n_extra, replace=False))
    cands = list(pool_val) + list(extra)
    print(f"候選人 {len(cands)} 位：seed0 驗證玩家 {len(pool_val)} 位 + 訓練時沒用到的玩家 {n_extra} 位")

    moves = load_moves()
    by_p = {p: g.iloc[rng.permutation(len(g))] for p, g in idx[idx.player_id.isin(cands)].groupby("player_id")}
    used = {p: N_GAL for p in cands}                         # 每人前 10 盤當候選棋，之後的拿來出題

    def sgf(r):
        return moves_to_sgf(moves[r.start:r.start + r.n_moves])

    gal_rows = []
    for p in cands:
        for _, r in by_p[p].iloc[:N_GAL].iterrows():
            gal_rows.append([f"vg{r.row_id}", p, sgf(r), r.color])

    sizes = np.repeat(Q_SIZES, a.n_q // len(Q_SIZES))
    rng.shuffle(sizes)
    q_rows, ans_rows = [], []
    for qi, k in enumerate(sizes):
        while True:                                          # 隨機挑出題者，剩下的棋要夠
            p = cands[rng.integers(len(cands))]
            if used[p] + k <= len(by_p[p]):
                break
        g = by_p[p].iloc[used[p]:used[p] + k]
        used[p] += k
        qid = f"VQ{qi + 1:04d}"
        q_rows.append([qid, int(k)] + [sgf(r) for _, r in g.iterrows()] + [""] * (20 - k)
                      + list(g.color) + [""] * (20 - k))
        ans_rows.append([qid, p])

    def write(name, header, rows):
        with open(os.path.join(out, name), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(header)
            w.writerows(rows)

    gal_rows.sort(key=lambda r: (r[1], r[0]))
    write("gallery.csv", ["game_id", "player_id", "sgf_content", "color"], gal_rows)
    write("questions.csv", ["question_id", "num_games"] + [f"sgf_{i}" for i in range(1, 21)]
          + [f"color_{i}" for i in range(1, 21)], q_rows)
    write("answers.csv", ["question_id", "player_id"], ans_rows)
    n_q_players = len({p for _, p in ans_rows})
    multi = sum(1 for v in pd.Series([p for _, p in ans_rows]).value_counts() if v > 1)
    print(f"題目 {len(q_rows)} 題（1/2/3/5 盤各 {a.n_q // 4}）；出題者 {n_q_players} 位（{multi} 位出了不只一題）；"
          f"{len(cands) - n_q_players} 位候選人沒有題目")
    print(f"已寫出 {out}/gallery.csv、questions.csv、answers.csv")


if __name__ == "__main__":
    main()
