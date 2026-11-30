"""步驟 2：從訓練資料做一份「假考卷」，格式完全照官方任務一。

用法：python3 src/make_val_exam.py --seed 0
產出 val/seed{N}/：
  gallery.csv      候選庫：400 人 × 100 盤黑棋（game_id, player_id, sgf_content, color）
  questions.csv    題目：400 題，5/10/15/20 盤各 100 題（question_id, num_games, sgf_1..20, color_1..20）
  answers.csv      標準答案（question_id, player_id）——只給計分用，模型不能讀
  val_players.txt  這 400 位驗證玩家；之後訓練任何模型都要排除他們
規則：
  - 只從「執黑 ≥ 120 盤」的玩家挑，依等級比例分層抽樣。
  - 每人 100 盤當候選庫；從剩下的黑棋抽題目，兩者不重疊。
  - 每人恰好出一題（官方是否如此未知，所以模型不應利用「一人一題」這件事）。
"""
import argparse, os, csv
import numpy as np
from common import ROOT, load_index, load_moves, moves_to_sgf

N_CAND, N_GALLERY = 400, 100
Q_SIZES = [5, 10, 15, 20]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chrono", action="store_true",
                    help="壓力測試：每人依 game_id 先後排序，前 100 盤當候選庫、最後幾盤出題，"
                         "模擬候選棋譜和題目來自不同時期（假設 game_id 大致依時間編號）")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = os.path.join(ROOT, "val", f"{'chrono_' if a.chrono else ''}seed{a.seed}")
    os.makedirs(out, exist_ok=True)

    idx = load_index()
    moves = load_moves()
    blk = idx[idx.color == "B"]
    cnt = blk.groupby("player_id").size()
    pool = cnt[cnt >= N_GALLERY + max(Q_SIZES)].index
    prank = idx.drop_duplicates("player_id").set_index("player_id")["rank"]
    pool_rank = prank.loc[pool]

    # 依等級比例分層抽 400 人（最大餘數法讓總數剛好 400）
    share = pool_rank.value_counts() / len(pool_rank) * N_CAND
    take = share.astype(int)
    for r in (share - take).sort_values(ascending=False).index[: N_CAND - take.sum()]:
        take[r] += 1
    chosen = []
    for r, k in take.items():
        ids = sorted(pool_rank[pool_rank == r].index)
        chosen += list(rng.choice(ids, size=k, replace=False))
    rng.shuffle(chosen)

    sizes = np.repeat(Q_SIZES, N_CAND // len(Q_SIZES))
    rng.shuffle(sizes)
    by_player = blk.groupby("player_id")

    gal_rows, q_rows, ans_rows = [], [], []
    for qi, (pid, qsize) in enumerate(zip(chosen, sizes)):
        g = by_player.get_group(pid)
        if a.chrono:
            g = g.assign(_n=g.game_id.str[2:].astype(int)).sort_values("_n")
            gal, qg = g.iloc[:N_GALLERY], g.iloc[len(g) - qsize:]
        else:
            order = rng.permutation(len(g))
            gal = g.iloc[order[:N_GALLERY]]
            qg = g.iloc[order[N_GALLERY:N_GALLERY + qsize]]
        for _, r in gal.iterrows():
            pts = moves[r.start:r.start + r.n_moves]
            gal_rows.append([f"vg{r.row_id}", pid, moves_to_sgf(pts), "B"])
        sgfs = [moves_to_sgf(moves[r.start:r.start + r.n_moves]) for _, r in qg.iterrows()]
        qid = f"VQ{qi+1:04d}"
        q_rows.append([qid, int(qsize)] + sgfs + [""] * (20 - qsize)
                      + ["B"] * qsize + [""] * (20 - qsize))
        ans_rows.append([qid, pid])

    def write(name, header, rows):
        with open(os.path.join(out, name), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(header)
            w.writerows(rows)

    # 打亂順序：候選庫依 player_id 排序、題目隨機排序，
    # 避免「第 i 題的答案剛好是第 i 位候選人」這種順序洩漏
    gal_rows.sort(key=lambda r: (r[1], r[0]))
    perm = rng.permutation(len(q_rows))
    q_rows = [q_rows[i] for i in perm]
    remap = {q_rows[i][0]: f"VQ{i+1:04d}" for i in range(len(q_rows))}
    for i in range(len(q_rows)):
        q_rows[i][0] = f"VQ{i+1:04d}"
    ans_rows = sorted([[remap[q], p] for q, p in ans_rows])
    write("gallery.csv", ["game_id", "player_id", "sgf_content", "color"], gal_rows)
    write("questions.csv", ["question_id", "num_games"] + [f"sgf_{i}" for i in range(1, 21)]
          + [f"color_{i}" for i in range(1, 21)], q_rows)
    write("answers.csv", ["question_id", "player_id"], ans_rows)
    open(os.path.join(out, "val_players.txt"), "w").write("\n".join(chosen) + "\n")
    print(f"seed{a.seed}: pool={len(pool)} players, chosen ranks={dict(take)}, "
          f"gallery={len(gal_rows)} games, questions={len(q_rows)}")


if __name__ == "__main__":
    main()
