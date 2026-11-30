"""驗算計分計算機：亂猜應約 0.004；正確答案應為 1.000；正解放第 2 名應為 0.368。
也驗算假考卷的 SGF 還原是否和原始資料一致。"""
import os, sys, csv, random
import numpy as np
from common import ROOT, RANKS, read_gallery
from score import score_predictions, load_answers

exam = os.path.join(ROOT, "val", "seed0")
answers, ng = load_answers(exam)
cands = sorted({p for p in answers.values()})
rng = random.Random(0)
rand = score_predictions({q: rng.sample(cands, 5) for q in answers}, answers, ng)
perfect = score_predictions({q: [p] + ["x"] * 4 for q, p in answers.items()}, answers, ng)
second = score_predictions({q: ["x", p, "x", "x", "x"] for q, p in answers.items()}, answers, ng)
print("random  ", round(rand["overall"], 4), "(期望約", round(sum(np.exp(-np.arange(5))) / 400, 4), ")")
print("perfect ", perfect["overall"])
print("second  ", round(second["overall"], 4))

# 還原檢查：抽 gallery 前 50 盤，和原始 CSV 的 sgf_content 比對
csv.field_size_limit(10**8)
gal = list(csv.DictReader(open(os.path.join(exam, "gallery.csv"), encoding="utf-8")))[:50]
want = {g["game_id"]: g["sgf_content"] for g in gal}
import pandas as pd
idx = pd.read_csv(os.path.join(ROOT, "data", "index.csv"))
rows = idx.set_index("row_id").loc[[int(k[2:]) for k in want]]
ok = 0
for rank, grp in rows.groupby("rank"):
    gids = set(grp.game_id)
    for r in csv.DictReader(open(os.path.join(ROOT, "..", "Go_Dataset", "training", f"train_{rank}.csv"), encoding="utf-8")):
        if r["game_id"] in gids:
            rid = grp[grp.game_id == r["game_id"]].index[0]
            ok += want[f"vg{rid}"] == r["sgf_content"]
print("SGF 還原一致：", ok, "/", len(want))
