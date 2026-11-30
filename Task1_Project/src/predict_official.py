"""步驟 6：讀官方的候選庫和題目，輸出上傳檔。11/4 拿到正式資料後用這支。

用法（Public 和 Private 各跑一次）：
  python3 src/predict_official.py \\
      --gallery  官方/player_identification_candidates_public.csv \\
      --questions 官方/player_identification_test_public.csv \\
      --out results/submission_public.csv

設定（比對方法、權重）讀自 results/best_config.json，也就是假考卷上表現最好的那組。
輸出欄位預設為 question_id, top1..top5。官方若規定別的欄位名稱，改 --header 即可。

用假考卷自我檢查：
  python3 src/predict_official.py --gallery val/seed1/gallery.csv \\
      --questions val/seed1/questions.csv --out results/selftest.csv
  python3 src/score.py results/selftest.csv val/seed1
"""
import argparse, os, csv, json, time
import numpy as np
from common import ROOT, read_gallery, read_questions
from matcher import tokenize_all, family_scores, combine, top5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gallery", required=True)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=os.path.join(ROOT, "results", "best_config.json"))
    ap.add_argument("--header", default="question_id,top1,top2,top3,top4,top5")
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    t0 = time.time()

    gal = read_gallery(a.gallery)
    qs = read_questions(a.questions)
    cands = list(gal)
    print(f"候選人 {len(cands)} 位、候選棋譜 {sum(len(v) for v in gal.values())} 盤、題目 {len(qs)} 題")

    gal_games, gal_grp = [], []
    for ci, c in enumerate(cands):
        gal_games += gal[c]
        gal_grp += [ci] * len(gal[c])
    q_games, q_grp = [], []
    for qi, (_, games) in enumerate(qs):
        q_games += games
        q_grp += [qi] * len(games)
    gt = tokenize_all(gal_games, sym=cfg["sym"])
    qt = tokenize_all(q_games, sym=cfg["sym"])
    sc = family_scores(gt, np.array(gal_grp), len(cands), qt, np.array(q_grp), len(qs), cfg["method"])
    pred = top5(combine(sc, cfg["weights"]), cands, [q for q, _ in qs])

    with open(a.out, "w", newline="", encoding="utf-8") as f:   # UTF-8 無 BOM、Unix 換行
        w = csv.writer(f, lineterminator="\n")
        w.writerow(a.header.split(","))
        for qid, _ in qs:
            w.writerow([qid] + pred[qid])
    print(f"已寫出 {a.out}（{len(qs)} 題），耗時 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
