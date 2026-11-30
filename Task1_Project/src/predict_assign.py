"""任務一 v2：Naive Bayes + 一對一配對（二分圖最大權配對），一次產生 800 列答案紙。

和 predict_official.py 的差別：
  1. 算完「題目 × 候選人」的分數後，用 scipy 的 linear_sum_assignment
     找出「每位候選人只配一題、總分最大」的配對，把配到的人放在第 1 名；
     第 2～5 名照原本分數排。
  2. Public、Private 一次跑完，直接合併成官方要的 800 列答案紙，並自動檢查格式。

用法（在 Task1_Project/ 底下、已啟用 .venv）：
  python3 src/predict_assign.py
自我測試（用假考卷算分數，不產生答案紙）：
  python3 src/predict_assign.py --selftest val/seed1
"""
import argparse, csv, json, os, sys
import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, read_gallery, read_questions
from matcher import tokenize_all, family_scores, combine

HEADER = ["question_id", "top_1", "top_2", "top_3", "top_4", "top_5"]


def predict(gallery_path, questions_path, cfg, assign=True):
    gal = read_gallery(gallery_path)
    qs = read_questions(questions_path)
    cands = list(gal)
    gal_games, gal_grp, q_games, q_grp = [], [], [], []
    for ci, c in enumerate(cands):
        gal_games += gal[c]
        gal_grp += [ci] * len(gal[c])
    for qi, (_, games) in enumerate(qs):
        q_games += games
        q_grp += [qi] * len(games)
    gt = tokenize_all(gal_games, sym=cfg["sym"])
    qt = tokenize_all(q_games, sym=cfg["sym"])
    sc = family_scores(gt, np.array(gal_grp), len(cands), qt, np.array(q_grp), len(qs), cfg["method"])
    S = combine(sc, cfg["weights"])
    if assign:
        rows, cols = linear_sum_assignment(-S)   # 最大化總分的一對一配對
        S = S.copy()
        S[rows, cols] += 1e6                     # 配到的人保證排第 1 名
    order = np.argsort(-S, axis=1)[:, :5]
    return [(qid, [cands[j] for j in order[i]]) for i, (qid, _) in enumerate(qs)], set(cands)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tests", default=os.path.join(ROOT, "..", "Go_Dataset", "task1_tests"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "submission_player_v2_assign.csv"))
    ap.add_argument("--config", default=os.path.join(ROOT, "results", "best_config.json"))
    ap.add_argument("--no-assign", action="store_true", help="關掉一對一配對（等同 v1）")
    ap.add_argument("--selftest", help="假考卷資料夾，例如 val/seed1：只算分數，不寫答案紙")
    a = ap.parse_args()
    cfg = json.load(open(a.config))

    if a.selftest:
        from score import score_predictions, load_answers, fmt
        exam = a.selftest if os.path.isabs(a.selftest) else os.path.join(ROOT, a.selftest)
        answers, ng = load_answers(exam)
        for assign in (False, True):
            pred, _ = predict(os.path.join(exam, "gallery.csv"), os.path.join(exam, "questions.csv"), cfg, assign)
            print("一對一配對" if assign else "原本      ", fmt(score_predictions(dict(pred), answers, ng)))
        return

    all_rows = []
    for k, prefix in (("public", "pub_"), ("private", "priv_")):
        pred, pool = predict(os.path.join(a.tests, f"player_identification_candidates_{k}.csv"),
                             os.path.join(a.tests, f"player_identification_test_{k}.csv"), cfg, not a.no_assign)
        # 格式檢查：題數、前綴、同池、五人不重複
        assert len(pred) == 400, f"{k} 題數不是 400：{len(pred)}"
        for qid, top in pred:
            assert qid.startswith(prefix), f"題號前綴錯誤：{qid}"
            assert len(set(top)) == 5 and all(p in pool for p in top), f"{qid} 填了重複或池外的玩家"
        top1 = len({top[0] for _, top in pred})
        print(f"[{k}] 400 題完成；不同的第 1 名人數：{top1}（一對一配對時應為 400）")
        all_rows += [[qid] + top for qid, top in pred]

    with open(a.out, "w", newline="", encoding="utf-8") as f:   # UTF-8 無 BOM、Unix 換行
        w = csv.writer(f, lineterminator="\n")
        w.writerow(HEADER)
        w.writerows(all_rows)
    print(f"已寫出 {a.out}：{len(all_rows)} 題（應為 800）")


if __name__ == "__main__":
    main()