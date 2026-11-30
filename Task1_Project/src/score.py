"""步驟 3：計分計算機（任務一官方公式）。

正解出現在前 5 名的第 r 名 → 得 e^-(r-1) 分（1, 0.368, 0.135, 0.050, 0.018）；不在前 5 名 → 0 分。
總分 = 所有題目平均。另外拆成 5/10/15/20 盤四組各自的分數。

用法：python3 src/score.py <預測檔.csv> val/seed0
預測檔欄位：question_id, top1, top2, top3, top4, top5（每格是 player_id）
"""
import sys, os, math, csv
import pandas as pd

POINTS = [math.exp(-k) for k in range(5)]


def score_predictions(pred: dict, answers: dict, num_games: dict = None):
    """pred: {qid: [p1..p5]}；answers: {qid: player_id}；num_games: {qid: n}"""
    per_q = {}
    for qid, truth in answers.items():
        top = list(pred.get(qid, []))[:5]
        per_q[qid] = POINTS[top.index(truth)] if truth in top else 0.0
    res = {"overall": sum(per_q.values()) / len(per_q),
           "top1_acc": sum(v == 1.0 for v in per_q.values()) / len(per_q),
           "top5_acc": sum(v > 0 for v in per_q.values()) / len(per_q)}
    if num_games:
        for n in sorted(set(num_games.values())):
            qs = [q for q in per_q if num_games[q] == n]
            res[f"n{n}"] = sum(per_q[q] for q in qs) / len(qs)
    return res


def load_answers(exam_dir):
    ans = pd.read_csv(os.path.join(exam_dir, "answers.csv"))
    q = pd.read_csv(os.path.join(exam_dir, "questions.csv"), usecols=["question_id", "num_games"])
    return dict(zip(ans.question_id, ans.player_id)), dict(zip(q.question_id, q.num_games))


def load_pred(path):
    df = pd.read_csv(path, dtype=str)
    return {r.question_id: [r[f"top{i}"] for i in range(1, 6)] for _, r in df.iterrows()}


def fmt(res):
    return "  ".join(f"{k}={v:.4f}" for k, v in res.items())


if __name__ == "__main__":
    answers, ng = load_answers(sys.argv[2])
    print(fmt(score_predictions(load_pred(sys.argv[1]), answers, ng)))
