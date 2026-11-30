"""用「讀棋譜順序」的模型考試：算分數表，存成和 cnn_predict.py 一樣的格式，ensemble.py 可以直接用。

做法和 cnn_predict.py 一樣：每盤棋 → 棋風向量（長度 1）→ 候選人、題目各自平均 → cosine → 分數表 S。
差別只在「每盤棋怎麼變成向量」：這裡讀前 max_len 手的落子序列（seq_model.py）。

混合模型（train_hybrid.py 練的）也用這支：它會自動認出來，每盤取前 --windows 段（每段 k 手）平均。

用法（在 Task1_Project/ 底下、已啟用 .venv）：
  python3 src/CNN_workspace/seq_predict.py --run seq1 --exams t2_seed0 t2_seed1 t2_seed2 --official
會產生 results/cnn/<run>/S_<考卷>.npz（假考卷，並印出分數）、S_official_{public,private,public2,private2}.npz。
之後就能：python3 src/CNN_workspace/ensemble.py --runs seq1 run4 --search --exams t2_seed0 t2_seed1 t2_seed2
"""
import argparse, os, sys, time
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)
from common import ROOT, read_gallery, read_questions
from model import pick_device
from seq_model import load_seq_model, embed_games_seq
import torch
from cnn_predict import group_mean, rank_top5, OFFICIAL_SETS


def similarity_seq(model, gallery_path, questions_path, dev, embed=None):
    embed = embed or (lambda games: embed_games_seq(model, games, dev)[0])
    gal = read_gallery(gallery_path)
    qs = read_questions(questions_path)
    cands = list(gal)
    gg, gi, qg, qi = [], [], [], []
    for ci, c in enumerate(cands):
        gg += gal[c]; gi += [ci] * len(gal[c])
    for k, (_, games) in enumerate(qs):
        qg += games; qi += [k] * len(games)
    G = group_mean(embed(gg), np.array(gi), len(cands))
    Q = group_mean(embed(qg), np.array(qi), len(qs))
    return Q @ G.T, cands, [q for q, _ in qs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="seq1")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--exams", nargs="*", default=[], help="假考卷名稱，例如 t2_seed0 t2_seed1 t2_seed2 seed0")
    ap.add_argument("--official", action="store_true", help="也算官方四份考題的分數表")
    ap.add_argument("--tests", default=os.path.join(ROOT, "..", "Go_Dataset", "task1_tests"))
    ap.add_argument("--only-new", action="store_true", help="--official 時只算新增測試集（public2、private2）")
    ap.add_argument("--windows", type=int, default=4, help="混合模型：每盤取前幾段")
    ap.add_argument("--workers", type=int, default=4, help="混合模型：畫棋盤平面用幾個工人")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    if not a.exams and not a.official:
        raise SystemExit("請給 --exams 或 --official")
    dev = pick_device(a.device)
    run_dir = os.path.join(ROOT, "results", "cnn", a.run)
    path = os.path.join(run_dir, a.ckpt)
    kind = torch.load(path, map_location="cpu", weights_only=False)["args"].get("kind", "seq")
    if kind == "hybrid":
        from hybrid_model import load_hybrid_model, embed_games_hybrid
        model, ck = load_hybrid_model(path, dev)
        embed = lambda games: embed_games_hybrid(model, games, dev, windows=a.windows, workers=a.workers)[0]
        what = f"混合模型；每盤取前 {a.windows} 段、每段 {model.k} 手"
    else:
        model, ck = load_seq_model(path, dev)
        embed = None
        what = f"序列模型；每盤讀前 {model.max_len} 手"
    print(f"裝置：{dev}；模型：{a.run}/{a.ckpt}（第 {ck['epoch']} 輪、{'EMA' if ck.get('ema_weights') else '一般'}權重；"
          f"訓練時 {ck['exam']} {ck['exam_result']['overall']:.4f}）；{what}")

    from score import score_predictions, load_answers, fmt
    for ex in a.exams:
        t0 = time.time()
        d = os.path.join(ROOT, "val", ex)
        S, cands, qids = similarity_seq(model, os.path.join(d, "gallery.csv"), os.path.join(d, "questions.csv"), dev, embed)
        np.savez(os.path.join(run_dir, f"S_{ex}.npz"), S=S, cands=np.array(cands), qids=np.array(qids))
        answers, ng = load_answers(d)
        print(f"[{ex}]（{time.time() - t0:.0f} 秒）")
        for assign in (False, True):
            pred = dict(zip(qids, rank_top5(S, cands, assign)))
            print(f"  {'一對一配對' if assign else '只看相似度'}  {fmt(score_predictions(pred, answers, ng))}")

    if a.official:
        for kind, prefix, cand_file, test_file, one_to_one in OFFICIAL_SETS:
            if a.only_new and one_to_one:
                continue
            t0 = time.time()
            S, cands, qids = similarity_seq(model, os.path.join(a.tests, f"player_identification_{cand_file}.csv"),
                                            os.path.join(a.tests, f"player_identification_{test_file}.csv"), dev, embed)
            assert all(q.startswith(prefix) for q in qids)
            np.savez(os.path.join(run_dir, f"S_official_{kind}.npz"), S=S, cands=np.array(cands), qids=np.array(qids))
            print(f"[official_{kind}] {len(qids)} 題、候選人 {len(cands)} 位，分數表已存（{time.time() - t0:.0f} 秒）")


if __name__ == "__main__":
    main()
