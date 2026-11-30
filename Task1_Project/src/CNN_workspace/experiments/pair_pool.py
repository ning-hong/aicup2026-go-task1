"""盤對盤比對：不先把候選人的 10 盤平均，改成「題目的每一盤，去找候選人最像的 k 盤」。

原本的做法（seq_predict.py）：候選人 10 盤的向量平均成 1 個、題目幾盤平均成 1 個 → cosine。
這裡的做法：題目的每一盤和候選人的每一盤各算 cosine → 每位候選人只留最高的 k 個取平均
           → 題目有幾盤就再平均。
想法：序列／混合模型看的是開局和落子順序。同一個人不會每盤都下同一種開局，
     平均會把「這盤和他某幾盤幾乎一樣」的訊號沖淡；只看最像的幾盤就留得住。

結果（11/17，3 份 t2 假考卷）：
  單獨  seq1 平均 0.2694 → 最像 2 盤 0.3119；run4（CNN，每盤 32 手平均）0.4731 → 0.4194（變差，CNN 不適用）
  I 版合併：seq1 換成 seq1_top2  0.5778 → 0.5921（三份 +0.019／+0.005／+0.019）

用法（在 Task1_Project/ 底下）：
  python3 src/CNN_workspace/experiments/pair_pool.py --runs seq1 hybrid2 --exams t2_seed0 t2_seed1 t2_seed2
  官方新增測試集：--exams official_public2 official_private2
會產生 results/cnn/<模型>_top<k>/S_<考卷>.npz，可以直接放進 rank_mix.py 的 --runs。
每盤向量會快取在 results/cnn/<模型>/emb_seq_<考卷>.npz（序列）或 emb_game_<考卷>.npz（混合）。
"""
import argparse, os, sys, time
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_CNN = os.path.dirname(_HERE)
sys.path.insert(0, os.path.dirname(_CNN)); sys.path.insert(0, _CNN)
from common import ROOT
from model import pick_device
from explore_t2 import load_exam
import torch


def game_embeddings(run, exam, games, dev, windows, workers):
    run_dir = os.path.join(ROOT, "results", "cnn", run)
    path = os.path.join(run_dir, "best.pt")
    kind = torch.load(path, map_location="cpu", weights_only=False)["args"].get("kind", "seq")
    cache = os.path.join(run_dir, f"emb_{'seq' if kind == 'seq' else 'game'}_{exam}.npz")
    if os.path.exists(cache):
        E = np.load(cache)["E"]
        if len(E) == len(games):
            return E
    t0 = time.time()
    if kind == "hybrid":
        from hybrid_model import load_hybrid_model, embed_games_hybrid
        model, _ = load_hybrid_model(path, dev)
        E = embed_games_hybrid(model, games, dev, windows=windows, workers=workers)[0]
    else:
        from seq_model import load_seq_model, embed_games_seq
        model, _ = load_seq_model(path, dev)
        E = embed_games_seq(model, games, dev)[0]
    np.savez(cache, E=E)
    print(f"    {run} / {exam}：每盤向量算好（{time.time() - t0:.0f} 秒）", flush=True)
    return E


def norm(M):
    return M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)


def tables(E, owner, is_q, nc, nq, k):
    """回傳（平均後 cosine 的分數表、盤對盤最像 k 盤的分數表）。"""
    G, Q, og, oq = norm(E[~is_q]), norm(E[is_q]), owner[~is_q], owner[is_q]
    Cg = norm(np.stack([G[og == i].sum(0) for i in range(nc)]))
    Cq = norm(np.stack([Q[oq == i].sum(0) for i in range(nq)]))
    P = Q @ G.T                                             # 題目的每一盤 × 候選人的每一盤
    T = np.zeros((len(Q), nc), dtype=np.float32)
    for c in range(nc):
        cols = np.sort(P[:, og == c], axis=1)[:, ::-1]
        T[:, c] = cols[:, :k].mean(1)
    S = np.stack([T[oq == i].mean(0) for i in range(nq)])
    return (Cq @ Cg.T).astype(np.float32), S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--exams", nargs="+", default=["t2_seed0", "t2_seed1", "t2_seed2"])
    ap.add_argument("--k", type=int, default=2, help="每位候選人留最像的幾盤")
    ap.add_argument("--windows", type=int, default=2, help="混合模型：每盤取前幾段（和 seq_predict.py 存分數表時相同）")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    dev = pick_device(a.device)
    from score import score_predictions, load_answers

    for ex in a.exams:
        cands, qids, games, owner, colors, is_q = load_exam(ex)
        fake = not ex.startswith("official")
        if fake:
            answers, ng = load_answers(os.path.join(ROOT, "val", ex))
        for run in a.runs:
            E = game_embeddings(run, ex, games, dev, a.windows, a.workers)
            S0, S1 = tables(E, owner, is_q, len(cands), len(qids), a.k)
            out = os.path.join(ROOT, "results", "cnn", f"{run}_top{a.k}")
            os.makedirs(out, exist_ok=True)
            np.savez(os.path.join(out, f"S_{ex}.npz"), S=S1, cands=np.array(cands), qids=np.array(qids))
            if fake:
                def sc(S):
                    order = np.argsort(-S, axis=1)[:, :5]
                    r = score_predictions({q: [cands[j] for j in order[i]] for i, q in enumerate(qids)}, answers, ng)
                    return f"{r['overall']:.4f}（n1 {r['n1']:.4f}、n5 {r['n5']:.4f}）"
                print(f"[{ex}] {run}：平均後比 {sc(S0)} → 最像 {a.k} 盤 {sc(S1)}", flush=True)
            else:
                print(f"[{ex}] {run}：分數表已存 {out}", flush=True)


if __name__ == "__main__":
    main()
