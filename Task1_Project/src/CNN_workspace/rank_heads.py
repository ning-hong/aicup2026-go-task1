"""用我們自己模型的「猜棋力」出口，算每盤棋的 10 級機率（給 rank_mix.py 和 KataGo 的結果一起用）。

hybrid2、run5 訓練時順便學了猜棋力（rank_weight 0.3），單盤約猜中 25%。
它們是在同一個網站（幽玄）的棋上練的，和 KataGo（外部棋譜、別的段位標準）犯的錯不一樣，合起來會更準。
t2 假考卷的玩家沒有參加它們的訓練，所以在假考卷上評估是公平的。

輸出：results/kg_rank/head_<run>_<考卷>.npz（logp：每盤棋 10 級的對數機率）
用法（Mac，在 Task1_Project/ 底下、已啟用 .venv，約 10～15 分鐘）：
  python3 src/CNN_workspace/rank_heads.py --run hybrid2 --exams t2_seed0 t2_seed1 t2_seed2 --official
"""
import argparse, os, sys, time
import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)
from common import ROOT
from model import pick_device
from explore_t2 import load_exam, OFFICIAL_NEW


@torch.no_grad()
def cnn_rank(model, games, dev, k=32, batch=64):
    """CNN（例如 run5）：每盤挑 k 手 → 棋風向量 → 猜棋力出口。"""
    from dataset import own_move_indices, encode_fv, pick_moves
    out = np.full((len(games), 10), np.nan, dtype=np.float32)
    buf, idx = [], []

    def flush():
        e = model.embed(torch.from_numpy(np.stack(buf)).to(dev))
        out[idx] = torch.log_softmax(model.rank_head(e).float(), 1).cpu().numpy()
        buf.clear(); idx.clear()

    for i, (mv, color) in enumerate(games):
        mv = np.asarray(mv, dtype=np.int64)
        if len(own_move_indices(len(mv), color)) == 0:
            continue
        buf.append(encode_fv(mv, color, pick_moves(len(mv), color, k), model.fv)); idx.append(i)
        if len(buf) == batch:
            flush()
    if buf:
        flush()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="hybrid2")
    ap.add_argument("--exams", nargs="*", default=[])
    ap.add_argument("--official", action="store_true")
    ap.add_argument("--windows", type=int, default=2, help="混合模型：每盤取前幾段")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    dev = pick_device(a.device)
    path = os.path.join(ROOT, "results", "cnn", a.run, "best.pt")
    kind = torch.load(path, map_location="cpu", weights_only=False)["args"].get("kind", "cnn")
    if kind == "hybrid":
        from hybrid_model import load_hybrid_model, embed_games_hybrid
        model, _ = load_hybrid_model(path, dev)
        assert model.rank_head is not None, f"{a.run} 沒有猜棋力的出口"

        def ranks(games):
            _, R = embed_games_hybrid(model, games, dev, windows=a.windows, workers=a.workers)
            ok = R.sum(1) > 0
            out = np.full(R.shape, np.nan, dtype=np.float32); out[ok] = np.log(np.maximum(R[ok], 1e-6))
            return out
    else:
        from cnn_predict import load_model
        model, _ = load_model(path, dev)
        assert model.rank_head is not None, f"{a.run} 沒有猜棋力的出口"
        ranks = lambda games: cnn_rank(model, games, dev)
    print(f"裝置：{dev}；模型：{a.run}（{kind}）", flush=True)

    out_dir = os.path.join(ROOT, "results", "kg_rank")
    os.makedirs(out_dir, exist_ok=True)
    for exam in list(a.exams) + (list(OFFICIAL_NEW) if a.official else []):
        t0 = time.time()
        cands, qids, games, owner, colors, is_q = load_exam(exam)
        L = ranks(games)
        np.savez(os.path.join(out_dir, f"head_{a.run}_{exam}.npz"), logp=L, owner=owner, is_q=is_q,
                 cands=np.array(cands), qids=np.array(qids))
        print(f"[{exam}] {len(games):,} 盤（{time.time() - t0:.0f} 秒）", flush=True)


if __name__ == "__main__":
    main()
