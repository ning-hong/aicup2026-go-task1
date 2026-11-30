"""用 train_sid.py 練好的 sid 編碼器，產生考卷的分數表（和其他模型同格式，可以直接放進 rank_mix.py 的 --runs）。

每盤棋（候選人的、題目的）從「那位玩家」那一方看（color 欄位），畫成 lucas 的 260 層輸入，
模型跑一次得到 256 維向量（整盤一次、不做對稱平均，和 lucas 的 sid 推論相同）。HD[1] 平面：
官方考卷讀棋譜的 HD 標記，假考卷從訓練集索引對回來（rank_mix.exam_hd，和棋力一致那一層用同一份）。
然後和 pair_pool.py 一樣算兩種分數表：
  results/cnn/<run>/S_<考卷>.npz        候選人 10 盤平均 vs 題目幾盤平均（cosine）
  results/cnn/<run>_top1/S_<考卷>.npz   盤對盤：題目每盤只和候選人最像的 1 盤比，再對題目的盤平均
每盤向量快取在 results/cnn/<run>/emb_sid_<考卷>.npz。

用法（在 Task1_Project/ 底下）：
  python3 src/CNN_workspace/sid/sid_predict.py --run sid_d20 --exams t2_seed0 t2_seed1 t2_seed2 official_public2 official_private2
"""
import argparse, os, sys, time

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_WS = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
sys.path.insert(0, _WS)
sys.path.insert(0, os.path.join(_WS, "experiments"))
sys.path.insert(0, os.path.dirname(_WS))
from common import ROOT
from explore_t2 import load_exam
from pair_pool import tables
import sid_common as C


@torch.no_grad()
def embed_games(model, games, hd, device, batch=256, crop_at=0.0):
    """games：[(棋步, 'B'/'W'), ...]；hd：每盤的 HD。回傳 [盤數, emb] float32。
    crop_at > 0：只看前 crop_at 比例的棋（下限 40 手，和 train_sid.py --crop 的切法相同）。"""
    ns = np.array([len(m) for m, _ in games], np.int64)
    assert ns.max() <= C.LMAX, f"有超過 {C.LMAX} 手的棋"
    starts = np.concatenate([[0], np.cumsum(ns)[:-1]]).astype(np.int64)
    ns_use = np.maximum(40, np.floor(ns * crop_at)).astype(np.int64) if crop_at > 0 else ns
    moves = np.concatenate([np.asarray(m, np.int16) for m, _ in games])
    cap = np.concatenate([np.asarray(C.game_cap(np.asarray(m).tolist()), np.int16) for m, _ in games])
    packed = C.GpuPacked(moves, cap, device)
    amp, cl = C.fast_settings(device)
    render = C.Renderer(device, half=amp, channels_last=cl)
    if cl:
        model = model.to(memory_format=torch.channels_last)
    st = torch.as_tensor(starts, device=device)
    nm = torch.as_tensor(ns_use, device=device)
    co = torch.as_tensor(np.array([c == "W" for _, c in games], np.int64), device=device)
    hdt = torch.as_tensor(np.asarray(hd, np.int64), device=device)
    order = torch.argsort(nm, stable=True)
    E = None
    for s0 in range(0, len(games), batch):
        idx = order[s0:s0 + batch]
        mv, cp = packed.gather(st[idx], nm[idx])
        x = render(mv, cp, nm[idx], co[idx], torch.zeros(len(idx), dtype=torch.long, device=device), hdt[idx])
        with C.amp_ctx(device, amp):
            e = model.embed(x)
        e = e.float().cpu().numpy()
        if E is None:
            E = np.zeros((len(games), e.shape[1]), np.float32)
        E[idx.cpu().numpy()] = e
    return E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default="best.pth")
    ap.add_argument("--exams", nargs="+", default=["t2_seed0", "t2_seed1", "t2_seed2"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--crop-at", type=float, default=0.0, help="只看前這個比例的棋（0 = 整盤）")
    ap.add_argument("--out", default="", help="分數表存成哪個 run 名稱（預設 = --run）")
    a = ap.parse_args()
    from rank_mix import exam_hd
    from score import score_predictions, load_answers
    dev = C.pick_device(a.device)
    run_dir = os.path.join(ROOT, "results", "cnn", a.run)
    out_run = a.out or a.run
    out_dir = os.path.join(ROOT, "results", "cnn", out_run)
    os.makedirs(out_dir, exist_ok=True)
    model, ck = C.load_model(os.path.join(run_dir, a.ckpt), dev)
    print(f"[sid] {a.run}/{a.ckpt}：第 {ck['epoch']} 輪、{ck['cfg']}、裝置 {dev}"
          + (f"；crop-at {a.crop_at} → 存成 {out_run}" if a.crop_at > 0 else ""), flush=True)
    for ex in a.exams:
        cands, qids, games, owner, colors, is_q = load_exam(ex)
        cache = os.path.join(out_dir, f"emb_sid_{ex}.npz")
        E = np.load(cache)["E"] if os.path.exists(cache) else None
        if E is None or len(E) != len(games):
            t0 = time.time()
            hd = exam_hd(ex, games, cands, qids)
            E = embed_games(model, games, hd, dev, a.batch, a.crop_at)
            np.savez(cache, E=E)
            print(f"    {ex}：{len(games):,} 盤向量算好（{time.time() - t0:.0f} 秒；HD[1] {int((hd == 1).sum())} 盤）", flush=True)
        S0, S1 = tables(E, owner, is_q, len(cands), len(qids), 1)
        for name, S in ((out_run, S0), (f"{out_run}_top1", S1)):
            d = os.path.join(ROOT, "results", "cnn", name)
            os.makedirs(d, exist_ok=True)
            np.savez(os.path.join(d, f"S_{ex}.npz"), S=S, cands=np.array(cands), qids=np.array(qids))
        if ex.startswith("official"):
            print(f"[{ex}] 分數表已存（{a.run}、{a.run}_top1）", flush=True)
            continue
        answers, ng = load_answers(os.path.join(ROOT, "val", ex))

        def sc(S):
            order = np.argsort(-S, axis=1)[:, :5]
            r = score_predictions({q: [cands[j] for j in order[i]] for i, q in enumerate(qids)}, answers, ng)
            return f"{r['overall']:.4f}（n1 {r['n1']:.4f}、n5 {r['n5']:.4f}）"
        print(f"[{ex}] {out_run}：平均後比 {sc(S0)}；盤對盤 {sc(S1)}", flush=True)


if __name__ == "__main__":
    main()
