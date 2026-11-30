"""【結果（11/14，3 份 t2 假考卷，不訓練、不加 NB）：沒有採用】
  kg_pt（下的那一點）0.101、kg_cat 0.084、kg_pool（整個棋盤）0.051；對照 run4 0.473、亂猜約 0.003。
  KataGo 本身正常（像人類下法的平均對數機率 −2.21），但它學的是「同棋力的人共有的下法」，
  個人習慣被當成雜訊忽略，所以特徵認不出是誰。KataGo 改拿來推棋力（kg_rank.py）才有用。

試驗 A：拿 KataGo 的人類棋譜模型（humanSL，b18c384nbt-humanv0）當「眼睛」，不訓練，直接看它認不認得人。

為什麼：我們自己的 CNN 只從 6,854 個人身上學「怎麼看棋」，很快就開始死記人。
       KataGo humanSL 是用數百萬盤人類對局練的，看棋形的能力強很多（類似影像辨識用 ImageNet 預訓練模型）。

做法（每盤棋）：
  本人的前 --moves 手（預設 32 手，開局最能認人），每一手「下之前」的盤面丟進 KataGo，
  拿最後一層的特徵圖（384 × 19 × 19），取兩種向量：
    kg_pt   ：「他下的那一點」的 384 維向量 → KataGo 怎麼理解這一手
    kg_pool ：整個棋盤平均的 384 維向量    → 這個局面長什麼樣
  另外記下 KataGo 認為「人類下這手」的對數機率（kg_lp，像不像一般人的下法）。
  每盤棋把這些向量平均，之後和現在的做法一樣：候選人／題目各自平均 → cosine → 分數表。
  不訓練任何東西，所以分數就是 KataGo 本身「認人」的能力。

輸出（ensemble.py 可直接用）：results/cnn/kg_pt、kg_pool、kg_cat（前兩者接起來）/S_<考卷>.npz
用法（Kaggle，在 Task1_Project/ 底下）：
  python src/CNN_workspace/experiments/kg_probe.py --kg /kaggle/working/KataGo/python --ckpt /kaggle/working/humanv0.ckpt \
      --exams t2_seed0 t2_seed1 t2_seed2 --official
"""
import argparse, os, sys, time
import numpy as np
import multiprocessing as mp

_HERE = os.path.dirname(os.path.abspath(__file__))     # CNN_workspace/experiments/
_WS = os.path.dirname(_HERE)                           # CNN_workspace/
sys.path.insert(0, os.path.dirname(_WS))               # src/
sys.path.insert(0, _WS)
sys.path.insert(0, _HERE)

_G = {}


def _init(kg_path, config, moves):
    sys.path.insert(0, kg_path)
    from katago.game.gamestate import GameState
    from katago.game.features import Features
    from katago.game.board import Board
    _G.update(GameState=GameState, feats=Features(config, 19), Board=Board, moves=moves)


def _game(args):
    """一盤棋 → (bin [n,C,19,19] uint8、glob [n,G]、played tensor pos [n]、pla [n])；n = 實際取到的手數。"""
    gi, mv, color = args
    GameState, F, Board = _G["GameState"], _G["feats"], _G["Board"]
    rules = dict(GameState.RULES_CHINESE)
    gs = GameState(19, rules)
    first = 0 if color == "B" else 1
    targets = set(range(first, len(mv), 2))
    bins, globs, pos, plas = [], [], [], []
    for i, p in enumerate(mv):
        pla = Board.BLACK if i % 2 == 0 else Board.WHITE
        loc = Board.PASS_LOC if p >= 361 else gs.board.loc(int(p) % 19, int(p) // 19)
        if i in targets and p < 361:
            if gs.board.pla != pla:                     # 上一手是 pass 或資料異常：KataGo 輪到的人不對就跳過
                gs.board.pla = pla
            b, g = gs.get_input_features(F)
            bins.append(b[0].astype(np.uint8)); globs.append(g[0]); pos.append(F.loc_to_tensor_pos(loc, gs.board))
            plas.append(0 if pla == Board.BLACK else 1)
            if len(bins) >= _G["moves"]:
                break
        try:
            gs.play(pla, loc)
        except Exception:
            break
    if not bins:
        return gi, None
    return gi, (np.stack(bins), np.stack(globs).astype(np.float32), np.array(pos), np.array(plas))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kg", required=True, help="KataGo 原始碼的 python/ 資料夾")
    ap.add_argument("--ckpt", required=True, help="b18c384nbt-humanv0.ckpt")
    ap.add_argument("--exams", nargs="*", default=[])
    ap.add_argument("--official", action="store_true")
    ap.add_argument("--moves", type=int, default=32, help="每盤取本人前幾手")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="測試用：每份考卷只取前幾盤")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    import torch
    sys.path.insert(0, a.kg)
    from katago.train.load_model import load_model
    from katago.train.model_pytorch import ExtraOutputs
    from katago.game.sgfmetadata import SGFMetadata
    from katago.game.board import Board
    from common import ROOT
    from explore_t2 import load_exam, centroids, OFFICIAL_NEW
    from cnn_predict import rank_top5
    from score import score_predictions, load_answers, fmt

    dev = torch.device(a.device)
    _load = torch.load                                    # 官方存檔是舊格式，PyTorch 新版預設拒絕；這是官方釋出的檔案，可以信任
    torch.load = lambda *x, **k: _load(*x, **{**k, "weights_only": False})
    model, swa, _ = load_model(a.ckpt, use_swa=False, device=dev, pos_len=19, verbose=False)
    model.eval()
    amp = dev.type == "cuda"
    meta = SGFMetadata(bIsHuman=True, wIsHuman=True, bRankIsUnknown=True, wRankIsUnknown=True,
                       source=SGFMetadata.SOURCE_FOX, gameDate=__import__("datetime").date(2020, 1, 1))
    metarows = torch.tensor(np.stack([meta.get_metadata_row(nextPlayer=Board.BLACK, boardArea=361),
                                      meta.get_metadata_row(nextPlayer=Board.WHITE, boardArea=361)]),
                            dtype=torch.float32, device=dev)
    print(f"KataGo humanSL 載入完成：{sum(p.numel() for p in model.parameters()):,} 個參數；裝置 {dev}；每盤取本人前 {a.moves} 手")

    @torch.no_grad()
    def forward(B, G, P, L):
        x = torch.from_numpy(B).to(dev).float(); g = torch.from_numpy(G).to(dev)
        im = metarows[torch.from_numpy(L).to(dev)]
        eo = ExtraOutputs(["trunkfinal"])
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            out = model(x, g, input_meta=im, extra_outputs=eo)
        t = eo.returned["trunkfinal"].float()                       # (n, 384, 19, 19)
        pidx = torch.from_numpy(P).to(dev)
        pt = t.flatten(2).gather(2, pidx[:, None, None].expand(-1, t.shape[1], 1))[..., 0]
        pool = t.mean((2, 3))
        pol = out[0][0][:, 0, :].float()                            # 主要 policy（下一手）
        lp = torch.log_softmax(pol, 1).gather(1, pidx[:, None])[:, 0]
        return pt.cpu().numpy(), pool.cpu().numpy(), lp.cpu().numpy()

    exams = list(a.exams) + (list(OFFICIAL_NEW) if a.official else [])
    ctx = mp.get_context("fork")
    summary = {}
    for exam in exams:
        t0 = time.time()
        cands, qids, games, owner, colors, is_q = load_exam(exam)
        if a.limit:
            games = games[:a.limit]; owner = owner[:a.limit]; is_q = is_q[:a.limit]
        N = len(games)
        E = {k: np.zeros((N, 384), np.float64) for k in ("pt", "pool")}
        LP = np.zeros(N); cnt = np.zeros(N)
        buf = []

        def flush():
            gi = np.concatenate([np.full(len(x[0]), i) for i, x in buf])
            B = np.concatenate([x[0] for _, x in buf]); G = np.concatenate([x[1] for _, x in buf])
            P = np.concatenate([x[2] for _, x in buf]); L = np.concatenate([x[3] for _, x in buf])
            for s in range(0, len(B), a.batch):
                pt, pool, lp = forward(B[s:s + a.batch], G[s:s + a.batch], P[s:s + a.batch], L[s:s + a.batch])
                g = gi[s:s + a.batch]
                np.add.at(E["pt"], g, pt); np.add.at(E["pool"], g, pool)
                np.add.at(LP, g, lp); np.add.at(cnt, g, 1)
            buf.clear()

        jobs = ((i, np.asarray(mv, np.int64), col) for i, (mv, col) in enumerate(games))
        with ctx.Pool(a.workers, initializer=_init, initargs=(a.kg, model.config, a.moves)) as pool:
            n_pos = 0
            for k, (gi, r) in enumerate(pool.imap(_game, jobs, chunksize=8)):
                if r is not None:
                    buf.append((gi, r)); n_pos += len(r[0])
                if sum(len(x[0]) for _, x in buf) >= a.batch * 4:
                    flush()
                if (k + 1) % 1000 == 0:
                    el = time.time() - t0
                    print(f"    {exam} {k + 1:,}/{N:,} 盤（{n_pos / el:.0f} 盤面/秒），剩約 {el / (k + 1) * (N - k - 1):.0f} 秒", flush=True)
            if buf:
                flush()
        ok = cnt > 0
        res = {}
        for k in ("pt", "pool"):
            M = E[k].copy(); M[ok] /= cnt[ok][:, None]
            M -= M[ok].mean(0)                                           # 減去全體平均：所有盤面共有的部分
            M /= np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12); M[~ok] = 0
            res[f"kg_{k}"] = M
        C = np.concatenate([res["kg_pt"], res["kg_pool"]], 1)
        res["kg_cat"] = C / np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-12)
        g, q = ~is_q, is_q
        has_ans = not exam.startswith("official") and not a.limit
        if has_ans:
            answers, ng = load_answers(os.path.join(ROOT, "val", exam))
        print(f"[{exam}] {N:,} 盤、平均每盤 {cnt[ok].mean():.1f} 手、KataGo 認為像人類下法的平均對數機率 {LP[ok].sum() / cnt[ok].sum():.3f}"
              f"（{time.time() - t0:.0f} 秒）")
        for run, M in res.items():
            S = centroids(M[q], owner[q], len(qids)) @ centroids(M[g], owner[g], len(cands)).T
            d = os.path.join(ROOT, "results", "cnn", run); os.makedirs(d, exist_ok=True)
            if not a.limit:
                np.savez(os.path.join(d, f"S_{exam}.npz"), S=S.astype(np.float32), cands=np.array(cands), qids=np.array(qids))
            if has_ans:
                r = score_predictions(dict(zip(qids, rank_top5(S, cands, False))), answers, ng)
                summary.setdefault(run, []).append(r["overall"])
                print(f"  {run:<8} {fmt(r)}")
    if summary:
        print("\n===== 平均（不訓練、不加 NB；對照：run4 0.473、hybrid2 0.498）=====")
        for run, v in summary.items():
            print(f"  {run:<8} {np.mean(v):.4f}   各份：{'  '.join(f'{x:.4f}' for x in v)}")


if __name__ == "__main__":
    main()
