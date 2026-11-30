"""用 KataGo humanSL 推棋力（第一版：只看本人下的手）。

做法（和隊友 lucas 任務二的 humanSL 特徵同一個想法）：
  每盤棋取本人下的 --moves 手（整盤平均間隔，不含 pass），每一手「下之前」的盤面，
  分別用 6 種棋力設定問 KataGo：「如果你是這個棋力的人，下這一手的機率多高？」
  記下每種設定的：平均對數機率、KataGo 第一選擇剛好就是這手的比例 → 每盤棋 12 個數字（棋力曲線）。
  哪種設定最常覺得「我也會這樣下」，這個人大概就是那個棋力。

--side opp：改看「對手」下的手（換顏色），存成 results/kg_rank/opp_<考卷>.npz。
--shard 0/2、1/2：兩張 GPU 各算一半（每張開一個程式），最後用 --merge 合起來。

這支只負責算「每盤棋的棋力曲線」，存成 results/kg_rank/<考卷>.npz。
「曲線 → 我們的 10 級」的校正、合成每位候選人／每題的棋力、加進合併，由 rank_mix.py 在 Mac 上做。
--calib：另外取一批訓練集的棋（真實棋力已知、玩家都有 20 盤以上，不會是 t2 假考卷的人）當校正資料。

用法（Kaggle，在 Task1_Project/ 底下）：
  python src/CNN_workspace/kg_rank.py --kg /kaggle/tmp/KataGo/python --ckpt /kaggle/tmp/humanv0.ckpt \
      --tests /kaggle/working/task1_tests --calib --exams t2_seed0 t2_seed1 t2_seed2 --official
"""
import argparse, datetime, os, sys, time
import numpy as np
import multiprocessing as mp

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)

# KataGo 的棋力編碼：1 = 9 段、9 = 1 段、10 = 1 級 … 24 = 15 級（和 lucas 用的 6 種設定相同）
PROFILES = {"15k": 24, "8k": 17, "2k": 11, "2d": 8, "4d": 6, "6d": 4}
_G = {}


def _init(kg_path, config, moves, side):
    sys.path.insert(0, kg_path)
    from katago.game.gamestate import GameState
    from katago.game.features import Features
    from katago.game.board import Board
    _G.update(GameState=GameState, feats=Features(config, 19), Board=Board, moves=moves, side=side)


def _game(args):
    """一盤棋 → (bin [n,C,19,19] uint8、glob [n,G]、這手在 policy 的位置 [n]、執色 0 黑 1 白 [n])。"""
    gi, mv, color = args
    GameState, F, Board = _G["GameState"], _G["feats"], _G["Board"]
    gs = GameState(19, dict(GameState.RULES_CHINESE))
    me_black = (color == "B") == (_G["side"] == "own")           # 要看的那一方是不是執黑
    own = np.arange(0 if me_black else 1, len(mv), 2)
    own = own[mv[own] < 361]
    if len(own) == 0:
        return gi, None
    k = _G["moves"]
    targets = set(own[np.linspace(0, len(own) - 1, min(k, len(own))).round().astype(int)].tolist())
    last = max(targets)
    bins, globs, pos, plas = [], [], [], []
    for i in range(last + 1):
        p = int(mv[i])
        pla = Board.BLACK if i % 2 == 0 else Board.WHITE
        loc = Board.PASS_LOC if p >= 361 else gs.board.loc(p % 19, p // 19)
        if i in targets:
            gs.board.pla = pla
            b, g = gs.get_input_features(F)
            bins.append(b[0].astype(np.uint8)); globs.append(g[0]); pos.append(F.loc_to_tensor_pos(loc, gs.board))
            plas.append(0 if pla == Board.BLACK else 1)
        try:
            gs.play(pla, loc)
        except Exception:
            break
    if not bins:
        return gi, None
    return gi, (np.stack(bins), np.stack(globs).astype(np.float32), np.array(pos), np.array(plas))


def calib_pick(n_per_rank=400, seed=0):
    """校正資料要用哪幾盤：訓練集裡每個棋力各取 n 盤（每人最多 1 盤、玩家都有 20 盤以上）。固定亂數，每次結果相同。"""
    import pandas as pd
    from common import DATA
    idx = pd.read_csv(os.path.join(DATA, "index.csv"), usecols=["player_id", "rank", "color", "start", "n_moves", "hd"])
    idx = idx[(idx.hd <= 1) & (idx.n_moves >= 30)]
    cnt = idx.groupby("player_id").size()
    idx = idx[idx.player_id.isin(cnt[cnt >= 20].index)]
    one = idx.groupby("player_id").sample(1, random_state=seed)
    return pd.concat([d.sample(min(n_per_rank, len(d)), random_state=seed) for _, d in one.groupby("rank")])


def calib_games(n_per_rank, seed=0):
    from common import load_moves
    pick = calib_pick(n_per_rank, seed)
    mv = load_moves()
    games = [(np.asarray(mv[s:s + n], dtype=np.int64), c) for s, n, c in zip(pick.start, pick.n_moves, pick.color)]
    return games, pick


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kg", required=True, help="KataGo 原始碼的 python/ 資料夾")
    ap.add_argument("--ckpt", required=True, help="b18c384nbt-humanv0.ckpt")
    ap.add_argument("--exams", nargs="*", default=[])
    ap.add_argument("--official", action="store_true", help="也算官方新增測試集 public2、private2")
    ap.add_argument("--tests", default=None, help="官方考題 csv 所在資料夾（預設用 explore_t2 的路徑）")
    ap.add_argument("--calib", action="store_true", help="先算一批訓練集的棋當校正資料")
    ap.add_argument("--calib-per-rank", type=int, default=400)
    ap.add_argument("--moves", type=int, default=20, help="每盤取本人幾手（整盤平均間隔）")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="測試用：每份只取前幾盤")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--side", choices=["own", "opp"], default="own", help="看本人（own）還是對手（opp）的手")
    ap.add_argument("--shard", default="0/1", help="k/n：只算第 k 份（共 n 份），給多張 GPU 分工用")
    ap.add_argument("--merge", action="store_true", help="把各份的結果合成一個檔（不用 GPU）")
    a = ap.parse_args()
    sk, sn = map(int, a.shard.split("/"))
    pre = "" if a.side == "own" else "opp_"
    from common import ROOT
    import explore_t2
    if a.tests:
        explore_t2.TESTS = a.tests
    out_dir = os.path.join(ROOT, "results", "kg_rank")
    os.makedirs(out_dir, exist_ok=True)
    exams = list(a.exams) + (list(explore_t2.OFFICIAL_NEW) if a.official else [])
    todo = (["calib"] if a.calib else []) + exams

    if a.merge:                                   # 各份的盤互不重疊（沒算的那幾列是 0），直接相加就是完整結果
        for name in todo:
            parts = [dict(np.load(os.path.join(out_dir, f"{pre}{name}.part{k}of{sn}.npz"), allow_pickle=True)) for k in range(sn)]
            out = dict(parts[0])
            out["X"] = sum(p["X"] for p in parts); out["cnt"] = sum(p["cnt"] for p in parts)
            np.savez(os.path.join(out_dir, f"{pre}{name}.npz"), **out)
            print(f"[合併] {pre}{name}.npz：{len(out['cnt']):,} 盤，{(out['cnt'] > 0).sum():,} 盤有結果")
        return
    suffix = "" if sn == 1 else f".part{sk}of{sn}"

    import torch
    sys.path.insert(0, a.kg)
    from katago.train.load_model import load_model
    from katago.train.model_pytorch import ExtraOutputs
    from katago.game.sgfmetadata import SGFMetadata
    from katago.game.board import Board

    dev = torch.device(a.device)
    _load = torch.load                                    # 官方存檔是舊格式，PyTorch 新版預設拒絕；這是官方釋出的檔案，可以信任
    torch.load = lambda *x, **k: _load(*x, **{**k, "weights_only": False})
    model, _, _ = load_model(a.ckpt, use_swa=False, device=dev, pos_len=19, verbose=False)
    model.eval()
    amp = dev.type == "cuda"
    rows = []
    for name, inv in PROFILES.items():
        m = SGFMetadata(inverseBRank=inv, inverseWRank=inv, bIsHuman=True, wIsHuman=True,
                        tcIsUnknown=False, tcIsByoYomi=True, mainTimeSeconds=900, periodTimeSeconds=15, byoYomiPeriods=5,
                        gameDate=datetime.date(2018, 6, 1), source=SGFMetadata.SOURCE_FOX)
        rows.append([m.get_metadata_row(nextPlayer=Board.BLACK, boardArea=361),
                     m.get_metadata_row(nextPlayer=Board.WHITE, boardArea=361)])
    META = torch.tensor(np.array(rows), dtype=torch.float32, device=dev)    # (K, 2, 192)
    K = len(PROFILES)
    print(f"KataGo humanSL 載入完成；裝置 {dev}；每盤取{'本人' if a.side == 'own' else '對手'} {a.moves} 手；"
          f"棋力設定 {list(PROFILES)}；第 {sk + 1}/{sn} 份", flush=True)

    @torch.no_grad()
    def forward(B, G, P, L):
        n = len(B)
        x = torch.from_numpy(B).to(dev).float().repeat(K, 1, 1, 1)
        g = torch.from_numpy(G).to(dev).repeat(K, 1)
        pl = torch.from_numpy(L).to(dev)
        im = META[torch.arange(K, device=dev).repeat_interleave(n), pl.repeat(K)]
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            out = model(x, g, input_meta=im, extra_outputs=ExtraOutputs([]))
        pol = out[0][0][:, 0, :].float()                                  # (K*n, 362)
        pidx = torch.from_numpy(P).to(dev).repeat(K)
        lp = torch.log_softmax(pol, 1).gather(1, pidx[:, None])[:, 0]
        top = (pol.argmax(1) == pidx).float()
        return lp.view(K, n).T.cpu().numpy(), top.view(K, n).T.cpu().numpy()   # (n, K)

    def run(label, games):
        t0 = time.time()
        N = len(games)
        LP = np.zeros((N, K)); TOP = np.zeros((N, K)); cnt = np.zeros(N)
        buf = []

        def flush():
            gi = np.concatenate([np.full(len(x[0]), i) for i, x in buf])
            B = np.concatenate([x[0] for _, x in buf]); G = np.concatenate([x[1] for _, x in buf])
            P = np.concatenate([x[2] for _, x in buf]); L = np.concatenate([x[3] for _, x in buf])
            for s in range(0, len(B), a.batch):
                lp, top = forward(B[s:s + a.batch], G[s:s + a.batch], P[s:s + a.batch], L[s:s + a.batch])
                g = gi[s:s + a.batch]
                np.add.at(LP, g, lp); np.add.at(TOP, g, top); np.add.at(cnt, g, 1)
            buf.clear()

        mine = [i for i in range(N) if i % sn == sk]
        jobs = ((i, np.asarray(games[i][0], np.int64), games[i][1]) for i in mine)
        n_pos = 0
        with mp.get_context("fork").Pool(a.workers, initializer=_init, initargs=(a.kg, model.config, a.moves, a.side)) as pool:
            for k, (gi, r) in enumerate(pool.imap(_game, jobs, chunksize=8)):
                if r is not None:
                    buf.append((gi, r)); n_pos += len(r[0])
                if sum(len(x[0]) for _, x in buf) >= a.batch * 4:
                    flush()
                if (k + 1) % 1000 == 0:
                    el = time.time() - t0
                    print(f"    {label} {k + 1:,}/{len(mine):,} 盤（{n_pos / el:.0f} 盤面/秒），剩約 {el / (k + 1) * (len(mine) - k - 1):.0f} 秒", flush=True)
            if buf:
                flush()
        ok = cnt > 0
        LP[ok] /= cnt[ok][:, None]; TOP[ok] /= cnt[ok][:, None]
        best = np.array(list(PROFILES))[LP[ok].argmax(1)]
        u, c = np.unique(best, return_counts=True)
        print(f"[{label}] {ok.sum():,} 盤、平均每盤 {cnt[ok].mean():.1f} 手（{time.time() - t0:.0f} 秒）；"
              f"每盤最像的設定：{dict(zip(u, c))}", flush=True)
        return np.concatenate([LP, TOP], 1).astype(np.float32), cnt

    names = np.array([f"lp_{p}" for p in PROFILES] + [f"top_{p}" for p in PROFILES])
    if a.calib:
        games, pick = calib_games(a.calib_per_rank)
        if a.limit:
            games, pick = games[:a.limit], pick.iloc[:a.limit]
        X, cnt = run("calib", games)
        np.savez(os.path.join(out_dir, f"{pre}calib{suffix}.npz"), X=X, cnt=cnt, rank=pick["rank"].values,
                 player=pick.player_id.values, color=pick.color.values, hd=pick.hd.values, start=pick.start.values, names=names)
    for exam in exams:
        cands, qids, games, owner, colors, is_q = explore_t2.load_exam(exam)
        if a.limit:
            games, owner, is_q = games[:a.limit], owner[:a.limit], is_q[:a.limit]
        X, cnt = run(exam, games)
        np.savez(os.path.join(out_dir, f"{pre}{exam}{suffix}.npz"), X=X, cnt=cnt, owner=owner, is_q=is_q,
                 cands=np.array(cands), qids=np.array(qids), names=names)
    print(f"全部完成（第 {sk + 1}/{sn} 份），結果在 results/kg_rank/")


if __name__ == "__main__":
    main()
