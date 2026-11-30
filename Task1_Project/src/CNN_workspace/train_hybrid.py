"""訓練混合模型（hybrid_model.py 的 HybridNet）：每一手 CNN 看棋形 → Transformer 讀順序。

訓練題目和 seq 系列一樣是「模擬考」（共用 train_episodic.py 的抽樣和 loss），用的玩家也一樣。
  每一步抽 --players 個人、每人 --games 盤；每盤隨機取一段連續的 --k 手（本人的手），
  每盤棋要和「同一人另外幾盤的平均」最像、和其他人都不像。

和 train_seq.py 不同的地方：
  - 每一手都畫成棋盤平面、過 CNN（比 seq 慢很多，建議在 Kaggle 的 GPU 上跑，加 --amp）
  - CNN 接著 --init 指定的模型（預設 run4）；CNN 的學習率是其他部分的 --cnn-lr-mult 倍（預設 0.2），
    避免一開始就把已經學好的「看棋形」能力弄亂
  - 每輪考 t2_seed0 時，每盤取前 --exam-windows 段（每段 k 手）平均，省時間；
    正式考試（seq_predict.py）預設取 4 段
  - --open-p：每盤有這個機率「從本人第 0 手（開局）開始取」，其餘隨機挑起點。
    開局是認人最強的線索，考試也是從開局取，這樣訓練和考試比較一致（hybrid1 是 0，hybrid2 起用 0.5）

用法（在 Task1_Project/ 底下）：
  python src/CNN_workspace/train_hybrid.py --name hybrid1 --bench 20 --amp     # 先測速度
  python src/CNN_workspace/train_hybrid.py --name hybrid1 --epochs N --amp
  hybrid2：python src/CNN_workspace/train_hybrid.py --name hybrid2 --init run2 --open-p 0.5 --players 32 --games 6 --epochs 8 --amp
練完用 seq_predict.py 算分數表（它會自動認出這是混合模型），之後 ensemble.py 就能用 --runs hybrid1。
"""
import argparse, contextlib, copy, csv, json, math, os, sys, time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)
from common import ROOT, DATA, load_moves
from model import pick_device
from train_episodic import build_pool, EpisodeSampler, episode_loss, RANKS, RANK_OF, fmt_time, lr_factor
from hybrid_model import HybridNet, encode_window, embed_games_hybrid


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="hybrid1")
    ap.add_argument("--init", default="run4", help="CNN 從哪個模型接著練（none = 從零開始）")
    ap.add_argument("--features", type=int, choices=[1, 2], default=2, help="只在 --init none 時用")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--steps", type=int, default=2000, help="每輪幾步")
    ap.add_argument("--players", type=int, default=48, help="每批抽幾個人")
    ap.add_argument("--games", type=int, default=4, help="每人幾盤")
    ap.add_argument("--min-games", type=int, default=4)
    ap.add_argument("--same-rank-frac", type=float, default=0.5)
    ap.add_argument("--rank-weight", type=float, default=0.3)
    ap.add_argument("--k", type=int, default=32, help="每盤取連續幾手（本人的手）")
    ap.add_argument("--open-p", type=float, default=0.5, help="每盤從開局（本人第 0 手）開始取的機率；其餘隨機挑起點")
    ap.add_argument("--exam-windows", type=int, default=2, help="每輪考試時每盤取幾段")
    ap.add_argument("--cnn-lr-mult", type=float, default=0.2, help="CNN 部分的學習率倍數")
    ap.add_argument("--d", type=int, default=256, help="Transformer 每個字的向量長度")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--ff", type=int, default=1024)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--scale", type=float, default=10.0)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--ema", type=float, default=0.999, help="權重移動平均的保留比例（0 = 不用）")
    ap.add_argument("--exam", default="t2_seed0")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", action="store_true", help="半精度訓練（只在 NVIDIA GPU 上有效；Mac 上會自動忽略）")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--bench", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


class HybridRows(Dataset):
    """第 i 筆 = 第 i 盤棋隨機一段連續 k 手的 (平面, 第幾手, 實際手數, 執色, 棋力)。"""

    def __init__(self, df, k, fv, open_p=0.0):
        self.starts = df.start.values.astype(np.int64)
        self.lens = df.n_moves.values.astype(np.int64)
        self.colors = df.color.values
        self.ranks = df["rank"].map(RANK_OF).values.astype(np.int64)
        self.k, self.fv, self.open_p = k, fv, open_p
        self.moves = self.rng = None

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, i):
        if self.moves is None:
            self.moves = load_moves()
            self.rng = np.random.default_rng()
        s = self.starts[i]
        mv = np.asarray(self.moves[s:s + self.lens[i]], dtype=np.int64)
        start = 0 if self.rng.random() < self.open_p else None          # None = 隨機挑起點
        x, p, n = encode_window(mv, self.colors[i], self.k, self.fv, start=start, rng=self.rng)
        return torch.from_numpy(x), torch.from_numpy(p), n, (0 if self.colors[i] == "B" else 1), int(self.ranks[i])


def exam_score_seq(model, exam, dev, rank_of_player, windows=2, workers=4):
    """舊做法考 t2 假考卷（候選人、題目各自平均、cosine、不做一對一配對）；另外算猜棋力的正確率。"""
    from explore_t2 import load_exam, centroids
    from score import score_predictions, load_answers
    cands, qids, games, owner, colors, is_q = load_exam(exam)
    E, R = embed_games_hybrid(model, games, dev, windows=windows, workers=workers)
    g, q = ~is_q, is_q
    S = centroids(E[q], owner[q], len(qids)) @ centroids(E[g], owner[g], len(cands)).T
    order = np.argsort(-S, axis=1)[:, :5]
    pred = {qids[i]: [cands[j] for j in order[i]] for i in range(len(qids))}
    answers, ng = load_answers(os.path.join(ROOT, "val", exam))
    res = score_predictions(pred, answers, ng)
    if R is not None:
        truth = np.array([RANK_OF.get(rank_of_player.get(cands[o], ""), -1) for o in owner[g]])
        ok = truth >= 0
        gp = R[g].argmax(1)
        res["rank_game"] = float((gp[ok] == truth[ok]).mean()) if ok.any() else float("nan")
        P = np.zeros((len(cands), R.shape[1]))
        np.add.at(P, owner[g], R[g])
        ct = np.array([RANK_OF.get(rank_of_player.get(c, ""), -1) for c in cands])
        res["rank_player"] = float((P.argmax(1)[ct >= 0] == ct[ct >= 0]).mean()) if (ct >= 0).any() else float("nan")
    return res


def main():
    a = parse_args()
    torch.manual_seed(a.seed)
    dev = pick_device(a.device)
    out_dir = os.path.join(ROOT, "results", "cnn", a.name)
    last_path, best_path = os.path.join(out_dir, "last.pt"), os.path.join(out_dir, "best.pt")
    print(f"裝置：{dev}　存檔位置：{out_dir}")
    if not a.bench and not a.resume and not a.overwrite and os.path.exists(last_path):
        raise SystemExit(f"\n{out_dir} 裡已經有訓練結果了，為了不蓋掉它，這次不開始。\n"
                         f"  - 要接著上次的進度跑：加 --resume\n"
                         f"  - 要另外訓練一個新的：換名字，例如 --name seq2\n"
                         f"  - 確定要從頭重練、蓋掉舊的：加 --overwrite")
    ck_last = None
    if a.resume:
        if not os.path.exists(last_path):
            raise SystemExit(f"找不到 {last_path}，沒辦法接著跑")
        ck_last = torch.load(last_path, map_location="cpu", weights_only=False)
        ck_last["args"].setdefault("open_p", 0.0)                 # hybrid1 存檔時還沒有這個選項（等於 0）
        keep_cli = {"resume", "device", "workers", "log_every", "name", "amp"}
        for k, v in ck_last["args"].items():
            if k not in keep_cli:
                setattr(a, k, v)                          # 接著跑時沿用原本的設定（含 CNN 的大小）
    a.n_ranks = len(RANKS) if a.rank_weight > 0 else 0
    a.kind = "hybrid"
    init_ck = None
    if ck_last is None and a.init != "none":
        init_ck = torch.load(os.path.join(ROOT, "results", "cnn", a.init, "best.pt"), map_location="cpu",
                             weights_only=False)
        ia = init_ck["args"]
        a.features, a.channels, a.blocks = ia.get("features", 1), ia["channels"], ia["blocks"]
    elif ck_last is None:
        a.channels, a.blocks = 64, 6

    # ---------------------------------------------------------------- 資料
    df, _, info = build_pool(a.min_games)
    df = df[df.n_moves >= 10]                                   # 太短的棋（不到 10 手）不拿來訓練
    cnt = df.groupby("player_id").size()
    keep = set(cnt[cnt >= max(a.games, a.min_games)].index)
    df = df[df.player_id.isin(keep)]
    players = sorted(keep)
    rank_of_player = dict(zip(*pd.read_csv(os.path.join(DATA, "index.csv"), usecols=["player_id", "rank"])
                              .drop_duplicates("player_id").values.T))
    print(f"[資料] 訓練玩家 {len(players):,} 位、{len(df):,} 盤（和 run5 同一批人；排除驗證玩家 {info['val']} 位、"
          f"t2 假考卷用的 {info['t2_pool']} 位）；每盤取連續 {a.k} 手（本人的手），"
          f"{a.open_p:.0%} 從開局開始取")
    if len(players) < a.players:
        raise SystemExit(f"玩家只有 {len(players)} 位，不夠一批 {a.players} 人")
    sampler = EpisodeSampler(df, players, a.players, a.games, a.steps, a.same_rank_frac, a.seed)
    ds = HybridRows(df, a.k, a.features, a.open_p)
    dl = DataLoader(ds, batch_sampler=sampler, num_workers=a.workers, persistent_workers=a.workers > 0)

    # ---------------------------------------------------------------- 模型
    model = HybridNet(fv=a.features, channels=a.channels, blocks=a.blocks, d=a.d, layers=a.layers,
                      heads=a.heads, ff=a.ff, n_ranks=a.n_ranks, dropout=a.dropout)
    if init_ck is not None:
        sd = {k: v for k, v in init_ck["model"].items() if not k.startswith(("classifier.", "rank_head."))}
        missing, unexpected = model.cnn.load_state_dict(sd, strict=False)
        bad = [k for k in missing if not k.startswith(("classifier.", "rank_head."))] + list(unexpected)
        if bad:
            raise SystemExit(f"{a.init} 的權重和 CNN 對不上：{bad[:5]}")
        print(f"[接著練] CNN 沿用 {a.init}（第 {init_ck['epoch']} 輪、特徵第 {a.features} 版）的權重")
    model = model.to(dev)
    model.k = a.k
    ema = copy.deepcopy(model).eval() if a.ema > 0 else None
    for p in (ema.parameters() if ema is not None else []):
        p.requires_grad_(False)
    log_scale = torch.nn.Parameter(torch.tensor(math.log(a.scale), device=dev))
    cnn_ids = {id(p) for p in model.cnn.parameters()}
    groups = []
    for is_cnn in (True, False):
        ps = [p for p in model.parameters() if (id(p) in cnn_ids) == is_cnn]
        lr = a.lr * (a.cnn_lr_mult if is_cnn else 1.0)
        groups.append({"params": [p for p in ps if p.dim() >= 2], "weight_decay": a.weight_decay, "lr": lr})
        groups.append({"params": [p for p in ps if p.dim() < 2], "weight_decay": 0.0, "lr": lr})
    groups.append({"params": [log_scale], "weight_decay": 0.0, "lr": a.lr})
    opt = torch.optim.AdamW(groups, lr=a.lr)
    total = a.steps * a.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, a.warmup, total))
    n_par = sum(p.numel() for p in model.parameters())
    B = a.players * a.games
    print(f"[模型] CNN（{a.blocks} 塊、{a.channels} 通道）+ Transformer {a.layers} 層、{a.d} 維、{a.heads} 頭，"
          f"共 {n_par:,} 個參數；學習率 {a.lr:g}（CNN × {a.cnn_lr_mult:g}）；EMA {a.ema:g}")
    print(f"[計畫] {a.epochs} 輪 × 每輪 {a.steps:,} 步；每步 {a.players} 人 × {a.games} 盤 × {a.k} 手 "
          f"= {B * a.k:,} 手過 CNN")

    # 半精度：前向計算用 float16（CUDA），loss 和權重仍是 float32；GradScaler 防止梯度太小變成 0
    use_amp = a.amp and dev.type in ("cuda", "cpu")
    amp_ctx = (lambda: torch.autocast(device_type=dev.type, dtype=torch.float16 if dev.type == "cuda" else torch.bfloat16)) \
        if use_amp else contextlib.nullcontext
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and dev.type == "cuda")
    if a.amp and not use_amp:
        print(f"[半精度] {dev.type} 上不支援，照一般精度跑")
    if dev.type == "cuda":
        print(f"[GPU] {torch.cuda.get_device_name(0)}；半精度 {'開' if use_amp else '關'}")

    def train_step(x, p, n, col, r):
        x, p, n, col, r = (t.to(dev, non_blocking=True) for t in (x, p, n, col, r))
        with amp_ctx():
            e = model.embed(x, p, n, col)                 # 模型本體用半精度（如果有開）
        e = e.float()                                         # loss 一律用一般精度算，比較穩
        loss_p, acc = episode_loss(e, a.players, a.games, log_scale.exp().clamp(max=50))
        loss = loss_p
        ra = torch.zeros((), device=dev)
        if model.rank_head is not None:
            rl = model.rank_head(e).float()
            loss = loss + a.rank_weight * F.cross_entropy(rl, r)
            ra = (rl.argmax(1) == r).float().mean()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        if ema is not None:
            with torch.no_grad():
                for pe, p in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(p, 1 - a.ema)
                for be, b in zip(ema.buffers(), model.buffers()):      # BatchNorm 的統計值直接照抄
                    be.copy_(b)
        return loss_p.detach(), acc.detach(), ra.detach()

    # ---------------------------------------------------------------- 測速度
    if a.bench:
        model.train()
        it = iter(dl)
        for _ in range(3):
            train_step(*next(it))
        if dev.type == "mps":
            torch.mps.synchronize()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(a.bench):
            loss, _, _ = train_step(*next(it))
        loss.item()
        dt = (time.time() - t0) / a.bench
        ep = dt * a.steps + 240
        print(f"[測速] 每步 {dt:.2f} 秒 = 每秒 {B / dt:,.0f} 盤 = 每秒 {B * a.k / dt:,.0f} 手過 CNN")
        if dev.type == "cuda":
            print(f"       GPU 記憶體最高用到 {torch.cuda.max_memory_allocated() / 2**30:.1f} GB"
                  f"（總共 {torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GB）")
        print(f"       每輪（{a.steps:,} 步 + 考一次 {a.exam}）約 {fmt_time(ep)}；{a.epochs} 輪共約 {fmt_time(ep * a.epochs)}")
        for h in (3, 6, 8, 10):
            print(f"       {h} 小時大約可以跑 {max(1, int(h * 3600 // ep))} 輪（--epochs {max(1, int(h * 3600 // ep))}）")
        return

    # ---------------------------------------------------------------- 正式訓練
    os.makedirs(out_dir, exist_ok=True)
    start_epoch, best = 1, -1.0
    if ck_last is not None:
        model.load_state_dict(ck_last["model"])
        if ema is not None:
            ema.load_state_dict(ck_last["ema"])
        log_scale.data.fill_(ck_last["log_scale"])
        opt.load_state_dict(ck_last["opt"])
        sched.load_state_dict(ck_last["sched"])
        start_epoch, best = ck_last["epoch"] + 1, ck_last["best"]
        print(f"[接著跑] 從第 {ck_last['epoch']} 輪的存檔繼續")
        if start_epoch > a.epochs:
            raise SystemExit("已經跑完所有輪數了。")
    else:
        with open(os.path.join(out_dir, "config.json"), "w") as f:
            json.dump(vars(a), f, indent=2)
        with open(os.path.join(out_dir, "log.csv"), "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "loss", "batch_acc", "rank_acc", "scale", "exam", "exam_ema",
                                    "exam_n1", "exam_n5", "rank_game", "rank_player", "lr_end", "minutes"])

    def save(path, epoch, net, res, full, used_ema):
        obj = {"epoch": epoch, "args": vars(a), "exam": a.exam, "exam_result": res, "ema_weights": used_ema,
               "train_players": players, "ranks": RANKS, "model": net.state_dict(),
               "log_scale": float(log_scale.item())}
        if full:
            obj.update(ema=ema.state_dict() if ema is not None else None, opt=opt.state_dict(),
                       sched=sched.state_dict(), best=best, model=model.state_dict())
        torch.save(obj, path + ".tmp")
        os.replace(path + ".tmp", path)

    t_run = time.time()
    for epoch in range(start_epoch, a.epochs + 1):
        model.train()
        sampler.epoch = epoch
        t0 = time.time()
        tot = torch.zeros(3, device=dev)
        win = torch.zeros(3, device=dev)
        print(f"\n=== 第 {epoch}/{a.epochs} 輪 ===")
        print(f"     步數        loss  {a.players}選1正確率  猜棋力  放大倍率  每秒盤數   已過     本輪剩餘")
        for step, batch in enumerate(dl, 1):
            v = torch.stack(train_step(*batch))
            tot += v; win += v
            if step % a.log_every == 0 or step == a.steps:
                el = time.time() - t0
                w = (step - 1) % a.log_every + 1
                m = (win / w).tolist()
                print(f"  {step:>6,}/{a.steps:<6,} {m[0]:>6.3f}  {m[1]:>10.1%}  {m[2]:>7.1%}  {log_scale.exp().item():>7.1f}"
                      f"  {step * B / el:>9,.0f}  {fmt_time(el)}  {fmt_time(el / step * (a.steps - step))}", flush=True)
                win.zero_()
        m = (tot / a.steps).tolist()
        res = exam_score_seq(model, a.exam, dev, rank_of_player, a.exam_windows, a.workers)
        res_e = exam_score_seq(ema, a.exam, dev, rank_of_player, a.exam_windows, a.workers) if ema is not None else None
        use_ema = res_e is not None and res_e["overall"] > res["overall"]
        bestres = res_e if use_ema else res
        minutes = (time.time() - t0) / 60
        print(f"  訓練：loss {m[0]:.3f}、{a.players} 選 1 正確率 {m[1]:.1%}、猜棋力 {m[2]:.1%}")
        line = f"  考 {a.exam}（只用這個模型、不加 Naive Bayes）：{res['overall']:.4f}"
        if res_e is not None:
            line += f"｜EMA 權重：{res_e['overall']:.4f}"
        line += f"（較好那份 n1 {bestres['n1']:.4f}、n5 {bestres['n5']:.4f}）"
        if "rank_game" in bestres:
            line += f"｜猜棋力：每盤 {bestres['rank_game']:.1%}、每人 10 盤平均 {bestres['rank_player']:.1%}"
        print(line + f"　本輪 {minutes:.0f} 分鐘")
        is_best = bestres["overall"] > best
        best = max(best, bestres["overall"])
        save(last_path, epoch, model, res, full=True, used_ema=False)
        if is_best:
            save(best_path, epoch, ema if use_ema else model, bestres, full=False, used_ema=use_ema)
        with open(os.path.join(out_dir, "log.csv"), "a", newline="") as f:
            csv.writer(f).writerow([epoch] + [f"{x:.4f}" for x in m] + [f"{log_scale.exp().item():.2f}",
                                   f"{res['overall']:.4f}", f"{res_e['overall'] if res_e else float('nan'):.4f}",
                                   f"{bestres['n1']:.4f}", f"{bestres['n5']:.4f}",
                                   f"{bestres.get('rank_game', float('nan')):.4f}",
                                   f"{bestres.get('rank_player', float('nan')):.4f}",
                                   f"{sched.get_last_lr()[0]:.2e}", f"{minutes:.1f}"])
        print(f"  已存檔：last.pt{'、best.pt（目前最好，用' + ('EMA' if use_ema else '一般') + '權重）' if is_best else ''}")

    print(f"\n訓練完成，共 {fmt_time(time.time() - t_run)}。{a.exam} 最好 {best:.4f}。")
    print(f"下一步：python3 src/CNN_workspace/seq_predict.py --run {a.name} --exams t2_seed0 t2_seed1 t2_seed2 --official --only-new")


if __name__ == "__main__":
    main()
