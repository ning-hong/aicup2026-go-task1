"""訓練「讀棋譜順序」的模型（seq_model.py 的 SeqStyleNet），從零開始。

訓練題目和 run5 一樣是「模擬考」（共用 train_episodic.py 的抽樣和 loss）：
  每一步抽 --players 個人、每人 --games 盤；每盤棋要和「同一人另外幾盤的平均」最像、和其他人都不像。
  一半的批次只從同一個棋力等級抽人；另外也猜棋力（比重 --rank-weight）。
用的玩家、排除的玩家和 run5 完全一樣（t2 假考卷的考生都沒看過）。

和 run5 不同的地方：
  - 輸入是落子座標的序列（前 --max-len 手），不是棋盤平面，所以資料準備幾乎不花時間
  - 權重移動平均（EMA）：另外存一份「最近權重的平均」，通常比最後一步的權重穩、考得好一點。
    每輪兩份都考 t2_seed0，比較好的那份存成 best.pt
  - 防死背：一半的棋只讀前 32～128 手（--trunc-p），每個字有 10% 機率被遮住（--mask-p）

用法（在 Task1_Project/ 底下、已啟用 .venv）：
  python3 src/CNN_workspace/train_seq.py --name seq1 --bench 30             # 先測速度
  caffeinate -i python3 src/CNN_workspace/train_seq.py --name seq1 --epochs N
  caffeinate -i python3 src/CNN_workspace/train_seq.py --name seq1 --resume  # 中斷後接著跑
  在 NVIDIA GPU（例如 Kaggle）上加 --amp：用半精度（float16）計算，快很多、也省記憶體。
練完用 seq_predict.py 算分數表，之後 ensemble.py 就能用 --runs seq1。

--loss pair（11/17 新增，預設仍是 proto，舊模型不受影響）：
  proto：每盤棋要和「同一人另外幾盤的平均」最像。
  pair ：每盤棋要和「同一人的某一盤」最像（盤對盤），和考試時的盤對盤比對（experiments/pair_pool.py）一致。
  用 pair 時 best.pt 改用盤對盤的考試分數挑；log.csv 最後一欄 exam_pair 兩種 loss 都會記。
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
from seq_model import SeqStyleNet, encode_seq, embed_games_seq


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="seq1")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--steps", type=int, default=2000, help="每輪幾步")
    ap.add_argument("--players", type=int, default=128, help="每批抽幾個人")
    ap.add_argument("--games", type=int, default=4, help="每人幾盤")
    ap.add_argument("--min-games", type=int, default=4)
    ap.add_argument("--same-rank-frac", type=float, default=0.5)
    ap.add_argument("--rank-weight", type=float, default=0.3)
    ap.add_argument("--max-len", type=int, default=128, help="每盤讀前幾手")
    ap.add_argument("--d", type=int, default=256, help="每個字的向量長度")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--ff", type=int, default=1024)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--trunc-p", type=float, default=0.5, help="訓練時幾成的棋只讀前 32～max-len 手")
    ap.add_argument("--mask-p", type=float, default=0.1, help="訓練時每個字被遮住的機率")
    ap.add_argument("--scale", type=float, default=10.0)
    ap.add_argument("--loss", choices=["proto", "pair"], default="proto",
                    help="proto = 和同一人其他盤的平均比（seq1～3）；pair = 和同一人的每一盤各自比、取最像的（盤對盤）")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--ema", type=float, default=0.999, help="權重移動平均的保留比例（0 = 不用）")
    ap.add_argument("--exam", default="t2_seed0")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", action="store_true", help="半精度訓練（只在 NVIDIA GPU 上有效；Mac 上會自動忽略）")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--bench", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


class SeqRows(Dataset):
    def __init__(self, df, max_len, trunc_p, mask_p):
        self.starts = df.start.values.astype(np.int64)
        self.lens = df.n_moves.values.astype(np.int64)
        self.colors = df.color.values
        self.ranks = df["rank"].map(RANK_OF).values.astype(np.int64)
        self.max_len, self.trunc_p, self.mask_p = max_len, trunc_p, mask_p
        self.moves = self.rng = None

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, i):
        if self.moves is None:
            self.moves = load_moves()
            self.rng = np.random.default_rng()
        s = self.starts[i]
        n = min(self.lens[i], self.max_len)
        mv = np.asarray(self.moves[s:s + n], dtype=np.int64)
        tok, who, n, col = encode_seq(mv, self.colors[i], self.max_len, self.rng, self.trunc_p, self.mask_p)
        return torch.from_numpy(tok), torch.from_numpy(who), n, col, int(self.ranks[i])


def pair_loss(e, P, M, scale):
    """盤對盤的對比 loss。e：(P*M, D) 棋風向量（未縮放），同一個人的 M 盤排在一起。回傳 (loss, P 選 1 的正確率)。
    每盤棋對每個人的分數 = 那個人「每一盤」的 cosine 取「平滑的最大值」（logsumexp；自己那個人不算自己這盤）。
    只要和同一人的其中一盤很像就夠了，不要求和他的每一盤都像（一個人可以有好幾套開局）。"""
    z = F.normalize(e.float(), dim=1)
    N = P * M
    sim = scale * (z @ z.T)                                                       # (N, N) 盤對盤
    sim = sim.masked_fill(torch.eye(N, dtype=torch.bool, device=z.device), float("-inf"))   # 不和自己比
    logits = torch.logsumexp(sim.view(N, P, M), dim=2)                            # 每個人：他的 M 盤取平滑最大值
    who = torch.arange(P, device=z.device).repeat_interleave(M)
    return F.cross_entropy(logits, who), (logits.argmax(1) == who).float().mean()


def pair_table(Eq, oq, nq, Eg, og, nc, k=1):
    """盤對盤分數表：題目的每一盤只留每位候選人最像的 k 盤，再照題目平均。"""
    Pm = Eq @ Eg.T
    T = np.zeros((len(Eq), nc), dtype=np.float32)
    for c in range(nc):
        T[:, c] = np.sort(Pm[:, og == c], axis=1)[:, ::-1][:, :k].mean(1)
    return np.stack([T[oq == i].mean(0) for i in range(nq)])


def exam_score_seq(model, exam, dev, rank_of_player):
    """舊做法考 t2 假考卷（候選人、題目各自平均、cosine、不做一對一配對）；另外算猜棋力的正確率。"""
    from explore_t2 import load_exam, centroids
    from score import score_predictions, load_answers
    cands, qids, games, owner, colors, is_q = load_exam(exam)
    E, R = embed_games_seq(model, games, dev)
    g, q = ~is_q, is_q
    S = centroids(E[q], owner[q], len(qids)) @ centroids(E[g], owner[g], len(cands)).T
    order = np.argsort(-S, axis=1)[:, :5]
    pred = {qids[i]: [cands[j] for j in order[i]] for i in range(len(qids))}
    answers, ng = load_answers(os.path.join(ROOT, "val", exam))
    res = score_predictions(pred, answers, ng)
    Sp = pair_table(E[q], owner[q], len(qids), E[g], owner[g], len(cands))        # 盤對盤（留最像的 1 盤）
    op = np.argsort(-Sp, axis=1)[:, :5]
    res["pair"] = score_predictions({qids[i]: [cands[j] for j in op[i]] for i in range(len(qids))}, answers, ng)["overall"]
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
        keep_cli = {"resume", "device", "workers", "log_every", "name", "amp"}
        for k, v in ck_last["args"].items():
            if k not in keep_cli and hasattr(a, k):
                setattr(a, k, v)                          # 接著跑時沿用原本的設定
    a.n_ranks = len(RANKS) if a.rank_weight > 0 else 0
    a.kind = "seq"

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
          f"t2 假考卷用的 {info['t2_pool']} 位）；每盤讀前 {a.max_len} 手")
    if len(players) < a.players:
        raise SystemExit(f"玩家只有 {len(players)} 位，不夠一批 {a.players} 人")
    sampler = EpisodeSampler(df, players, a.players, a.games, a.steps, a.same_rank_frac, a.seed)
    ds = SeqRows(df, a.max_len, a.trunc_p, a.mask_p)
    dl = DataLoader(ds, batch_sampler=sampler, num_workers=a.workers, persistent_workers=a.workers > 0)

    # ---------------------------------------------------------------- 模型
    model = SeqStyleNet(d=a.d, layers=a.layers, heads=a.heads, ff=a.ff, max_len=a.max_len,
                        n_ranks=a.n_ranks, dropout=a.dropout).to(dev)
    ema = copy.deepcopy(model).eval() if a.ema > 0 else None
    for p in (ema.parameters() if ema is not None else []):
        p.requires_grad_(False)
    log_scale = torch.nn.Parameter(torch.tensor(math.log(a.scale), device=dev))
    decay = [p for p in model.parameters() if p.dim() >= 2]          # 矩陣類的權重做 weight decay
    no_decay = [p for p in model.parameters() if p.dim() < 2]        # 偏差值、LayerNorm 不做
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.weight_decay},
                             {"params": no_decay + [log_scale], "weight_decay": 0.0}], lr=a.lr)
    total = a.steps * a.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, a.warmup, total))
    n_par = sum(p.numel() for p in model.parameters())
    B = a.players * a.games
    print(f"[模型] Transformer {a.layers} 層、每個字 {a.d} 維、{a.heads} 個注意力頭，共 {n_par:,} 個參數；"
          f"學習率 {a.lr:g}；EMA {a.ema:g}")
    print(f"[計畫] {a.epochs} 輪 × 每輪 {a.steps:,} 步；每步 {a.players} 人 × {a.games} 盤 = {B} 盤")

    # 半精度：前向計算用 float16（CUDA），loss 和權重仍是 float32；GradScaler 防止梯度太小變成 0
    use_amp = a.amp and dev.type in ("cuda", "cpu")
    amp_ctx = (lambda: torch.autocast(device_type=dev.type, dtype=torch.float16 if dev.type == "cuda" else torch.bfloat16)) \
        if use_amp else contextlib.nullcontext
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and dev.type == "cuda")
    if a.amp and not use_amp:
        print(f"[半精度] {dev.type} 上不支援，照一般精度跑")
    if dev.type == "cuda":
        print(f"[GPU] {torch.cuda.get_device_name(0)}；半精度 {'開' if use_amp else '關'}")

    loss_fn = pair_loss if a.loss == "pair" else episode_loss
    key = "pair" if a.loss == "pair" else "overall"          # 挑 best.pt 用哪個考試分數
    print(f"[loss] {a.loss}；best.pt 用「{'盤對盤' if key == 'pair' else '平均後比'}」的考試分數挑")

    def train_step(tok, who, n, col, r):
        tok, who, n, col, r = (t.to(dev, non_blocking=True) for t in (tok, who, n, col, r))
        with amp_ctx():
            e = model.embed(tok, who, n, col)                 # 模型本體用半精度（如果有開）
        e = e.float()                                         # loss 一律用一般精度算，比較穩
        loss_p, acc = loss_fn(e, a.players, a.games, log_scale.exp().clamp(max=50))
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
        ep = dt * a.steps + 60
        print(f"[測速] 每步 {dt:.2f} 秒 = 每秒 {B / dt:,.0f} 盤")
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
                                    "exam_n1", "exam_n5", "rank_game", "rank_player", "lr_end", "minutes", "exam_pair"])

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
        res = exam_score_seq(model, a.exam, dev, rank_of_player)
        res_e = exam_score_seq(ema, a.exam, dev, rank_of_player) if ema is not None else None
        use_ema = res_e is not None and res_e[key] > res[key]
        bestres = res_e if use_ema else res
        minutes = (time.time() - t0) / 60
        print(f"  訓練：loss {m[0]:.3f}、{a.players} 選 1 正確率 {m[1]:.1%}、猜棋力 {m[2]:.1%}")
        line = f"  考 {a.exam}（只用這個模型、不加 Naive Bayes）：{res['overall']:.4f}"
        if res_e is not None:
            line += f"｜EMA 權重：{res_e['overall']:.4f}"
        line += f"（較好那份 n1 {bestres['n1']:.4f}、n5 {bestres['n5']:.4f}）｜盤對盤：{bestres['pair']:.4f}"
        if "rank_game" in bestres:
            line += f"｜猜棋力：每盤 {bestres['rank_game']:.1%}、每人 10 盤平均 {bestres['rank_player']:.1%}"
        print(line + f"　本輪 {minutes:.0f} 分鐘")
        is_best = bestres[key] > best
        best = max(best, bestres[key])
        save(last_path, epoch, model, res, full=True, used_ema=False)
        if is_best:
            save(best_path, epoch, ema if use_ema else model, bestres, full=False, used_ema=use_ema)
        with open(os.path.join(out_dir, "log.csv"), "a", newline="") as f:
            csv.writer(f).writerow([epoch] + [f"{x:.4f}" for x in m] + [f"{log_scale.exp().item():.2f}",
                                   f"{res['overall']:.4f}", f"{res_e['overall'] if res_e else float('nan'):.4f}",
                                   f"{bestres['n1']:.4f}", f"{bestres['n5']:.4f}",
                                   f"{bestres.get('rank_game', float('nan')):.4f}",
                                   f"{bestres.get('rank_player', float('nan')):.4f}",
                                   f"{sched.get_last_lr()[0]:.2e}", f"{minutes:.1f}", f"{bestres['pair']:.4f}"])
        print(f"  已存檔：last.pt{'、best.pt（目前最好，用' + ('EMA' if use_ema else '一般') + '權重）' if is_best else ''}")

    print(f"\n訓練完成，共 {fmt_time(time.time() - t_run)}。{a.exam} 最好 {best:.4f}。")
    print(f"下一步：python3 src/CNN_workspace/seq_predict.py --run {a.name} --exams t2_seed0 t2_seed1 t2_seed2 --official")


if __name__ == "__main__":
    main()
