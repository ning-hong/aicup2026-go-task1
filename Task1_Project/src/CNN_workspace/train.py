"""第 4 關：正式訓練 —— 5,762 位玩家、72 萬盤棋。

訓練題目和第 3 關一樣：「這盤棋是哪一位玩家下的？」只是規模變大。
訓練完的模型存在 results/cnn/<名稱>/，第 5 關拿它算考卷上每盤棋的棋風向量。

和第 3 關（過擬合測試）不同的地方：
  - 訓練時每盤棋「隨機」抽 8 手（--k-train）：比 32 手快 4 倍；每輪抽到的手不同，
    跑幾輪下來大部分的手都看過，也不容易死背。
  - 每輪結束用監測組（同一批玩家、沒拿來訓練的棋）考一次，評估時每盤固定取 32 手（--k-eval）。
  - 學習率先暖身、再慢慢降到 0（warmup + cosine）：一開始步子小、避免亂跳，最後步子小、收斂得細。
  - 每輪結束存檔：last.pt（接著跑用）、best.pt（監測組最準的那一輪，第 5 關用）。
    中途關機或按 Ctrl+C，用 --resume 從最後存檔的那一輪接著跑。

用法（在 Task1_Project/ 底下、已啟用 .venv）：
  python3 src/CNN_workspace/train.py --bench 100          # 先測速度：跑 100 步就停，估算總時間
  caffeinate -i python3 src/CNN_workspace/train.py         # 正式訓練（caffeinate：Mac 不會睡著）
  caffeinate -i python3 src/CNN_workspace/train.py --resume # 中斷後接著跑

會產生的檔案（results/cnn/<名稱>/）：
  config.json   這次訓練的設定        players.txt  標籤 i 對應的玩家 ID（第 i 行）
  log.csv       每輪的 loss、正確率   last.pt      最新一輪（含優化器狀態，可接著跑）
  best.pt       監測組最準的一輪（只有模型，第 5 關用）
"""
import argparse, contextlib, csv, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))   # 上一層 src/：common.py、sgf_utils.py
sys.path.insert(0, _HERE)                    # 同一層 CNN_workspace/：go_board.py、dataset.py
from common import ROOT
from dataset import build_splits, GameDataset, n_planes
from model import StyleNet, pick_device, count_params


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="run1", help="這次訓練的名稱（存檔資料夾名）")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--k-train", type=int, default=8, help="訓練時每盤隨機抽幾手")
    ap.add_argument("--k-eval", type=int, default=32, help="評估時每盤固定取幾手")
    ap.add_argument("--batch", type=int, default=128, help="每批幾盤")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--features", type=int, choices=[1, 2], default=1,
                    help="輸入特徵版本：1 = 原本 7 張（run1～run3）；2 = 20 張（多了氣、這手的後果、更長的歷史）")
    ap.add_argument("--loss", choices=["ce", "cosface"], default="ce",
                    help="ce：一般分類（run1、run2）；cosface：分數用 cosine，正確答案要多贏 margin")
    ap.add_argument("--scale", type=float, default=30.0, help="CosFace：cosine 乘上多少再算 loss")
    ap.add_argument("--margin", type=float, default=0.2, help="CosFace：正確答案的 cosine 要先扣掉多少")
    ap.add_argument("--warmup", type=int, default=500, help="暖身步數")
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--monitor-games", type=int, default=10000, help="每輪評估用幾盤監測組（0 = 全部）")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", action="store_true", help="半精度加速（只在 NVIDIA/CUDA 上有效，Colab 用）")
    ap.add_argument("--resume", action="store_true", help="從 results/cnn/<名稱>/last.pt 接著跑")
    ap.add_argument("--overwrite", action="store_true", help="確定要從頭重練、蓋掉同名的舊結果")
    ap.add_argument("--bench", type=int, default=0, help="只跑這麼多步測速度，不存檔")
    ap.add_argument("--limit-train", type=int, default=0, help="只用這麼多盤訓練（測試程式用）")
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def lr_factor(step, warmup, total):
    """學習率的倍率：前 warmup 步從 0 線性升到 1，之後照 cosine 曲線慢慢降到 0。"""
    if step < warmup:
        return (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return 0.5 * (1 + math.cos(math.pi * p))


def fmt_time(sec):
    sec = int(sec)
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def to_logits(out, y, a, train):
    """把模型輸出變成算 loss 用的分數。
    ce：輸出本身就是分數。
    cosface：輸出是 cosine；乘上 scale 放大差距，訓練時正確答案先扣掉 margin，
             等於要求「正確答案的 cosine 要比別人多贏 margin 才算贏」，逼同一人的向量擠得更緊。"""
    if a.loss != "cosface":
        return out
    if train:
        out = out - a.margin * F.one_hot(y, out.shape[1]).to(out.dtype)
    return a.scale * out


@torch.no_grad()
def evaluate(model, loader, dev, amp_ctx, a):
    """回傳 (loss, top-1 正確率, top-5 正確率)。top-5 = 正確答案在模型前 5 名裡。"""
    model.eval()
    tot_loss = top1 = top5 = n = 0
    for x, y in loader:
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        with amp_ctx():
            logits = model(x)
        logits = to_logits(logits.float(), y, a, train=False)
        tot_loss += F.cross_entropy(logits, y, reduction="sum").item()
        top = logits.topk(5, dim=1).indices
        top1 += (top[:, 0] == y).sum().item()
        top5 += (top == y[:, None]).any(1).sum().item()
        n += len(y)
    return tot_loss / n, top1 / n, top5 / n


def main():
    a = parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = pick_device(a.device)
    out_dir = os.path.join(ROOT, "results", "cnn", a.name)
    print(f"裝置：{dev}　存檔位置：{out_dir}")
    # 防呆：同名資料夾已經有訓練結果，又沒說要接著跑或覆蓋 → 不准開始，避免蓋掉好幾小時的成果
    if (not a.bench and not a.resume and not a.overwrite
            and os.path.exists(os.path.join(out_dir, "last.pt"))):
        raise SystemExit(f"\n{out_dir} 裡已經有訓練結果了，為了不蓋掉它，這次不開始。\n"
                         f"  - 要接著上次的進度跑：加 --resume\n"
                         f"  - 要另外訓練一個新的：換名字，例如 --name run2\n"
                         f"  - 確定要從頭重練、蓋掉舊的：加 --overwrite")

    # ---------------------------------------------------------------- 資料
    sp = build_splits()
    players = sp["players"]
    tr_rows, tr_lab = sp["train_rows"], sp["train_labels"]
    if a.limit_train:
        pick = rng.choice(len(tr_rows), size=min(a.limit_train, len(tr_rows)), replace=False)
        tr_rows, tr_lab = tr_rows[pick], tr_lab[pick]
    mo_rows, mo_lab = sp["monitor_rows"], sp["monitor_labels"]
    if a.monitor_games and a.monitor_games < len(mo_rows):
        pick = np.random.default_rng(123).choice(len(mo_rows), size=a.monitor_games, replace=False)
        mo_rows, mo_lab = mo_rows[pick], mo_lab[pick]       # 固定同一批，每輪才比得出進步
    print(f"[資料] {len(players):,} 位玩家；訓練 {len(tr_rows):,} 盤（每盤隨機 {a.k_train} 手）；"
          f"監測 {len(mo_rows):,} 盤（每盤固定 {a.k_eval} 手）")

    cuda = dev.type == "cuda"
    kw = dict(num_workers=a.workers, persistent_workers=a.workers > 0, pin_memory=cuda)
    train_dl = DataLoader(GameDataset(tr_rows, tr_lab, k=a.k_train, train=True, fv=a.features),
                          batch_size=a.batch, shuffle=True, drop_last=True, **kw)
    mon_dl = DataLoader(GameDataset(mo_rows, mo_lab, k=a.k_eval, train=False, fv=a.features),
                        batch_size=64, shuffle=False, **kw)

    # ---------------------------------------------------------------- 模型與優化器
    model = StyleNet(n_classes=len(players), channels=a.channels, blocks=a.blocks,
                     head="cosine" if a.loss == "cosface" else "linear", in_planes=n_planes(a.features)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    steps_per_epoch = len(train_dl)
    total_steps = steps_per_epoch * a.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, a.warmup, total_steps))
    use_amp = a.amp and cuda
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)

    def amp_ctx():
        if use_amp:
            return torch.autocast("cuda", dtype=amp_dtype)
        return contextlib.nullcontext()

    print(f"[模型] {a.blocks} 個殘差塊、{a.channels} 層，共 {count_params(model):,} 個參數"
          f"{'；半精度 ' + str(amp_dtype).split('.')[-1] if use_amp else ''}"
          f"{f'；CosFace（scale {a.scale:g}、margin {a.margin:g}）' if a.loss == 'cosface' else ''}"
          f"；輸入特徵第 {a.features} 版（每手 {n_planes(a.features)} 張平面）")
    print(f"[計畫] {a.epochs} 輪 × 每輪 {steps_per_epoch:,} 步（每步 {a.batch} 盤 × {a.k_train} 手"
          f" = {a.batch * a.k_train:,} 手）")

    start_epoch, best_acc = 1, -1.0
    last_path, best_path = os.path.join(out_dir, "last.pt"), os.path.join(out_dir, "best.pt")
    if a.resume:
        if not os.path.exists(last_path):
            raise SystemExit(f"找不到 {last_path}，沒辦法接著跑")
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best_acc = ck["epoch"] + 1, ck["best_acc"]
        print(f"[接著跑] 從第 {ck['epoch']} 輪的存檔繼續，下一輪是第 {start_epoch} 輪")
        if start_epoch > a.epochs:
            raise SystemExit("已經跑完所有輪數了。要多跑幾輪，請用新的 --name 重新訓練。")

    # ---------------------------------------------------------------- 一步訓練
    def train_step(x, y):
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        with amp_ctx():
            out = model(x)                                      # 1. 猜
            loss = F.cross_entropy(to_logits(out.float(), y, a, train=True), y)   # 2. 和答案比
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()                           # 3. 算每個參數該往哪調
        scaler.step(opt)                                        # 4. 調一小步
        scaler.update()
        sched.step()                                            #    學習率照計畫變化
        return loss.detach(), (out.argmax(1) == y).sum()

    # ---------------------------------------------------------------- 測速度模式
    if a.bench:
        model.train()
        it = iter(train_dl)
        for _ in range(5):                                      # 前幾步含啟動時間，不計
            train_step(*next(it))
        if dev.type == "mps":
            torch.mps.synchronize()
        t0 = time.time()
        for _ in range(a.bench):
            loss, _ = train_step(*next(it))
        loss.item()                                             # 等 GPU 算完再停表
        dt = (time.time() - t0) / a.bench
        pos = a.batch * a.k_train / dt
        epoch_sec = dt * steps_per_epoch
        eval_sec = len(mo_rows) * a.k_eval / (pos * 3)          # 評估只算「猜」，約訓練的 1/3 計算量
        print(f"[測速] 每步 {dt:.3f} 秒 = 每秒訓練 {pos:,.0f} 手")
        print(f"       每輪約 {fmt_time(epoch_sec)}（+ 評估約 {fmt_time(eval_sec)}）；"
              f"{a.epochs} 輪共約 {fmt_time((epoch_sec + eval_sec) * a.epochs)}")
        return

    # ---------------------------------------------------------------- 正式訓練
    os.makedirs(out_dir, exist_ok=True)
    if not a.resume:
        with open(os.path.join(out_dir, "config.json"), "w") as f:
            json.dump(vars(a), f, indent=2)
        with open(os.path.join(out_dir, "players.txt"), "w") as f:
            f.write("\n".join(players) + "\n")
        with open(os.path.join(out_dir, "log.csv"), "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "train_acc", "mon_loss", "mon_acc",
                                    "mon_top5", "lr_end", "minutes"])

    t_run = time.time()
    for epoch in range(start_epoch, a.epochs + 1):
        model.train()
        t0 = time.time()
        sum_loss = torch.zeros((), device=dev)
        sum_hit = torch.zeros((), device=dev, dtype=torch.long)
        win_loss = torch.zeros((), device=dev)
        win_hit = torch.zeros((), device=dev, dtype=torch.long)
        n_seen = 0
        print(f"\n=== 第 {epoch}/{a.epochs} 輪 ===")
        print("     步數        loss   正確率    每秒手數   已過     本輪剩餘")
        for step, (x, y) in enumerate(train_dl, 1):
            loss, hit = train_step(x, y)
            sum_loss += loss * len(y); sum_hit += hit
            win_loss += loss * len(y); win_hit += hit
            n_seen += len(y)
            if step % a.log_every == 0 or step == steps_per_epoch:
                el = time.time() - t0
                w = (step - 1) % a.log_every + 1                # 這個區間有幾步
                print(f"  {step:>6,}/{steps_per_epoch:<6,} {win_loss.item() / (w * a.batch):>6.3f}"
                      f"  {win_hit.item() / (w * a.batch):>6.1%}  {n_seen * a.k_train / el:>9,.0f}"
                      f"  {fmt_time(el)}  {fmt_time(el / step * (steps_per_epoch - step))}", flush=True)
                win_loss.zero_(); win_hit.zero_()
        train_loss, train_acc = sum_loss.item() / n_seen, sum_hit.item() / n_seen

        ml, m1, m5 = evaluate(model, mon_dl, dev, amp_ctx, a)
        minutes = (time.time() - t0) / 60
        print(f"  訓練：loss {train_loss:.3f}、正確率 {train_acc:.1%}")
        print(f"  監測：loss {ml:.3f}、正確率 {m1:.1%}、前 5 名命中 {m5:.1%}"
              f"（亂猜是 {1 / len(players):.3%}）　本輪 {minutes:.0f} 分鐘")

        # ---- 存檔
        is_best = m1 > best_acc
        best_acc = max(best_acc, m1)
        meta = {"epoch": epoch, "mon_acc": m1, "args": vars(a), "players": players}
        torch.save({**meta, "model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                    "best_acc": best_acc}, last_path + ".tmp")
        os.replace(last_path + ".tmp", last_path)           # 先寫暫存檔再改名：存到一半斷電也不會壞掉
        if is_best:
            torch.save({**meta, "model": model.state_dict()}, best_path)
        with open(os.path.join(out_dir, "log.csv"), "a", newline="") as f:
            csv.writer(f).writerow([epoch, f"{train_loss:.4f}", f"{train_acc:.4f}", f"{ml:.4f}",
                                    f"{m1:.4f}", f"{m5:.4f}", f"{sched.get_last_lr()[0]:.2e}",
                                    f"{minutes:.1f}"])
        print(f"  已存檔：last.pt{'、best.pt（目前最好）' if is_best else ''}")

    print(f"\n訓練完成，共 {fmt_time(time.time() - t_run)}。監測組最好正確率 {best_acc:.1%}。")
    print(f"第 5 關會用：{best_path}")


if __name__ == "__main__":
    main()
