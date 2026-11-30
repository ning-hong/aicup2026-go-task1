"""第 3 關：過擬合測試 —— 確認「資料 → 模型 → 訓練」整條流程真的學得動。

做法：只拿 50 位玩家、每人 20 盤（共 1,000 盤），每盤固定同樣的 32 手，
      反覆訓練，看模型能不能把這 1,000 盤「背」到幾乎全對。

為什麼先做這個：
  - 題目很小、答案固定，一個正常的模型一定背得起來。
  - 背不起來 → 流程有 bug（標籤對錯、資料沒進去、梯度沒更新…），現在抓最便宜。
  - 背得起來 → 換成 5,762 人的正式訓練（第 4 關）時，出問題就不是這幾段程式。
  - 順便看「監測組」（這 50 人沒拿來訓練的棋）：只背 20 盤就能比亂猜（1/50 = 2%）
    準多少，是「模型有學到真東西」的第一個跡象。

用法（在 Task1_Project/ 底下、已啟用 .venv）：
  python3 src/CNN_workspace/overfit_test.py
  python3 src/CNN_workspace/overfit_test.py --epochs 40      # 背不完可以多跑幾輪
"""
import argparse, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))   # 上一層 src/：common.py、sgf_utils.py
sys.path.insert(0, _HERE)                    # 同一層 CNN_workspace/：go_board.py、dataset.py
from dataset import build_splits, GameDataset
from model import StyleNet, pick_device, count_params


def choose_small_set(sp, n_players, n_games, seed):
    """隨機選 n_players 位「訓練組至少有 n_games 盤」的玩家，每人隨機取 n_games 盤。

    標籤重新編成 0 ~ n_players-1。也回傳這些人在監測組的棋（訓練時沒看過）。
    """
    rng = np.random.default_rng(seed)
    tr_rows, tr_lab = sp["train_rows"], sp["train_labels"]
    counts = np.bincount(tr_lab, minlength=len(sp["players"]))
    pool = np.flatnonzero(counts >= n_games)
    chosen = rng.choice(pool, size=n_players, replace=False)
    rows, labels, mon_rows, mon_labels = [], [], [], []
    for new_label, old_label in enumerate(chosen):
        mine = tr_rows[tr_lab == old_label]
        rows += list(rng.choice(mine, size=n_games, replace=False))
        labels += [new_label] * n_games
        m = sp["monitor_rows"][sp["monitor_labels"] == old_label]
        mon_rows += list(m)
        mon_labels += [new_label] * len(m)
    names = [sp["players"][i] for i in chosen]
    return (np.array(rows), np.array(labels), np.array(mon_rows), np.array(mon_labels), names)


@torch.no_grad()
def evaluate(model, loader, dev):
    """評估模式：回傳 (平均 loss, 正確率)。"""
    model.eval()
    tot_loss = correct = n = 0
    for x, y in loader:
        x, y = x.to(dev), y.to(dev)
        logits = model(x)
        tot_loss += F.cross_entropy(logits, y, reduction="sum").item()
        correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
    return tot_loss / n, correct / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--players", type=int, default=50)
    ap.add_argument("--games", type=int, default=20, help="每位玩家拿幾盤來背")
    ap.add_argument("--k", type=int, default=32, help="每盤取幾手")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32, help="每批幾盤")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    dev = pick_device(a.device)
    print(f"裝置：{dev}")

    # ---- 資料
    sp = build_splits()
    rows, labels, mon_rows, mon_labels, names = choose_small_set(sp, a.players, a.games, a.seed)
    print(f"[1] 小題目：{a.players} 位玩家 × {a.games} 盤 = {len(rows)} 盤，每盤固定 {a.k} 手；"
          f"監測組（沒拿來訓練）{len(mon_rows)} 盤")
    print(f"    例如：{', '.join(names[:3])} …")
    # train=False：每盤每次都是同樣的 32 手 → 純粹考「背不背得起來」
    train_ds = GameDataset(rows, labels, k=a.k, train=False)
    mon_ds = GameDataset(mon_rows, mon_labels, k=a.k, train=False)
    kw = dict(num_workers=a.workers, persistent_workers=a.workers > 0)
    train_dl = DataLoader(train_ds, batch_size=a.batch, shuffle=True, **kw)
    train_eval_dl = DataLoader(train_ds, batch_size=a.batch, shuffle=False, **kw)
    mon_dl = DataLoader(mon_ds, batch_size=a.batch, shuffle=False, **kw)

    # ---- 模型
    model = StyleNet(n_classes=a.players, channels=a.channels, blocks=a.blocks).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    print(f"[2] 模型：{a.blocks} 個殘差塊、{a.channels} 層，共 {count_params(model):,} 個參數")
    print(f"    還沒訓練時 loss 應該約 ln({a.players}) = {np.log(a.players):.2f}（亂猜的程度）")
    l0, acc0 = evaluate(model, train_eval_dl, dev)
    print(f"    實際：loss {l0:.2f}、正確率 {acc0:.1%}")

    # ---- 訓練
    print(f"[3] 訓練 {a.epochs} 輪（每輪把 {len(rows)} 盤全部看過一次）")
    print("    輪   訓練loss   訓練正確率   秒數")
    t_all = time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        t0 = time.time()
        tot_loss = correct = n = 0
        for x, y in train_dl:
            x, y = x.to(dev), y.to(dev)
            logits = model(x)                       # 1. 猜：每位玩家一個分數
            loss = F.cross_entropy(logits, y)       # 2. 和答案比：猜錯越離譜，loss 越大
            opt.zero_grad()
            loss.backward()                         # 3. 算出每個參數該往哪個方向調
            opt.step()                              # 4. 調一小步
            tot_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n += len(y)
        print(f"    {ep:>3}   {tot_loss / n:>8.3f}   {correct / n:>10.1%}   {time.time() - t0:>5.1f}")
    print(f"    共 {time.time() - t_all:.0f} 秒")

    # ---- 結果
    print("[4] 結果（評估模式）")
    tl, ta = evaluate(model, train_eval_dl, dev)
    ml, ma = evaluate(model, mon_dl, dev)
    print(f"    背過的 {len(rows)} 盤：loss {tl:.3f}、正確率 {ta:.1%}")
    print(f"    沒看過的監測組 {len(mon_rows)} 盤：正確率 {ma:.1%}（亂猜是 {1 / a.players:.1%}）")
    ok = ta >= 0.95 and tl < l0 / 4
    print(("\n第 3 關通過：模型背得起來，整條流程能學東西。" if ok else
           "\n第 3 關沒通過：背不起來。可以先試 --epochs 40；還是不行就把整段輸出貼給 Claude。"))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
