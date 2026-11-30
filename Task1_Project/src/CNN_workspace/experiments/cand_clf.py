"""實驗：直接拿「這份考卷的候選人」當類別，訓練一個分類器來認人（新增測試集用）。

【結果（11/14，3 份 t2 假考卷）：沒有採用】
  run4 現在的做法（每盤挑 32 手）0.4731
  run4_allmv（每盤全部的手）      0.4729 → 手數變多沒有幫助
  run4_clf0（候選人分類器，單層）  0.4074 → 變差
  run4_clf512（多一層中間層）      0.3430 → 更差，訓練時每一手的正確率很高，明顯是死記
  加進 F 版合併（0.5514）：allmv +0.003 ± 0.002（不顯著）、clf0 −0.004、clf512 −0.011
  結論：CNN 固定不動、只在候選人的 10 盤棋上訓練分類器，資料太少，學不到比 cosine 更好的東西。

為什麼要試：
  現在的做法（run4、seq1、hybrid1）是「通用的棋風向量」：模型在 6,854 位訓練玩家身上學會怎麼描述棋風，
  考試時每盤棋只取 32 手算一個向量，候選人 10 盤平均，再和題目比 cosine。
  候選人那 6,000 盤棋只拿來「平均」，沒有拿來「學」。
  排行榜前段的隊伍在新增測試集上大約比我們高 0.1～0.24，很可能就是直接從候選人的棋學習。

這支程式做兩件事（不用重新訓練 CNN，CNN 固定不動）：
  1. 把每盤棋「本人下的每一手」都過一次 CNN（--base，預設 run4），得到每一手的 256 維向量。
     （不是只挑 32 手：一盤約 100 多手，全部用上）
  2. 用候選人棋裡的每一手當訓練資料、候選人是誰當答案，訓練一個小分類器（600 選 1）。
     考試時，題目棋的每一手都問分類器「這手像誰下的」，取平均的對數機率，就是這題對每位候選人的分數。

  另外順便算一個對照組：「全部手數」的棋風向量（每一手向量平均，不是只挑 32 手），一樣比 cosine。
  這樣可以分開看：進步來自「手數變多」，還是來自「直接學候選人」。

輸出（和 cnn_predict.py 同樣格式，ensemble.py 可以直接用）：
  results/cnn/<base>_allmv/S_<考卷>.npz       全部手數的棋風向量
  results/cnn/<base>_clf<hidden>/S_<考卷>.npz  候選人分類器（hidden = 0 表示單層線性）

用法（在 Task1_Project/ 底下、已啟用 .venv）：
  python3 src/CNN_workspace/experiments/cand_clf.py --base run4 --exams t2_seed0 t2_seed1 t2_seed2
  python3 src/CNN_workspace/experiments/cand_clf.py --base run4 --official      # 官方新增測試集（public2、private2）
之後：python3 src/CNN_workspace/ensemble.py ... --runs-new run2 run3 run4 seq1 hybrid1 run4_clf0 ...
"""
import argparse, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

_HERE = os.path.dirname(os.path.abspath(__file__))     # CNN_workspace/experiments/
_WS = os.path.dirname(_HERE)                           # CNN_workspace/
sys.path.insert(0, os.path.dirname(_WS))               # src/
sys.path.insert(0, _WS)
sys.path.insert(0, _HERE)
from common import ROOT
from dataset import own_move_indices, encode_fv
from model import pick_device
from cnn_predict import load_model, rank_top5
from explore_t2 import load_exam, centroids, OFFICIAL_NEW
from score import score_predictions, load_answers, fmt


# ---------------------------------------------------------------- 1. 每一手 → 向量
class _AllMoves(Dataset):
    """第 i 筆 = 第 i 盤棋本人下的每一手（最多 max_moves 手）的棋盤平面。"""

    def __init__(self, games, fv, max_moves):
        self.games, self.fv, self.max_moves = games, fv, max_moves

    def __len__(self):
        return len(self.games)

    def __getitem__(self, i):
        mv, color = self.games[i]
        mv = np.asarray(mv, dtype=np.int64)
        own = own_move_indices(len(mv), color)[:self.max_moves]
        if len(own) == 0:
            return i, None
        return i, torch.from_numpy(encode_fv(mv, color, own, self.fv))


def _collate(batch):
    gid, xs = [], []
    for i, x in batch:
        if x is not None:
            gid.append(torch.full((len(x),), i, dtype=torch.int64))
            xs.append(x)
    if not xs:
        return None, None
    return torch.cat(gid), torch.cat(xs)


@torch.no_grad()
def move_features(model, games, dev, max_moves=400, workers=4, batch_games=16, label=""):
    """回傳 (H：每一手的向量 (N, 256)、gid：這一手屬於第幾盤棋 (N,))。"""
    model.eval()
    dl = DataLoader(_AllMoves(games, model.fv, max_moves), batch_size=batch_games, num_workers=workers,
                    collate_fn=_collate)
    Hs, gids = [], []
    t0 = time.time()
    done = 0
    for gid, x in dl:
        done += batch_games
        if x is None:
            continue
        h = model.move_vectors(x[None].to(dev))[0]          # (n, 256)
        Hs.append(h.float().cpu())
        gids.append(gid)
        if done % (batch_games * 100) == 0:
            el = time.time() - t0
            print(f"    {label} {min(done, len(games)):,}/{len(games):,} 盤，剩約 {el / done * (len(games) - done):.0f} 秒",
                  flush=True)
    return torch.cat(Hs), torch.cat(gids)


# ---------------------------------------------------------------- 2. 對照組：全部手數的棋風向量
@torch.no_grad()
def allmoves_scores(model, H, gid, n_games, owner, is_q, n_cands, n_qs, dev):
    """每盤棋：所有手的向量平均 → game_fc → 棋風向量；之後和現在的做法一樣比 cosine。"""
    s = torch.zeros(n_games, H.shape[1])
    s.index_add_(0, gid, H)
    cnt = torch.bincount(gid, minlength=n_games).clamp(min=1)[:, None].float()
    E = model.game_fc((s / cnt).to(dev)).float()
    E = F.normalize(E, dim=1).cpu().numpy()
    E[torch.bincount(gid, minlength=n_games).numpy() == 0] = 0
    g, q = ~is_q, is_q
    return centroids(E[q], owner[q], n_qs) @ centroids(E[g], owner[g], n_cands).T


# ---------------------------------------------------------------- 3. 候選人分類器
def train_classifier(X, y, n_cls, dev, hidden=0, epochs=6, lr=2e-3, wd=1e-4, smooth=0.1, bs=4096, seed=0):
    torch.manual_seed(seed)
    D = X.shape[1]
    if hidden:
        net = nn.Sequential(nn.Linear(D, hidden), nn.ReLU(), nn.Dropout(0.2), nn.Linear(hidden, n_cls))
    else:
        net = nn.Linear(D, n_cls)
    net = net.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    N = len(X)
    steps = epochs * math.ceil(N / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    Xd, yd = X.to(dev), y.to(dev)
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(N, generator=g).to(dev)
        tot, acc = 0.0, 0.0
        for i in range(0, N, bs):
            idx = perm[i:i + bs]
            out = net(Xd[idx])
            loss = F.cross_entropy(out, yd[idx], label_smoothing=smooth)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
            acc += (out.argmax(1) == yd[idx]).sum().item()
        print(f"      第 {ep + 1}/{epochs} 輪：loss {tot / N:.3f}、每一手 {n_cls} 選 1 正確率 {acc / N:.1%}", flush=True)
    return net.eval()


@torch.no_grad()
def classifier_scores(net, X, qrow, n_qs, dev, bs=8192):
    """題目的每一手 → 每位候選人的對數機率；同一題所有手取平均。"""
    S = torch.zeros(n_qs, net(X[:1].to(dev)).shape[1], dtype=torch.float64)
    cnt = torch.zeros(n_qs, dtype=torch.float64)
    for i in range(0, len(X), bs):
        lp = F.log_softmax(net(X[i:i + bs].to(dev)).float(), dim=1).cpu().double()
        S.index_add_(0, qrow[i:i + bs], lp)
        cnt.index_add_(0, qrow[i:i + bs], torch.ones(len(lp), dtype=torch.float64))
    return (S / cnt.clamp(min=1)[:, None]).numpy()


# ---------------------------------------------------------------- 主程式
def save_S(run, exam, S, cands, qids):
    d = os.path.join(ROOT, "results", "cnn", run)
    os.makedirs(d, exist_ok=True)
    name = exam if exam.startswith("official") else exam
    np.savez(os.path.join(d, f"S_{name}.npz"), S=S.astype(np.float32), cands=np.array(cands), qids=np.array(qids))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="run4", help="用哪個 CNN 把每一手變成向量（固定不動）")
    ap.add_argument("--exams", nargs="*", default=[], help="假考卷，例如 t2_seed0 t2_seed1 t2_seed2")
    ap.add_argument("--official", action="store_true", help="也算官方新增測試集 public2、private2")
    ap.add_argument("--hidden", type=int, nargs="+", default=[0, 512],
                    help="分類器中間層大小，可以給好幾個一起比；0 = 單層線性")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--max-moves", type=int, default=400, help="每盤最多取本人前幾手")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    exams = list(a.exams) + (list(OFFICIAL_NEW) if a.official else [])
    if not exams:
        raise SystemExit("請給 --exams 或 --official")
    dev = pick_device(a.device)
    model, ck = load_model(os.path.join(ROOT, "results", "cnn", a.base, "best.pt"), dev)
    print(f"裝置：{dev}；CNN：{a.base}（固定不動，只拿來把每一手變成向量）；分類器中間層：{a.hidden}")

    summary = {}
    for exam in exams:
        t0 = time.time()
        cands, qids, games, owner, colors, is_q = load_exam(exam)
        nc, nq = len(cands), len(qids)
        print(f"\n[{exam}] 候選人 {nc} 位、題目 {nq} 題、共 {len(games):,} 盤")
        H, gid = move_features(model, games, dev, a.max_moves, a.workers, label=exam)
        print(f"  每一手的向量：{len(H):,} 手（{time.time() - t0:.0f} 秒）")
        gid_np = gid.numpy()
        hq = torch.from_numpy(is_q[gid_np])
        own = torch.from_numpy(owner[gid_np])

        results = {}
        S = allmoves_scores(model, H, gid, len(games), owner, is_q, nc, nq, dev)
        results[f"{a.base}_allmv"] = S

        # 標準化：用候選人那邊的手算平均、標準差
        Xg, yg = H[~hq], own[~hq]
        mu, sd = Xg.mean(0), Xg.std(0) + 1e-6
        Xg = (Xg - mu) / sd
        Xq, qrow = (H[hq] - mu) / sd, own[hq]
        for hd in a.hidden:
            print(f"  訓練分類器（中間層 {hd}）：{len(Xg):,} 手、{nc} 位候選人")
            net = train_classifier(Xg, yg, nc, dev, hidden=hd, epochs=a.epochs, lr=a.lr, wd=a.wd)
            results[f"{a.base}_clf{hd}"] = classifier_scores(net, Xq, qrow, nq, dev)

        has_ans = not exam.startswith("official")
        if has_ans:
            answers, ng = load_answers(os.path.join(ROOT, "val", exam))
        for run, S in results.items():
            save_S(run, exam, S, cands, qids)
            if has_ans:
                res = score_predictions(dict(zip(qids, rank_top5(S, cands, False))), answers, ng)
                summary.setdefault(run, []).append(res["overall"])
                print(f"  {run:<16} {fmt(res)}")
        print(f"  分數表已存（本份 {time.time() - t0:.0f} 秒）")

    if summary:
        print("\n===== 平均（只用這個模型、不加 Naive Bayes；對照：run4 現在的做法約 0.473）=====")
        for run, v in summary.items():
            print(f"  {run:<16} {np.mean(v):.4f}   各份：{'  '.join(f'{x:.4f}' for x in v)}")


if __name__ == "__main__":
    main()
