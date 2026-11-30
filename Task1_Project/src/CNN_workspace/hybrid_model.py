"""混合模型（HybridNet）：每一手先用 CNN 看棋形，再用 Transformer 讀順序。

參考：McIlroy-Young 等人，NeurIPS 2021〈Behavioral Stylometry in Chess〉——西洋棋上的同一個任務
     （從一個人下的棋認出他是誰、考沒見過的玩家），做法就是「每手 CNN → Transformer → 平均」。

和現有兩種模型的差別：
  CNN（run4）：平均間隔挑 32 手，每手過 CNN，直接平均 → 看得到棋形、看不到順序
  seq（seq1）：前 128 手的「座標」給 Transformer → 看得到順序、看不到棋形
  混合      ：取「連續」一段本人的手（預設 32 手），每手過 CNN 得到「這手長什麼樣」的向量，
             依照順序交給 Transformer，讓每一手參考其他手 → 棋形 + 順序

一盤棋怎麼變成輸入：
  本人的手依序編號 0, 1, 2, …（只取本人下的手，對手的手已經畫在棋盤平面裡）
  訓練：隨機取連續 K 手（不足 K 手就全取、後面補空）
  考試：從頭開始，每 K 手一段，最多 --windows 段；每段各算一個向量，縮放成長度 1 後平均
  每一手的「字」= CNN 的 256 維輸出（經過一層全連接）+「第幾手」的向量 + 「執黑／執白」的向量

CNN 可以接著 run 系列的權重（--init run4 或 run2），「看棋形」的能力不用從頭學。
"""
import os, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)
from dataset import own_move_indices, encode_fv, n_planes
from model import StyleNet
from seq_model import Block

MAX_POS = 256                      # 本人的第幾手，超過就算第 255 手


def window_picks(n_moves, color, k, start=None, rng=None):
    """回傳 (picks：要畫成平面的手數（整盤棋的編號）, pos：本人的第幾手)。
    start 有給：從本人的第 start 手開始取 k 手；rng 有給：隨機挑起點。"""
    own = own_move_indices(n_moves, color)
    L = len(own)
    if start is None:
        start = int(rng.integers(0, max(1, L - k + 1))) if rng is not None else 0
    pos = np.arange(start, min(start + k, L))
    return own[pos], pos


def encode_window(moves, color, k, fv, start=None, rng=None):
    """一段連續的手 → (x [k, C, 19, 19]、pos [k]、實際手數 n)。不足 k 手的部分補 0。"""
    picks, pos = window_picks(len(moves), color, k, start, rng)
    C = n_planes(fv)
    x = np.zeros((k, C, 19, 19), dtype=np.float32)
    p = np.zeros(k, dtype=np.int64)
    n = len(picks)
    if n:
        x[:n] = encode_fv(moves, color, picks, fv)
        p[:n] = np.minimum(pos, MAX_POS - 1)
    return x, p, n


class HybridNet(nn.Module):
    def __init__(self, fv=2, channels=64, blocks=6, d=256, layers=4, heads=8, ff=1024,
                 emb_dim=256, n_ranks=10, dropout=0.1):
        super().__init__()
        self.fv = fv
        self.cnn = StyleNet(n_classes=1, channels=channels, blocks=blocks, in_planes=n_planes(fv))
        self.proj = nn.Linear(self.cnn.move_fc.out_features, d)
        self.pos = nn.Embedding(MAX_POS, d)
        self.col = nn.Embedding(2, d)
        self.blocks = nn.ModuleList([Block(d, heads, ff, dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, emb_dim)
        self.rank_head = nn.Linear(emb_dim, n_ranks) if n_ranks else None
        self.game_fc = self.out                                    # 讓舊程式查得到向量維度

    def embed(self, x, pos, n, color):
        """x (B, K, C, 19, 19)、pos (B, K)、n (B,)、color (B,) → (B, emb_dim)。"""
        B, K = x.shape[:2]
        keep = torch.arange(K, device=x.device)[None, :] < n[:, None]
        h = self.cnn.move_vectors(x)                               # (B, K, 256)：每一手的棋形
        h = self.proj(h) + self.pos(pos) + self.col(color)[:, None]
        for blk in self.blocks:
            h = blk(h, keep)                                       # 每一手參考同一段裡的其他手
        h = self.norm(h)
        m = keep.float()[..., None]
        return self.out((h * m).sum(1) / m.sum(1).clamp(min=1.0))


def build_hybrid(args):
    return HybridNet(fv=args["features"], channels=args["channels"], blocks=args["blocks"], d=args["d"],
                     layers=args["layers"], heads=args["heads"], ff=args["ff"],
                     n_ranks=args.get("n_ranks", 0), dropout=args["dropout"])


def load_hybrid_model(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = build_hybrid(ck["args"])
    model.load_state_dict(ck["model"])
    model.k = ck["args"]["k"]
    return model.to(dev).eval(), ck


# ---------------------------------------------------------------- 考試時：很多盤棋 → 向量（平行畫平面）
class _Windows(torch.utils.data.Dataset):
    def __init__(self, games, k, fv, windows):
        self.items = []
        for gi, (mv, color) in enumerate(games):
            L = len(own_move_indices(len(mv), color))
            for w in range(min(windows, max(1, -(-L // k)))):
                if w * k < L:
                    self.items.append((gi, w * k))
        self.games, self.k, self.fv = games, k, fv

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        gi, start = self.items[i]
        mv, color = self.games[gi]
        x, p, n = encode_window(np.asarray(mv, dtype=np.int64), color, self.k, self.fv, start=start)
        return gi, torch.from_numpy(x), torch.from_numpy(p), n, (0 if color == "B" else 1)


@torch.no_grad()
def embed_games_hybrid(model, games, dev, windows=4, batch=64, workers=4):
    """games: [(moves, color)] → (每盤縮放成長度 1 的棋風向量 (N, D)、猜棋力機率 (N, 10) 或 None)。
    每盤取前 windows 段（每段 k 手）各算一個向量，縮放後平均。本人一手都沒下的棋回傳全 0。"""
    model.eval()
    ds = _Windows(games, model.k, model.fv, windows)
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, num_workers=workers)
    D = model.out.out_features
    E = np.zeros((len(games), D), dtype=np.float64)
    R = None if model.rank_head is None else np.zeros((len(games), model.rank_head.out_features))
    cnt = np.zeros(len(games))
    for gi, x, p, n, col in dl:
        e = model.embed(x.to(dev), p.to(dev), n.to(dev), col.to(dev)).float()
        z = F.normalize(e, dim=1).cpu().numpy()
        gi = gi.numpy()
        np.add.at(E, gi, z)
        if R is not None:
            np.add.at(R, gi, torch.softmax(model.rank_head(e), 1).cpu().numpy())
        np.add.at(cnt, gi, 1)
    ok = cnt > 0
    E[ok] /= np.linalg.norm(E[ok], axis=1, keepdims=True)
    if R is not None:
        R[ok] /= cnt[ok][:, None]
    return E.astype(np.float32), (None if R is None else R.astype(np.float32))


# ---------------------------------------------------------------- 自我檢查
if __name__ == "__main__":
    def check(name, cond):
        print(("  通過 " if cond else "  失敗 ") + name)
        if not cond:
            raise SystemExit(1)

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    from sgf_utils import sgf_to_pt  # noqa: F401（確認 import 路徑正確）
    for fv in (1, 2):
        m = HybridNet(fv=fv).eval()
        print(f"特徵第 {fv} 版：參數 {sum(p.numel() for p in m.parameters()):,}")
    # 一盤合法的棋：隨機在空點下（不提子的簡單情況就夠測形狀）
    pts = rng.permutation(361)[:150]
    x, p, n = encode_window(pts, "W", 32, 1, rng=rng)
    check("執白：取到 32 手，第幾手是連續的", n == 32 and np.all(np.diff(p) == 1))
    x2, p2, n2 = encode_window(pts[:20], "B", 32, 1, start=0)
    check("短棋：本人只有 10 手 → 取 10 手，其餘補 0", n2 == 10 and not x2[10:].any() and x2[:10].any())
    m = HybridNet(fv=1).eval()
    X = torch.from_numpy(np.stack([x, x2])); P = torch.from_numpy(np.stack([p, p2]))
    N = torch.tensor([n, n2]); Cc = torch.tensor([1, 0])
    with torch.no_grad():
        e = m.embed(X, P, N, Cc)
        X3 = X.clone(); X3[1, 15] = 1.0                            # 改動補上去的部分
        e3 = m.embed(X3, P, N, Cc)
    check("補上去的手怎麼改都不影響結果（遮罩有效）", torch.allclose(e[1], e3[1], atol=1e-5))
    with torch.no_grad():
        X4 = X.clone(); X4[0, 0] = 0                               # 改第 0 手的棋盤
        e4 = m.embed(X4, P, N, Cc)
    check("改動其中一手，向量會變", not torch.allclose(e[0], e4[0], atol=1e-5))
    m.k = 32
    E, R = embed_games_hybrid(m, [(pts, "B"), (pts[:20], "W"), ([5], "W")], torch.device("cpu"), workers=0)
    check("一批算向量：長度 1；本人沒下過的棋是全 0",
          np.allclose(np.linalg.norm(E[:2], axis=1), 1, atol=1e-5) and not E[2].any())
    print("\n混合模型自我檢查全部通過。")
