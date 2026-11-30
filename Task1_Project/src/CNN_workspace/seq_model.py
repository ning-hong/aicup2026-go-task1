"""讀棋譜順序的模型（SeqStyleNet）：把一盤棋當成一串「字」來讀。

和 CNN（StyleNet）的差別：
  CNN：隨機挑幾手，每手畫成棋盤平面、各自看，再取平均 → 看不到手的先後順序。
  這個模型：直接讀落子座標的序列 → 看得到順序、前後呼應、開局習慣（第一手下哪、從哪個角開始）。
           看不到棋盤形狀（氣、提子），所以和 CNN 互補。

一盤棋怎麼變成模型的輸入（每一手 = 一個「字」，最多讀前 max_len 手）：
  字      ：棋盤上的點 0～360、PASS = 361、遮住 = 362（訓練時隨機遮掉一些字，避免死背）
  誰下的  ：0 = 本人、1 = 對手
  第幾手  ：0, 1, 2, ...
  本人執色：0 = 黑、1 = 白（整盤共用）
  四個標籤各查一張表變成 256 維向量，相加 = 這個字的向量（和 makemore 的 embedding 一樣的概念）。

模型：
  字的向量 ──4 層 Transformer（每一手都可以「看」這盤棋其他所有手）──>
  只取「本人下的手」的向量平均 ──全連接──> 這盤棋的棋風向量（256 維）
  （可選）棋風向量 ──全連接──> 猜棋力 10 級

約 330 萬個參數，和 CNN（run4 約 270 萬）同一個量級。
"""
import os, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)

PASS, MASK, N_TOKENS = 361, 362, 363


# ---------------------------------------------------------------- 一盤棋 → 字串
def encode_seq(moves, color, max_len, rng=None, trunc_p=0.0, mask_p=0.0):
    """回傳 (字 [max_len], 誰下的 [max_len], 實際長度 n, 本人執色 0/1)。不足 max_len 的部分補 PASS、標成對手（會被遮罩忽略）。

    rng 有給（訓練）：
      trunc_p 的機率只讀前 32～n 手（學會只看開局也能認人）
      每個字有 mask_p 的機率被換成「遮住」（不能只靠背某一手）
    rng 是 None（考試）：固定讀前 max_len 手，不遮。
    """
    moves = np.asarray(moves)
    n = min(len(moves), max_len)
    if rng is not None and trunc_p > 0 and n > 32 and rng.random() < trunc_p:
        n = int(rng.integers(32, n + 1))
    tok = np.full(max_len, PASS, dtype=np.int64)
    tok[:n] = moves[:n]
    tok[:n][tok[:n] > PASS] = PASS                     # 保險：不合法的值當成 PASS
    first = 0 if color == "B" else 1
    who = np.ones(max_len, dtype=np.int64)
    who[first:n:2] = 0                                 # 本人下的手：執黑第 0、2、4…，執白第 1、3、5…
    if rng is not None and mask_p > 0:
        m = rng.random(n) < mask_p
        tok[:n][m] = MASK
    return tok, who, n, (0 if color == "B" else 1)


# ---------------------------------------------------------------- 模型
class Block(nn.Module):
    """Transformer 的一層：先「互相看」（self-attention），再各自過一個小 MLP；兩步都把輸入加回去（殘差）。"""

    def __init__(self, d, heads, ff, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, keep):
        B, L, D = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).view(B, L, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        # keep[b, j] = 第 b 盤的第 j 個字是真的棋（不是補上去的）→ 只准看真的棋：補上去的位置加上 −∞，注意力權重變 0
        bias = torch.zeros(keep.shape, dtype=q.dtype, device=q.device).masked_fill(~keep, float("-inf"))
        att = F.scaled_dot_product_attention(q, k, v, attn_mask=bias[:, None, None, :],
                                             dropout_p=self.dropout if self.training else 0.0)
        x = x + self.drop(self.proj(att.transpose(1, 2).reshape(B, L, D)))
        x = x + self.drop(self.mlp(self.ln2(x)))
        return x


class SeqStyleNet(nn.Module):
    def __init__(self, d=256, layers=4, heads=8, ff=1024, max_len=128, emb_dim=256, n_ranks=10, dropout=0.1):
        super().__init__()
        self.max_len = max_len
        self.tok = nn.Embedding(N_TOKENS, d)       # 哪個點
        self.who = nn.Embedding(2, d)              # 本人 / 對手
        self.pos = nn.Embedding(max_len, d)        # 第幾手
        self.col = nn.Embedding(2, d)              # 本人執黑 / 執白
        self.blocks = nn.ModuleList([Block(d, heads, ff, dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, emb_dim)
        self.rank_head = nn.Linear(emb_dim, n_ranks) if n_ranks else None
        self.game_fc = self.out                    # 讓舊程式用 model.game_fc.out_features 查向量維度

    def embed(self, tok, who, n, color):
        """(B, L) 的字串 → (B, emb_dim) 的棋風向量（未縮放）。"""
        B, L = tok.shape
        ar = torch.arange(L, device=tok.device)
        keep = ar[None, :] < n[:, None]
        x = self.tok(tok) + self.who(who) + self.pos(ar)[None] + self.col(color)[:, None]
        for blk in self.blocks:
            x = blk(x, keep)
        x = self.norm(x)
        own = (keep & (who == 0)).float()[..., None]   # 只平均「本人下的手」
        pooled = (x * own).sum(1) / own.sum(1).clamp(min=1.0)
        return self.out(pooled)


def build_seq_model(args):
    return SeqStyleNet(d=args["d"], layers=args["layers"], heads=args["heads"], ff=args["ff"],
                       max_len=args["max_len"], n_ranks=args.get("n_ranks", 0), dropout=args["dropout"])


def load_seq_model(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = build_seq_model(ck["args"])
    model.load_state_dict(ck["model"])
    return model.to(dev).eval(), ck


@torch.no_grad()
def embed_games_seq(model, games, dev, batch=256):
    """games: [(moves, color), ...] → (每盤縮放成長度 1 的棋風向量 (N, D), 猜棋力的機率 (N, 10) 或 None)。
    這位玩家在前 max_len 手裡一手都沒下的棋（極短的棋）回傳全 0 向量，平均時等於被忽略。"""
    model.eval()
    D = model.out.out_features
    E = np.zeros((len(games), D), dtype=np.float32)
    R = None if model.rank_head is None else np.zeros((len(games), model.rank_head.out_features), dtype=np.float32)
    buf, idx = [], []

    def flush():
        tok, who, n, col = (torch.from_numpy(np.stack(z)).to(dev) for z in zip(*buf))
        e = model.embed(tok, who, n, col)
        E[idx] = F.normalize(e, dim=1).cpu().numpy()
        if R is not None:
            R[idx] = torch.softmax(model.rank_head(e).float(), 1).cpu().numpy()
        buf.clear(); idx.clear()

    for i, (mv, color) in enumerate(games):
        tok, who, n, col = encode_seq(mv, color, model.max_len)
        if not (who[:n] == 0).any():
            continue
        buf.append((tok, who, np.int64(n), np.int64(col)))
        idx.append(i)
        if len(buf) == batch:
            flush()
    if buf:
        flush()
    return E, R


# ---------------------------------------------------------------- 自我檢查
if __name__ == "__main__":
    def check(name, cond):
        print(("  通過 " if cond else "  失敗 ") + name)
        if not cond:
            raise SystemExit(1)

    torch.manual_seed(0)
    m = SeqStyleNet().eval()
    print(f"參數數量：{sum(p.numel() for p in m.parameters()):,}")
    rng = np.random.default_rng(0)
    g1 = rng.integers(0, 361, size=200)
    g2 = rng.integers(0, 361, size=60)
    tok, who, n, col = encode_seq(g1, "W", 128)
    check("長棋只讀前 128 手", n == 128 and (tok == g1[:128]).all())
    check("執白：本人是第 1、3、5…手", who[0] == 1 and who[1] == 0 and who[2] == 1)
    tok, who, n, col = encode_seq(g2, "B", 128)
    check("短棋：後面補上的字標成對手（不會被平均到）", n == 60 and (who[60:] == 1).all() and who[0] == 0)
    t1 = [torch.from_numpy(np.stack(z)) for z in zip(*[encode_seq(g2, "B", 128)])]
    t1 = [t1[0], t1[1], torch.tensor([60]), torch.tensor([0])]
    with torch.no_grad():
        e = m.embed(*t1)
        tok2 = t1[0].clone(); tok2[0, 60:] = 5           # 改動補上去的部分
        e2 = m.embed(tok2, t1[1], t1[2], t1[3])
    check("補上去的字怎麼改都不影響結果（遮罩有效）", torch.allclose(e, e2, atol=1e-5))
    with torch.no_grad():
        tok3 = t1[0].clone(); tok3[0, 1] = (tok3[0, 1] + 1) % 361    # 改對手的第 1 手
        e3 = m.embed(tok3, t1[1], t1[2], t1[3])
    check("改動對手的一手，本人的向量也會變（看得到前後呼應）", not torch.allclose(e, e3, atol=1e-5))
    E, R = embed_games_seq(m, [(g1, "B"), (g2, "W"), ([10], "W")], torch.device("cpu"))
    check("一批算向量：長度 1；本人沒下過的棋是全 0", np.allclose(np.linalg.norm(E[:2], axis=1), 1) and not E[2].any())
    print("\n序列模型自我檢查全部通過。")
