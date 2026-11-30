"""sid（lucas 的玩家辨識編碼器）在任務一用的共用零件：盤面繪製、模型、提子重播、裝置設定。

出處（隊友 lucas 的任務二程式，Task2_Project/ 底下，只讀、沒有改）：
  - 常數、sym_perms、Renderer、Block、param_groups：src/cnn_v2/common.py（照抄）
  - StyleNet、GpuPacked：src/sid/train.py（照抄）
  - _NEIGH、_dead_group、replay：src/go_data.py（照抄）
和原版不同的只有：
  - fast_settings(device)：原版一開頭就呼叫 torch.cuda.get_device_name，沒有 CUDA 會出錯；
    改成「不是 cuda 就不用半精度、不用 channels_last」。cuda 上的行為和原版相同。
  - pick_device()、amp_ctx()、sync()：讓同一份程式在 Mac（mps／cpu）上也能跑小測試和推論。

輸入格式（lucas 的設計，詳見 Task2_Project/src/cnn_v2/common.py 開頭）：
  一盤棋從「目標玩家」那一方看，畫成 260 張 19×19 的平面：
    開局 64 張盤面（第 2、4、…、128 手後）+ 收尾 64 張盤面（最後 126、124、…、0 手前），
    每張盤面 2 個平面（自己的子、對手的子），再加 4 個常數平面
    （全 1、目標執黑、最後一手是對手下的、HD[1]）。
  所以模型「一盤只跑一次」，比我們每手跑一次 CNN 快很多。
  cap[i] = 第 i 手那顆子在第幾手被提掉（沒被提就是 n；PASS 或自殺就是 i 自己）。
"""
import contextlib

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------------- 常數（cnn_v2/common.py）
SIZE, NPT, PASS = 19, 361, 361
KS = KE = 64                      # snapshots in the start / end block
STRIDE = 2
NSNAP = KS + KE
NCONST = 4
CIN = 2 * NSNAP + NCONST          # 260
LMAX = 448                        # >= longest game (445 train, 367 test)


# ----------------------------------------------------------------------------- 裝置（任務一新增）
def pick_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def fast_settings(device):
    """(半精度, channels_last)。cuda：照 lucas（GTX 16xx 不用，其他用）；不是 cuda：都不用。"""
    if device.type != "cuda":
        return False, False
    if "GTX 16" in torch.cuda.get_device_name(device):
        return False, False
    return True, True


def amp_ctx(device, enabled):
    return torch.autocast("cuda", dtype=torch.float16) if (device.type == "cuda" and enabled) else contextlib.nullcontext()


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


# ----------------------------------------------------------------------------- 對稱（cnn_v2/common.py）
def sym_perms():
    """[8, 362] int64: point p -> image of p under symmetry s (flip x if s >= 4, then s % 4 quarter turns).
    Index 361 (pass / padding) maps to itself."""
    out = np.empty((8, NPT + 1), np.int64)
    for s in range(8):
        for p in range(NPT):
            y, x = divmod(p, SIZE)
            if s & 4:
                x = SIZE - 1 - x
            for _ in range(s & 3):
                y, x = x, SIZE - 1 - y
            out[s, p] = y * SIZE + x
        out[s, NPT] = NPT
    return out


# ----------------------------------------------------------------------------- 盤面繪製（cnn_v2/common.py）
class Renderer:
    """Builds the [B, CIN, 19, 19] float16 input on the GPU."""

    def __init__(self, device, half=True, channels_last=True):
        self.device, self.half, self.cl = device, half, channels_last
        self.perm = torch.as_tensor(sym_perms(), device=device)
        self.ks = torch.arange(1, KS + 1, device=device) * STRIDE                  # 2..128
        self.ke_off = (KE - 1 - torch.arange(KE, device=device)) * STRIDE          # 126..0

    def __call__(self, mv, cp, n, colour, sym, hd):
        """mv, cp: int [B, L] (cuda); n, colour (0 = target black, 1 = white), sym (0..7), hd (0/1): int [B]."""
        dev = self.device
        mv = mv.long()
        cp = cp.long()
        n = n.long()
        colour = colour.long()
        B, L = mv.shape
        i = torch.arange(L, device=dev)
        t = torch.cat([self.ks.expand(B, -1), n[:, None] - self.ke_off[None, :]], 1)       # [B, S] states
        t = torch.where(t <= n[:, None], t, torch.zeros_like(t))                             # start block past the end -> empty
        present = (i[None, None, :] < t[:, :, None]) & (cp[:, None, :] >= t[:, :, None])   # [B, S, L]
        own = (i[None, :] & 1) == colour[:, None]                                           # move i is black iff i even
        pt = torch.gather(self.perm[sym.long()], 1, mv)                                     # [B, L] symmetry applied
        col = torch.where(pt == PASS, torch.full_like(pt, 2 * NPT), pt + NPT * (~own).long())
        out = torch.zeros(B, NSNAP, 2 * NPT + 1, device=dev, dtype=torch.float32)   # fp32: native atomics
        out.scatter_add_(2, col[:, None, :].expand(B, NSNAP, L), present.to(torch.float32))
        dt = torch.float16 if self.half else torch.float32
        snaps = out[:, :, :2 * NPT].to(dt).reshape(B, 2 * NSNAP, SIZE, SIZE)
        last_by_target = ((n - 1) & 1) == colour
        const = torch.stack([torch.ones(B, device=dev),
                             (colour == 0).float(),
                             (~last_by_target).float(),
                             (hd == 1).float()], 1).to(dt)
        const = const[:, :, None, None].expand(B, NCONST, SIZE, SIZE)
        x = torch.cat([snaps, const], 1)
        return x.contiguous(memory_format=torch.channels_last) if self.cl else x.contiguous()


# ----------------------------------------------------------------------------- 模型（cnn_v2/common.py、sid/train.py）
class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(c)
        self.c2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(c)
        nn.init.zeros_(self.b2.weight)            # each block starts as the identity

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        return F.relu(x + self.b2(self.c2(y)))


def param_groups(model, wd):
    decay, no = [], []
    for name, p in model.named_parameters():
        (no if p.ndim <= 1 or name == 'pos_emb' else decay).append(p)     # pos_emb：StyleViT 的位置編碼，不做 weight decay
    return [{'params': decay, 'weight_decay': wd}, {'params': no, 'weight_decay': 0.0}]


class StyleNet(nn.Module):
    def __init__(self, ncls, ch=128, blocks=10, head=96, pos=8, emb=256, drop=0.2, scale=24.0):
        super().__init__()
        self.cfg = dict(ncls=ncls, ch=ch, blocks=blocks, head=head, pos=pos, emb=emb, drop=drop, scale=scale)
        self.stem = nn.Sequential(nn.Conv2d(CIN, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.ReLU(inplace=True))
        self.trunk = nn.Sequential(*[Block(ch) for _ in range(blocks)])
        self.hconv = nn.Sequential(nn.Conv2d(ch, head, 1, bias=False), nn.BatchNorm2d(head), nn.ReLU(inplace=True))
        self.pconv = nn.Sequential(nn.Conv2d(ch, pos, 1, bias=False), nn.BatchNorm2d(pos), nn.ReLU(inplace=True))
        self.drop = nn.Dropout(drop)
        self.fc = nn.Linear(2 * head + pos * NPT, emb)
        self.bn = nn.BatchNorm1d(emb)
        self.W = nn.Parameter(torch.randn(ncls, emb) * 0.05)
        self.scale = scale

    def embed(self, x):
        t = self.trunk(self.stem(x))
        h = self.hconv(t)
        f = torch.cat([h.mean((2, 3)), h.amax((2, 3)), self.pconv(t).flatten(1)], 1).float()
        return F.normalize(self.bn(self.fc(self.drop(f))), dim=1)

    def logits(self, e):
        return self.scale * e @ F.normalize(self.W, dim=1).t()

    def forward(self, x):
        return self.logits(self.embed(x))


# ----------------------------------------------------------------------------- 模型 B：Transformer 版（任務一 11/21 新增）
class _ViTBlock(nn.Module):
    """Pre-LN Transformer 層：x + DropPath(Attn(LN(x)))，再 x + DropPath(MLP(LN(x)))。"""

    def __init__(self, dim, heads, mlp, drop_path):
        super().__init__()
        self.heads = heads
        self.n1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.n2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, mlp * dim)
        self.fc2 = nn.Linear(mlp * dim, dim)
        self.dp = drop_path

    def _drop(self, y):
        """Stochastic depth：訓練時每個樣本以機率 dp 整條殘差分支丟掉（剩下的放大 1/(1-dp)）。"""
        if not self.training or self.dp == 0:
            return y
        keep = (torch.rand(y.shape[0], 1, 1, device=y.device) >= self.dp).to(y.dtype)
        return y * keep / (1 - self.dp)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, T, D)
        x = x + self._drop(self.proj(a))
        return x + self._drop(self.fc2(F.gelu(self.fc1(self.n2(x)))))


class StyleViT(nn.Module):
    """sid 的 Transformer 版（「B 方案」）：輸入、輸出和 StyleNet 完全相同，只換掉中間的 ResNet 主幹。

    設計（為什麼這樣做）：
      1. token = 棋盤上的一個交叉點（361 個）。每點的 260 個輸入數字就是「這一點在 128 張快照裡
         有沒有我的子／對手的子」＋ 4 個常數，也就是這一點的完整歷史。不用「一張快照一個 token」，
         因為那樣要先把 19×19 壓扁，棋形細節會丟掉。
      2. 前面只放「一層」3×3 卷積當 stem（不是純線性投影）：讓每個 token 一開始就帶有 3×3 鄰域的局部棋形。
         文獻（Xiao et al. 2021 "Early Convolutions Help Transformers See Better"）的結論是：小的卷積 stem
         讓訓練更穩、對學習率不敏感，而且**不管資料多寡都有幫助**，所以將來加 OGS 也不用拿掉。
         只放一層，是為了不要變成另一顆 ResNet（那就失去互補性了）：全盤關係仍然全部交給 attention。
      3. 位置編碼用「學出來的絕對位置」（每點一個向量），不做對稱增強：方向（習慣先下哪個角）是認人線索，
         這點和 StyleNet 刻意不做 TTA 的理由相同。
      4. Pre-LN、GELU、stochastic depth（drop_path，越深的層丟越多）：小資料上訓練 ViT 的標準配方，
         比 Post-LN 穩、半精度也穩。資料變多（OGS）時把 drop_path 調小即可。
      5. 輸出頭照抄 StyleNet：96 維的「平均＋最大」池化，加上 8 維 ×361 點的「位置特徵」攤平，
         再 fc → 256 維 → BN → 單位長度；分類一樣是 cosine × scale。
         所以 embed()／logits() 的介面完全相同，sid_predict.py、合併流程都不用改。
      6. 將來加 OGS（資料變 2～3 倍）時要放大的是 depth（層數）和 dim，介面不變。
    """

    def __init__(self, ncls, dim=256, depth=8, heads=8, mlp=4, head=96, pos=8, emb=256, drop=0.2,
                 drop_path=0.1, scale=24.0, arch="vit"):
        super().__init__()
        self.cfg = dict(arch="vit", ncls=ncls, dim=dim, depth=depth, heads=heads, mlp=mlp, head=head, pos=pos,
                        emb=emb, drop=drop, drop_path=drop_path, scale=scale)
        self.stem = nn.Sequential(nn.Conv2d(CIN, dim, 3, padding=1, bias=False), nn.BatchNorm2d(dim), nn.GELU())
        self.pos_emb = nn.Parameter(torch.zeros(1, NPT, dim))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)
        self.blocks = nn.ModuleList([_ViTBlock(dim, heads, mlp, drop_path * i / max(1, depth - 1)) for i in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.hproj = nn.Linear(dim, head)
        self.pproj = nn.Linear(dim, pos)
        self.drop = nn.Dropout(drop)
        self.fc = nn.Linear(2 * head + pos * NPT, emb)
        self.bn = nn.BatchNorm1d(emb)
        self.W = nn.Parameter(torch.randn(ncls, emb) * 0.05)
        self.scale = scale
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def embed(self, x):
        t = self.stem(x).flatten(2).transpose(1, 2) + self.pos_emb        # [B, 361, dim]
        for blk in self.blocks:
            t = blk(t)
        t = self.norm(t)
        h = F.gelu(self.hproj(t))                                          # [B, 361, head]
        p = F.gelu(self.pproj(t))                                          # [B, 361, pos]
        f = torch.cat([h.mean(1), h.amax(1), p.flatten(1)], 1).float()
        return F.normalize(self.bn(self.fc(self.drop(f))), dim=1)

    def logits(self, e):
        return self.scale * e @ F.normalize(self.W, dim=1).t()

    def forward(self, x):
        return self.logits(self.embed(x))


def build_model(cfg):
    """依存檔裡的 cfg 建模型：沒有 arch（以前存的 sid）或 arch == 'resnet' → StyleNet；'vit' → StyleViT。"""
    cfg = dict(cfg)
    arch = cfg.pop("arch", "resnet")
    return StyleViT(**cfg) if arch == "vit" else StyleNet(**cfg)


class GpuPacked:
    """The packed moves / cap arrays on the GPU with the same fixed-width gather as cnn_v2.common.Packed."""

    def __init__(self, moves, cap, device):
        self.moves = torch.as_tensor(np.asarray(moves, np.int16), device=device)
        self.cap = torch.as_tensor(np.asarray(cap, np.int16), device=device)
        self.device = device

    def gather(self, start, n):
        """start, n: int64 tensors [B] on the device. Returns mv, cp int16 [B, L]; padding is PASS / -1."""
        L = int(min(LMAX, (int(n.max()) + 31) // 32 * 32))
        ar = torch.arange(L, device=self.device)
        valid = ar[None, :] < n[:, None]
        idx = torch.where(valid, start[:, None] + ar[None, :], torch.zeros((), dtype=torch.long, device=self.device))
        mv = torch.where(valid, self.moves[idx], torch.full((), PASS, dtype=torch.int16, device=self.device))
        cp = torch.where(valid, self.cap[idx], torch.full((), -1, dtype=torch.int16, device=self.device))
        return mv, cp


# ----------------------------------------------------------------------------- 提子重播（go_data.py）
_NEIGH = []
for _p in range(NPT):
    _y, _x = divmod(_p, SIZE)
    _NEIGH.append(tuple(q for q, ok in ((_p - SIZE, _y > 0), (_p + SIZE, _y < SIZE - 1),
                                        (_p - 1, _x > 0), (_p + 1, _x < SIZE - 1)) if ok))
_NEIGH = tuple(_NEIGH)


class IllegalMove(ValueError):
    pass


def _dead_group(board, start):
    """Stones of start's group if it has no liberty, else None (stops at the first liberty)."""
    colour = board[start]
    seen = {start}
    stack = [start]
    while stack:
        p = stack.pop()
        for q in _NEIGH[p]:
            v = board[q]
            if v == 0:
                return None
            if v == colour and q not in seen:
                seen.add(q)
                stack.append(q)
    return seen


def replay(pts, colours):
    """Play the moves with sgfmill's rules and return (cap, n_captured, n_suicide).
    colours: 1 = black, 2 = white."""
    n = len(pts)
    board = [0] * NPT
    placed_at = [0] * NPT
    cap = [n] * n
    n_captured = n_suicide = 0
    for i in range(n):
        p = pts[i]
        if p == PASS:
            cap[i] = i
            continue
        if board[p]:
            raise IllegalMove('move %d plays on an occupied point %d' % (i, p))
        c = colours[i]
        board[p] = c
        placed_at[p] = i
        opp = 3 - c
        took = False
        for q in _NEIGH[p]:
            if board[q] == opp:
                g = _dead_group(board, q)
                if g:
                    for r in g:
                        board[r] = 0
                        cap[placed_at[r]] = i
                    n_captured += len(g)
                    took = True
        if not took:
            g = _dead_group(board, p)
            if g:
                for r in g:
                    board[r] = 0
                    cap[placed_at[r]] = i
                n_suicide += len(g)
    return cap, n_captured, n_suicide


def game_cap(pts):
    """一盤棋（黑先、交替）的 cap。"""
    return replay(list(pts), [1 if i % 2 == 0 else 2 for i in range(len(pts))])[0]


def load_model(path, device):
    """讀 train_sid.py 存的 best.pth／last.pth，回傳（eval 模式的模型, 存檔內容）。StyleNet 或 StyleViT 依 cfg 決定。"""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(ck["cfg"])
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck
