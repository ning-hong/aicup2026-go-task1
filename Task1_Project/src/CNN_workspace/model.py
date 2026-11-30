"""第 3 關：CNN 模型本身（StyleNet）。

一盤棋的資料是 (K, 7, 19, 19)：K 手，每手 7 張 19×19 平面（見 dataset.py）。
模型分三段：

  ① 看「一手」：小型 ResNet
       (7, 19, 19) ──卷積 + 6 個殘差塊──> (64, 19, 19) ──1×1 卷積壓成 8 層、攤平──> 2,888 個數字
       ──全連接──> 這一手的向量（256 維）
     攤平而不是整張平均：「下在棋盤哪裡」本身就是棋風，要保留位置資訊。

  ② 把一盤棋的 K 手合起來：取平均
       K 個 256 維向量 ──平均──> 1 個 256 維向量 ──全連接──> 這盤棋的「棋風向量」（embedding）
     取平均的好處：和手的順序無關；K 可以隨意改（訓練用 8 手、評估用 32 手都行）。

  ③ 分類：棋風向量 ──全連接──> 每位訓練玩家一個分數（logits），分數最高的就是模型的猜測。
  ④（run5 起，可選）猜棋力：棋風向量 ──全連接──> 10 個等級（D、C、B、A、1D～6D）各一個分數。

訓練完之後（第 5 關），丟掉 ③，只用 ② 的棋風向量：
  同一個人的棋，向量會靠得很近 → 拿考題的向量去比 400 位候選人的向量，就能配對。
"""
import os, sys
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))   # 上一層 src/：common.py、sgf_utils.py
sys.path.insert(0, _HERE)                    # 同一層 CNN_workspace/：go_board.py、dataset.py
from dataset import N_PLANES, n_planes

SIZE = 19


class ResBlock(nn.Module):
    """殘差塊：兩層 3×3 卷積，再把輸入直接加回輸出（x + f(x)）。

    「加回去」讓每一塊只需要學「要在原本的基礎上修正什麼」，
    網路疊深了也還訓練得動（這就是 ResNet 的核心想法）。
    """

    def __init__(self, c):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c)

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return F.relu(x + y)


class StyleNet(nn.Module):
    """head="linear"：一般分類層（run1、run2），分數 = w·e + b。
    head="cosine"：CosFace 用的分類層，分數 = cos(w, e)：棋風向量和每位玩家的 w 都先縮放成長度 1，
                   和考試時的 cosine 比對規則一致（margin 在 train.py 的 loss 裡加）。"""

    def __init__(self, n_classes, channels=64, blocks=6, move_dim=256, emb_dim=256,
                 in_planes=N_PLANES, head="linear", n_ranks=0):
        super().__init__()
        self.head = head
        # ① 看一手
        self.stem = nn.Sequential(
            nn.Conv2d(in_planes, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels), nn.ReLU())
        self.blocks = nn.Sequential(*[ResBlock(channels) for _ in range(blocks)])
        self.squeeze = nn.Sequential(                      # 64 層壓成 8 層，攤平後才不會太大
            nn.Conv2d(channels, 8, 1, bias=False),
            nn.BatchNorm2d(8), nn.ReLU())
        self.move_fc = nn.Linear(8 * SIZE * SIZE, move_dim)
        # ② 一盤棋的棋風向量
        self.game_fc = nn.Linear(move_dim, emb_dim)
        # ③ 分類
        self.classifier = nn.Linear(emb_dim, n_classes, bias=(head == "linear"))
        # ④ 猜棋力（n_ranks = 0 就沒有這個出口，舊模型 run1～run4 都是 0）
        self.rank_head = nn.Linear(emb_dim, n_ranks) if n_ranks else None

    def move_vectors(self, x):
        """(B, K, 7, 19, 19) → (B, K, move_dim)：每一手各自算一個向量。"""
        B, K = x.shape[:2]
        h = x.reshape(B * K, *x.shape[2:])                 # 把 B 盤 × K 手攤成 B*K 張「一手」
        h = self.squeeze(self.blocks(self.stem(h)))        # (B*K, 8, 19, 19)
        h = F.relu(self.move_fc(h.flatten(1)))             # (B*K, move_dim)
        return h.reshape(B, K, -1)

    def embed(self, x):
        """(B, K, 7, 19, 19) → (B, emb_dim)：每盤棋的棋風向量。"""
        return self.game_fc(self.move_vectors(x).mean(dim=1))

    def forward(self, x):
        """(B, K, 7, 19, 19) → (B, n_classes)：每位玩家的分數。
        head="cosine" 時回傳的是 cosine（介於 −1 和 1），train.py 會再乘上 scale、扣掉 margin。"""
        e = self.embed(x)
        if self.head == "cosine":
            return F.normalize(e, dim=1) @ F.normalize(self.classifier.weight, dim=1).T
        return self.classifier(e)


def build_model(ck_args, n_classes):
    """依照存檔裡的訓練設定，蓋出同樣結構的模型（cnn_predict.py 讀存檔時用）。"""
    head = "cosine" if ck_args.get("loss", "ce") == "cosface" else "linear"
    fv = ck_args.get("features", 1)                       # 舊存檔沒有這個欄位 = 第 1 版（7 張）
    return StyleNet(n_classes=n_classes, channels=ck_args["channels"], blocks=ck_args["blocks"], head=head,
                    in_planes=n_planes(fv), n_ranks=ck_args.get("n_ranks", 0))


def pick_device(name="auto"):
    """有 Apple GPU（MPS）就用，其次 NVIDIA（CUDA），都沒有就用 CPU。"""
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def count_params(model):
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------- 自我檢查
if __name__ == "__main__":
    def check(name, cond):
        print(("  通過 " if cond else "  失敗 ") + name)
        if not cond:
            raise SystemExit(1)

    torch.manual_seed(0)
    dev = pick_device()
    print(f"裝置：{dev}")
    m = StyleNet(n_classes=5762).to(dev)
    print("[1] 參數數量（每一段各有多少個可調整的數字）")
    for name, part in [("① 卷積（stem + 6 個殘差塊 + 壓縮）", [m.stem, m.blocks, m.squeeze]),
                       ("① 一手 → 向量（move_fc）", [m.move_fc]),
                       ("② 平均後 → 棋風向量（game_fc）", [m.game_fc]),
                       ("③ 分類層（classifier）", [m.classifier])]:
        n = sum(count_params(p) for p in part)
        print(f"  {name:<28} {n:>10,}")
    print(f"  {'合計':<28} {count_params(m):>10,}")

    print("[2] 形狀")
    x = torch.randn(4, 32, N_PLANES, SIZE, SIZE, device=dev)
    m.eval()
    with torch.no_grad():
        mv, emb, out = m.move_vectors(x), m.embed(x), m(x)
    print(f"  輸入 {tuple(x.shape)} → 每手向量 {tuple(mv.shape)} → 棋風向量 {tuple(emb.shape)} → 分數 {tuple(out.shape)}")
    check("形狀正確", mv.shape == (4, 32, 256) and emb.shape == (4, 256) and out.shape == (4, 5762))

    print("[3] 平均的性質")
    with torch.no_grad():
        perm = torch.randperm(32, device=dev)
        e_perm = m.embed(x[:, perm])
        e8 = m.embed(x[:, :8])
    check("把 32 手的順序打亂，棋風向量不變", torch.allclose(emb, e_perm, atol=1e-4))
    check("只給 8 手也能算（訓練、評估可以用不同手數）", e8.shape == (4, 256))
    with torch.no_grad():
        one = m.embed(x[:1])
        batch = m.embed(x)[:1]
    check("評估模式下，一盤棋單獨算和放在一批裡算結果一樣", torch.allclose(one, batch, atol=1e-4))

    print("[4] CosFace 用的分類層（head=\"cosine\"）")
    mc = StyleNet(n_classes=5762, head="cosine").to(dev).eval()
    with torch.no_grad():
        cos = mc(x)
    check("輸出形狀正確", cos.shape == (4, 5762))
    check("輸出都是 cosine（介於 −1 和 1）", bool((cos.abs() <= 1 + 1e-5).all()))
    check("分類層沒有偏差值（純 cosine）", mc.classifier.bias is None)
    print("\n模型自我檢查全部通過。")
