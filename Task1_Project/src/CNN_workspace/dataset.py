"""第 2 關：把棋譜變成 CNN 的訓練資料。

訓練題目：「這盤棋是哪一位訓練玩家下的？」（分類）
  一筆資料 = 一盤棋隨機抽 K 手（預設 32），每手做成 7 張 19×19 的平面
             + 這盤棋是誰下的（玩家編號）
  模型為了答對，被迫學會分辨棋風；訓練完拿掉分類層，倒數第二層的輸出就是棋風向量。

每一手的 7 張平面（都從「下這手的人」的角度，不分黑白）：
  0  自己的子              1  對手的子
  2  全部填 1（讓 CNN 分得出棋盤邊緣）
  3  對手上一手下在哪      4  對手上上一手下在哪
  5  這手下在哪（他的選擇，最關鍵的一層）
  6  整層填「手數 ÷ 300」（上限 1），告訴模型現在是開局、中盤還是收官

資料上的決定：
  - 排除 val/seed0 的 400 位驗證玩家（之後用 seed0 假考卷評 CNN，不能讓模型先看過他們）
  - 排除讓 2 子以上的棋（HD >= 2，盤面重建不正確）
  - 只用「可用的棋 >= 20 盤」的玩家當分類對象
  - 每位玩家抽約 5% 的棋留作「監測組」：訓練中看模型對沒見過的棋猜得準不準
  - 不做棋盤旋轉、翻轉（10 月實驗：「習慣下哪個角」本身就是棋風）
  - 盤面在取資料時才現場重建（全部預先存起來約需 80 GB）

需要的檔案：data/index.csv（要有 hd 欄）、data/moves.bin（build_index.py）、
            val/seed0/val_players.txt（make_val_exam.py --seed 0）
"""
import os, sys
import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))   # 上一層 src/：common.py、sgf_utils.py
sys.path.insert(0, _HERE)                    # 同一層 CNN_workspace/：go_board.py、dataset.py
from common import ROOT, DATA, load_moves
from go_board import replay, replay_pairs, liberties, BLACK, WHITE, EMPTY, SIZE, NPTS, PASS

N_PLANES = 7
PLANE_NAMES = ["自己的子", "對手的子", "全部是 1", "對手上一手", "對手上上一手", "這手下在哪", "手數/300"]


# ---------------------------------------------------------------- 單盤棋 → 張量
def own_move_indices(n_moves, color):
    """這位玩家自己下的是第幾手：執黑是第 0、2、4…手，執白是第 1、3、5…手。"""
    return np.arange(0 if color == "B" else 1, n_moves, 2)


def pick_moves(n_moves, color, k, rng=None):
    """從這位玩家自己的手數中選出 k 手。

    rng 有給（訓練）：隨機抽，每次抽到的都不同，等於免費的資料擴增。
    rng 是 None（評估）：平均間隔取 k 手，結果固定，同一盤棋每次都得到同樣的向量。
    """
    own = own_move_indices(n_moves, color)
    if rng is None:
        pos = np.linspace(0, len(own) - 1, k).round().astype(int)
        return own[pos]
    return np.sort(rng.choice(own, size=k, replace=len(own) < k))


def encode(moves, color, picks):
    """把一盤棋的指定手數做成平面。

    moves: 整盤棋的點位（黑先交替）；color: 'B' 或 'W'（被辨識的人執的顏色）
    picks: 要的手數（都必須是這個人自己下的手）
    回傳: float32 陣列，形狀 (len(picks), 7, 19, 19)
    """
    snaps = replay(moves, picks)                         # 第 1 關：每手「下之前」的盤面
    me = BLACK if color == "B" else WHITE
    x = np.zeros((len(picks), N_PLANES, NPTS), dtype=np.float32)
    for i, k in enumerate(picks):
        k = int(k)
        b = snaps[k]
        x[i, 0] = b == me
        x[i, 1] = (b != EMPTY) & (b != me)
        x[i, 2] = 1.0
        if k >= 1 and moves[k - 1] != PASS:
            x[i, 3, int(moves[k - 1])] = 1.0
        if k >= 3 and moves[k - 3] != PASS:
            x[i, 4, int(moves[k - 3])] = 1.0
        if moves[k] != PASS:
            x[i, 5, int(moves[k])] = 1.0
        x[i, 6] = min(k / 300.0, 1.0)
    return x.reshape(len(picks), N_PLANES, SIZE, SIZE)


# ---------------------------------------------------------------- 第 2 版特徵（20 張平面）
N_PLANES_V2 = 20
PLANE_NAMES_V2 = [
    "自己的子", "對手的子", "全部是 1",
    "自己：只剩 1 口氣", "自己：2 口氣", "自己：3 口氣以上",
    "對手：只剩 1 口氣", "對手：2 口氣", "對手：3 口氣以上",
    "對手上 1 手", "對手上 2 手", "對手上 3 手", "對手上 4 手",
    "自己上 1 手", "自己上 2 手",
    "這手下在哪",
    "這手提掉的子",
    "這手下完後，自己那塊棋的氣（÷4，上限 1）",
    "這手讓對手變成被打吃的子",
    "手數/300",
]


def n_planes(fv):
    """特徵版本 → 每手幾張平面。第 1 版 7 張（run1～run3），第 2 版 20 張。"""
    return N_PLANES if fv == 1 else N_PLANES_V2


def encode_v2(moves, color, picks):
    """第 2 版：在第 1 版的基礎上，加上「氣」「這手的後果」「更長的歷史」。

    為什麼要加：CNN 只看黑白子的話，要自己推算「哪塊棋快被吃」，大棋塊很難算準。
    直接告訴它氣數，它就能把力氣花在「這個人在這種局面下怎麼選擇」，也就是棋風上。
    回傳: float32 陣列，形狀 (len(picks), 20, 19, 19)
    """
    pairs = replay_pairs(moves, picks)
    me = BLACK if color == "B" else WHITE
    opp = WHITE if me == BLACK else BLACK
    x = np.zeros((len(picks), N_PLANES_V2, NPTS), dtype=np.float32)
    for i, k in enumerate(picks):
        k = int(k)
        b, a = pairs[k]                                  # 下之前、下之後
        libs_b, _ = liberties(b)
        mine, theirs = b == me, b == opp
        x[i, 0] = mine
        x[i, 1] = theirs
        x[i, 2] = 1.0
        x[i, 3] = mine & (libs_b == 1)
        x[i, 4] = mine & (libs_b == 2)
        x[i, 5] = mine & (libs_b >= 3)
        x[i, 6] = theirs & (libs_b == 1)
        x[i, 7] = theirs & (libs_b == 2)
        x[i, 8] = theirs & (libs_b >= 3)
        for j, back in enumerate((1, 3, 5, 7)):          # 對手最近 4 手：第 k-1、k-3、k-5、k-7 手
            if k >= back and moves[k - back] != PASS:
                x[i, 9 + j, int(moves[k - back])] = 1.0
        for j, back in enumerate((2, 4)):                # 自己最近 2 手：第 k-2、k-4 手
            if k >= back and moves[k - back] != PASS:
                x[i, 13 + j, int(moves[k - back])] = 1.0
        p = int(moves[k])
        if p != PASS:
            x[i, 15, p] = 1.0
            x[i, 16] = theirs & (a == EMPTY)             # 下之前是對手的子、下之後變空 = 被這手提掉
            libs_a, labels_a = liberties(a)
            if a[p] == me:                               # （自殺的話這手的子已被拿掉，這張留空）
                grp = labels_a[me] == labels_a[me][p]
                x[i, 17] = grp * min(libs_a[p] / 4.0, 1.0)
            x[i, 18] = (a == opp) & (libs_a == 1) & (libs_b != 1)   # 這手之後才變成只剩 1 口氣
        x[i, 19] = min(k / 300.0, 1.0)
    return x.reshape(len(picks), N_PLANES_V2, SIZE, SIZE)


def encode_fv(moves, color, picks, fv=1):
    """依特徵版本選擇做法：1 = 原本 7 張，2 = 新的 20 張。"""
    return encode(moves, color, picks) if fv == 1 else encode_v2(moves, color, picks)


# ---------------------------------------------------------------- 決定誰、哪些棋拿來訓練
def build_splits(val_players_path=None, min_games=20, monitor_frac=0.05, seed=0):
    """回傳訓練組、監測組的列號與標籤，以及玩家名單（標籤 i ⇔ players[i]）。"""
    if val_players_path is None:
        val_players_path = os.path.join(ROOT, "val", "seed0", "val_players.txt")
    idx = pd.read_csv(os.path.join(DATA, "index.csv"),
                      usecols=["row_id", "player_id", "color", "start", "n_moves", "hd"])
    if (idx.hd < 0).any():
        raise SystemExit("index.csv 的 hd 欄有 -1：請用 v1.1 訓練集重跑 build_index.py")
    hd = idx.hd.values
    val_players = set(open(val_players_path).read().split())

    ok = (hd <= 1) & ~idx.player_id.isin(val_players).values
    df = idx[ok]
    cnt = df.groupby("player_id").size()
    players = sorted(cnt[cnt >= min_games].index)
    label_of = {p: i for i, p in enumerate(players)}
    df = df[df.player_id.isin(label_of)]

    rng = np.random.default_rng(seed)
    is_monitor = rng.random(len(df)) < monitor_frac
    labels = df.player_id.map(label_of).values.astype(np.int64)
    rows = df.row_id.values
    return {
        "players": players,
        "train_rows": rows[~is_monitor], "train_labels": labels[~is_monitor],
        "monitor_rows": rows[is_monitor], "monitor_labels": labels[is_monitor],
        "excluded_val_players": len(val_players),
        "excluded_hd_games": int((hd > 1).sum()),
    }


# ---------------------------------------------------------------- PyTorch Dataset
try:
    import torch
    from torch.utils.data import Dataset
except ImportError:            # 沒裝 torch 時，上面的函式仍可單獨使用
    torch, Dataset = None, object


class GameDataset(Dataset):
    """第 i 筆 = (第 i 盤棋抽 k 手做成的平面 [k, 7, 19, 19], 玩家編號)。

    train=True：每次隨機抽 k 手；train=False：固定平均間隔取 k 手。
    moves.bin 在每個 DataLoader 工人裡第一次用到時才打開，避免多個行程搶同一個檔案物件。
    """

    def __init__(self, rows, labels, k=32, train=True, fv=1):
        idx = pd.read_csv(os.path.join(DATA, "index.csv"), usecols=["start", "n_moves", "color"])
        rows = np.asarray(rows)
        self.starts = idx.start.values[rows].astype(np.int64)
        self.lens = idx.n_moves.values[rows].astype(np.int64)
        self.colors = idx.color.values[rows]
        self.labels = np.asarray(labels, dtype=np.int64)
        self.k, self.train, self.fv = k, train, fv          # fv：特徵版本（1 = 7 張、2 = 20 張）
        self.moves = None
        self.rng = None

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        if self.moves is None:
            self.moves = load_moves()
            self.rng = np.random.default_rng()          # 每個工人各自的亂數
        s, n = self.starts[i], self.lens[i]
        mv = np.asarray(self.moves[s:s + n], dtype=np.int64)
        picks = pick_moves(n, self.colors[i], self.k, self.rng if self.train else None)
        x = encode_fv(mv, self.colors[i], picks, self.fv)
        return torch.from_numpy(x), int(self.labels[i])
