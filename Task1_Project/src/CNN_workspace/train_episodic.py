"""run5：「模擬考」式訓練 + 猜棋力。

為什麼要換訓練方式：
  run1～run4 的訓練題目是「這盤棋是 5,762 人裡的誰」（背名字），
  新增測試集考的卻是「1～5 盤陌生人的棋，和 600 位也是陌生人的候選人比，找出同一人」。
  監測正確率（認熟人）進步了，認陌生人卻幾乎沒進步 → 訓練題目要改成和考試一樣。

每一步（一批）的「模擬考」：
  1. 抽 64 個人（--players），每人 4 盤棋（--games），每盤隨機取 8 手（--k-train）
  2. 每盤棋算出棋風向量（長度縮放成 1）
  3. 每個人的「代表向量」= 他那幾盤的平均；
     但算某一盤自己的分數時，自己那個人的代表只用「另外 3 盤」（不能偷看自己）
  4. 每盤棋要和自己那個人的代表最像、和其他 63 人的代表都不像（64 選 1 的分類，cross entropy）
  一半的批次（--same-rank-frac）只從同一個棋力等級抽人：棋力相同時，只能靠真正的棋風分辨。

猜棋力（第二個出口）：
  每盤棋的棋風向量 ──全連接──> 10 個等級（D、C、B、A、1D～6D），和真正等級比（cross entropy，比重 --rank-weight）。
  用途：任務一可以多一條「棋力像不像」的線索；這個出口本身也能拿去做任務二。

和 train.py 的其他差別：
  - 依「人」抽樣：每個人被抽到的機會一樣（train.py 依「棋」抽，100 盤以上的老手佔 78%）
  - 不需要「每人至少 20 盤」：4 盤以上就能用（但 15～19 盤的人保留給 t2 假考卷，不拿來訓練）
  - 預設從 run4 的權重接著練（--init run4）：「看棋盤」的部分沿用，丟掉舊的「猜 5,762 人」出口
  - 每輪結束直接考 t2_seed0（舊做法：整盤取 32 手、不加 Naive Bayes），用這個分數挑 best.pt

用法（在 Task1_Project/ 底下、已啟用 .venv）：
  python3 src/CNN_workspace/train_episodic.py --name run5 --bench 30       # 先測速度，估算總時間
  caffeinate -i python3 src/CNN_workspace/train_episodic.py --name run5 --epochs 10
  caffeinate -i python3 src/CNN_workspace/train_episodic.py --name run5 --epochs 10 --resume   # 中斷後接著跑

--add-gallery（11/17 加的實驗）：把某份考卷的「候選人」也當成訓練玩家。
  官方候選檔每盤棋都標了是哪位候選人下的，所以考試要分辨的那些人，訓練時就可以先學過。
  只讀候選檔（gallery.csv），題目檔的棋完全不碰；開始前會檢查加進來的棋沒有任何一盤和題目相同。
  候選人沒有棋力標籤（官方沒給），所以他們不參加「猜棋力」，也不會出現在「同棋力」的批次裡。
  注意：這樣練出來的模型看過那份考卷的玩家，只能用那一份考卷評分；
        三份 t2 假考卷抽自同一批玩家，所以另外兩份的分數會偏高、不能看，也不能把它放進正式的合併。
  caffeinate -i python3 src/CNN_workspace/train_episodic.py --name tx_seed0 --add-gallery t2_seed0 --epochs 10 --stop-after 4

存檔（results/cnn/<名稱>/）：config.json、log.csv、last.pt、best.pt。
best.pt 的格式和 run1～run4 相容：cnn_predict.py、explore_t2.py、ensemble.py 都能直接用 --run run5。
"""
import argparse, contextlib, csv, glob, json, math, os, sys, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))   # 上一層 src/：common.py、score.py
sys.path.insert(0, _HERE)
from common import ROOT, DATA, load_moves
from dataset import pick_moves, encode_fv, own_move_indices, n_planes
from model import StyleNet, pick_device, count_params

RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]      # 由弱到強
RANK_OF = {r: i for i, r in enumerate(RANKS)}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="run5")
    ap.add_argument("--init", default="run4", help="從哪個模型的權重接著練（none = 從零開始）")
    ap.add_argument("--features", type=int, choices=[1, 2], default=2, help="只在 --init none 時用")
    ap.add_argument("--channels", type=int, default=64, help="只在 --init none 時用")
    ap.add_argument("--blocks", type=int, default=6, help="只在 --init none 時用")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--steps", type=int, default=2000, help="每輪幾步")
    ap.add_argument("--players", type=int, default=64, help="每批抽幾個人")
    ap.add_argument("--games", type=int, default=4, help="每人幾盤")
    ap.add_argument("--k-train", type=int, default=8, help="訓練時每盤隨機取幾手")
    ap.add_argument("--min-games", type=int, default=4, help="至少幾盤的玩家才拿來訓練")
    ap.add_argument("--same-rank-frac", type=float, default=0.5, help="幾成的批次只從同一個棋力等級抽人")
    ap.add_argument("--rank-weight", type=float, default=0.3, help="猜棋力的 loss 佔多少比重（0 = 不猜）")
    ap.add_argument("--scale", type=float, default=10.0, help="cosine 放大倍率的起始值（訓練中會自己調）")
    ap.add_argument("--lr", type=float, default=None, help="學習率（預設：接著練 3e-4、從零 1e-3）")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--exam", default="t2_seed0", help="每輪結束考哪份假考卷（挑 best.pt 用）")
    ap.add_argument("--add-gallery", nargs="*", default=[],
                    help="把這些考卷的候選人（只有候選檔的棋）也當成訓練玩家，例如 t2_seed0")
    ap.add_argument("--add-frac", type=float, default=0.0,
                    help="幾成的批次「只」從加進來的候選人裡抽（候選人互相比）。0 = 候選人只和所有人混在一起抽")
    ap.add_argument("--stop-after", type=int, default=0,
                    help="跑完第幾輪就停（0 = 跑完 --epochs）。學習率排程仍照 --epochs 算，方便和別的模型逐輪比較")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--bench", type=int, default=0, help="只跑這麼多步測速度，不存檔")
    ap.add_argument("--skip-initial-exam", action="store_true", help="開始前不先考一次（省約 1～2 分鐘）")
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def fmt_time(sec):
    sec = int(sec)
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def lr_factor(step, warmup, total):
    if step < warmup:
        return (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return 0.5 * (1 + math.cos(math.pi * p))


# ---------------------------------------------------------------- 資料：哪些人、哪些棋
def build_pool(min_games):
    """訓練用的玩家和棋。排除：seed0 驗證玩家（seed0、chrono、t2 假考卷都用他們）、
    15～19 盤的玩家（t2 假考卷的另一半考生）、讓 2 子以上的棋。"""
    idx = pd.read_csv(os.path.join(DATA, "index.csv"),
                      usecols=["row_id", "player_id", "rank", "color", "start", "n_moves", "hd"])
    idx = idx[idx.hd <= 1]
    val = set(open(os.path.join(ROOT, "val", "seed0", "val_players.txt")).read().split())
    cnt = idx.groupby("player_id").size()
    t2_pool = set(cnt[(cnt >= 15) & (cnt < 20)].index)
    keep = cnt[(cnt >= min_games) & ~cnt.index.isin(val) & ~cnt.index.isin(t2_pool)].index
    df = idx[idx.player_id.isin(set(keep))].sort_values(["player_id", "row_id"])
    players = sorted(keep)
    info = {"val": len(val), "t2_pool": len(t2_pool),
            "few": int(((cnt < min_games) & ~cnt.index.isin(val)).sum()),
            "n20": int((cnt.loc[players] >= 20).sum()), "n_small": int((cnt.loc[players] < 20).sum())}
    return df, players, info


NO_RANK = -100          # 沒有棋力標籤（加進來的候選人）；cross_entropy 的 ignore_index


def load_added_galleries(names, exam):
    """讀 --add-gallery 指定的考卷的候選檔。回傳 (玩家名稱, 棋 [(moves, color)], 每位玩家的棋在清單裡的位置)。
    只讀 gallery.csv；另外讀同一份考卷和 --exam 的題目，只用來確認沒有任何一盤重複，不拿來訓練。"""
    from common import read_gallery, read_questions
    key = lambda mv: np.asarray(mv, dtype=np.int16).tobytes()
    players, games, rows = [], [], []
    for name in names:
        d = os.path.join(ROOT, "val", name)
        gal = read_gallery(os.path.join(d, "gallery.csv"))
        for c, gs in gal.items():
            players.append(f"{name}:{c}")
            rows.append(np.arange(len(games), len(games) + len(gs)))
            games.extend((np.asarray(mv, dtype=np.int16), col) for mv, col in gs)
    seen = {key(mv) for mv, _ in games}
    for name in sorted(set(names) | {exam}):
        qs = read_questions(os.path.join(ROOT, "val", name, "questions.csv"))
        dup = sum(key(mv) in seen for _, gs in qs for mv, _ in gs)
        if dup:
            raise SystemExit(f"加進訓練的候選棋裡有 {dup} 盤和 {name} 的題目相同：這樣評分不公平，不開始。")
    return players, games, rows


class GameRows(Dataset):
    """第 i 筆 = (第 i 盤棋隨機取 k 手做成的平面, 這盤棋玩家的棋力等級)。
    extra：不在 moves.bin 裡、直接放在記憶體的棋（--add-gallery 的候選棋），排在最後面，棋力 = NO_RANK。"""

    def __init__(self, df, k, fv, extra=()):
        self.extra = list(extra)
        self.starts = df.start.values.astype(np.int64)
        self.lens = df.n_moves.values.astype(np.int64)
        self.colors = df.color.values
        self.ranks = df["rank"].map(RANK_OF).values.astype(np.int64)
        self.k, self.fv = k, fv
        self.moves = self.rng = None

    def __len__(self):
        return len(self.starts) + len(self.extra)

    def __getitem__(self, i):
        if self.moves is None:
            self.moves = load_moves()
            self.rng = np.random.default_rng()
        if i >= len(self.starts):
            mv, color = self.extra[i - len(self.starts)]
            mv = mv.astype(np.int64)
            x = encode_fv(mv, color, pick_moves(len(mv), color, self.k, self.rng), self.fv)
            return torch.from_numpy(x), NO_RANK
        s, n = self.starts[i], self.lens[i]
        mv = np.asarray(self.moves[s:s + n], dtype=np.int64)
        x = encode_fv(mv, self.colors[i], pick_moves(n, self.colors[i], self.k, self.rng), self.fv)
        return torch.from_numpy(x), int(self.ranks[i])


class EpisodeSampler:
    """每次給出一批的棋（在 GameRows 裡的位置），排列方式：第 1 人的 M 盤、第 2 人的 M 盤……"""

    def __init__(self, df, players, P, M, steps, same_rank_frac, seed, extra_rows=(), add_frac=0.0):
        pos = np.arange(len(df))
        pid = df.player_id.values
        bounds = np.flatnonzero(np.r_[True, pid[1:] != pid[:-1], True])
        self.rows = [pos[bounds[i]:bounds[i + 1]] for i in range(len(bounds) - 1)]   # 每人的棋
        assert len(self.rows) == len(players)
        rank_of_player = df["rank"].values[bounds[:-1]]
        self.by_rank = [np.flatnonzero(rank_of_player == r) for r in RANKS]
        self.by_rank = [g for g in self.by_rank if len(g) >= P]               # 人數夠一批的等級才用
        n_base = len(self.rows)
        self.rows += [len(df) + np.asarray(r) for r in extra_rows if len(r) >= M]   # 加進來的候選人：不會出現在同棋力的批次
        self.added = np.arange(n_base, len(self.rows))
        self.add_frac = add_frac if len(self.added) >= P else 0.0
        self.P, self.M, self.steps, self.frac, self.seed = P, M, steps, same_rank_frac, seed
        self.epoch = 0

    def __len__(self):
        return self.steps

    def __iter__(self):
        rng = np.random.default_rng(self.seed * 1000 + self.epoch)
        n = len(self.rows)
        for _ in range(self.steps):
            if self.add_frac and rng.random() < self.add_frac:              # 只抽候選人：候選人互相比
                who = rng.choice(self.added, size=self.P, replace=False)
            elif self.by_rank and rng.random() < self.frac:
                g = self.by_rank[rng.integers(len(self.by_rank))]
                who = rng.choice(g, size=self.P, replace=False)
            else:
                who = rng.choice(n, size=self.P, replace=False)
            yield np.concatenate([rng.choice(self.rows[p], size=self.M, replace=False) for p in who]).tolist()


def episode_loss(e, P, M, scale):
    """e：(P*M, D) 棋風向量（未縮放）。回傳 (loss, 64 選 1 的正確率)。"""
    z = F.normalize(e.float(), dim=1)
    D = z.shape[1]
    zz = z.view(P, M, D)
    tot = zz.sum(1)                                            # 每人 M 盤的總和
    proto = F.normalize(tot, dim=1)                            # 每人的代表（M 盤平均）
    logits = z @ proto.T                                       # (P*M, P)
    who = torch.arange(P, device=z.device).repeat_interleave(M)
    own = F.normalize(tot[who] - z, dim=1)                     # 自己那個人：只用另外 M-1 盤
    own_cos = (z * own).sum(1)
    logits = logits.scatter(1, who[:, None], own_cos[:, None])
    logits = scale * logits
    return F.cross_entropy(logits, who), (logits.argmax(1) == who).float().mean()


# ---------------------------------------------------------------- 每輪的考試：t2 假考卷
@torch.no_grad()
def exam_score(model, exam, dev, rank_of_player, batch=64):
    """舊做法考 t2 假考卷（每盤整盤平均取 32 手、候選人和題目各自平均、cosine、不做一對一配對）。
    另外算猜棋力的正確率（用候選棋，每盤和 10 盤平均兩種）。"""
    from explore_t2 import load_exam, centroids
    from score import score_predictions, load_answers
    cands, qids, games, owner, colors, is_q = load_exam(exam)
    model.eval()
    E = np.zeros((len(games), model.game_fc.out_features), dtype=np.float32)
    R = None if model.rank_head is None else np.zeros((len(games), len(RANKS)), dtype=np.float32)
    buf, idx = [], []

    def flush():
        e = model.embed(torch.from_numpy(np.stack(buf)).to(dev))
        E[idx] = F.normalize(e, dim=1).cpu().numpy()
        if R is not None:
            R[idx] = torch.softmax(model.rank_head(e).float(), 1).cpu().numpy()
        buf.clear(); idx.clear()

    for i, (mv, color) in enumerate(games):
        mv = np.asarray(mv, dtype=np.int64)
        if len(own_move_indices(len(mv), color)) == 0:
            continue
        buf.append(encode_fv(mv, color, pick_moves(len(mv), color, 32), model.fv))
        idx.append(i)
        if len(buf) == batch:
            flush()
    if buf:
        flush()
    g, q = ~is_q, is_q
    S = centroids(E[q], owner[q], len(qids)) @ centroids(E[g], owner[g], len(cands)).T
    order = np.argsort(-S, axis=1)[:, :5]
    pred = {qids[i]: [cands[j] for j in order[i]] for i in range(len(qids))}
    answers, ng = load_answers(os.path.join(ROOT, "val", exam))
    res = score_predictions(pred, answers, ng)
    if R is not None:
        truth = np.array([RANK_OF.get(rank_of_player.get(cands[o], ""), -1) for o in owner[g]])
        ok = truth >= 0
        game_pred = R[g].argmax(1)
        res["rank_game"] = float((game_pred[ok] == truth[ok]).mean()) if ok.any() else float("nan")
        res["rank_game_pm1"] = float((abs(game_pred[ok] - truth[ok]) <= 1).mean()) if ok.any() else float("nan")
        P = np.zeros((len(cands), len(RANKS)))
        np.add.at(P, owner[g], R[g])
        ct = np.array([RANK_OF.get(rank_of_player.get(c, ""), -1) for c in cands])
        okc = ct >= 0
        res["rank_player"] = float((P.argmax(1)[okc] == ct[okc]).mean()) if okc.any() else float("nan")
    model.train()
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
                         f"  - 要另外訓練一個新的：換名字，例如 --name run6\n"
                         f"  - 確定要從頭重練、蓋掉舊的：加 --overwrite")
    if a.resume:
        if not os.path.exists(last_path):
            raise SystemExit(f"找不到 {last_path}，沒辦法接著跑")
        ck_last = torch.load(last_path, map_location="cpu", weights_only=False)
        saved = ck_last["args"]
        for key in ("init", "features", "channels", "blocks", "steps", "players", "games", "k_train",
                    "min_games", "same_rank_frac", "rank_weight", "lr", "warmup", "epochs", "add_gallery", "add_frac"):
            if key in saved:
                setattr(a, key, saved[key])                 # 接著跑時沿用原本的設定，避免前後不一致

    # ---------------------------------------------------------------- 模型
    init_ck = None
    if not a.resume and a.init != "none":
        init_path = os.path.join(ROOT, "results", "cnn", a.init, "best.pt")
        init_ck = torch.load(init_path, map_location="cpu", weights_only=False)
        ia = init_ck["args"]
        a.features, a.channels, a.blocks = ia.get("features", 1), ia["channels"], ia["blocks"]
    if a.lr is None:
        a.lr = 1e-3 if a.init == "none" else 3e-4
    a.loss, a.n_ranks, a.k_eval = "proto", (len(RANKS) if a.rank_weight > 0 else 0), 32   # k_eval：考試時每盤取幾手（cnn_predict.py 讀）
    model = StyleNet(n_classes=1, channels=a.channels, blocks=a.blocks, in_planes=n_planes(a.features),
                     n_ranks=a.n_ranks).to(dev)
    model.fv = a.features
    if init_ck is not None:
        sd = {k: v for k, v in init_ck["model"].items() if not k.startswith("classifier.")}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        bad = [k for k in missing if not k.startswith(("classifier.", "rank_head."))] + list(unexpected)
        if bad:
            raise SystemExit(f"{a.init} 的權重和模型對不上：{bad[:5]}")
        print(f"[接著練] 從 {a.init}（第 {init_ck['epoch']} 輪）的權重開始；「看棋盤」部分全部沿用，丟掉舊的分類出口")
    log_scale = nn.Parameter(torch.tensor(math.log(a.scale), device=dev))

    # ---------------------------------------------------------------- 資料
    df, players, info = build_pool(a.min_games)
    rank_of_player = dict(zip(*pd.read_csv(os.path.join(DATA, "index.csv"), usecols=["player_id", "rank"])
                              .drop_duplicates("player_id").values.T))
    print(f"[資料] 訓練玩家 {len(players):,} 位（20 盤以上 {info['n20']:,} 位、{a.min_games}～14 盤 {info['n_small']:,} 位）、"
          f"{len(df):,} 盤；排除：驗證玩家 {info['val']} 位、t2 假考卷用的 15～19 盤玩家 {info['t2_pool']} 位、"
          f"不到 {a.min_games} 盤的 {info['few']} 位")
    if len(players) < a.players:
        raise SystemExit(f"玩家只有 {len(players)} 位，不夠一批 {a.players} 人")
    add_players, add_games, add_rows = [], [], []
    if a.add_gallery:
        add_players, add_games, add_rows = load_added_galleries(a.add_gallery, a.exam)
        if set(add_players) & set(players):
            raise SystemExit("加進來的候選人名稱和訓練玩家重複")
        print(f"[加入候選人] {'、'.join(a.add_gallery)} 的候選人 {len(add_players):,} 位、{len(add_games):,} 盤也當成訓練玩家"
              f"（佔全部訓練玩家 {len(add_players) / (len(players) + len(add_players)):.1%}）；"
              f"{a.add_frac:.0%} 的批次只從他們裡面抽；已確認沒有任何一盤和題目相同。這個模型只能用 {'、'.join(a.add_gallery)} 評分。")
    sampler = EpisodeSampler(df, players, a.players, a.games, a.steps, a.same_rank_frac, a.seed, add_rows, a.add_frac)
    ds = GameRows(df, a.k_train, a.features, add_games)
    dl = DataLoader(ds, batch_sampler=sampler, num_workers=a.workers, persistent_workers=a.workers > 0)
    B = a.players * a.games

    opt = torch.optim.AdamW([{"params": model.parameters(), "weight_decay": a.weight_decay},
                             {"params": [log_scale], "weight_decay": 0.0}], lr=a.lr)
    total = a.steps * a.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, a.warmup, total))
    print(f"[模型] {count_params(model):,} 個參數；特徵第 {a.features} 版；學習率 {a.lr:g}；"
          f"猜棋力比重 {a.rank_weight:g}")
    print(f"[計畫] {a.epochs} 輪 × 每輪 {a.steps:,} 步；每步 {a.players} 人 × {a.games} 盤 × {a.k_train} 手"
          f" = {B * a.k_train:,} 手；{a.same_rank_frac:.0%} 的批次只抽同一個棋力等級")

    def train_step(x, r):
        x, r = x.to(dev, non_blocking=True), r.to(dev, non_blocking=True)
        e = model.embed(x)
        loss_p, acc = episode_loss(e, a.players, a.games, log_scale.exp().clamp(max=50))
        loss = loss_p
        rank_acc = torch.zeros((), device=dev)
        if model.rank_head is not None:
            rl = model.rank_head(e).float()
            has = r != NO_RANK                              # 加進來的候選人沒有棋力標籤，不算
            if has.any():
                loss = loss + a.rank_weight * F.cross_entropy(rl[has], r[has])
                rank_acc = (rl[has].argmax(1) == r[has]).float().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        return loss_p.detach(), acc.detach(), rank_acc.detach()

    # ---------------------------------------------------------------- 測速度
    if a.bench:
        model.train()
        it = iter(dl)
        for _ in range(3):
            train_step(*next(it))
        if dev.type == "mps":
            torch.mps.synchronize()
        t0 = time.time()
        for _ in range(a.bench):
            loss, _, _ = train_step(*next(it))
        loss.item()
        dt = (time.time() - t0) / a.bench
        pos = B * a.k_train / dt
        t_exam = 7100 * 32 / (pos * 3) + 20
        ep = dt * a.steps + t_exam
        print(f"[測速] 每步 {dt:.2f} 秒 = 每秒訓練 {pos:,.0f} 手")
        print(f"       每輪（{a.steps:,} 步 + 考一次 {a.exam}）約 {fmt_time(ep)}；{a.epochs} 輪共約 {fmt_time(ep * a.epochs)}")
        for h in (3, 6, 8):
            print(f"       {h} 小時大約可以跑 {max(1, int(h * 3600 // ep))} 輪（--epochs {max(1, int(h * 3600 // ep))}）")
        return

    # ---------------------------------------------------------------- 正式訓練
    os.makedirs(out_dir, exist_ok=True)
    start_epoch, best = 1, -1.0
    if a.resume:
        model.load_state_dict(ck_last["model"])
        log_scale.data.fill_(ck_last["log_scale"])
        opt.load_state_dict(ck_last["opt"])
        sched.load_state_dict(ck_last["sched"])
        start_epoch, best = ck_last["epoch"] + 1, ck_last["best"]
        print(f"[接著跑] 從第 {ck_last['epoch']} 輪的存檔繼續")
        if start_epoch > a.epochs:
            raise SystemExit("已經跑完所有輪數了。")
    else:
        stale = glob.glob(os.path.join(out_dir, "emb_*.npz")) + glob.glob(os.path.join(out_dir, "S_*.npz"))
        for p in stale:                                       # 舊模型留下的向量／分數表，留著會被誤用
            os.remove(p)
        if stale:
            print(f"[清理] 刪掉這個資料夾裡舊模型留下的 {len(stale)} 個向量／分數表檔")
        with open(os.path.join(out_dir, "config.json"), "w") as f:
            json.dump(vars(a), f, indent=2)
        with open(os.path.join(out_dir, "log.csv"), "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "loss", "batch_acc", "rank_acc", "scale", "exam_overall",
                                    "exam_n1", "exam_n5", "rank_game", "rank_game_pm1", "rank_player",
                                    "lr_end", "minutes"])
        if not a.skip_initial_exam:
            t0 = time.time()
            r0 = exam_score(model, a.exam, dev, rank_of_player)
            print(f"[開始前] {a.exam} 舊做法分數 {r0['overall']:.4f}（還沒訓練 = 起點模型的成績；"
                  f"猜棋力的出口還是亂數，不用看）　{time.time() - t0:.0f} 秒")

    def save(path, epoch, res, full):
        meta = {"epoch": epoch, "mon_acc": res["overall"], "exam": a.exam, "exam_result": res,
                "args": vars(a), "players": ["(none)"], "train_players": players + add_players, "ranks": RANKS}
        obj = {**meta, "model": model.state_dict(), "log_scale": float(log_scale.item())}
        if full:
            obj.update(opt=opt.state_dict(), sched=sched.state_dict(), best=best)
        torch.save(obj, path + ".tmp")
        os.replace(path + ".tmp", path)

    t_run = time.time()
    model.train()
    for epoch in range(start_epoch, a.epochs + 1):
        sampler.epoch = epoch
        t0 = time.time()
        tot = torch.zeros(3, device=dev)
        win = torch.zeros(3, device=dev)
        print(f"\n=== 第 {epoch}/{a.epochs} 輪 ===")
        print(f"     步數        loss  {a.players}選1正確率  猜棋力  放大倍率  每秒手數   已過     本輪剩餘")
        for step, (x, r) in enumerate(dl, 1):
            l, acc, ra = train_step(x, r)
            v = torch.stack([l, acc, ra])
            tot += v; win += v
            if step % a.log_every == 0 or step == a.steps:
                el = time.time() - t0
                w = (step - 1) % a.log_every + 1
                m = (win / w).tolist()
                print(f"  {step:>6,}/{a.steps:<6,} {m[0]:>6.3f}  {m[1]:>9.1%}  {m[2]:>7.1%}  {log_scale.exp().item():>7.1f}"
                      f"  {step * B * a.k_train / el:>9,.0f}  {fmt_time(el)}  {fmt_time(el / step * (a.steps - step))}",
                      flush=True)
                win.zero_()
        m = (tot / a.steps).tolist()
        res = exam_score(model, a.exam, dev, rank_of_player)
        minutes = (time.time() - t0) / 60
        print(f"  訓練：loss {m[0]:.3f}、{a.players} 選 1 正確率 {m[1]:.1%}、猜棋力 {m[2]:.1%}")
        line = f"  考 {a.exam}（舊做法、不加 Naive Bayes）：{res['overall']:.4f}（n1 {res['n1']:.4f}、n5 {res['n5']:.4f}）"
        if "rank_game" in res:
            line += (f"｜猜棋力：每盤 {res['rank_game']:.1%}（差一級以內 {res['rank_game_pm1']:.1%}）、"
                     f"每人 10 盤平均 {res['rank_player']:.1%}")
        print(line + f"　本輪 {minutes:.0f} 分鐘")
        is_best = res["overall"] > best
        best = max(best, res["overall"])
        save(last_path, epoch, res, full=True)
        if is_best:
            save(best_path, epoch, res, full=False)
        with open(os.path.join(out_dir, "log.csv"), "a", newline="") as f:
            csv.writer(f).writerow([epoch] + [f"{x:.4f}" for x in m] + [f"{log_scale.exp().item():.2f}"]
                                   + [f"{res.get(k, float('nan')):.4f}" for k in
                                      ("overall", "n1", "n5", "rank_game", "rank_game_pm1", "rank_player")]
                                   + [f"{sched.get_last_lr()[0]:.2e}", f"{minutes:.1f}"])
        print(f"  已存檔：last.pt{'、best.pt（目前最好）' if is_best else ''}")
        if a.stop_after and epoch >= a.stop_after:
            print(f"\n--stop-after {a.stop_after}：到這裡停。要接著跑：同一行指令加 --resume（並把 --stop-after 改大或拿掉）")
            break

    print(f"\n訓練完成，共 {fmt_time(time.time() - t_run)}。{a.exam} 最好 {best:.4f}。")


if __name__ == "__main__":
    main()
