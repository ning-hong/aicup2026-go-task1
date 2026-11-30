"""sid 編碼器（lucas 的「這盤棋是哪位玩家下的」）在任務一的訓練程式。

出處：隊友 lucas 的 Task2_Project/src/sid/train.py（rank-020／rank-024）。模型、loss（cosine 分類 + label smoothing）、
AdamW、warmup + cosine 學習率、--crop、每輪用留出的棋挑 best.pth：全部照抄，數字和預設值都沒改。
和原版不同的只有：
  1. 哪些玩家、哪些棋（select）：改用任務一所有模型共用的 train_episodic.build_pool()，
     排除 seed0 驗證玩家、t2 假考卷用的 15～19 盤玩家、HD ≥ 2 的棋——和 run5／seq1／hybrid 同一批人。
     另外檢查三份 t2 假考卷（val/t2_seed0～2/gallery.csv）的候選人沒有任何一位是訓練類別（防洩漏，失敗就停）。
  2. 資料：moves 讀任務一的 data/moves.bin；cap 讀 --cap（不存在就先用 build_cap.py 算）。
  3. 裝置：--device auto（cuda → mps → cpu）。半精度和 channels_last 只在 cuda 上開（同 lucas 在 T4 上的設定）；
     Mac 只是拿來跑小測試。
  4. 拿掉任務二專用的 --all-players、--exclude-parts、--extra（oppid）。
  5. 輸出放 results/cnn/<--out>/，多存一份 config.json（我們的慣例）。

一個訓練樣本 = 某位訓練玩家的一盤棋（從他那一方看，黑白都有），類別 = 玩家。
用的是最後的棋風向量（embed），之後由 sid_predict.py 拿去比對考卷的候選人。

用法（在 Task1_Project/ 底下）：
  # Mac 小測試（幾分鐘）
  python3 src/CNN_workspace/sid/train_sid.py --out sid_smoke --cap /tmp/aicup_cap.npy --blocks 2 --ch 32 --batch 32 --max-steps 30 --val-max 500
  # Kaggle T4 正式（lucas 的 sid_*_d20 設定，約 3.5 小時）
  python src/CNN_workspace/sid/train_sid.py --out sid_d20 --cap /tmp/aicup_cap.npy --blocks 20 --ch 128 --epochs 14 --seed 7 --crop 0.5
  # 11/21：加原測試集候選庫 800 人 × 100 盤當額外類別（--add-old-gallery；Kaggle 上加 --oldgal-dir results/oldgal）
  # 11/21：外部資料 OGS（--extra-dirs data/ogs，src/build_index_ogs.py 的輸出；報告須揭露）
  # 11/21：B 方案，主幹換成 Transformer（--arch vit；模型 sid_common.StyleViT，設計理由寫在它的說明裡）
  #   python src/CNN_workspace/sid/train_sid.py --out sid_vit --arch vit --dim 256 --depth 8 --lr 5e-4 --warmup 2000 ...
  #   不加 --arch（預設 resnet）時，行為和之前完全相同。
"""
import argparse
import json
import math
import re
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_WS = os.path.dirname(_HERE)                               # CNN_workspace/
sys.path.insert(0, _HERE)
sys.path.insert(0, _WS)
sys.path.insert(0, os.path.dirname(_WS))                   # src/：common.py
from common import ROOT, DATA, read_gallery
from train_episodic import build_pool
import sid_common as C
from sid_common import StyleNet, StyleViT, GpuPacked, pick_device, fast_settings, amp_ctx, sync

EXAMS = ["t2_seed0", "t2_seed1", "t2_seed2"]


def log(msg, fh=None):
    line = '[%s] %s' % (time.strftime('%m-%d %H:%M:%S'), msg)
    print(line, flush=True)
    if fh:
        fh.write(line + '\n')
        fh.flush()


OLDGAL = os.path.join(DATA, "oldgal")       # build_index_oldgal.py 的輸出（原測試集候選庫 800 人 × 100 盤）
OLDGAL_GID = 10_000_000                     # 加進來的棋 gid = 這個數 + oldgal 的 row_id（和訓練集的 row_id 分開）


OGS_PREFIX = "ogs:"                         # build_index_ogs.py 的 player_id 開頭；這些是外部資料（OGS），不是幽玄的棋
_RANK_RE = re.compile(r"^\s*(\d+)\s*([kdp])", re.I)


def ogs_rank_value(s):
    """OGS 棋力字串 → 數值（越大越強）：30k = 0、1k = 29、1d = 30、9d = 38、p = 39+。和 build_index_ogs.rank_value 相同。"""
    m = _RANK_RE.match(str(s) if isinstance(s, str) else "")
    if not m:
        return None
    n, t = int(m.group(1)), m.group(2).lower()
    return 30 - n if t == "k" else (29 + n if t == "d" else 38 + n)


def limit_ogs(o, min_rank, max_rows, seed):
    """只動 OGS 的棋：(1) 只留本人棋力 ≥ min_rank 的筆（None = 不篩）；(2) 總筆數超過 max_rows（0 = 不限）時，
    **整個人**隨機抽（被抽到的玩家保留全部的棋），抽到總筆數不超過 max_rows。回傳 (表, 說明字串)。"""
    is_ogs = o["player_id"].astype(str).str.startswith(OGS_PREFIX)
    if not is_ogs.any():
        return o, ""
    note = []
    if min_rank is not None:
        rv = o["rank"].map(ogs_rank_value)
        keep = ~is_ogs | (rv.fillna(-1) >= min_rank)
        note.append("棋力 ≥ %d：%d → %d 筆" % (min_rank, int(is_ogs.sum()), int((keep & is_ogs).sum())))
        o, is_ogs = o[keep], is_ogs[keep]
    if max_rows and is_ogs.sum() > max_rows:
        cnt = o[is_ogs].groupby("player_id").size()
        order = np.random.default_rng(seed + 991).permutation(len(cnt))
        cum = cnt.iloc[order].cumsum()
        chosen = set(cum.index[cum.to_numpy() <= max_rows])
        keep = ~is_ogs | o["player_id"].isin(chosen)
        note.append("上限 %d 筆：%d 人 → %d 人、%d 筆" % (max_rows, len(cnt), len(chosen), int((keep & is_ogs).sum())))
        o = o[keep]
    return o, "；".join(note)


def main_moves_len():
    return os.path.getsize(os.path.join(DATA, 'moves.bin')) // 2


def load_extra(dirs):
    """額外資料（build_index_oldgal.py／build_index_ogs.py 的輸出資料夾），欄位對齊 build_pool。
    第 k 份的 gid = 10,000,000 ×（k+1）+ 它自己的 row_id；start 位移到 moves.bin 和前面幾份之後
    （main() 會照同樣順序把 moves／cap 接起來）。回傳 [(資料夾, 表)]。"""
    out, offset = [], main_moves_len()
    for k, d in enumerate(dirs):
        o = pd.read_csv(os.path.join(d, "index.csv"),
                        usecols=["row_id", "player_id", "rank", "color", "start", "n_moves", "hd"])
        o = o[o.hd <= 1].copy()
        o["row_id"] += OLDGAL_GID * (k + 1)
        o["start"] += offset
        offset += os.path.getsize(os.path.join(d, "moves.bin")) // 2
        out.append((d, o))
    return out


def select(val_frac, seed, min_games, dirs=(), ogs_min_rank=None, ogs_max_rows=0):
    """訓練用的棋（任務一的 build_pool）。回傳 (table, 類別名稱)。table 欄位和 lucas 的相同：
    gid（= index.csv 的 row_id）、player_id、n_moves、start、hd、cls、colour（0 = 執黑、1 = 執白）、val。
    dirs：額外資料夾（原測試集候選庫 800 人、OGS 等），每位玩家是新的類別；檢查不會和訓練玩家或彼此撞名。"""
    df, _, info = build_pool(min_games)
    info['extra'] = []
    seen = set(df.player_id)
    for d, o in load_extra(dirs):
        o, note = limit_ogs(o, ogs_min_rank, ogs_max_rows, seed)
        if note:
            info.setdefault('ogs_note', []).append(note)
        names_o = set(o.player_id)
        assert not (names_o & seen), f"{d} 的玩家和訓練玩家（或前面的額外資料）撞名"
        assert not any(str(p).startswith(("pub2_", "priv2_")) for p in names_o), "混進了新增測試集的候選人"
        seen |= names_o
        info['extra'].append((d, len(names_o), len(o)))
        df = pd.concat([df, o], ignore_index=True)
    g = df.rename(columns={"row_id": "gid"}).copy()
    cnt = g.groupby('player_id')['gid'].transform('size')
    g = g[cnt >= min_games].copy()
    cls, names = pd.factorize(g['player_id'], sort=True)
    g['cls'] = cls
    g['colour'] = (g['color'] == 'W').astype(np.int64)
    rng = np.random.default_rng(seed)
    g['val'] = rng.random(len(g)) < val_frac
    return g.reset_index(drop=True), np.asarray(names), info


def leak_guard(names):
    """三份 t2 假考卷的候選人（出題者都在候選人裡）不可以是訓練類別。"""
    exam_players = set()
    for ex in EXAMS:
        exam_players |= set(read_gallery(os.path.join(ROOT, "val", ex, "gallery.csv")))
    hit = exam_players & set(names)
    assert not hit, f"有 {len(hit)} 位假考卷候選人是訓練類別（例如 {sorted(hit)[:3]}），評分會作廢"
    return len(exam_players)


@torch.no_grad()
def evaluate(model, packed, tab, render, device, batch, amp):
    model.eval()
    st, nm, co, hd, y = (torch.as_tensor(tab[c].to_numpy(np.int64), device=device) for c in ('start', 'n_moves', 'colour', 'hd', 'cls'))
    order = torch.argsort(nm, stable=True)
    hit = nll = 0.0
    for s0 in range(0, len(tab), batch):
        idx = order[s0:s0 + batch]
        mv, cp = packed.gather(st[idx], nm[idx])
        x = render(mv, cp, nm[idx], co[idx], torch.zeros(len(idx), dtype=torch.long, device=device), hd[idx])
        with amp_ctx(device, amp):
            lg = model(x)
        lg = lg.float()
        yy = y[idx]
        hit += (lg.argmax(1) == yy).sum().item()
        nll += F.cross_entropy(lg, yy, reduction='sum').item()
    model.train()
    return hit / len(tab), nll / len(tab)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True, help='名字；輸出放 results/cnn/<名字>/')
    ap.add_argument('--cap', default='/tmp/aicup_cap.npy', help='build_cap.py 的輸出；不存在就先算')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--epochs', type=float, default=14.0)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--wd', type=float, default=0.05)
    ap.add_argument('--smooth', type=float, default=0.1)
    ap.add_argument('--arch', choices=['resnet', 'vit'], default='resnet', help='resnet = StyleNet（原本的 sid）；vit = StyleViT（B 方案）')
    ap.add_argument('--dim', type=int, default=256, help='vit：token 維度')
    ap.add_argument('--depth', type=int, default=8, help='vit：Transformer 層數')
    ap.add_argument('--heads', type=int, default=8, help='vit：attention 頭數')
    ap.add_argument('--drop-path', type=float, default=0.1, help='vit：stochastic depth 最深一層的機率')
    ap.add_argument('--ch', type=int, default=128)
    ap.add_argument('--blocks', type=int, default=10)
    ap.add_argument('--emb', type=int, default=256)
    ap.add_argument('--scale', type=float, default=24.0)
    ap.add_argument('--warmup', type=int, default=800)
    ap.add_argument('--val-frac', type=float, default=0.04)
    ap.add_argument('--val-max', type=int, default=12000)
    ap.add_argument('--min-games', type=int, default=5)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--max-steps', type=int, default=0, help='smoke test: stop after this many steps')
    ap.add_argument('--budget-hours', type=float, default=0.0,
                    help='時間預算（小時，0 = 不用）：第 300 步量實際速度，把總步數縮到預算內（保留 8%% 給每輪評估），'
                         '學習率排程照新的總步數降完。第 300 步還在 warmup，所以排程不會跳。只會縮短、不會加長。')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--split-seed', type=int, default=-1, help='留出棋的切分 seed（預設 = --seed）')
    ap.add_argument('--crop', type=float, default=0.0,
                    help='probability that a training game is cut at a random move in [max(40, n/2), n]')
    ap.add_argument('--add-old-gallery', action='store_true',
                    help='加入原測試集候選庫 800 人 × 100 盤當額外類別（先跑 src/build_index_oldgal.py）')
    ap.add_argument('--extra-dirs', nargs='*', default=[],
                    help='其他額外資料夾（例如 data/ogs，src/build_index_ogs.py 的輸出），接在 --add-old-gallery 之後')
    ap.add_argument('--ogs-min-rank', default='', help='OGS：只用本人棋力 ≥ 這個的筆（例如 1k、1d；空 = 不再篩，轉檔時已是 ≥ 5k）')
    ap.add_argument('--ogs-max-rows', type=int, default=0, help='OGS：最多用幾筆（整個人隨機抽；0 = 全部）')
    ap.add_argument('--oldgal-dir', default=OLDGAL,
                    help='build_index_oldgal.py 的輸出資料夾（Kaggle 上是 results/oldgal，由 make_code_dataset.py --with-oldgal 放進去）')
    a = ap.parse_args()
    out = os.path.join(ROOT, "results", "cnn", a.out)
    os.makedirs(out, exist_ok=True)
    fh = open(os.path.join(out, 'train.log'), 'a', encoding='utf8')
    T0 = time.time()
    log('args %s' % json.dumps(vars(a)), fh)
    torch.manual_seed(a.seed)
    device = pick_device(a.device)
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
        log('device %s | torch %s' % (torch.cuda.get_device_name(0), torch.__version__), fh)
    else:
        log('device %s | torch %s（只適合小測試）' % (device, torch.__version__), fh)

    # ------------------------------------------------------------------ 資料
    dirs = ([a.oldgal_dir] if a.add_old_gallery else []) + list(a.extra_dirs)
    g, names, info = select(a.val_frac, a.seed if a.split_seed < 0 else a.split_seed, a.min_games, dirs,
                            ogs_rank_value(a.ogs_min_rank) if a.ogs_min_rank else None, a.ogs_max_rows)
    n_exam = leak_guard(names)
    log('LEAK GUARD 通過：三份 t2 假考卷的 %d 位候選人都不是類別；build_pool 排除 seed0 驗證玩家 %d 位、t2 考生池 %d 位、HD>=2 的棋' % (
        n_exam, info['val'], info['t2_pool']), fh)
    for d, n_p, n_g in info['extra']:
        log('ADD EXTRA %s：%d 人、%d 盤加為額外類別' % (d, n_p, n_g), fh)
    for note in info.get('ogs_note', []):
        log('OGS 篩選：%s' % note, fh)
    tr = g[~g['val']].reset_index(drop=True)
    is_ogs = g['player_id'].astype(str).str.startswith(OGS_PREFIX)
    va = g[g['val'] & ~is_ogs]                                # 挑 best.pth 只用幽玄的留出棋（沒有 OGS 時和以前完全相同）
    if len(va) > a.val_max:
        va = va.sample(a.val_max, random_state=a.seed)
    va = va.reset_index(drop=True)
    va_ogs = g[g['val'] & is_ogs]                             # OGS 的留出棋：只記錄，不拿來挑
    if len(va_ogs) > a.val_max // 4:
        va_ogs = va_ogs.sample(a.val_max // 4, random_state=a.seed)
    va_ogs = va_ogs.reset_index(drop=True)
    log('CLASSES %d；train games %d, val games %d (of %d held out)；執白的棋 %.1f%%' % (
        len(names), len(tr), len(va), int(g['val'].sum()), 100 * tr['colour'].mean()), fh)
    if is_ogs.any():
        log('OGS：訓練棋 %d 筆（佔 %.1f%%）、%d 人；挑 best.pth 只用幽玄的留出棋 %d 盤；OGS 留出 %d 盤只記錄' % (
            int((~g['val'] & is_ogs).sum()), 100 * (~g['val'] & is_ogs).sum() / max(1, len(tr)),
            g.loc[is_ogs, 'player_id'].nunique(), len(va), len(va_ogs)), fh)
    np.save(os.path.join(out, 'train_gids.npy'), g.loc[~g['val'], 'gid'].to_numpy(np.int64))
    np.save(os.path.join(out, 'val_gids.npy'), g.loc[g['val'], 'gid'].to_numpy(np.int64))
    with open(os.path.join(out, 'classes.txt'), 'w') as f:
        f.write('\n'.join(names) + '\n')

    moves = np.fromfile(os.path.join(DATA, 'moves.bin'), dtype=np.int16)
    if os.path.exists(a.cap):
        cap = np.load(a.cap)
    else:
        log('找不到 %s，先算 cap' % a.cap, fh)
        from build_cap import build
        cap = build(a.cap)
    assert len(cap) == len(moves), 'cap 和 moves.bin 長度不同（cap 檔是舊的？）'
    assert len(moves) == main_moves_len()
    for d in dirs:
        mo = np.fromfile(os.path.join(d, 'moves.bin'), dtype=np.int16)
        co_ = np.load(os.path.join(d, 'cap.npy'))
        assert len(co_) == len(mo), f'{d} 的 cap／moves 長度不對'
        moves, cap = np.concatenate([moves, mo]), np.concatenate([cap, co_])
        del mo, co_
    packed = GpuPacked(moves, cap, device)
    del moves, cap
    amp, cl = fast_settings(device)
    render = C.Renderer(device, half=amp, channels_last=cl)
    if a.arch == 'vit':
        model = StyleViT(len(names), dim=a.dim, depth=a.depth, heads=a.heads, emb=a.emb, drop_path=a.drop_path,
                         scale=a.scale).to(device)
    else:
        model = StyleNet(len(names), ch=a.ch, blocks=a.blocks, emb=a.emb, scale=a.scale).to(device)
    if cl:
        model = model.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(C.param_groups(model, a.wd), lr=a.lr)
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    log('model %s | params %.2fM | fp16 %s | channels_last %s' % (
        model.cfg, sum(p.numel() for p in model.parameters()) / 1e6, amp, cl), fh)
    with open(os.path.join(out, 'config.json'), 'w') as f:
        json.dump(dict(vars(a), kind='sid', ncls=len(names), n_train=len(tr), n_val=len(va), model=model.cfg), f, indent=1)

    st, nm, co, hd, lab = (torch.as_tensor(tr[c].to_numpy(np.int64), device=device) for c in ('start', 'n_moves', 'colour', 'hd', 'cls'))
    N = len(tr)
    spe = N // a.batch
    total = int(a.epochs * spe)
    step, epoch0, history, best = 0, 0, [], float('inf')
    last = os.path.join(out, 'last.pth')
    if a.resume and os.path.exists(last):
        ck = torch.load(last, map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        step, epoch0, history, best = ck['step'], ck['epoch'], ck['history'], ck['best']
        total = ck.get('total', total)                   # --budget-hours 縮短過的總步數
        log('RESUME from epoch %d step %d' % (epoch0, step), fh)

    def lr_at(s):
        if s < a.warmup:
            return a.lr * (s + 1) / a.warmup
        return a.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, (s - a.warmup) / max(1, total - a.warmup))))

    gen_dev = device if device.type == 'cuda' else torch.device('cpu')     # mps 的 Generator 支援不完整，非 cuda 時在 cpu 抽
    crop_gen = torch.Generator(device=gen_dev)
    crop_gen.manual_seed(a.seed + 77)
    run_loss = torch.zeros((), device=device)
    run_acc = torch.zeros((), device=device)
    run_n, t_mark = 0, None
    step0_budget = None
    model.train()
    for epoch in range(epoch0 + 1, int(math.ceil(a.epochs)) + 1):
        order = torch.as_tensor(np.random.default_rng([a.seed, epoch]).permutation(N), device=device)
        te = time.time()
        for b in range(spe):                                  # checkpoints are written at epoch ends only
            if step >= total or (a.max_steps and step >= a.max_steps):
                break
            idx = order[b * a.batch:(b + 1) * a.batch]
            nb = nm[idx]
            if a.crop > 0:
                lo = torch.clamp(nb // 2, min=40).minimum(nb)
                r1 = torch.rand(len(idx), device=gen_dev, generator=crop_gen).to(device)
                r2 = torch.rand(len(idx), device=gen_dev, generator=crop_gen).to(device)
                cut = lo + (r1 * (nb - lo + 1).float()).long().minimum(nb - lo)
                nb = torch.where(r2 < a.crop, cut, nb)
            mv_t, cp_t = packed.gather(st[idx], nb)
            x = render(mv_t, cp_t, nb, co[idx], torch.zeros(len(idx), dtype=torch.long, device=device), hd[idx])
            y = lab[idx]
            for gr in opt.param_groups:
                gr['lr'] = lr_at(step)
            with amp_ctx(device, amp):
                logits = model(x)
            loss = F.cross_entropy(logits.float(), y, label_smoothing=a.smooth)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            run_loss += loss.detach()
            run_acc += (logits.detach().argmax(1) == y).float().mean()
            run_n += 1
            step += 1
            if step % 100 == 50 and t_mark is None:
                sync(device)
                t_mark = (time.time(), step)
            if a.budget_hours > 0 and step == 300 and t_mark is not None and step0_budget is None:
                sync(device)
                rate_b = (step - t_mark[1]) / max(time.time() - t_mark[0], 1e-9)          # 步／秒
                left = a.budget_hours * 3600 * 0.92 - (time.time() - T0)
                step0_budget = total
                total = min(total, step + int(rate_b * max(left, 0)))
                log('BUDGET %.2f h：實測 %.0f 盤/秒 → 總步數 %d → %d（約 %.1f 輪）' % (
                    a.budget_hours, rate_b * a.batch, step0_budget, total, total / spe), fh)
            if step % 500 == 0 or (a.max_steps and step == a.max_steps):
                sync(device)
                rate = (step - t_mark[1]) / max(time.time() - t_mark[0], 1e-9) if t_mark else 0
                mem = torch.cuda.max_memory_allocated() / 2**30 if device.type == 'cuda' else 0.0
                log('ep %d step %d/%d loss %.4f acc %.3f lr %.2e | %.0f games/s | eta %.1f h | 每輪約 %.1f 分 | mem %.2f GB' % (
                    epoch, step, total, (run_loss / run_n).item(), (run_acc / run_n).item(), lr_at(step),
                    rate * a.batch, (total - step) / max(rate, 1e-9) / 3600, spe / max(rate, 1e-9) / 60, mem), fh)
                run_loss.zero_()
                run_acc.zero_()
                run_n = 0
        acc, nll = evaluate(model, packed, va, render, device, a.batch, amp)
        history.append(dict(epoch=epoch, step=step, val_acc=acc, val_nll=nll, minutes=(time.time() - T0) / 60))
        log('EPOCH %d (step %d): held-out games top-1 %.4f nll %.4f (uniform %.2f) | epoch %.1f min' % (
            epoch, step, acc, nll, math.log(len(names)), (time.time() - te) / 60), fh)
        if len(va_ogs):
            acc_o, nll_o = evaluate(model, packed, va_ogs, render, device, a.batch, amp)
            history[-1].update(ogs_val_acc=acc_o, ogs_val_nll=nll_o)
            log('  OGS held-out（只記錄）top-1 %.4f nll %.4f' % (acc_o, nll_o), fh)
        is_best = nll < best
        best = min(best, nll)
        ck = {'model': model.state_dict(), 'opt': opt.state_dict(), 'cfg': model.cfg, 'epoch': epoch, 'step': step,
              'history': history, 'best': best, 'args': vars(a), 'total': total}
        torch.save(ck, last + '.tmp')
        os.replace(last + '.tmp', last)
        if is_best:
            torch.save({k: ck[k] for k in ('model', 'cfg', 'epoch', 'step', 'history', 'args')}, os.path.join(out, 'best.pth'))
            log('  new best -> best.pth', fh)
        with open(os.path.join(out, 'history.json'), 'w') as f:
            json.dump(history, f, indent=1)
        if step >= total or (a.max_steps and step >= a.max_steps):
            break
    log('DONE: %d steps, best held-out nll %.4f, wall %.2f h' % (step, best, (time.time() - T0) / 3600), fh)
    fh.close()


if __name__ == '__main__':
    main()
