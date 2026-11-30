"""棋力一致：用 KataGo 推出的棋力，把「棋力對不上」的候選人往後排（新增測試集用）。

輸入：kg_rank.py 在 Kaggle 算好的 results/kg_rank/*.npz（每盤棋 12 個數字的棋力曲線）。
步驟：
  1. 校正：用 calib.npz（訓練集的棋，真實棋力已知）練一個小分類器：棋力曲線 → 我們的 10 級機率。
  2. 合成：同一位候選人（10 盤）、同一題（1～5 盤）的每盤機率相乘 → 這個人是各級的機率。
     --heads hybrid2：再乘上我們自己模型「猜棋力」出口的機率（rank_heads.py 算的），--alpha 是它的比重；
     --kg-w 是 KataGo 的比重（0 = 不用 KataGo）。
     --opp：校正器同時看「本人的曲線 + 對手的曲線 + 讓子設定（HD、本人執黑或執白）」，直接學「本人是幾級」。
            對手棋力 → 本人棋力的關係（對戰配對、讓先局的差距）由校正器自己從訓練集的棋學，不用手寫規則。
            需要 kg_rank.py --side opp 算好的 opp_*.npz。
     --r4opp：再加上「run4 認對手 → 查訓練集棋力」：認出對手是哪位訓練玩家，查他的棋力，
            再假設本人和對手通常差不多（相差 k 級的機率 ∝ exp(−k / --w)），--beta 是比重。
            需要 opp_check.py 算好的 results/cnn/run4/opp_*.npz。
     --tau（0～1）：相乘時打折。同一個人的幾盤棋不是完全獨立，全乘會太有把握。
  3. 加分：棋力一致分 = log（候選人和出題者是同一級的機率）；
     最後分數 = 原本的合併分數（ensemble.py 的 5 人組）+ --lam × 棋力一致分。

用法（在 Task1_Project/ 底下、已啟用 .venv）：
  # 在 3 份假考卷上試各種 lam、tau（會先印出棋力推得準不準）
  python3 src/CNN_workspace/rank_mix.py --search
  python3 src/CNN_workspace/rank_mix.py --search --heads hybrid2      # 也試 KataGo + hybrid2 的各種比重
  python3 src/CNN_workspace/rank_mix.py --search --opp                # 本人 + 對手 + 讓子
  python3 src/CNN_workspace/rank_mix.py --search --opp --r4opp        # 再加上 run4 認對手
  # 寫上傳檔：原測試集照抄 --base 那份，新增測試集換成「5 人組 + 棋力一致」
  python3 src/CNN_workspace/rank_mix.py --official --lam 1 --tau 0.5 --base results/submission_F.csv --out results/submission_G.csv
"""
import argparse, csv, os, sys
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)
from common import ROOT, DATA
from ensemble import nb_scores, cnn_scores, blend, rank_top5, HEADER, TESTS, OFFICIAL_SETS

RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
KG = os.path.join(ROOT, "results", "kg_rank")
OPP = False                                                    # main() 依 --opp 設定


def feats(X, cnt):
    lp, top = X[:, :6], X[:, 6:]
    shape = lp - lp.mean(1, keepdims=True)                     # 曲線的形狀（扣掉整體高低）
    return np.concatenate([lp, shape, top, np.log1p(cnt)[:, None]], 1)


class Calibrator:
    """棋力曲線 → 10 級機率：多類別邏輯迴歸（加 L2），用 numpy 的梯度下降練，不需要額外套件。"""

    def fit(self, F, y, l2=1e-3, steps=3000, lr=0.5):
        self.mu, self.sd = F.mean(0), F.std(0) + 1e-6
        Z = (F - self.mu) / self.sd
        n, d = Z.shape
        W, b = np.zeros((d, 10)), np.zeros(10)
        Y = np.eye(10)[y]
        for _ in range(steps):
            P = self._soft(Z @ W + b)
            G = (P - Y) / n
            W -= lr * (Z.T @ G + l2 * W); b -= lr * G.sum(0)
        self.W, self.b = W, b
        return self

    @staticmethod
    def _soft(L):
        L = L - L.max(1, keepdims=True); E = np.exp(L); return E / E.sum(1, keepdims=True)

    def logp(self, F):
        L = ((F - self.mu) / self.sd) @ self.W + self.b
        L = L - L.max(1, keepdims=True)
        return L - np.log(np.exp(L).sum(1, keepdims=True))


def side_feats(d):
    ok = d["cnt"] > 0
    F = np.zeros((len(ok), 19)); F[ok] = feats(d["X"][ok], d["cnt"][ok])
    return F, ok


def full_feats(own, opp=None, hd=None, black=None, use_opp=None):
    """每盤棋的特徵。只看本人：19 個數字；--opp：本人 19 + 對手 19 + 有沒有本人／對手的手、HD、HD×執黑、執黑。"""
    Fo, oko = side_feats(own)
    if not (OPP if use_opp is None else use_opp):
        return Fo, oko
    Fp, okp = side_feats(opp)
    extra = np.stack([oko, okp, hd, hd * black, black], 1).astype(float)
    return np.concatenate([Fo, Fp, extra], 1), oko | okp


def load_calib(use_opp=None):
    d = dict(np.load(os.path.join(KG, "calib.npz"), allow_pickle=True))
    y = np.array([RANKS.index(r) for r in d["rank"]])
    if OPP if use_opp is None else use_opp:
        e = dict(np.load(os.path.join(KG, "opp_calib.npz"), allow_pickle=True))
        assert list(e["player"]) == list(d["player"]), "本人和對手的校正資料不是同一批棋（兩次抽樣不同）"
        F, ok = full_feats(d, e, e["hd"].astype(float), (e["color"] == "B").astype(float), True)
    else:
        F, ok = full_feats(d, use_opp=False)
    return F[ok], y[ok], d["player"][ok]


def exam_hd(exam, games, cands, qids):
    """每盤棋的 HD（0／1）。官方：讀棋譜裡的 HD 標記；假考卷：棋譜沒保留，從訓練集索引對回來（整盤棋步完全相同）。"""
    import re
    key = lambda mv: hash(np.asarray(mv, np.int16).tobytes())
    m = {}
    if exam.startswith("official"):
        from common import sgf_to_moves
        from explore_t2 import OFFICIAL_NEW
        import explore_t2
        cf, tf = OFFICIAL_NEW[exam]
        for fn in (cf, tf):
            for r in csv.DictReader(open(os.path.join(explore_t2.TESTS, f"player_identification_{fn}.csv"), encoding="utf-8")):
                for col in ["sgf_content"] + [f"sgf_{i}" for i in range(1, 21)]:
                    sgf = r.get(col)
                    if sgf:
                        h = re.search(r"HD\[(\d+)\]", sgf)
                        m[key(sgf_to_moves(sgf))] = int(h.group(1)) if h else 0
    else:
        import pandas as pd
        from common import load_moves
        ans = dict(pd.read_csv(os.path.join(ROOT, "val", exam, "answers.csv")).values)
        who = set(cands) | {ans[q] for q in qids}
        idx = pd.read_csv(os.path.join(DATA, "index.csv"), usecols=["player_id", "start", "n_moves", "hd"])
        idx = idx[idx.player_id.isin(who)]
        mv = load_moves()
        for st, n, h in zip(idx.start, idx.n_moves, idx.hd):
            m[key(mv[st:st + n])] = int(h)
    miss = sum(key(g) not in m for g, _ in games)
    assert miss == 0, f"{exam}：有 {miss} 盤找不到 HD"
    return np.array([m[key(g)] for g, _ in games], dtype=float)


_FEAT_CACHE = {}


def exam_feats(exam):
    """回傳 (每盤特徵、哪些盤有結果、KataGo 本人的 npz)。--opp 時會讀對手的結果和每盤的 HD、執色。"""
    if (exam, OPP) in _FEAT_CACHE:
        return _FEAT_CACHE[exam, OPP]
    d = dict(np.load(os.path.join(KG, f"{exam}.npz"), allow_pickle=True))
    if OPP:
        from explore_t2 import load_exam
        e = dict(np.load(os.path.join(KG, f"opp_{exam}.npz"), allow_pickle=True))
        assert list(e["cands"]) == list(d["cands"]) and len(e["cnt"]) == len(d["cnt"]), f"{exam}：本人和對手的盤序不同"
        cands, qids, games, owner, colors, is_q = load_exam(exam)
        assert np.array_equal(np.asarray(owner), d["owner"]), f"{exam}：盤序和考卷不同"
        hd = exam_hd(exam, games, cands, qids)
        black = (np.asarray(colors) == "B").astype(float)
        F, ok = full_feats(d, e, hd, black)
    else:
        F, ok = full_feats(d)
    _FEAT_CACHE[exam, OPP] = (F, ok, d)
    return F, ok, d


def check_calib(F, y, players):
    """5 折交叉驗證（依玩家分組）：單盤猜中確切棋力、差 1 級以內的比例。"""
    uniq = np.unique(players); rng = np.random.default_rng(0); fold = dict(zip(uniq, rng.integers(0, 5, len(uniq))))
    f = np.array([fold[p] for p in players]); pred = np.zeros(len(y), int)
    for k in range(5):
        c = Calibrator().fit(F[f != k], y[f != k]); pred[f == k] = c.logp(F[f == k]).argmax(1)
    print(f"[校正] 訓練集 {len(y):,} 盤；單盤猜中確切棋力 {np.mean(pred == y):.1%}、差 1 級以內 {np.mean(abs(pred - y) <= 1):.1%}"
          f"（亂猜 10%／約 28%）")
    return Calibrator().fit(F, y)


_R4 = {}


def r4_opp_probs(exam):
    """run4 認對手：每盤棋「對手是各級」的機率（前 50 名訓練玩家的機率按棋力加總，其餘平均分給 10 級）。"""
    if exam in _R4:
        return _R4[exam]
    if "crank" not in _R4:
        import torch, pandas as pd
        ck = torch.load(os.path.join(ROOT, "results", "cnn", "run4", "best.pt"), map_location="cpu", weights_only=False)
        rk = pd.read_csv(os.path.join(DATA, "index.csv"), usecols=["player_id", "rank"]).drop_duplicates("player_id") \
            .set_index("player_id")["rank"].map(RANKS.index)
        _R4["crank"] = np.array([rk[p] for p in ck["players"]])
    o = np.load(os.path.join(ROOT, "results", "cnn", "run4", f"opp_{exam}.npz"))
    TI, TP = o["TI"], o["TP"]
    R = np.zeros((len(TI), 10))
    np.add.at(R, (np.repeat(np.arange(len(TI)), TI.shape[1]), _R4["crank"][TI].ravel()), TP.ravel())
    _R4[exam] = R + (1 - TP.sum(1, keepdims=True)) / 10
    return _R4[exam]


def group_probs(cal, exam, tau, heads=(), alpha=0.0, kg_w=1.0, beta=0.0, w=1.0):
    """回傳 {候選人: 10 級機率}、{題號: 10 級機率}。
    每盤的對數機率 = kg_w × KataGo + alpha × 各 head + beta × run4 認對手（經「本人和對手差不多」換算）。"""
    F, ok, d = exam_feats(exam)
    lp = np.zeros((len(ok), 10)); lp[ok] = kg_w * cal.logp(F[ok])
    if beta:
        P = r4_opp_probs(exam)
        assert len(P) == len(lp), f"{exam}：run4 對手快取的盤數不同（請重跑 opp_check.py）"
        K = np.exp(-np.abs(np.arange(10)[:, None] - np.arange(10)[None]) / w); K /= K.sum(0, keepdims=True)
        lo = np.log(P @ K.T + 1e-9); lo -= lo.mean(1, keepdims=True)
        lp += beta * lo; ok = np.ones_like(ok)
    for h in heads:
        e = np.load(os.path.join(KG, f"head_{h}_{exam}.npz"), allow_pickle=True)
        assert list(e["cands"]) == list(d["cands"]) and len(e["logp"]) == len(lp), f"{h} 和 KataGo 的盤序不同"
        hl = np.nan_to_num(e["logp"].astype(float), nan=0.0)
        hl -= hl.mean(1, keepdims=True)                          # 只留「相對哪一級比較像」
        lp += alpha * hl; ok = ok | ~np.isnan(e["logp"]).any(1)
    out = []
    for is_q, names in ((False, d["cands"]), (True, d["qids"])):
        m = (d["is_q"] == is_q) & ok
        L = np.zeros((len(names), 10)); np.add.at(L, d["owner"][m], tau * lp[m])
        L -= L.max(1, keepdims=True); P = np.exp(L); P /= P.sum(1, keepdims=True)
        out.append(dict(zip(names, P)))
    return out


def bonus(Pc, Pq, cands, qids):
    C = np.stack([Pc[c] for c in cands]); Q = np.stack([Pq[q] for q in qids])
    return np.log(Q @ C.T + 1e-6), C, Q


def base_scores(runs, w2, name, gal, que):
    nb, cands, qids = nb_scores(name, gal, que)
    return blend(nb, [cnn_scores(r, name, cands, qids) for r in runs], w2), cands, qids


def search(a, cal):
    import pandas as pd
    from score import score_predictions, load_answers
    rank_of = pd.read_csv(os.path.join(DATA, "index.csv"), usecols=["player_id", "rank"]).drop_duplicates("player_id") \
        .set_index("player_id")["rank"].map(RANKS.index)
    P = np.array([1, np.exp(-1), np.exp(-2), np.exp(-3), np.exp(-4)])
    data = []
    for ex in a.exams:
        d = os.path.join(ROOT, "val", ex)
        base, cands, qids = base_scores(a.runs, a.w2, ex, os.path.join(d, "gallery.csv"), os.path.join(d, "questions.csv"))
        ans, ng = load_answers(d)
        rc = np.array([rank_of[c] for c in cands]); rq = np.array([rank_of[ans[q]] for q in qids])
        data.append((ex, base, cands, qids, ans, rc, rq))

    def perq(S, cands, qids, ans):
        top = rank_top5(S, cands, False)
        return np.array([P[t.index(ans[q])] if ans[q] in t else 0.0 for q, t in zip(qids, top)])

    ref = {ex: perq(b, c, q, an) for ex, b, c, q, an, _, _ in data}
    print(f"\n基準（{' + '.join(a.runs)} + NB，w2 = {a.w2}）："
          + "  ".join(f"{ex} {ref[ex].mean():.4f}" for ex in ref) + f"  平均 {np.mean([v.mean() for v in ref.values()]):.4f}")
    rows = []
    combos = [(1.0, 0.0, 0.0, 1.0)] + ([(1.0, x, 0.0, 1.0) for x in a.alphas] + [(0.0, 1.0, 0.0, 1.0)] if a.heads else [])
    if a.r4opp:
        combos += [(1.0, 0.0, b, w) for b in a.betas for w in a.ws]
    for (kg_w, alpha, beta, w) in combos:
      for tau in a.taus:
        probs = {ex: group_probs(cal, ex, tau, a.heads, alpha, kg_w, beta, w) for ex, *_ in data}
        acc = []
        for ex, b, c, q, an, rc, rq in data:
            _, C, Q = bonus(*probs[ex], c, q)
            acc.append((np.mean(C.argmax(1) == rc), np.mean(abs(C.argmax(1) - rc) <= 1),
                        np.mean(Q.argmax(1) == rq), np.mean(abs(Q.argmax(1) - rq) <= 1)))
        acc = np.mean(acc, 0)
        print(f"\n[KataGo{'（本人+對手+讓子）' if OPP else '（本人）'} × {kg_w}" + (f" + {'+'.join(a.heads)} × {alpha}" if alpha else "")
              + (f" + run4 認對手 × {beta}（w = {w}）" if beta else "") + f"，tau = {tau}] 推出的棋力：候選人猜中 {acc[0]:.1%}（差 1 級內 {acc[1]:.1%}）、"
              f"題目猜中 {acc[2]:.1%}（差 1 級內 {acc[3]:.1%}）")
        for lam in a.lams:
            per, diff = [], []
            for ex, b, c, q, an, rc, rq in data:
                B, _, _ = bonus(*probs[ex], c, q)
                v = perq(b + lam * B, c, q, an); per.append(v.mean()); diff.append(v - ref[ex])
            dd = np.concatenate(diff)
            win = sum(x > y.mean() for x, y in zip(per, ref.values()))
            rows.append((np.mean(per), tau, lam, kg_w, alpha, beta, w))
            print(f"  lam = {lam:<5} " + "  ".join(f"{x:.4f}" for x in per) + f"  平均 {np.mean(per):.4f}"
                  f"  差 {dd.mean():+.4f} ± {dd.std() / np.sqrt(len(dd)):.4f}  （{win}/{len(per)} 份進步）")
    m, tau, lam, kg_w, alpha, beta, w = max(rows)
    print(f"\n最好：KataGo × {kg_w}、head × {alpha}、run4 認對手 × {beta}（w = {w}）、tau = {tau}、lam = {lam}，平均 {m:.4f}（基準 {np.mean([v.mean() for v in ref.values()]):.4f}）")


def official(a, cal):
    keep = {}
    with open(a.base, encoding="utf-8") as f:
        for r in csv.reader(f):
            if r[0] != "question_id" and not r[0].startswith(("pub2_", "priv2_")):
                keep[r[0]] = r[1:]
    rows = [[q] + t for q, t in keep.items()]
    for kind, prefix, cand_file, test_file, is_new in OFFICIAL_SETS:
        if not is_new:
            continue
        name = f"official_{kind}"
        base, cands, qids = base_scores(a.runs, a.w2, name, os.path.join(TESTS, f"player_identification_{cand_file}.csv"),
                                        os.path.join(TESTS, f"player_identification_{test_file}.csv"))
        B, C, Q = bonus(*group_probs(cal, name, a.tau, a.heads, a.alpha, a.kg_w, a.beta, a.w), cands, qids)
        S = base + a.lam * B
        pred = rank_top5(S, cands, False)
        pool = set(cands)
        for q, t in zip(qids, pred):
            assert q.startswith(prefix) and len(set(t)) == 5 and all(p in pool and p.startswith(prefix) for p in t)
        changed = np.mean(S.argmax(1) != base.argmax(1))
        dist = np.bincount(C.argmax(1), minlength=10)
        print(f"[{kind}] 400 題；第 1 名有 {changed:.1%} 題因棋力而改變；候選人推出的棋力分布 "
              + " ".join(f"{r}:{n}" for r, n in zip(RANKS, dist)))
        rows += [[q] + t for q, t in zip(qids, pred)]
    assert len(rows) == 1600 and len({r[0] for r in rows}) == 1600, f"上傳檔應為 1600 題：{len(rows)}"
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(HEADER); w.writerows(rows)
    print(f"已寫出 {a.out}（原測試集 800 題照抄 {os.path.basename(a.base)}；新增測試集 800 題換成棋力一致版）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["run4", "seq1", "hybrid1", "hybrid2"])
    ap.add_argument("--w2", type=float, default=0.9)
    ap.add_argument("--search", action="store_true")
    ap.add_argument("--exams", nargs="+", default=["t2_seed0", "t2_seed1", "t2_seed2"])
    ap.add_argument("--lams", type=float, nargs="+", default=[0, 0.1, 0.25, 0.5, 1, 1.5, 2, 3])
    ap.add_argument("--taus", type=float, nargs="+", default=[0.25, 0.5, 1.0])
    ap.add_argument("--opp", action="store_true", help="校正器也看對手的曲線和讓子設定（需要 opp_*.npz）")
    ap.add_argument("--heads", nargs="*", default=[], help="也用這些模型的猜棋力出口（先跑 rank_heads.py）")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.5, 1.0], help="--search 時 head 比重的候選值")
    ap.add_argument("--alpha", type=float, default=1.0, help="--official 時 head 的比重")
    ap.add_argument("--r4opp", action="store_true", help="--search 時也試 run4 認對手（需要 results/cnn/run4/opp_*.npz）")
    ap.add_argument("--betas", type=float, nargs="+", default=[0.5, 1.0], help="--search 時 run4 認對手比重的候選值")
    ap.add_argument("--ws", type=float, nargs="+", default=[0.7, 1.5], help="--search 時「本人和對手差幾級」寬度的候選值")
    ap.add_argument("--beta", type=float, default=0.0, help="--official 時 run4 認對手的比重（0 = 不用）")
    ap.add_argument("--w", type=float, default=1.0, help="--official 時「本人和對手差幾級」的寬度")
    ap.add_argument("--kg-w", type=float, default=1.0, help="--official 時 KataGo 的比重")
    ap.add_argument("--official", action="store_true")
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--base", default=os.path.join(ROOT, "results", "submission_F.csv"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "submission_G.csv"))
    a = ap.parse_args()
    global OPP
    if a.opp:
        print("（對照）只看本人：", end="")
        check_calib(*load_calib(use_opp=False))
        print("本人 + 對手 + 讓子：", end="")
    OPP = a.opp
    cal = check_calib(*load_calib())
    if a.search:
        search(a, cal)
    if a.official:
        official(a, cal)


if __name__ == "__main__":
    main()
