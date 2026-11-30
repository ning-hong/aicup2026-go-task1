"""實驗：「對手是誰」能不能幫忙認人？（不用訓練，用現成的 run4）

想法（來自組員任務二的發現：訓練棋譜裡約 8 成的對手，本身也是訓練玩家）：
  如果一個人常和固定的圈子下棋，「他的對手是誰」本身就是身分線索。
  候選人 A 的 10 盤對手是 X、Y、Z、X…；某題 3 盤的對手是 X、Q、Y → 有共同對手，這題可能是 A。

做法：
  1. 每盤棋改看「對手那一方」的手（執色反過來），丟進 run4：
       - 棋風向量（256 維）
       - 分類層：對手是 5,762 位訓練玩家裡誰的機率（只留前 50 名）
  2. 三種「對手分數」（題 × 候選人）：
       對手棋風：候選人對手們的平均向量 vs 題目對手們的平均向量（cosine）→ 對手的棋風、棋力像不像
       共同對手：兩邊「對手是誰」的平均機率做內積 → 兩邊遇到同一位對手的機率
       共同對手（開根號）：同上，但先開根號，降低單一次很有把握的配對的份量
  3. 單獨考一次；再加到目前最好的合併（run2+3+4 + Naive Bayes，w=0.8，0.5085）上，比重 λ 從小到大試。
  4. 診斷：正確的候選人和題目「有共同的、有把握認出的對手」的比例，和隨便一位候選人相比；
     官方新增測試集的對手被認出來的比例，和假考卷像不像（--official）。

每盤棋的對手向量存在 results/cnn/<run>/opp_<考卷>.npz，第二次起直接讀。

用法（在 Task1_Project/ 底下、已啟用 .venv；可以和訓練同時跑，兩邊都會慢一點）：
  python3 src/CNN_workspace/experiments/opp_check.py --exams t2_seed0 t2_seed1 t2_seed2 --official
"""
import argparse, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))     # CNN_workspace/experiments/
_WS = os.path.dirname(_HERE)                           # CNN_workspace/
sys.path.insert(0, os.path.dirname(_WS))               # src/：common.py、score.py
sys.path.insert(0, _WS)                                # dataset.py、model.py、explore_t2.py…
sys.path.insert(0, _HERE)
from common import ROOT
from dataset import pick_moves, encode_fv, own_move_indices
from model import pick_device
from cnn_predict import load_model
from explore_t2 import load_exam, centroids, OFFICIAL_NEW
from ensemble import nb_scores, cnn_scores, zrow, blend
from score import score_predictions, load_answers

TOPK = 50


@torch.no_grad()
def opp_features(model, games, dev, batch=64):
    """每盤棋「對手那一方」→ (縮放成長度 1 的棋風向量 (N, 256), 前 50 名玩家編號 (N, 50), 機率 (N, 50))。"""
    N = len(games)
    E = np.zeros((N, model.game_fc.out_features), dtype=np.float32)
    TI = np.zeros((N, TOPK), dtype=np.int32)
    TP = np.zeros((N, TOPK), dtype=np.float32)
    buf, idx = [], []
    t0 = time.time()

    def flush():
        e = model.embed(torch.from_numpy(np.stack(buf)).to(dev))
        if model.head == "cosine":
            logits = 30.0 * (F.normalize(e, dim=1) @ F.normalize(model.classifier.weight, dim=1).T)
        else:
            logits = model.classifier(e)
        p = torch.softmax(logits.float(), 1)
        v, i = p.topk(TOPK, dim=1)
        E[idx] = F.normalize(e, dim=1).cpu().numpy()
        TI[idx], TP[idx] = i.cpu().numpy(), v.cpu().numpy()
        buf.clear(); idx.clear()

    for gi, (mv, color) in enumerate(games):
        opp = "W" if color == "B" else "B"
        mv = np.asarray(mv, dtype=np.int64)
        if len(own_move_indices(len(mv), opp)) == 0:
            continue
        buf.append(encode_fv(mv, opp, pick_moves(len(mv), opp, 32), model.fv))
        idx.append(gi)
        if len(buf) == batch:
            flush()
        if (gi + 1) % 2000 == 0:
            print(f"      {gi + 1:,}/{N:,} 盤（{time.time() - t0:.0f} 秒）", flush=True)
    if buf:
        flush()
    return E, TI, TP


def get_opp(run, exam, model, dev):
    cache = os.path.join(ROOT, "results", "cnn", run, f"opp_{exam}.npz")
    cands, qids, games, owner, colors, is_q = load_exam(exam)
    if os.path.exists(cache):
        z = np.load(cache)
        if len(z["E"]) == len(games):
            return cands, qids, owner, is_q, z["E"], z["TI"], z["TP"]
    print(f"    {exam}：算 {len(games):,} 盤棋的對手…", flush=True)
    E, TI, TP = opp_features(model, games, dev)
    np.savez(cache, E=E, TI=TI, TP=TP)
    return cands, qids, owner, is_q, E, TI, TP


def mean_probs(TI, TP, owner, n, n_cls):
    """每位候選人（或每題）：對手機率的平均（n × 5,762）。"""
    P = np.zeros((n, n_cls), dtype=np.float32)
    cnt = np.zeros(n)
    for o, ti, tp in zip(owner, TI, TP):
        P[o, ti] += tp
        cnt[o] += 1
    return P / np.maximum(cnt, 1)[:, None]


def opp_scores(cands, qids, owner, is_q, E, TI, TP, n_cls):
    g, q = ~is_q, is_q
    S = {"對手棋風": centroids(E[q], owner[q], len(qids)) @ centroids(E[g], owner[g], len(cands)).T}
    Pg = mean_probs(TI[g], TP[g], owner[g], len(cands), n_cls)
    Pq = mean_probs(TI[q], TP[q], owner[q], len(qids), n_cls)
    S["共同對手"] = Pq @ Pg.T
    S["共同對手（開根號）"] = np.sqrt(Pq) @ np.sqrt(Pg).T
    return S


def evaluate(S, cands, qids, answers, ng):
    order = np.argsort(-S, axis=1)[:, :5]
    return score_predictions({qids[i]: [cands[j] for j in order[i]] for i in range(len(qids))}, answers, ng)


def confident_ids(TI, TP, owner, n, tau):
    """每位候選人（或每題）：有把握（機率 > tau）認出的對手編號集合。"""
    out = [set() for _ in range(n)]
    for o, ti, tp in zip(owner, TI, TP):
        if tp[0] > tau:
            out[o].add(int(ti[0]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="run4", help="用哪個模型認對手（要有分類層：run1～run4）")
    ap.add_argument("--exams", nargs="+", default=["t2_seed0", "t2_seed1", "t2_seed2"])
    ap.add_argument("--official", action="store_true", help="也檢查官方新增測試集的對手被認出的比例（並存快取）")
    ap.add_argument("--base-runs", nargs="+", default=["run2", "run3", "run4"], help="目前最好的合併用哪些 CNN")
    ap.add_argument("--base-w", type=float, default=0.8, help="目前最好的合併裡 CNN 的比重")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    dev = pick_device(a.device)
    model, ck = load_model(os.path.join(ROOT, "results", "cnn", a.run, "best.pt"), dev)
    n_cls = len(ck["players"])
    if n_cls < 2:
        raise SystemExit(f"{a.run} 沒有「猜訓練玩家」的分類層（只有 {n_cls} 類），請用 run1～run4")
    print(f"裝置：{dev}；用 {a.run} 認對手（{n_cls:,} 位訓練玩家）；目前最好的合併：{'+'.join(a.base_runs)} + NB，w={a.base_w}")

    lams = [0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5]
    table, diag, conf = {}, [], []
    for ex in a.exams:
        d = os.path.join(ROOT, "val", ex)
        cands, qids, owner, is_q, E, TI, TP = get_opp(a.run, ex, model, dev)
        answers, ng = load_answers(d)
        S_opp = opp_scores(cands, qids, owner, is_q, E, TI, TP, n_cls)
        nb, nb_c, nb_q = nb_scores(ex, os.path.join(d, "gallery.csv"), os.path.join(d, "questions.csv"))
        base = blend(nb, [cnn_scores(r, ex, nb_c, nb_q) for r in a.base_runs], a.base_w)
        # 對齊順序：opp 分數表用 load_exam 的順序，base 用 Naive Bayes 的順序
        ci = [cands.index(c) for c in nb_c]
        qi = [qids.index(q) for q in nb_q]
        table.setdefault("目前最好的合併（對照）", []).append(evaluate(base, nb_c, nb_q, answers, ng))
        for name, S in S_opp.items():
            S = S[np.ix_(qi, ci)]
            table.setdefault(f"只用{name}", []).append(evaluate(S, nb_c, nb_q, answers, ng))
            for lam in lams:
                table.setdefault(f"合併 + {lam:g} × {name}", []).append(
                    evaluate(zrow(base) + lam * zrow(S), nb_c, nb_q, answers, ng))
        # 診斷：正確候選人和題目有共同的、有把握認出的對手嗎？
        g, q = ~is_q, is_q
        for tau in (0.3, 0.5):
            cg = confident_ids(TI[g], TP[g], owner[g], len(cands), tau)
            cq = confident_ids(TI[q], TP[q], owner[q], len(qids), tau)
            rng = np.random.default_rng(0)
            true_hit = rand_hit = 0
            for k, qid in enumerate(qids):
                t = cands.index(answers[qid])
                true_hit += bool(cq[k] & cg[t])
                rand_hit += bool(cq[k] & cg[rng.integers(len(cands))])
            diag.append((ex, tau, true_hit / len(qids), rand_hit / len(qids)))
        conf.append((ex, float((TP[:, 0] > 0.5).mean()), float((TP[:, 0] > 0.9).mean()), float(np.median(TP[:, 0]))))

    if a.official:
        for ex in OFFICIAL_NEW:
            cands, qids, owner, is_q, E, TI, TP = get_opp(a.run, ex, model, dev)
            conf.append((ex, float((TP[:, 0] > 0.5).mean()), float((TP[:, 0] > 0.9).mean()), float(np.median(TP[:, 0]))))

    print("\n[1] 對手被認出來的比例（每盤棋的對手，最可能那位訓練玩家的機率）")
    print(f"  {'考卷':20s} 機率 > 0.5   機率 > 0.9   中位數")
    for ex, p5, p9, med in conf:
        print(f"  {ex:20s} {p5:9.1%}   {p9:9.1%}   {med:.3f}")
    print("  （怎麼看：官方的數字如果和假考卷差不多 → 官方題目的對手也是訓練玩家，這招在官方題目上也能用）")

    print("\n[2] 題目和候選人「有共同的、有把握認出的對手」的比例")
    print(f"  {'考卷':12s} 把握門檻   正確的候選人   隨便一位候選人")
    for ex, tau, th, rh in diag:
        print(f"  {ex:12s} {tau:8.1f}   {th:12.1%}   {rh:14.1%}")
    print("  （怎麼看：正確的候選人如果遠高於隨便一位 → 大家真的常和固定的對手下棋）")

    base_avg = np.mean([r["overall"] for r in table["目前最好的合併（對照）"]])
    print(f"\n[3] 分數（只看分數表、不做一對一配對；{len(a.exams)} 份假考卷平均）。「差」= 和目前最好的合併 {base_avg:.4f} 相比")
    print(f"  {'方法':30s}   總分      差      n1      n2      n3      n5")
    rows = sorted(table.items(), key=lambda kv: -np.mean([r["overall"] for r in kv[1]]))
    for name, rs in rows:
        m = {k: np.mean([r[k] for r in rs]) for k in ("overall", "n1", "n2", "n3", "n5")}
        print(f"  {name:30s} {m['overall']:.4f} {m['overall'] - base_avg:+.4f}  {m['n1']:.4f}  {m['n2']:.4f}  {m['n3']:.4f}  {m['n5']:.4f}")
    print(f"\n（{len(a.exams)} 份平均，差距大約要超過 ±{0.02 / np.sqrt(len(a.exams)):.3f} 才比較可信）")


if __name__ == "__main__":
    main()
