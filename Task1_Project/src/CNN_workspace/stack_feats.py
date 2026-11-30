"""stacker 第 0 步：把 M 版「合併分數 + 棋力一致」拆成每題 × 每位候選人的特徵，並驗證能完全重現 M 版。

M 版的最終分數（rank_mix.py --opp --beta 0.5 --w 0.7 --tau 0.25 --lam 0.5，runs = 7 顆 + sid_d20 × 11）是
特徵的一個固定線性組合：
    S = 0.9 × Σ_m (k_m / 18) × zrow(S_m) + 0.1 × zrow(NB) + 0.5 × B
    k_m = 1（run4、seq1_top1、hybrid1～4、seqp_big_top1）、11（sid_d20）；B = log P(候選人和出題者同一級)
這支程式只 import rank_mix.py／ensemble.py 的函式，不改它們，所以特徵和 M 版用的是同一份計算。

輸出：results/cnn/stack/S_feats_<考卷>.npz（被 .gitignore 排除；壞了重跑這支即可，約 1 分鐘）
  X      [題, 候選人, 特徵] float32，特徵順序見 names
  names  特徵名稱：8 顆模型的 zrow 分數、nb（zrow）、rank（B）
  n      每題盤數
  cands、qids  候選人、題目順序（和 NB 分數表相同）
  y      假考卷才有：每題正解在 cands 裡的位置

驗證（自動做）：
  假考卷：用 M 版的權重組回分數，三份分數要是 0.6387／0.6744／0.6468（平均 0.6533）
  官方：組回的前 5 名要和 results/submission_M.csv 的新增測試集 800 題完全相同

用法（在 Task1_Project/ 底下）：
  python3 src/CNN_workspace/stack_feats.py
"""
import csv, os, sys
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)
import rank_mix as RM
from ensemble import nb_scores, cnn_scores, zrow, rank_top5, TESTS, OFFICIAL_SETS
from common import ROOT

MODELS = ["run4", "seq1_top1", "hybrid1", "hybrid2", "hybrid3", "hybrid4", "seqp_big_top1", "sid_d20"]
M_COUNT = {m: (11 if m == "sid_d20" else 1) for m in MODELS}         # M 版 --runs 裡每顆出現幾次
M_CFG = dict(tau=0.25, beta=0.5, w=0.7, lam=0.5, w2=0.9)
NAMES = MODELS + ["nb", "rank"]
OUT = os.path.join(ROOT, "results", "cnn", "stack")
EXAMS = ["t2_seed0", "t2_seed1", "t2_seed2", "official_public2", "official_private2"]
EXPECT = {"t2_seed0": 0.6387, "t2_seed1": 0.6744, "t2_seed2": 0.6468}   # M 版（rank_mix.py 印到小數 4 位）
GAIN = np.array([1, np.exp(-1), np.exp(-2), np.exp(-3), np.exp(-4)])


def m_weights():
    """M 版對 NAMES 每個特徵的權重。"""
    tot = sum(M_COUNT.values())
    w = [M_CFG["w2"] * M_COUNT[m] / tot for m in MODELS] + [1 - M_CFG["w2"], M_CFG["lam"]]
    return np.array(w)


def exam_paths(ex):
    if ex.startswith("official"):
        kind = ex.split("_", 1)[1]
        for k, prefix, cand_file, test_file, is_new in OFFICIAL_SETS:
            if k == kind:
                return (os.path.join(TESTS, f"player_identification_{cand_file}.csv"),
                        os.path.join(TESTS, f"player_identification_{test_file}.csv"))
        raise KeyError(ex)
    d = os.path.join(ROOT, "val", ex)
    return os.path.join(d, "gallery.csv"), os.path.join(d, "questions.csv")


def build(ex, cal):
    gal, que = exam_paths(ex)
    nb, cands, qids = nb_scores(ex, gal, que)
    feats = [zrow(cnn_scores(m, ex, cands, qids)) for m in MODELS] + [zrow(nb)]
    Pc, Pq = RM.group_probs(cal, ex, M_CFG["tau"], (), 0.0, 1.0, M_CFG["beta"], M_CFG["w"])
    B, _, _ = RM.bonus(Pc, Pq, cands, qids)
    feats.append(B)
    X = np.stack(feats, axis=2).astype(np.float32)
    # 每題盤數：KataGo 檔裡題目那幾盤的 owner 計數（官方和假考卷用同一個來源）
    d = dict(np.load(os.path.join(RM.KG, f"{ex}.npz"), allow_pickle=True))
    cnt = np.bincount(d["owner"][d["is_q"]], minlength=len(d["qids"]))
    n_of = dict(zip(d["qids"], cnt))
    n = np.array([n_of[q] for q in qids])
    out = dict(X=X, names=np.array(NAMES), n=n, cands=np.array(cands), qids=np.array(qids))
    if not ex.startswith("official"):
        from score import load_answers
        ans, ng = load_answers(os.path.join(ROOT, "val", ex))
        assert all(ng[q] == k for q, k in zip(qids, n)), f"{ex}：盤數和 questions.csv 對不上"
        ci = {c: i for i, c in enumerate(cands)}
        out["y"] = np.array([ci[ans[q]] for q in qids])
    return out


def exam_score(S, y):
    """每題得分（正解在第 r 名得 e^-(r-1)），用 rank_top5 同一套排序。"""
    order = np.argsort(-S, axis=1)[:, :5]
    hit = order == y[:, None]
    return (hit * GAIN).sum(1)


def main():
    os.makedirs(OUT, exist_ok=True)
    RM.OPP = True                                       # 等同 rank_mix.py --opp
    cal = RM.check_calib(*RM.load_calib())
    w = m_weights()
    print("M 版權重：" + "、".join(f"{k} {v:.4f}" for k, v in zip(NAMES, w)))
    m_rows = {r[0]: r[1:] for r in csv.reader(open(os.path.join(ROOT, "results", "submission_M.csv"), encoding="utf-8"))}
    ok = True
    for ex in EXAMS:
        o = build(ex, cal)
        np.savez_compressed(os.path.join(OUT, f"S_feats_{ex}.npz"), **o)
        S = o["X"].astype(np.float64) @ w
        if "y" in o:
            v = exam_score(S, o["y"])
            good = abs(v.mean() - EXPECT[ex]) < 5e-5
            ok &= good
            by_n = "、".join(f"n{k} {v[o['n'] == k].mean():.4f}（{(o['n'] == k).sum()} 題）" for k in np.unique(o["n"]))
            print(f"[{ex}] 重現 M 版 {v.mean():.4f}（應為 {EXPECT[ex]:.4f}）{'✓' if good else '✗'}；{by_n}")
        else:
            pred = rank_top5(S, list(o["cands"]), False)
            diff = sum(m_rows[q] != t for q, t in zip(o["qids"], pred))
            ok &= diff == 0
            print(f"[{ex}] 前 5 名和 submission_M.csv 不同 {diff}/{len(pred)} 題 {'✓' if diff == 0 else '✗'}")
    print("全部重現成功" if ok else "有對不上的地方，先查原因")


if __name__ == "__main__":
    main()
