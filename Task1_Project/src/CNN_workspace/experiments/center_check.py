"""實驗：棋風向量「去中心化」能不能讓比對更準？（不用訓練，幾分鐘）

問題：所有人的棋風向量都擠在同一個方向附近（組員在任務二發現：毫不相干的兩個人 cosine 也有 0.72）。
      cosine 大部分在比「大家共同的那一塊」，真正區分人的差異只佔一小部分。
做法：在每份考卷上，用這份考卷「全部的棋」（候選棋 + 題目棋，不用任何答案）算出：
  去中心        每盤向量減掉全部棋的平均向量，再縮放成長度 1
  去中心 + 去掉前 k 個主成分（k = 1, 2, 4, 8）
                再把「變化最大的 k 個方向」也拿掉：這些方向常常是所有人共有的差異
                （例如執黑／執白、棋局長短），不是「這個人是誰」
  白化          每個方向都縮放成差不多的變化量（加一點收縮，避免放大雜訊）
然後和原本一樣：同一人／同一題取平均 → cosine → 分數表。

比較：
  [1] 每個模型單獨考，各種做法的分數
  [2] 把做法套用在 D 版（run2+3+4+seq1 + NB，w=0.9）的每個模型上，看合併分數

--save 做法名稱：把那種做法的分數表存成 S_<考卷>_<名稱>.npz（假考卷 + 官方新增測試集），
               之後 ensemble.py --runs-new run2 run3 run4 seq1 --tag-new <名稱> 就能做上傳檔。

每盤向量的快取：CNN 沿用 explore_t2.py 的 emb_<考卷>.npz（取手方式 all），
               序列模型存成 emb_seq_<考卷>.npz。都在 results/cnn/<模型>/ 底下。

用法（在 Task1_Project/ 底下、已啟用 .venv）：
  python3 src/CNN_workspace/experiments/center_check.py
  python3 src/CNN_workspace/experiments/center_check.py --save c_pc2      # 決定好做法後，存分數表
"""
import argparse, os, sys, time
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))     # CNN_workspace/experiments/
_WS = os.path.dirname(_HERE)                           # CNN_workspace/
sys.path.insert(0, os.path.dirname(_WS))               # src/：common.py、score.py
sys.path.insert(0, _WS)                                # dataset.py、model.py、explore_t2.py…
sys.path.insert(0, _HERE)
from common import ROOT
from model import pick_device
from explore_t2 import load_exam, centroids, OFFICIAL_NEW
from ensemble import nb_scores, zrow, blend, rank_top5
from score import score_predictions, load_answers

VARIANTS = ["原本", "c", "c_pc1", "c_pc2", "c_pc4", "c_pc8", "w"]
NAMES = {"原本": "原本（不處理）", "c": "去中心", "c_pc1": "去中心 + 去掉前 1 個主成分",
         "c_pc2": "去中心 + 去掉前 2 個主成分", "c_pc4": "去中心 + 去掉前 4 個主成分",
         "c_pc8": "去中心 + 去掉前 8 個主成分", "w": "白化（收縮 0.5）"}


def norm(M):
    return M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)


def transform(E, variant):
    """E：這份考卷每盤棋的向量（長度 1；全 0 的列 = 沒有向量的棋，保持全 0）。"""
    if variant == "原本":
        return E
    ok = np.abs(E).sum(1) > 0
    X = E.astype(np.float64).copy()
    mu = X[ok].mean(0)
    X[ok] -= mu
    if variant.startswith("c_pc"):
        k = int(variant[4:])
        _, _, Vt = np.linalg.svd(X[ok], full_matrices=False)
        P = Vt[:k]
        X[ok] -= (X[ok] @ P.T) @ P
    elif variant == "w":
        C = np.cov(X[ok], rowvar=False)
        lam, V = np.linalg.eigh(C)
        lam = np.maximum(lam, 0)
        scale = 1.0 / np.sqrt(lam + 0.5 * lam.mean())
        X[ok] = (X[ok] @ V) * scale @ V.T
    out = np.zeros_like(E, dtype=np.float32)
    out[ok] = norm(X[ok])
    return out


# ---------------------------------------------------------------- 每盤向量
def cnn_embeddings(run, exam, games, dev):
    from explore_t2 import embed
    from cnn_predict import load_model
    cache = os.path.join(ROOT, "results", "cnn", run, f"emb_{exam}.npz")
    E = {}
    if os.path.exists(cache):
        z = np.load(cache)
        E = {v: z[v] for v in z.files if len(z[v]) == len(games)}
    if "all" not in E:
        print(f"    {run} / {exam}：算每盤向量…", flush=True)
        model, ck = load_model(os.path.join(ROOT, "results", "cnn", run, "best.pt"), dev)
        model.fv = ck["args"].get("features", 1)
        E["all"] = embed(model, games, "all", dev)
        np.savez(cache, **E)
    return E["all"]


def seq_embeddings(run, exam, games, dev, cache_models={}):
    from seq_model import load_seq_model, embed_games_seq
    cache = os.path.join(ROOT, "results", "cnn", run, f"emb_seq_{exam}.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        if len(z["E"]) == len(games):
            return z["E"]
    print(f"    {run} / {exam}：算每盤向量…", flush=True)
    if run not in cache_models:
        cache_models[run] = load_seq_model(os.path.join(ROOT, "results", "cnn", run, "best.pt"), dev)[0]
    E, _ = embed_games_seq(cache_models[run], games, dev)
    np.savez(cache, E=E)
    return E


def is_seq(run):
    return os.path.exists(os.path.join(ROOT, "results", "cnn", run, "config.json")) and \
        '"kind": "seq"' in open(os.path.join(ROOT, "results", "cnn", run, "config.json")).read()


def exam_tables(runs, exam, dev):
    """回傳 {run: {做法: 分數表 S（題 × 候選人，load_exam 的順序）}}、cands、qids。"""
    cands, qids, games, owner, colors, is_q = load_exam(exam)
    g, q = ~is_q, is_q
    out = {}
    for r in runs:
        E = seq_embeddings(r, exam, games, dev) if is_seq(r) else cnn_embeddings(r, exam, games, dev)
        out[r] = {}
        for v in VARIANTS:
            T = transform(E, v)
            out[r][v] = centroids(T[q], owner[q], len(qids)) @ centroids(T[g], owner[g], len(cands)).T
    return out, cands, qids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["run2", "run3", "run4", "seq1"], help="D 版用的模型")
    ap.add_argument("--w", type=float, default=0.9, help="D 版的 CNN 比重")
    ap.add_argument("--exams", nargs="+", default=["t2_seed0", "t2_seed1", "t2_seed2"])
    ap.add_argument("--save", default=None, choices=VARIANTS[1:], help="把這種做法的分數表存起來（含官方新增測試集）")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    dev = pick_device(a.device)
    print(f"裝置：{dev}；模型：{' '.join(a.runs)}；假考卷：{' '.join(a.exams)}")
    t0 = time.time()

    alone = {(r, v): [] for r in a.runs for v in VARIANTS}
    combo = {v: [] for v in VARIANTS}
    for ex in a.exams:
        d = os.path.join(ROOT, "val", ex)
        tabs, cands, qids = exam_tables(a.runs, ex, dev)
        nb, nb_c, nb_q = nb_scores(ex, os.path.join(d, "gallery.csv"), os.path.join(d, "questions.csv"))
        ci, qi = [cands.index(c) for c in nb_c], [qids.index(x) for x in nb_q]
        answers, ng = load_answers(d)

        def sc(S):
            return score_predictions(dict(zip(nb_q, rank_top5(S, nb_c, False))), answers, ng)

        for v in VARIANTS:
            aligned = [tabs[r][v][np.ix_(qi, ci)] for r in a.runs]
            for r, S in zip(a.runs, aligned):
                alone[r, v].append(sc(S)["overall"])
            combo[v].append(sc(blend(nb, aligned, a.w)))
        if a.save:
            for r in a.runs:
                np.savez(os.path.join(ROOT, "results", "cnn", r, f"S_{ex}_{a.save}.npz"),
                         S=tabs[r][a.save], cands=np.array(cands), qids=np.array(qids))

    if a.save:
        for ex in OFFICIAL_NEW:
            tabs, cands, qids = exam_tables(a.runs, ex, dev)
            for r in a.runs:
                np.savez(os.path.join(ROOT, "results", "cnn", r, f"S_{ex}_{a.save}.npz"),
                         S=tabs[r][a.save], cands=np.array(cands), qids=np.array(qids))
        print(f"已存「{NAMES[a.save]}」的分數表（假考卷 + 官方新增測試集），標記 _{a.save}")

    n = len(a.exams)
    print(f"\n[1] 每個模型單獨考（只看分數表、不加 Naive Bayes；{n} 份假考卷平均）")
    print(f"  {'做法':28s}" + "".join(f"{r:>9s}" for r in a.runs))
    for v in VARIANTS:
        print(f"  {NAMES[v]:28s}" + "".join(f"{np.mean(alone[r, v]):9.4f}" for r in a.runs))

    base = np.mean([x["overall"] for x in combo["原本"]])
    print(f"\n[2] D 版合併（{'+'.join(a.runs)} + NB，w={a.w}），每個模型都套用同一種做法；「差」= 和原本 {base:.4f} 相比")
    print(f"  {'做法':28s}   總分      差      n1      n2      n3      n5   " + "  ".join(a.exams))
    for v in sorted(VARIANTS, key=lambda v: -np.mean([x["overall"] for x in combo[v]])):
        m = {k: np.mean([x[k] for x in combo[v]]) for k in ("overall", "n1", "n2", "n3", "n5")}
        print(f"  {NAMES[v]:28s} {m['overall']:.4f} {m['overall'] - base:+.4f}  {m['n1']:.4f}  {m['n2']:.4f}  "
              f"{m['n3']:.4f}  {m['n5']:.4f}   " + "  ".join(f"{x['overall']:.4f}" for x in combo[v]))
    print(f"\n（{n} 份平均，差距大約要超過 ±{0.02 / np.sqrt(n):.3f} 才比較可信；三份都進步更可信）")
    print(f"共 {time.time() - t0:.0f} 秒")


if __name__ == "__main__":
    main()
