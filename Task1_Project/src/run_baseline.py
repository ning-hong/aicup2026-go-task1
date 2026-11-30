"""步驟 5：在三份假考卷上跑手工特徵 baseline，比較不同設定，結果記到 results/experiments.csv。

流程：
  1. 每份考卷、每種特徵設定（是否轉向統一），算出每個特徵家族的分數矩陣（存快取）。
  2. 先看每個家族單獨的分數，再試全部等權重。
  3. 只在 seed0 上調權重（座標上升法），再拿到 seed1、seed2 上檢驗——
     如果只在 seed0 變好、在另外兩份沒變好，就是過擬合。
"""
import os, sys, time, json, itertools, functools
import numpy as np
import pandas as pd
from common import ROOT, read_gallery, read_questions
from matcher import tokenize_all, family_scores, combine, top5
from score import score_predictions, load_answers
from features import FAMILIES

SEEDS = [0, 1, 2]
CACHE = os.path.join(ROOT, "results", "cache")
LOG = os.path.join(ROOT, "results", "experiments.csv")
os.makedirs(CACHE, exist_ok=True)


@functools.lru_cache(maxsize=None)
def exam_scores(seed, method, sym):
    path = os.path.join(CACHE, f"s{seed}_{method}_sym{int(sym)}.npz")
    exam = os.path.join(ROOT, "val", seed if isinstance(seed, str) else f"seed{seed}")
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        return {f: z[f] for f in FAMILIES}, list(z["cands"]), list(z["qids"])
    gal = read_gallery(os.path.join(exam, "gallery.csv"))
    qs = read_questions(os.path.join(exam, "questions.csv"))
    cands = list(gal)
    gal_games, gal_grp = [], []
    for ci, c in enumerate(cands):
        gal_games += gal[c]
        gal_grp += [ci] * len(gal[c])
    q_games, q_grp = [], []
    for qi, (_, games) in enumerate(qs):
        q_games += games
        q_grp += [qi] * len(games)
    gt = tokenize_all(gal_games, sym=sym)
    qt = tokenize_all(q_games, sym=sym)
    sc = family_scores(gt, np.array(gal_grp), len(cands), qt, np.array(q_grp), len(qs), method)
    qids = [q for q, _ in qs]
    np.savez(path, cands=np.array(cands), qids=np.array(qids), **sc)
    return sc, cands, qids


def evaluate(seed, method, sym, weights):
    sc, cands, qids = exam_scores(seed, method, sym)
    answers, ng = _answers(seed)
    return score_predictions(top5(combine(sc, weights), cands, qids), answers, ng)


@functools.lru_cache(maxsize=None)
def _answers(seed):
    return load_answers(os.path.join(ROOT, "val", seed if isinstance(seed, str) else f"seed{seed}"))


def log(rows):
    df = pd.DataFrame(rows)
    df.to_csv(LOG, mode="a", header=not os.path.exists(LOG), index=False)


def run_config(tag, method, sym, weights, seeds=SEEDS):
    rows = []
    for s in seeds:
        r = evaluate(s, method, sym, weights)
        rows.append({"time": time.strftime("%m-%d %H:%M"), "tag": tag, "method": method,
                     "sym": sym, "weights": json.dumps(weights), "seed": s,
                     **{k: round(v, 4) for k, v in r.items()}})
    log(rows)
    m = np.mean([r["overall"] for r in rows])
    print(f"{tag:28s} {method:8s} sym={int(sym)}  mean={m:.4f}  " +
          " ".join(f"s{r['seed']}={r['overall']:.4f}" for r in rows), flush=True)
    return m


def tune(method, sym, start, seed=0, grid=(0, 0.25, 0.5, 1, 2, 4), rounds=3):
    """座標上升：一次調一個家族的權重，只看 seed0。"""
    w = dict(start)
    best = evaluate(seed, method, sym, w)["overall"]
    for _ in range(rounds):
        improved = False
        for f in FAMILIES:
            for g in grid:
                cand = dict(w, **{f: g})
                if sum(cand.values()) == 0:
                    continue
                s = evaluate(seed, method, sym, cand)["overall"]
                if s > best + 1e-6:
                    best, w, improved = s, cand, True
        if not improved:
            break
    return w, best


if __name__ == "__main__":
    t0 = time.time()
    if len(sys.argv) > 1 and sys.argv[1] == "features":   # 只算特徵快取（可分段跑）
        for method, sym in itertools.product(["centroid", "nb"], [False, True]):
            for s in SEEDS:
                exam_scores(s, method, sym)
        print("features ready", f"{time.time()-t0:.0f}s"); sys.exit()
    for method, sym in itertools.product(["centroid", "nb"], [False, True]):
        for s in SEEDS:
            exam_scores(s, method, sym)
        print(f"[features ready] {method} sym={sym}  {time.time()-t0:.0f}s", flush=True)
    for method, sym in itertools.product(["centroid", "nb"], [False, True]):
        for f in FAMILIES:
            run_config(f"only_{f}", method, sym, {f: 1})
        run_config("all_equal", method, sym, {f: 1 for f in FAMILIES})
    best = None
    for method, sym in itertools.product(["centroid", "nb"], [False, True]):
        w, s0 = tune(method, sym, {f: 1 for f in FAMILIES})
        m = run_config("tuned_on_seed0", method, sym, w)
        print("   weights:", w, flush=True)
        if best is None or m > best[0]:
            best = (m, method, sym, w)
    json.dump({"method": best[1], "sym": best[2], "weights": best[3], "val_mean": best[0]},
              open(os.path.join(ROOT, "results", "best_config.json"), "w"), indent=2)
    print("BEST", best, f"total {time.time()-t0:.0f}s")
