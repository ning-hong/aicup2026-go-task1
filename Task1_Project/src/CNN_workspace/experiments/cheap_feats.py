"""便宜訊號（不需訓練）的分數表，給 make_sub_sid.py --extra 用 group_sep 學獨立權重（11/21，A 版）。

緣起：開局熱度圖（前 10 手本人落子位置）單獨只有 0.175，但放進 P 版合併學到穩定的「負」權重，
交叉擬合 0.6642 → 0.6734（seed1 退步）。解讀：sid 太相信「開局像」，扣掉一點反而更準。
這裡做幾種同類訊號，看哪些在 seed0／seed1 穩定有用，seed2 只拿來確認。

訊號（每份考卷存成 results/cnn/<名稱>/S_<考卷>.npz，格式同其他模型：S [題, 候選人]、cands、qids）：
  open<N>       前 N 手（雙方合計的手數）本人落子位置的熱度圖，候選人／題目各自平均 → cosine
  opencol<N>    同上，但黑白分開放（執黑的棋只和執黑的比），722 維
  endcol<N>     收尾：本人最後 N 手（雙方合計的最後 N 手裡本人的落子）的位置熱度圖，黑白分開放
  seq<k>        本人前 k 手的完整順序當成一個「詞」（黑白分開），候選人／題目各自的詞頻 → cosine
  endself       「最後一手是本人」：候選人的比例（加 1 平滑）→ 題目每盤的 log 機率相加
  loglen        棋局長度（log）：候選人的平均，用全體的標準差 → 題目每盤的常態 log 機率相加

用法（在 Task1_Project/ 底下，約 1 分鐘）：
  python3 src/CNN_workspace/experiments/cheap_feats.py
  python3 src/CNN_workspace/make_sub_sid.py --extra sid_d20b sid_m10 open10      # 看 group_sep
"""
import os, sys
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(_HERE)))
from explore_t2 import load_exam
from common import ROOT

EXAMS = ["t2_seed0", "t2_seed1", "t2_seed2", "official_public2", "official_private2"]


def nrm(M):
    return M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)


def heat(games, N, by_colour):
    X = np.zeros((len(games), 722 if by_colour else 361), np.float32)
    for i, (mv, col) in enumerate(games):
        own = 0 if col == "B" else 1
        off = 361 * own if by_colour else 0
        for t, p in enumerate(mv[:N]):
            if t % 2 == own and p < 361:
                X[i, off + p] += 1
    return X


def end_heat(games, N):
    X = np.zeros((len(games), 722), np.float32)
    for i, (mv, col) in enumerate(games):
        own = 0 if col == "B" else 1
        n = len(mv)
        for t in range(max(0, n - N), n):
            if t % 2 == own and mv[t] < 361:
                X[i, 361 * own + mv[t]] += 1
    return X


def seq_onehot(games, k):
    keys = []
    for mv, col in games:
        own = 0 if col == "B" else 1
        keys.append((col,) + tuple(mv[own::2][:k]))
    vocab = {w: j for j, w in enumerate(sorted(set(keys)))}
    X = np.zeros((len(games), len(vocab)), np.float32)
    X[np.arange(len(games)), [vocab[w] for w in keys]] = 1
    return X


def cos_table(X, owner, is_q, nc, nq):
    X = nrm(X)
    C = np.zeros((nc, X.shape[1])); Q = np.zeros((nq, X.shape[1]))
    np.add.at(C, owner[~is_q], X[~is_q]); np.add.at(Q, owner[is_q], X[is_q])
    return nrm(Q) @ nrm(C).T


def endself_table(games, owner, is_q, nc, nq):
    # 最後一手是本人：手數 n，本人執黑（own=0）時第 n 手（index n-1）是本人 ⇔ (n-1) % 2 == own
    z = np.array([((len(mv) - 1) % 2) == (0 if col == "B" else 1) for mv, col in games], np.float64)
    k = np.zeros(nc); n = np.zeros(nc)
    np.add.at(k, owner[~is_q], z[~is_q]); np.add.at(n, owner[~is_q], 1)
    p = (k + 1) / (n + 2)
    S = np.zeros((nq, nc))
    for g in np.where(is_q)[0]:
        S[owner[g]] += np.log(p) if z[g] else np.log(1 - p)
    return S


def loglen_table(games, owner, is_q, nc, nq):
    L = np.log(np.maximum([len(mv) for mv, _ in games], 1)).astype(np.float64)
    s = np.zeros(nc); n = np.zeros(nc)
    np.add.at(s, owner[~is_q], L[~is_q]); np.add.at(n, owner[~is_q], 1)
    mu = s / n
    sd = L[~is_q].std()
    S = np.zeros((nq, nc))
    for g in np.where(is_q)[0]:
        S[owner[g]] += -0.5 * ((L[g] - mu) / sd) ** 2
    return S


def main():
    for ex in EXAMS:
        cands, qids, games, owner, colors, is_q = load_exam(ex)
        nc, nq = len(cands), len(qids)
        tabs = {}
        for N in (6, 10, 16):
            tabs[f"open{N}"] = cos_table(heat(games, N, False), owner, is_q, nc, nq)
            tabs[f"opencol{N}"] = cos_table(heat(games, N, True), owner, is_q, nc, nq)
        for N in (10, 20):
            tabs[f"endcol{N}"] = cos_table(end_heat(games, N), owner, is_q, nc, nq)
        for k in (2, 3, 4):
            tabs[f"seq{k}"] = cos_table(seq_onehot(games, k), owner, is_q, nc, nq)
        tabs["endself"] = endself_table(games, owner, is_q, nc, nq)
        tabs["loglen"] = loglen_table(games, owner, is_q, nc, nq)
        for name, S in tabs.items():
            d = os.path.join(ROOT, "results", "cnn", name)
            os.makedirs(d, exist_ok=True)
            np.savez(os.path.join(d, f"S_{ex}.npz"), S=S.astype(np.float32), cands=np.array(cands), qids=np.array(qids))
        print(f"{ex}: {', '.join(tabs)}", flush=True)


if __name__ == "__main__":
    main()
