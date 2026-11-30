"""stacker v1：用學的（而不是手調）決定 M 版各項分數的權重。參考 lucas 任務二 rank-017 的堆疊。

輸入：stack_feats.py 存的 results/cnn/stack/S_feats_<考卷>.npz（每題 × 每位候選人 10 個特徵）。

模型（conditional logit）：每題對 600 位候選人算 s_c = Σ_f w_f × X[c, f]，softmax 後讓正解的機率最大。
  這個問題對 w 是凸的（沒有區域最佳解），所以結果不受初始值影響。
  shared：10 個權重，所有題目共用（= 把 M 版的手調權重改成用學的）
  pern  ：每種盤數（1／2／3／5）各一組，40 個權重
  group ：只有 4 個權重：sid、其他 7 顆的平均、NB、棋力層（弱模型之間太像，合成一個平均避免權重亂跳）
  hier  ：共用權重 + 每種盤數的修正量，修正量加 L2（強度 lam2 在訓練考卷內部挑，不看測試考卷）

評估（交叉擬合）：用兩份考卷學、在第三份打分，輪三次；三份的分數都是「學的時候沒看過」的。
  和 M 版（固定權重）逐題配對比較，回報差值 ± 標準誤。
  注意：三份考卷的候選人重疊很多（424/600），所以不是完全獨立；但只學 10～40 個權重、
  特徵裡沒有玩家身分，背到玩家的機會很小。

用法（在 Task1_Project/ 底下，先跑過 stack_feats.py）：
  python3 src/CNN_workspace/stacker.py                       # 三種形式的交叉擬合
  python3 src/CNN_workspace/stacker.py --forms shared        # 只跑一種
  python3 src/CNN_workspace/stacker.py --official shared --out results/submission_N.csv
      # 用三份考卷一起學，寫官方上傳檔（原測試集照抄 submission_M.csv）。不會上傳。
"""
import argparse, csv, os, sys
import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)
from common import ROOT
from stack_feats import OUT, NAMES, m_weights, exam_score
from ensemble import rank_top5, HEADER

torch.set_default_dtype(torch.float64)
EXAMS = ["t2_seed0", "t2_seed1", "t2_seed2"]
SIZES = [1, 2, 3, 5]
LAM2S = [0.01, 0.1, 1.0, 10.0]
GROUPS = ["sid_d20", "其他7顆平均", "nb", "rank"]
# group 的 4 個權重 → 10 個特徵的權重：其他 7 顆各分到 1/7（等於對它們的分數取平均）
P_GROUP = np.zeros((len(NAMES), 4))
for i, k in enumerate(NAMES):
    P_GROUP[i, 0 if k == "sid_d20" else 2 if k == "nb" else 3 if k == "rank" else 1] = 1 if k in ("sid_d20", "nb", "rank") else 1 / 7


def load(ex):
    d = np.load(os.path.join(OUT, f"S_feats_{ex}.npz"))
    assert list(d["names"]) == NAMES, "特徵順序和 stack_feats.py 不同，請重跑 stack_feats.py"
    return {k: d[k] for k in d.files}


def size_idx(n):
    return np.array([SIZES.index(int(k)) for k in n])


def fit(Xs, ys, ns, form, lam2=0.0):
    """回傳權重矩陣 W [4 種盤數, 10]（shared 時 4 列相同）。"""
    X = torch.tensor(np.concatenate(Xs).astype(np.float64))    # [題, 候選人, 特徵]
    y = torch.tensor(np.concatenate(ys))
    g = torch.tensor(size_idx(np.concatenate(ns)))
    F = X.shape[2]
    w0 = torch.tensor(m_weights() * 4.0)                       # 從 M 版的方向出發（凸問題，只影響速度）
    if form == "group":
        w0 = torch.tensor(np.linalg.lstsq(P_GROUP, m_weights() * 4.0, rcond=None)[0])
    base = w0.clone().requires_grad_(True)
    delta = torch.zeros(len(SIZES), F, requires_grad=True)
    params = [base] + ([delta] if form not in ("shared", "group") else [])
    Pg = torch.tensor(P_GROUP)

    def W():
        if form == "group":
            return (Pg @ base).expand(len(SIZES), F)
        if form == "shared":
            return base.expand(len(SIZES), F)
        return base + delta                                    # pern：不加懲罰（等於每種盤數各自一組）

    opt = torch.optim.LBFGS(params, lr=1, max_iter=500, tolerance_grad=1e-9, tolerance_change=1e-12,
                            history_size=50, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        S = torch.einsum("qcf,qf->qc", X, W()[g])
        loss = torch.nn.functional.cross_entropy(S, y)
        if form == "hier":
            loss = loss + 0.5 * lam2 * (delta ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return W().detach().numpy().copy()


def ce(X, y, n, W):
    S = np.einsum("qcf,qf->qc", X, W[size_idx(n)])
    S = S - S.max(1, keepdims=True)
    return float(np.mean(np.log(np.exp(S).sum(1)) - S[np.arange(len(y)), y]))


def predict(X, n, W):
    return np.einsum("qcf,qf->qc", X.astype(np.float64), W[size_idx(n)])


def fit_form(train, form):
    """hier 的 lam2 在訓練考卷內部挑：一份學、另一份算 CE，兩個方向平均。"""
    args = ([d["X"] for d in train], [d["y"] for d in train], [d["n"] for d in train])
    if form != "hier":
        return fit(*args, form), None
    best = None
    for lam2 in LAM2S:
        c = np.mean([ce(b["X"], b["y"], b["n"], fit([a["X"]], [a["y"]], [a["n"]], form, lam2))
                     for a, b in ((train[0], train[1]), (train[1], train[0]))])
        if best is None or c < best[0]:
            best = (c, lam2)
    return fit(*args, form, best[1]), best[1]


def show_w(W, form):
    if form == "group":
        g = np.linalg.lstsq(P_GROUP, W[0], rcond=None)[0]
        print("      4 權重：" + "  ".join(f"{k} {v:+.2f}" for k, v in zip(GROUPS, g))
              + f"  （棋力／sid = {g[3] / g[0]:.2f}，M 版 {0.5 / 0.55:.2f}）")
        return
    rows = [W[0]] if form == "shared" else W
    for i, r in enumerate(rows):
        lab = "共用" if form == "shared" else f"n{SIZES[i]}"
        print(f"      {lab:>4}：" + "  ".join(f"{k} {v:+.2f}" for k, v in zip(NAMES, r)))


def crossfit(forms):
    data = {ex: load(ex) for ex in EXAMS}
    Wm = np.tile(m_weights(), (len(SIZES), 1))
    ref = {ex: exam_score(predict(d["X"], d["n"], Wm), d["y"]) for ex, d in data.items()}
    print("M 版（固定權重）：" + "  ".join(f"{ex} {v.mean():.4f}" for ex, v in ref.items())
          + f"  平均 {np.mean([v.mean() for v in ref.values()]):.4f}")
    for form in forms:
        print(f"\n=== {form}")
        per, diff, by_n = [], [], {k: [] for k in SIZES}
        for ex in EXAMS:
            train = [data[e] for e in EXAMS if e != ex]
            W, lam2 = fit_form(train, form)
            d = data[ex]
            v = exam_score(predict(d["X"], d["n"], W), d["y"])
            per.append(v.mean()); diff.append(v - ref[ex])
            for k in SIZES:
                by_n[k].append((v - ref[ex])[d["n"] == k])
            print(f"  測 {ex}（用另外兩份學{'，lam2 = ' + str(lam2) if lam2 is not None else ''}）：{v.mean():.4f}"
                  f"（M {ref[ex].mean():.4f}，{v.mean() - ref[ex].mean():+.4f}）")
            show_w(W, form)
        dd = np.concatenate(diff)
        print(f"  → 平均 {np.mean(per):.4f}，比 M {dd.mean():+.4f} ± {dd.std() / np.sqrt(len(dd)):.4f}"
              f"（{sum(p > r.mean() for p, r in zip(per, ref.values()))}/3 份進步）")
        print("    依盤數：" + "、".join(f"n{k} {np.concatenate(by_n[k]).mean():+.4f}" for k in SIZES))


def official(form, out):
    train = [load(ex) for ex in EXAMS]
    W, lam2 = fit_form(train, form)
    print(f"用三份考卷一起學（{form}{'，lam2 = ' + str(lam2) if lam2 is not None else ''}）：")
    show_w(W, form)
    m_rows = [r for r in csv.reader(open(os.path.join(ROOT, "results", "submission_M.csv"), encoding="utf-8"))][1:]
    keep = {r[0]: r[1:] for r in m_rows if not r[0].startswith(("pub2_", "priv2_"))}
    new = {}
    for ex in ("official_public2", "official_private2"):
        d = load(ex)
        S = predict(d["X"], d["n"], W)
        Sm = predict(d["X"], d["n"], np.tile(m_weights(), (len(SIZES), 1)))
        print(f"[{ex}] 第 1 名和 M 版不同 {np.mean(S.argmax(1) != Sm.argmax(1)):.1%}")
        new.update(zip(d["qids"], rank_top5(S, list(d["cands"]), False)))
    rows = [[q] + (keep[q] if q in keep else new[q]) for q in (r[0] for r in m_rows)]
    assert len(rows) == 1600 and sum(q in new for q, *_ in rows) == 800
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(HEADER); w.writerows(rows)
    print(f"已寫出 {out}（原測試集照抄 submission_M.csv；新增測試集用 stacker）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--forms", nargs="+", default=["shared", "hier", "pern"])
    ap.add_argument("--official", default=None, help="用這種形式、三份考卷一起學，寫官方上傳檔")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "submission_N.csv"))
    a = ap.parse_args()
    if a.official:
        official(a.official, a.out)
    else:
        crossfit(a.forms)


if __name__ == "__main__":
    main()
