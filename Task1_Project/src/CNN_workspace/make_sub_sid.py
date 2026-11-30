"""把新的 sid（sid_d20b、sid_m10…）加進 M 版，評估並產生上傳檔。不需要 KataGo／NB／run4 認對手的原始資料。

M 版的全部成分（8 顆模型的 zrow 分數、NB、棋力層）已經存在 stack_feats.py 產生的
results/cnn/stack/S_feats_<考卷>.npz；這裡只再讀新 sid 的分數表 results/cnn/<run>/S_<考卷>.npz
（sid_predict.py 產生的「平均後比」那份，不是 _top1）。

比較四種合併方式（假考卷三份，交叉擬合：兩份學、第三份打分；和 M 版逐題配對）：
  M        ：M 版本身（基準）
  M_avg    ：M 版權重完全不變，只把「sid_d20」換成「所有 sid 的 zrow 平均」。什麼都不學（最保守）
  group_avg：4 個權重（sid 平均／其他 7 顆平均／NB／棋力），用學的（stacker.py 的 group，11/19 最好的形式）
  group_sep：每顆 sid 各一個權重 + 其他平均／NB／棋力（3 + sid 顆數 個權重）
學的形式最後用三份考卷一起學出寫上傳檔用的權重。

用法（在 Task1_Project/ 底下）：
  python3 src/CNN_workspace/make_sub_sid.py --extra sid_d20b                  # 只評估
  python3 src/CNN_workspace/make_sub_sid.py --extra sid_d20b sid_m10          # 兩顆新 sid
  python3 src/CNN_workspace/make_sub_sid.py --extra sid_d20b --write M_avg --out results/submission_N.csv
      # 寫上傳檔：原測試集 800 列照抄 submission_M.csv，新增測試集 800 題用選的方式。不會上傳。
自我檢查：--extra sid_d20（同一顆）時，M_avg 必須等於 M（程式會印出）。
"""
import argparse, csv, os, sys
import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)
from common import ROOT
from ensemble import cnn_scores, zrow, rank_top5, HEADER
from stack_feats import OUT, NAMES, m_weights, exam_score

torch.set_default_dtype(torch.float64)
EXAMS = ["t2_seed0", "t2_seed1", "t2_seed2"]
OFFICIAL = ["official_public2", "official_private2"]
FORMS = ["M", "M_avg", "group_avg", "group_sep"]
L2 = 1e-3


def load(ex, extra):
    path = os.path.join(OUT, f"S_feats_{ex}.npz")
    if not os.path.exists(path):
        raise SystemExit(f"找不到 {path}：請先解壓 morris 給的 S_feats 檔（或在有原始資料的電腦跑 stack_feats.py）")
    d = dict(np.load(path))
    assert list(d["names"]) == NAMES, "S_feats 的特徵順序和 stack_feats.py 不同"
    cands, qids = list(d["cands"]), list(d["qids"])
    X = d["X"].astype(np.float64)
    sids = [X[:, :, NAMES.index("sid_d20")]] + [zrow(cnn_scores(r, ex, cands, qids)) for r in extra]
    others = [i for i, k in enumerate(NAMES) if k not in ("sid_d20", "nb", "rank")]
    d.update(X=X, sids=np.stack(sids, 2), oth=X[:, :, others].mean(2),
             nb=X[:, :, NAMES.index("nb")], rk=X[:, :, NAMES.index("rank")])
    return d


def design(d, form):
    """回傳（特徵 [題, 候選人, F]、名稱）。M／M_avg 是固定權重，用 fixed_w() 。"""
    sid_avg = d["sids"].mean(2)
    if form == "M":
        return d["X"], NAMES
    if form == "M_avg":
        X = d["X"].copy(); X[:, :, NAMES.index("sid_d20")] = sid_avg
        return X, NAMES
    if form == "group_avg":
        return np.stack([sid_avg, d["oth"], d["nb"], d["rk"]], 2), ["sid平均", "其他", "nb", "棋力"]
    k = d["sids"].shape[2]
    return (np.concatenate([d["sids"], np.stack([d["oth"], d["nb"], d["rk"]], 2)], 2),
            [f"sid{i}" for i in range(k)] + ["其他", "nb", "棋力"])


def fit(Xs, ys):
    X = torch.tensor(np.concatenate(Xs)); y = torch.tensor(np.concatenate(ys))
    w = torch.zeros(X.shape[2], requires_grad=True)
    opt = torch.optim.LBFGS([w], lr=1, max_iter=500, tolerance_grad=1e-9, tolerance_change=1e-12,
                            history_size=50, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(torch.einsum("qcf,f->qc", X, w), y) + 0.5 * L2 * (w ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy()


def weights(form, train):
    if form in ("M", "M_avg"):
        return m_weights()
    return fit([design(d, form)[0] for d in train], [d["y"] for d in train])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", nargs="+", required=True, help="新 sid 的 run 名稱（results/cnn/<run>/S_*.npz）")
    ap.add_argument("--write", choices=FORMS, default=None, help="用這種方式寫上傳檔")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "submission_N.csv"))
    a = ap.parse_args()
    data = {ex: load(ex, a.extra) for ex in EXAMS}
    print(f"sid：sid_d20 + {' + '.join(a.extra)}")
    for ex, d in data.items():
        print(f"  {ex} 各顆 sid 單獨（平均後比）："
              + "  ".join(f"{n} {exam_score(d['sids'][:, :, i], d['y']).mean():.4f}"
                          for i, n in enumerate(["sid_d20"] + a.extra)))
    ref = {ex: exam_score(d["X"] @ m_weights(), d["y"]) for ex, d in data.items()}
    print("\n交叉擬合（兩份學、第三份打分），和 M 版逐題比：")
    for form in FORMS:
        per, diff, ws = [], [], []
        for ex in EXAMS:
            w = weights(form, [data[e] for e in EXAMS if e != ex])
            v = exam_score(design(data[ex], form)[0] @ w, data[ex]["y"])
            per.append(v.mean()); diff.append(v - ref[ex]); ws.append(w)
        dd = np.concatenate(diff)
        wins = sum(p > r.mean() for p, r in zip(per, ref.values()))
        print(f"  {form:<10} " + " ".join(f"{p:.4f}" for p in per) + f"  平均 {np.mean(per):.4f}"
              f"  比 M {dd.mean():+.4f} ± {dd.std() / np.sqrt(len(dd)):.4f}（{wins}/3 份進步）")
        if form.startswith("group"):
            names = design(data[EXAMS[0]], form)[1]
            print("             三折權重：" + "；".join("  ".join(f"{k} {x:+.2f}" for k, x in zip(names, w)) for w in ws))
    if not a.write:
        return
    w = weights(a.write, list(data.values()))
    print(f"\n寫上傳檔：{a.write}（三份考卷一起學／固定權重）")
    m_rows = [r for r in csv.reader(open(os.path.join(ROOT, "results", "submission_M.csv"), encoding="utf-8"))][1:]
    keep = {r[0]: r[1:] for r in m_rows if not r[0].startswith(("pub2_", "priv2_"))}
    new = {}
    for ex in OFFICIAL:
        d = load(ex, a.extra)
        S = design(d, a.write)[0] @ w
        Sm = d["X"] @ m_weights()
        pred = rank_top5(S, list(d["cands"]), False)
        pool = set(d["cands"])
        assert all(len(set(t)) == 5 and all(p in pool for p in t) for t in pred)
        print(f"  [{ex}] 第 1 名和 M 版不同 {int((S.argmax(1) != Sm.argmax(1)).sum())}/{len(S)} 題")
        new.update(zip(d["qids"], pred))
    rows = [[q] + (keep[q] if q in keep else new[q]) for q in (r[0] for r in m_rows)]
    assert len(rows) == 1600 and sum(r[0] in new for r in rows) == 800, "上傳檔應為 1600 題、新增測試集 800 題"
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f, lineterminator="\n"); wr.writerow(HEADER); wr.writerows(rows)
    print(f"已寫出 {a.out}（原測試集照抄 submission_M.csv）。不會自動上傳。")


if __name__ == "__main__":
    main()
