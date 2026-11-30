"""第 6 關：合併 CNN 和 Naive Bayes 的分數表。

為什麼合併：兩種方法看的東西不同（Naive Bayes 看人工設計的統計，CNN 看自己學到的局面特徵），
            錯的題目也不完全一樣。把兩張分數表加起來，一邊沒把握的題，另一邊常常能補上。

怎麼合併：
  1. 每張分數表（400 題 × 400 位候選人）先「每一題各自標準化」：
     這一題的 400 個分數減掉平均、除以標準差。
     原因：Naive Bayes 的分數和 CNN 的 cosine 單位不同、範圍不同，不先統一尺度，相加沒有意義。
  2. 有好幾個 CNN（例如 run1、run2）就先把它們平均，當成「CNN 這一票」。
  3. 合併分數 = w × CNN + (1 − w) × Naive Bayes。w = 0 就是純 Naive Bayes，w = 1 就是純 CNN。
  4. 合併後一樣做一對一配對、排前 5 名。

w 怎麼決定（--search）：在 seed0 和 chrono_seed0 兩份假考卷上，把 w = 0, 0.1, …, 1 全部試一次，
  選「兩份平均最好」的那個。只看一份容易選到剛好適合那份考卷的值。
  只能用 seed0 / chrono_seed0：seed1、seed2 的考生有一部分在 CNN 的訓練組裡。

新增測試集（11/11 起，pub2_／priv2_）：候選人 600 位、每人 10 盤、題目 1～5 盤、黑白都有，
  而且不是一人一題。所以它另外用 t2_seed0 假考卷（make_val_exam_t2.py）決定比重 --w2，
  預設不做一對一配對。

用法（在 Task1_Project/ 底下、已啟用 .venv）：
  python3 src/CNN_workspace/ensemble.py --runs run1 run2 --search                      # 原測試集的比重
  python3 src/CNN_workspace/ensemble.py --runs run1 run2 --search --exams t2_seed0     # 新增測試集的比重
  python3 src/CNN_workspace/ensemble.py --runs run1 run2 --w 0.7 --w2 0.5 --official   # 寫官方上傳檔（1600 列）
    （--official 之前，每個 run 都要先跑過 cnn_predict.py --official，產生四份官方考題的 CNN 分數表）

Naive Bayes 的分數表算一次約 40 秒，會存在 results/cnn/nb/，第二次起直接讀；
best_config.json、features.py、matcher.py 有改動時會自動重算（檔名帶有設定的指紋）。
"""
import argparse, csv, json, os, sys
import numpy as np
from scipy.optimize import linear_sum_assignment

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))   # 上一層 src/：common.py、matcher.py、score.py
sys.path.insert(0, _HERE)
from common import ROOT, read_gallery, read_questions

HEADER = ["question_id", "top_1", "top_2", "top_3", "top_4", "top_5"]
EXAMS = ["seed0", "chrono_seed0"]
TESTS = os.path.join(ROOT, "..", "Go_Dataset", "task1_tests")


# ---------------------------------------------------------------- 讀兩種分數表
def nb_version():
    """Naive Bayes 的「版本指紋」：best_config.json、features.py、matcher.py 任何一個改了，指紋就不同，
    快取自動失效、重新計算，不會拿到舊設定的結果。"""
    import hashlib
    h = hashlib.md5()
    for p in (os.path.join(ROOT, "results", "best_config.json"),
              os.path.join(ROOT, "src", "features.py"), os.path.join(ROOT, "src", "matcher.py")):
        h.update(open(p, "rb").read())
    return h.hexdigest()[:8]


def nb_scores(name, gallery_path, questions_path):
    """Naive Bayes 的分數表（做法和 predict_assign.py 完全一樣），算過就存起來。"""
    cache = os.path.join(ROOT, "results", "cnn", "nb", f"S_{name}_{nb_version()}.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        return d["S"], list(d["cands"]), list(d["qids"])
    from matcher import tokenize_all, family_scores, combine
    cfg = json.load(open(os.path.join(ROOT, "results", "best_config.json")))
    print(f"  計算 Naive Bayes 分數表（{name}，約 40 秒；設定沒變的話下次直接讀）…", flush=True)
    gal = read_gallery(gallery_path)
    qs = read_questions(questions_path)
    cands = list(gal)
    gal_games, gal_grp, q_games, q_grp = [], [], [], []
    for ci, c in enumerate(cands):
        gal_games += gal[c]
        gal_grp += [ci] * len(gal[c])
    for qi, (_, games) in enumerate(qs):
        q_games += games
        q_grp += [qi] * len(games)
    gt = tokenize_all(gal_games, sym=cfg["sym"])
    qt = tokenize_all(q_games, sym=cfg["sym"])
    sc = family_scores(gt, np.array(gal_grp), len(cands), qt, np.array(q_grp), len(qs), cfg["method"])
    S = np.asarray(combine(sc, cfg["weights"]), dtype=np.float64)
    qids = [q for q, _ in qs]
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez(cache, S=S, cands=np.array(cands), qids=np.array(qids))
    return S, cands, qids


def cnn_scores(run, name, cands, qids, k=32, tag=""):
    """讀 cnn_predict.py 存的分數表，並把順序對齊成 Naive Bayes 的候選人、題目順序。
    k 不是 32 時讀 S_<name>_k<k>.npz（cnn_predict.py 用 --k / --k-new 算出來的）；
    tag 有給時讀 S_<name>_<tag>.npz（例如 explore_t2.py --save-mix 存的 _mix）。"""
    suffix = ("" if k == 32 else f"_k{k}") + (f"_{tag}" if tag else "")
    path = os.path.join(ROOT, "results", "cnn", run, f"S_{name}{suffix}.npz")
    if not os.path.exists(path):
        hint = (("--official" + ("" if k == 32 else f" --k-new {k} --only-new")) if name.startswith("official")
                else f"--exam val/{name}" + ("" if k == 32 else f" --k {k}"))
        if tag:
            raise SystemExit(f"找不到 {path}\n請先跑：python3 src/CNN_workspace/explore_t2.py --run {run} "
                             f"--exams {name if not name.startswith('official') else 't2_seed0'} --views all open --save-mix"
                             f"{' --official' if name.startswith('official') else ''}")
        raise SystemExit(f"找不到 {path}\n請先跑：python3 src/CNN_workspace/cnn_predict.py --run {run} {hint}")
    d = np.load(path)
    ci = {c: i for i, c in enumerate(d["cands"])}
    qi = {q: i for i, q in enumerate(d["qids"])}
    if set(ci) != set(cands) or set(qi) != set(qids):
        raise SystemExit(f"{path} 的候選人或題目和 Naive Bayes 對不上，是不是用了不同的考卷？")
    return d["S"][np.ix_([qi[q] for q in qids], [ci[c] for c in cands])].astype(np.float64)


def zrow(S):
    """每一題（每一列）各自標準化：減平均、除以標準差。"""
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)


def blend(nb, cnns, w):
    return w * np.mean([zrow(S) for S in cnns], axis=0) + (1 - w) * zrow(nb)


def rank_top5(S, cands, assign):
    S = S.copy()
    if assign:
        r, c = linear_sum_assignment(-S)
        S[r, c] += 1e6
    order = np.argsort(-S, axis=1)[:, :5]
    return [[cands[j] for j in order[i]] for i in range(len(S))]


# ---------------------------------------------------------------- 在假考卷上找 w
def search(runs, grid, exams, k=32, tag=""):
    from score import score_predictions, load_answers
    table, small = {}, {}                           # (exam, assign) -> [各 w 的分數]；small：最難題組的欄名
    for ex in exams:
        d = os.path.join(ROOT, "val", ex)
        nb, cands, qids = nb_scores(ex, os.path.join(d, "gallery.csv"), os.path.join(d, "questions.csv"))
        cnns = [cnn_scores(r, ex, cands, qids, k, tag) for r in runs]
        answers, ng = load_answers(d)
        small[ex] = f"n{min(ng.values())}"
        for assign in (False, True):
            res = []
            for w in grid:
                pred = dict(zip(qids, rank_top5(blend(nb, cnns, w), cands, assign)))
                res.append(score_predictions(pred, answers, ng))
            table[ex, assign] = res

    print(f"\nCNN = {' + '.join(runs)}（每盤 {k} 手{'、' + tag if tag else ''}）；w = CNN 的比重（0 = 純 Naive Bayes，1 = 純 CNN）")
    for assign in (False, True):
        print(f"\n[{'一對一配對' if assign else '只看分數表'}]")
        print("    w   " + "".join(f"{ex:>14}" for ex in exams) + "        平均"
              + "".join(f"{ex[:6] + ' ' + small[ex]:>14}" for ex in exams))
        for i, w in enumerate(grid):
            ov = [table[ex, assign][i]["overall"] for ex in exams]
            hard = [table[ex, assign][i][small[ex]] for ex in exams]
            print(f"  {w:3.1f}   " + "".join(f"{v:14.4f}" for v in ov) + f"{np.mean(ov):12.4f}"
                  + "".join(f"{v:14.4f}" for v in hard))

    # 選 w：先看「一對一配對」平均；平手時看「只看分數表」平均；再平手選靠近 0.5 的
    # （新增測試集不是一人一題，請看「只看分數表」那張表自己判斷）
    def key(i):
        a = np.mean([table[ex, True][i]["overall"] for ex in exams])
        p = np.mean([table[ex, False][i]["overall"] for ex in exams])
        return (round(a, 6), round(p, 6), -abs(grid[i] - 0.5))
    best = max(range(len(grid)), key=key)
    bestp = max(range(len(grid)), key=lambda i: (round(np.mean([table[ex, False][i]["overall"] for ex in exams]), 6),
                                                 -abs(grid[i] - 0.5)))
    print(f"\n一對一配對最好：w = {grid[best]:.1f}（平均 {np.mean([table[ex, True][best]['overall'] for ex in exams]):.4f}）")
    print(f"只看分數表最好：w = {grid[bestp]:.1f}（平均 {np.mean([table[ex, False][bestp]['overall'] for ex in exams]):.4f}）")
    print(f"對照（只看分數表）w = 0 純 Naive Bayes：{np.mean([table[ex, False][0]['overall'] for ex in exams]):.4f}；"
          f"w = 1 純 CNN：{np.mean([table[ex, False][-1]['overall'] for ex in exams]):.4f}")


# ---------------------------------------------------------------- 寫官方上傳檔
# 官方四份考題（11/11 起）：(名稱, 題號前綴, 候選檔, 題目檔, 是否為新增測試集)
OFFICIAL_SETS = [
    ("public", "pub_", "candidates_public", "test_public", False),
    ("private", "priv_", "candidates_private", "test_private", False),
    ("public2", "pub2_", "candidates2_public", "test2_public", True),
    ("private2", "priv2_", "candidates2_private", "test2_private", True),
]


def official(runs, w, w2, assign, assign2, out, k_new=32, tag_new="", runs_new=None):
    """原測試集用比重 w、預設一對一配對；新增測試集用比重 w2、預設不做一對一配對（不是一人一題）。"""
    rows = []
    for kind, prefix, cand_file, test_file, is_new in OFFICIAL_SETS:
        nb, cands, qids = nb_scores(f"official_{kind}",
                                    os.path.join(TESTS, f"player_identification_{cand_file}.csv"),
                                    os.path.join(TESTS, f"player_identification_{test_file}.csv"))
        if is_new:
            cnns = [cnn_scores(r, f"official_{kind}", cands, qids, k_new, tag_new) for r in (runs_new or runs)]
        else:
            cnns = [cnn_scores(r, f"official_{kind}", cands, qids) for r in runs]
        ww, aa = (w2, assign2) if is_new else (w, assign)
        E = blend(nb, cnns, ww)
        pred = rank_top5(E, cands, aa)
        assert len(pred) == 400, f"{kind} 題數不是 400：{len(pred)}"
        pool = set(cands)
        for q, top in zip(qids, pred):
            assert q.startswith(prefix), f"題號前綴錯誤：{q}"
            assert len(set(top)) == 5 and all(p in pool for p in top), f"{q} 填了重複或池外的玩家"
            assert all(p.startswith(prefix) for p in top), f"{q} 填了前綴不同的玩家"
        distinct = len(set(E.argmax(1)))
        agree = np.mean(nb.argmax(1) == np.mean([zrow(S) for S in cnns], 0).argmax(1))
        print(f"[{kind}] {len(qids)} 題、候選人 {len(cands)} 位；CNN = {'+'.join((runs_new or runs) if is_new else runs)}"
              f"{'（' + tag_new + '）' if is_new and tag_new else ''}；w = {ww:.1f}、{'一對一配對' if aa else '不做一對一配對'}；"
              f"只看分數表時第 1 名共 {distinct} 位不同的人；Naive Bayes 和 CNN 的第 1 名有 {agree:.1%} 相同")
        rows += [[q] + t for q, t in zip(qids, pred)]
    assert len(rows) == 1600 and len({r[0] for r in rows}) == 1600, f"上傳檔應為 1600 題、題號不重複：{len(rows)}"
    with open(out, "w", newline="", encoding="utf-8") as f:          # UTF-8 無 BOM、Unix 換行
        wr = csv.writer(f, lineterminator="\n")
        wr.writerow(HEADER)
        wr.writerows(rows)
    print(f"已寫出 {out}：{len(rows)} 題（應為 1600）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["run1"], help="要合併的 CNN 訓練名稱，可以多個")
    ap.add_argument("--search", action="store_true", help="在假考卷上試各種 w")
    ap.add_argument("--exams", nargs="+", default=EXAMS,
                    help="--search 用哪些假考卷（預設 seed0 chrono_seed0；新增測試集用 t2_seed0）")
    ap.add_argument("--official", action="store_true", help="寫官方上傳檔（四份考題、1600 列）")
    ap.add_argument("--w", type=float, default=0.7, help="原測試集的 CNN 比重（0～1）")
    ap.add_argument("--w2", type=float, default=None, help="新增測試集的 CNN 比重（不給就和 --w 一樣）")
    ap.add_argument("--no-assign", action="store_true", help="原測試集不做一對一配對")
    ap.add_argument("--assign2", action="store_true", help="新增測試集也做一對一配對（預設不做：不是一人一題）")
    ap.add_argument("--k", type=int, default=32, help="--search 時讀每盤幾手的 CNN 分數表")
    ap.add_argument("--k-new", type=int, default=32, help="--official 時，新增測試集讀每盤幾手的 CNN 分數表")
    ap.add_argument("--tag", default="", help="--search 時讀 S_<考卷>_<tag>.npz（例如 mix）")
    ap.add_argument("--tag-new", default="", help="--official 時，新增測試集讀 S_official_*2_<tag>.npz（例如 mix）")
    ap.add_argument("--runs-new", nargs="+", default=None, help="--official 時，新增測試集用的 CNN（不給就和 --runs 一樣）")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "submission_player_ensemble.csv"))
    a = ap.parse_args()
    if a.search == a.official:
        raise SystemExit("請指定 --search 或 --official 其中一個")
    if a.search:
        search(a.runs, [round(x, 1) for x in np.arange(0, 1.01, 0.1)], a.exams, a.k, a.tag)
    else:
        official(a.runs, a.w, a.w if a.w2 is None else a.w2, not a.no_assign, a.assign2, a.out, a.k_new,
                 a.tag_new, a.runs_new)

if __name__ == "__main__":
    main()
