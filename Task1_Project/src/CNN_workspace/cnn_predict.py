"""第 5 關：用訓練好的 CNN 考試 —— 棋風向量 → 相似度 → 一對一配對 → 算分。

做法：
  1. 讀 best.pt（第 4 關訓練好的模型），丟掉分類層，只用「棋風向量」。
  2. 每盤棋固定取這位玩家的 32 手（平均間隔），算出一個 256 維的棋風向量，再把長度縮放成 1。
  3. 候選人：他 100 盤候選棋的向量取平均 → 代表這個人的棋風。
     題目：題目裡 5～20 盤的向量取平均 → 代表出題者的棋風。
  4. 相似度 = 兩個向量的 cosine（方向越接近越像，1 = 完全同方向）。
     得到 400 題 × 400 位候選人的分數表 S。
  5. 一對一配對（和 Naive Bayes v2 一樣）：每位候選人只配一題、總分最大的配對放第 1 名，
     第 2～5 名照相似度排。
  6. 有標準答案（假考卷）就算分；沒有（官方考題）就寫出上傳檔。

為什麼只能用 seed0 / chrono_seed0 評分：第 4 關訓練時只排除了 seed0 的 400 人，
seed1、seed2 的考生有一部分被模型看過，用它們評分會虛高。

用法（在 Task1_Project/ 底下、已啟用 .venv）：
  python3 src/CNN_workspace/cnn_predict.py --run run1 --exam val/seed0
  python3 src/CNN_workspace/cnn_predict.py --run run1 --exam val/chrono_seed0
  python3 src/CNN_workspace/cnn_predict.py --run run1 --official      # 官方四份考題（1600 列）
  python3 src/CNN_workspace/cnn_predict.py --run run1 --exam val/t2_seed0 --k 64          # 每盤取 64 手
  python3 src/CNN_workspace/cnn_predict.py --run run1 --official --k-new 64 --only-new   # 只重算新增測試集
  （手數不是 32 時，分數表檔名會加上 _k64，不會覆蓋 32 手的版本）

會產生：results/cnn/<run>/S_<考卷名>.npz（分數表，之後和 Naive Bayes 合併時用）
        --official 時另有 results/submission_player_cnn_<run>.csv
"""
import argparse, csv, os, sys, time
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))   # 上一層 src/：common.py、sgf_utils.py、score.py
sys.path.insert(0, _HERE)                    # 同一層 CNN_workspace/：go_board.py、dataset.py、model.py
from common import ROOT, read_gallery, read_questions
from dataset import pick_moves, encode_fv, own_move_indices
from model import build_model, pick_device

HEADER = ["question_id", "top_1", "top_2", "top_3", "top_4", "top_5"]

# 官方四份考題（11/11 起）：(名稱, 題號前綴, 候選檔, 題目檔, 預設做不做一對一配對)
#   原測試集：一人一題（實測一對一配對有效）
#   新增測試集：候選人 600 位、題目 400 題，同一人可能多題 → 預設不做一對一配對
OFFICIAL_SETS = [
    ("public", "pub_", "candidates_public", "test_public", True),
    ("private", "priv_", "candidates_private", "test_private", True),
    ("public2", "pub2_", "candidates2_public", "test2_public", False),
    ("private2", "priv2_", "candidates2_private", "test2_private", False),
]


def check_rows(kind, prefix, qids, pred, cands):
    """上傳前的格式檢查：每份 400 題、題號前綴正確、5 人不重複、都在這份的候選池裡、候選人前綴和題目一致。"""
    assert len(pred) == 400, f"{kind} 題數不是 400：{len(pred)}"
    pool = set(cands)
    for qid, top in zip(qids, pred):
        assert qid.startswith(prefix), f"題號前綴錯誤：{qid}"
        assert len(set(top)) == 5 and all(p in pool for p in top), f"{qid} 填了重複或池外的玩家"
        assert all(p.startswith(prefix) for p in top), f"{qid} 填了前綴不同的玩家"


def write_submission(path, rows):
    assert len(rows) == 1600 and len({r[0] for r in rows}) == 1600, f"上傳檔應為 1600 題、題號不重複：{len(rows)}"
    with open(path, "w", newline="", encoding="utf-8") as f:            # UTF-8 無 BOM、Unix 換行
        w = csv.writer(f, lineterminator="\n")
        w.writerow(HEADER)
        w.writerows(rows)


def load_model(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = ck["args"]
    model = build_model(a, len(ck["players"]))          # 依存檔設定蓋模型（一般分類或 CosFace 都可以）
    model.fv = a.get("features", 1)                      # 特徵版本：考試時要用和訓練時一樣的做法做平面
    model.load_state_dict(ck["model"])
    model.to(dev).eval()
    return model, ck


@torch.no_grad()
def embed_games(model, games, k, dev, batch=64, label=""):
    """games: [(moves, color), ...] → (N, D) 的棋風向量，每列長度為 1。

    這位玩家一手都沒下的棋（例如只有 1 手、他執白）回傳全 0 向量，平均時會被忽略。
    """
    out, buf, idx = None, [], []
    t0 = time.time()

    def flush():
        nonlocal out
        x = torch.from_numpy(np.stack(buf)).to(dev)
        e = model.embed(x)
        e = torch.nn.functional.normalize(e, dim=1).cpu().numpy()
        if out is None:
            out = np.zeros((len(games), e.shape[1]), dtype=np.float32)
        out[idx] = e
        buf.clear(); idx.clear()

    for i, (mv, color) in enumerate(games):
        mv = np.asarray(mv, dtype=np.int64)
        if len(own_move_indices(len(mv), color)) == 0:
            continue
        buf.append(encode_fv(mv, color, pick_moves(len(mv), color, k), model.fv))   # rng=None：固定取法
        idx.append(i)
        if len(buf) == batch:
            flush()
        if (i + 1) % 5000 == 0:
            el = time.time() - t0
            print(f"    {label} {i + 1:,}/{len(games):,} 盤，剩約 {el / (i + 1) * (len(games) - i - 1):.0f} 秒",
                  flush=True)
    if buf:
        flush()
    if out is None:
        raise SystemExit("沒有任何一盤棋可以算向量")
    return out


def group_mean(emb, groups, n):
    """把同一組（同一位候選人／同一題）的向量平均，再縮放成長度 1。"""
    m = np.zeros((n, emb.shape[1]), dtype=np.float64)
    np.add.at(m, groups, emb)
    m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)
    return m.astype(np.float32)


def similarity(model, gallery_path, questions_path, k, dev):
    """回傳 (S, 候選人名單, 題號名單)。S[i, j] = 第 i 題和第 j 位候選人的 cosine 相似度。"""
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
    print(f"  候選人 {len(cands)} 位、候選棋 {len(gal_games):,} 盤；題目 {len(qs)} 題、題目棋 {len(q_games):,} 盤")
    G = group_mean(embed_games(model, gal_games, k, dev, label="候選棋"), np.array(gal_grp), len(cands))
    Q = group_mean(embed_games(model, q_games, k, dev, label="題目棋"), np.array(q_grp), len(qs))
    return Q @ G.T, cands, [q for q, _ in qs]


def rank_top5(S, cands, assign):
    """每題排出前 5 名。assign=True：先做一對一配對，配到的人放第 1 名。"""
    S = S.copy()
    if assign:
        rows, cols = linear_sum_assignment(-S)
        S[rows, cols] += 1e6
    order = np.argsort(-S, axis=1)[:, :5]
    return [[cands[j] for j in order[i]] for i in range(len(S))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="run1", help="results/cnn/ 底下的訓練名稱")
    ap.add_argument("--ckpt", default="best.pt", help="用哪個存檔（best.pt 或 last.pt）")
    ap.add_argument("--exam", help="假考卷資料夾，例如 val/seed0：算分數")
    ap.add_argument("--official", action="store_true", help="改用官方考題，寫出上傳檔")
    ap.add_argument("--tests", default=os.path.join(ROOT, "..", "Go_Dataset", "task1_tests"))
    ap.add_argument("--k", type=int, default=0, help="每盤取幾手（0 = 用訓練時的 --k-eval，也就是 32）")
    ap.add_argument("--k-new", type=int, default=0,
                    help="--official 時，新增測試集（pub2_/priv2_）每盤取幾手（0 = 和 --k 一樣）")
    ap.add_argument("--no-assign", action="store_true", help="原測試集也不做一對一配對（新增測試集本來就不做）")
    ap.add_argument("--only-new", action="store_true", help="--official 時只算新增測試集（原測試集沿用之前的）")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    if bool(a.exam) == a.official:
        raise SystemExit("請指定 --exam val/seed0 或 --official 其中一個")

    dev = pick_device(a.device)
    run_dir = os.path.join(ROOT, "results", "cnn", a.run)
    model, ck = load_model(os.path.join(run_dir, a.ckpt), dev)
    k_default = ck["args"]["k_eval"]
    k = a.k or k_default
    k_new = a.k_new or k
    tag = lambda kk: "" if kk == k_default else f"_k{kk}"   # 手數不是預設 32 時，檔名加上 _k64 這類標記，不覆蓋原本的
    print(f"裝置：{dev}；模型：{a.run}/{a.ckpt}（第 {ck['epoch']} 輪，監測正確率 {ck['mon_acc']:.1%}）；每盤取 {k} 手；特徵第 {model.fv} 版")
    t0 = time.time()

    # ---------------------------------------------------------------- 假考卷：算分
    if a.exam:
        from score import score_predictions, load_answers, fmt
        exam = a.exam if os.path.isabs(a.exam) else os.path.join(ROOT, a.exam)
        name = os.path.basename(os.path.normpath(exam))
        if name in ("seed1", "seed2"):
            print(f"  注意：{name} 的考生有一部分在訓練組裡，分數會虛高，只能參考。CNN 請用 seed0 / chrono_seed0。")
        S, cands, qids = similarity(model, os.path.join(exam, "gallery.csv"),
                                    os.path.join(exam, "questions.csv"), k, dev)
        out = os.path.join(run_dir, f"S_{name}{tag(k)}.npz")
        np.savez(out, S=S, cands=np.array(cands), qids=np.array(qids))
        answers, ng = load_answers(exam)
        print(f"\n[{name}] 分數（overall = 官方公式；n5～n20 = 各題組；top1_acc = 第 1 名就猜中的比例）")
        for assign in (False, True):
            pred = dict(zip(qids, rank_top5(S, cands, assign)))
            print(f"  {'一對一配對' if assign else '只看相似度'}  {fmt(score_predictions(pred, answers, ng))}")
        top1 = len({c for c in np.array(cands)[S.argmax(1)]})
        print(f"  只看相似度時，{len(qids)} 題的第 1 名共有 {top1} 位不同的人（越接近 {len(qids)}，越像一人一題）")
        print(f"  分數表已存：{out}　共 {time.time() - t0:.0f} 秒")
        return

    # ---------------------------------------------------------------- 官方考題：寫上傳檔
    all_rows = []
    for kind, prefix, cand_file, test_file, one_to_one in OFFICIAL_SETS:
        if a.only_new and one_to_one:
            continue
        print(f"[{kind}]")
        kk = k if one_to_one else k_new                      # 原測試集用 k，新增測試集用 k_new
        print(f"  每盤取 {kk} 手")
        S, cands, qids = similarity(model, os.path.join(a.tests, f"player_identification_{cand_file}.csv"),
                                    os.path.join(a.tests, f"player_identification_{test_file}.csv"), kk, dev)
        np.savez(os.path.join(run_dir, f"S_official_{kind}{tag(kk)}.npz"), S=S, cands=np.array(cands), qids=np.array(qids))
        assign = one_to_one and not a.no_assign
        pred = rank_top5(S, cands, assign)
        check_rows(kind, prefix, qids, pred, cands)
        top1 = len({c for c in np.array(cands)[S.argmax(1)]})
        print(f"  {len(qids)} 題完成（{'一對一配對' if assign else '不做一對一配對'}）；"
              f"候選人 {len(cands)} 位；只看相似度時，第 1 名共有 {top1} 位不同的人")
        all_rows += [[q] + t for q, t in zip(qids, pred)]
    if a.only_new:
        print(f"只算了新增測試集的分數表，沒有寫上傳檔。共 {time.time() - t0:.0f} 秒")
        return
    path = os.path.join(ROOT, "results", f"submission_player_cnn_{a.run}.csv")
    write_submission(path, all_rows)
    print(f"已寫出 {path}：{len(all_rows)} 題（應為 1600），共 {time.time() - t0:.0f} 秒")

if __name__ == "__main__":
    main()
