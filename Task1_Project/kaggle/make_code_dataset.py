"""把 src/ 的程式打包成一個 Kaggle dataset 的資料夾（給沒有 u11316015/aicup-go-code 寫入權限的人用）。

用法（在 Task1_Project/ 底下）：
  python3 kaggle/make_code_dataset.py --user <你的 Kaggle 帳號>            # 產生 kaggle/_code_ds/
  kaggle datasets create -p kaggle/_code_ds --dir-mode zip                 # 第一次
  kaggle datasets version -p kaggle/_code_ds --dir-mode zip -m "更新程式"   # 之後更新
掛進 notebook 後會出現在 /kaggle/input/<名稱>/Task1_Project/src，make_kernel.py 的第一格找得到。
只放 .py（序列模型從零開始練，不需要任何 best.pt）。
"""
import argparse, json, os, shutil

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

ap = argparse.ArgumentParser()
ap.add_argument("--user", required=True)
ap.add_argument("--name", default="aicup-go-code-seqp")
ap.add_argument("--with-oldgal", action="store_true",
                help="把 data/oldgal/（build_index_oldgal.py 的輸出）放進 Task1_Project/results/oldgal/，給 train_sid.py --add-old-gallery --oldgal-dir results/oldgal")
a = ap.parse_args()

out = os.path.join(HERE, "_code_ds")
shutil.rmtree(out, ignore_errors=True)
n = 0
for d, _, files in os.walk(os.path.join(ROOT, "src")):
    if "__pycache__" in d or "StartUpStageReadMe" in d:
        continue
    for f in files:
        if f.endswith(".py"):
            dst = os.path.join(out, "Task1_Project", os.path.relpath(d, ROOT))
            os.makedirs(dst, exist_ok=True)
            shutil.copy2(os.path.join(d, f), dst)
            n += 1
if a.with_oldgal:
    dst = os.path.join(out, "Task1_Project", "results", "oldgal")
    os.makedirs(dst, exist_ok=True)
    for f in ("moves.bin", "index.csv", "cap.npy"):
        shutil.copy2(os.path.join(ROOT, "data", "oldgal", f), dst)
        n += 1
with open(os.path.join(out, "dataset-metadata.json"), "w") as f:
    json.dump({"title": a.name, "id": f"{a.user}/{a.name}", "licenses": [{"name": "CC0-1.0"}]}, f, indent=2)
print(f"已產生 {out}/（{n} 個 .py）；dataset 會是 {a.user}/{a.name}（預設為私人）")
