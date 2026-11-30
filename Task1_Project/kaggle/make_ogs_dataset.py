"""把 data/ogs/ 轉好的 OGS 資料（build_index_ogs.py 的輸出）準備成一個 Kaggle dataset 的資料夾 kaggle/_ogs_ds/。

用硬連結（不複製）：不多佔硬碟；而且只放 4 個轉好的檔，**不會**把同一個資料夾裡 6 GB 的原始 .part 檔傳上去。

用法（在 Task1_Project/ 底下）：
  python3 kaggle/make_ogs_dataset.py                                   # 產生 kaggle/_ogs_ds/
  kaggle datasets create -p kaggle/_ogs_ds                             # 上傳（約 1～3 GB）
  kaggle datasets status u11316015/aicup-ogs                           # 等到 ready
kernel：make_kernel.py ... --extra-ds u11316015/aicup-ogs，指令裡用 --extra-dirs data_extra/aicup-ogs。
來源與授權（報告須揭露）：https://archive.org/details/ogs2021（readme：distributed with permission of OGS）。
"""
import argparse, json, os, shutil

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FILES = ("moves.bin", "index.csv", "cap.npy", "report.txt")

ap = argparse.ArgumentParser()
ap.add_argument("--user", default="u11316015")
ap.add_argument("--name", default="aicup-ogs")
ap.add_argument("--src", default=os.path.join(ROOT, "data", "ogs"))
a = ap.parse_args()

for f in FILES:
    assert os.path.exists(os.path.join(a.src, f)), f"{a.src}/{f} 不存在：先跑 src/build_index_ogs.py"
out = os.path.join(HERE, "_ogs_ds")
shutil.rmtree(out, ignore_errors=True)
os.makedirs(out)
total = 0
for f in FILES:
    os.link(os.path.join(a.src, f), os.path.join(out, f))        # 硬連結：同一份資料，不佔第二份空間
    total += os.path.getsize(os.path.join(out, f))
with open(os.path.join(out, "dataset-metadata.json"), "w") as fh:
    json.dump({"title": a.name, "id": f"{a.user}/{a.name}", "licenses": [{"name": "unknown"}]}, fh, indent=2)
print(f"已產生 {out}/（{', '.join(FILES)}，共 {total / 2**30:.2f} GB，硬連結）；dataset 會是 {a.user}/{a.name}（預設為私人）")
