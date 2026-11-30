"""產生一個 Kaggle kernel 的資料夾（notebook + kernel-metadata.json），之後用 kaggle kernels push 推上去。

設定照抄現有的 notebook「AI CUP hybrid」（u11316015/ai-cup-hybrid）：
  - 掛兩個 dataset：aicup-go-code（程式 + run2／run4 的 best.pt）、moves-and-seeds（moves.bin、index.csv、假考卷）
  - GPU：NvidiaTeslaT4、同一個 docker image、不另外裝套件
  - 前兩格：把程式複製到 /kaggle/working/Task1_Project，資料複製到 /tmp 再做連結

和原本不同的地方：
  - 開頭多一格印出 GPU 和 CPU 數量
  - 訓練那格外面包一層 timeout：Kaggle 單次上限 12 小時，超時整份輸出都拿不到；
    所以到 --limit-hours 就先把訓練停掉，讓 kernel 正常結束，已存的 best.pt、last.pt、log.csv 才留得住
  - 訓練時每 --gpu-log-sec 秒記一次 GPU 使用率到 results/<名字>_gpu.csv，CPU 使用率到 results/<名字>_cpu.txt
  - --extra-ds 帳號/名稱（可多個；11/21 加，給 OGS 外部資料）：多掛這些 dataset，第一格找到裡面的 index.csv，
    把它所在的資料夾連結到 Task1_Project/data_extra/<名稱>，指令裡用 --extra-dirs data_extra/<名稱>

用法（在 Task1_Project/ 底下）：
  python3 kaggle/make_kernel.py hybrid3 --cmd "python src/CNN_workspace/train_hybrid.py --name hybrid3 --init run2 --open-p 0.5 --players 48 --games 4 --epochs 16 --seed 1 --amp"
  kaggle kernels push -p kaggle/hybrid3          # 推之前先問使用者
  kaggle kernels status u11316015/hybrid3
  kaggle kernels output u11316015/hybrid3 -p <暫存資料夾>
"""
import argparse, json, os

USER = "u11316015"
DOCKER = "gcr.io/kaggle-private-byod/python@sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01"

SETUP = '''import os, glob, shutil
def find_root(sub):
    # Kaggle 解壓 dataset 時，如果 zip 裡只有一個外層資料夾，會把那層去掉，
    # 所以 Task1_Project/ 這層可能在、也可能不在；兩種都找。
    for pat in (f"/kaggle/input/**/Task1_Project/{sub}", f"/kaggle/input/**/{sub}"):
        hits = glob.glob(pat, recursive=True)
        if hits:
            return hits[0][:-len(f"/{sub}")]
    raise SystemExit(f"在 /kaggle/input 底下找不到 {sub}/：{os.listdir('/kaggle/input')}")
data_root = find_root("data")
code_root = find_root("src")
W = "/kaggle/working/Task1_Project"
os.makedirs(W, exist_ok=True)
shutil.copytree(f"{code_root}/src", f"{W}/src", dirs_exist_ok=True)
if os.path.exists(f"{code_root}/results"):
    shutil.copytree(f"{code_root}/results", f"{W}/results", dirs_exist_ok=True)
LOCAL = "/tmp/aicup_data"
for d in ("data", "val"):
    if not os.path.exists(f"{LOCAL}/{d}"):
        shutil.copytree(f"{data_root}/{d}", f"{LOCAL}/{d}")
    if not os.path.exists(f"{W}/{d}"):
        os.symlink(f"{LOCAL}/{d}", f"{W}/{d}")
os.chdir(W)
os.makedirs("results", exist_ok=True)
print("資料：", data_root)
print("程式：", code_root)
print("權重：", sorted(glob.glob(f"{W}/results/cnn/*/best.pt")))
print(os.listdir(W), os.path.getsize(f"{W}/data/moves.bin") // 2**20, "MB")'''

INFO = '''!nvidia-smi --query-gpu=index,name,memory.total --format=csv
!echo "CPU 核心數：$(nproc)"; free -g | head -2'''


EXTRA = '''
for slug in {slugs!r}:
    hits = [h for h in glob.glob("/kaggle/input/**/index.csv", recursive=True) if f"/{{slug}}/" in h]
    if not hits:
        raise SystemExit(f"找不到 dataset {{slug}} 的 index.csv：{{os.listdir('/kaggle/input')}}")
    os.makedirs("data_extra", exist_ok=True)
    if not os.path.exists(f"data_extra/{{slug}}"):
        os.symlink(os.path.dirname(hits[0]), f"data_extra/{{slug}}")
    print("額外資料：", slug, "→", os.path.dirname(hits[0]), sorted(os.listdir(f"data_extra/{{slug}}")))'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", help="kernel 名稱，同時是資料夾名和輸出檔名的開頭（至少 5 個字）")
    ap.add_argument("--cmd", required=True, help="要在 Task1_Project/ 底下跑的指令")
    ap.add_argument("--limit-hours", type=float, default=11.0, help="指令跑超過這麼久就停掉（留時間讓 kernel 正常結束）")
    ap.add_argument("--user", default=USER, help="推到哪個 Kaggle 帳號底下（預設 u11316015）")
    ap.add_argument("--code-ds", default=f"{USER}/aicup-go-code", help="放程式的 dataset（帳號/名稱）")
    ap.add_argument("--data-ds", default=f"{USER}/moves-and-seeds", help="放 moves.bin、index.csv、假考卷的 dataset")
    ap.add_argument("--gpu-log-sec", type=int, default=60, help="每幾秒記一次 GPU／CPU 使用率")
    ap.add_argument("--extra-ds", nargs="*", default=[], help="額外掛的 dataset（帳號/名稱），例如 u11316015/aicup-ogs")
    a = ap.parse_args()
    assert len(a.name) >= 5, "Kaggle 的 kernel 標題至少要 5 個字"

    n, s = a.name, a.gpu_log_sec
    # notebook 的「!指令 &」不能在背景跑（會報 Background processes not supported），所以用 subprocess 開
    run = (f"import subprocess\n"
           f"mon = [subprocess.Popen(c, stdout=open(f, 'w'), stderr=subprocess.STDOUT) for c, f in (\n"
           f"    (['nvidia-smi', '--query-gpu=timestamp,index,utilization.gpu,memory.used', '--format=csv', '-l', '{s}'], 'results/{n}_gpu.csv'),\n"
           f"    (['vmstat', '{s}'], 'results/{n}_cpu.txt'))]\n"
           f"!timeout -k 60 {int(a.limit_hours * 3600)} {a.cmd} 2>&1 | tee results/{n}_output.txt\n"
           f"for m in mon: m.terminate()\n"
           f"!echo; echo '--- GPU 使用率（最後 40 筆）'; tail -40 results/{n}_gpu.csv; "
           f"echo '--- CPU（vmstat，us+sy 是使用率、id 是閒置；最後 40 筆）'; tail -40 results/{n}_cpu.txt")
    cells = [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}
             for src in (SETUP + (EXTRA.format(slugs=[d.split("/")[-1] for d in a.extra_ds]) if a.extra_ds else ""), INFO, run)]
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 4,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}}
    meta = {"id": f"{a.user}/{n}", "title": n, "code_file": f"{n}.ipynb", "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
            "dataset_sources": [a.code_ds, a.data_ds] + list(a.extra_ds),
            "kernel_sources": [], "competition_sources": [], "model_sources": [],
            "docker_image": DOCKER, "machine_shape": "NvidiaTeslaT4"}

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), n)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"{n}.ipynb"), "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    with open(os.path.join(out, "kernel-metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"已產生 {out}/（{n}.ipynb、kernel-metadata.json）")
    print(f"指令：{a.cmd}\n上限：{a.limit_hours:g} 小時")


if __name__ == "__main__":
    main()
