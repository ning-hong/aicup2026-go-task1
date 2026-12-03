# AI CUP 2026 秋季賽 - 圍棋棋力與風格預測競賽（競賽一：從圍棋棋譜集辨識玩家）

**隊伍：** TEAM_11007
**Private Leaderboard：** 0.8578296（Rank 29）
**Public Leaderboard：** 0.8428

給一題 1～20 盤同一位玩家的棋譜，從候選玩家中找出是誰並輸出 top-5。系統分兩條路線：原測試集（每題 5～20 盤）以比賽初期的 CNN + Naive Bayes 合併，再做一對一配對（已達滿分）；新增測試集（每題 1～5 盤）以多個棋風編碼器（sid，ResNet 20 層 × 128）為主，搭配 Naive Bayes、開局熱度圖與 KataGo 棋力一致層，以 conditional logit 學習合併權重。sid 加入 OGS 外部棋譜作為額外訓練類別。

---

## 環境配置

- 開發：macOS（Apple Silicon，PyTorch MPS），Python 3.10 以上（開發時用 3.14）
- GPU 訓練與 KataGo 推論：Kaggle Notebook，NVIDIA Tesla T4（半精度）

### 依賴 dependencies

```bash
cd Task1_Project
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt torch   # numpy、pandas、scikit-learn、scipy、torch（開發時 2.15.0）
```

KataGo 只在 Kaggle 上使用：需要 KataGo 原始碼的 `python/` 資料夾與 human SL 模型 `b18c384nbt-humanv0.ckpt`
（https://github.com/lightvector/KataGo/releases/tag/v1.15.0 ）。`kaggle/` 資料夾有產生 notebook 的程式（`make_kernel.py`、`make_code_dataset.py`）。

---

## 資料準備

官方資料與外部資料都不在 repo 裡，請自行下載：

1. 官方訓練集 v1.1（https://github.com/AILAB-NDHU/aicup2026-go-dataset/releases/tag/v1.1 ）→ `Go_Dataset/training/train_*.csv`（10 個檔）
2. 官方測試集（AIdea）→ `Go_Dataset/task1_tests/`（test／test2／candidates／candidates2 的 public、private 共 8 個 CSV）
3. （選用）OGS 2021 棋譜 `sgfs-by-date.tar.gz`（https://archive.org/details/ogs2021 ，md5 `ef835582b6a444a3dbda4cff76731fe5`）→ `Task1_Project/data/ogs/`

處理流程（以下指令都在 `Task1_Project/` 底下執行）：

- `src/build_index.py`：100 萬盤 SGF → `data/moves.bin`、`data/index.csv`（約 3 分鐘）
- `src/build_index_oldgal.py`：原測試集候選庫 800 人 → `data/oldgal/`（sid 的額外類別）
- `src/build_index_ogs.py --tar data/ogs/sgfs-by-date.tar.gz`：OGS 篩選與轉檔 → `data/ogs/`（約 1 小時）；加 `--min-games 10 --out data/ogs10` 產生 `data/ogs10/`
- `src/check_ogs_overlap.py`：OGS 與官方資料逐盤比對（完整手順、前 60 手），重複應為 0
- `src/CNN_workspace/sid/build_cap.py --out /tmp/aicup_cap.npy`：sid 需要的提子資訊
- `src/make_val_exam.py --seed 0/1/2`、`src/CNN_workspace/make_val_exam_t2.py`：本機假考卷 → `val/seed0～2/`、`val/t2_seed0～2/`
- 所有深度模型訓練時排除假考卷的玩家；`train_sid.py` 開頭自動檢查，類別中出現任何一位就停止

---

## 核心功能

### 1. 原測試集：CNN + Naive Bayes + 一對一配對

- **輸入：** 官方原測試集題目與候選檔、`results/best_config.json`、CNN 權重
- **輸出：** 上傳檔中原測試集的 800 列；確定後不再更動，之後各版本由 `make_sub_sid.py` 從 `results/submission_M.csv` 照抄
- **重點：**
  - `src/features.py`、`src/matcher.py`：每盤棋轉成手工特徵「單字」（開局落點、連續兩手、應對距離、線位等），統計每位候選人的單字機率（平滑 α = 0.1）
  - `src/run_baseline.py`：在假考卷上調整特徵家族權重；`src/score.py`：官方計分公式
  - `src/CNN_workspace/train.py`：每手 CNN（6 殘差塊），以「5,762 位訓練玩家中的誰」分類訓練
  - `src/CNN_workspace/cnn_predict.py`：CNN 分數表；`src/CNN_workspace/ensemble.py`：逐題標準化後以 w × CNN + (1 − w) × NB 合併，再做一對一配對（`scipy.optimize.linear_sum_assignment`）
  - `src/predict_assign.py`：只用 NB、不含 CNN 的一對一配對版本（比賽初期的對照）

### 2. sid 棋風編碼器訓練（`src/CNN_workspace/sid/train_sid.py`）

- **輸入：** `data/moves.bin`、`/tmp/aicup_cap.npy`；選用 `data/oldgal/`（`--add-old-gallery`）、`data/ogs/`（`--extra-dirs`）
- **輸出：** `results/cnn/<名稱>/best.pth`、`config.json`、`classes.txt`、`history.json`
- **重點：**
  - 一盤棋畫成 260 層 19×19 輸入（開局 64 張 + 收尾 64 張盤面，各分自己／對手的子，再加 4 個常數平面），整盤只跑一次
  - 輸出端兩路：96 通道取全盤平均與最大值、8 通道保留每個點的位置 → 全連接 → 256 維並長度正規化
  - 以玩家分類訓練，取 256 維棋風向量；只用官方資料的留出棋挑選最佳權重
  - `--budget-hours` 依實測速度縮短總步數，避免超過 Kaggle 時限

### 3. 分數表與合併（新增測試集）

- **輸入：** 各模型權重、官方新增測試集、假考卷
- **輸出：** `results/cnn/<模型>/S_<考卷>.npz`（題 × 候選人分數表）→ 1,600 列上傳檔
- **重點：**
  - `sid/sid_predict.py`：sid 分數表（平均後比、盤對盤 `_top1` 兩種）
  - `cnn_predict.py`、`seq_predict.py`（hybrid 加 `--windows 2`）、`experiments/pair_pool.py --k 1`：其他 7 顆模型分數表
  - `experiments/cheap_feats.py`：開局熱度圖 `opencol6`
  - `kg_rank.py`（Kaggle，本人與 `--side opp` 各一次）、`experiments/opp_check.py`：棋力一致層資料
  - `stack_feats.py` → `make_sub_sid.py`：逐題 z 標準化後以 conditional logit 學習權重（`group_sep`，L2 = 1e-3）

---

## 訓練與重現結果

本 repo 不附訓練好的權重（部分模型以 OGS 外部棋譜訓練，不重新散布）。**權重可應主辦單位要求提供。**

### 方案 A：復現原測試集結果（CNN + Naive Bayes）

1. 依「資料準備」執行 `build_index.py` 與 `make_val_exam.py --seed 0/1/2`
2. `python3 src/run_baseline.py`：最後一行應為 `BEST (... 0.9622 ...)`，並寫出 `results/best_config.json`
3. 訓練三顆 CNN（`train.py`；run2 為 `--weight-decay 0.05`，run3 為 `--weight-decay 0.05 --loss cosface`），再產生官方分數表：
   ```bash
   python3 src/CNN_workspace/cnn_predict.py --run run1 --official
   python3 src/CNN_workspace/cnn_predict.py --run run2 --official
   python3 src/CNN_workspace/cnn_predict.py --run run3 --official
   ```
4. 合併並一對一配對，寫出 `results/submission_M.csv`（方案 B 需要這個檔）：
   ```bash
   python3 src/CNN_workspace/ensemble.py --runs run1 run2 run3 --w 0.6 --official --out results/submission_M.csv
   ```
   - 其中原測試集的 800 列，和最終上傳檔完全相同

### 方案 B：復現最終上傳檔（Private 0.8578，Rank 29）

1. 依「資料準備」完成全部前處理（含 OGS、oldgal、`make_val_exam_t2.py`）
2. 訓練 sid 系列與其他 7 顆模型（參數見「超參數設定」；完整參數也記在各模型的 `config.json`）
3. 產生分數表並合併：

```bash
for r in sid_d20 sid_d20b sid_m10 sid_d20c sid_r20_ogs sid_r20_ogs2 sid_r20_ogsall sid_r20_ogs10 sid_r20_ogs10b; do
  python3 src/CNN_workspace/sid/sid_predict.py --run $r --exams t2_seed0 t2_seed1 t2_seed2 official_public2 official_private2
done
python3 src/CNN_workspace/experiments/cheap_feats.py
python3 src/CNN_workspace/stack_feats.py
python3 src/CNN_workspace/make_sub_sid.py \
  --extra sid_d20b sid_m10 sid_d20c opencol6 sid_r20_ogs sid_r20_ogs2 sid_r20_ogs_top1 sid_r20_ogsall sid_r20_ogs10 sid_r20_ogs10b \
  --write group_sep --out results/submission_V.csv
```

4. 自我檢查：`group_sep` 三份假考卷應為 **0.7495／0.7356／0.7295（平均 0.7382）**

> **Debug：** `make_sub_sid.py` 的原測試集 800 列照抄 `results/submission_M.csv`，請先跑完方案 A 產生這個檔；
> 這樣產生的檔案只有原測試集的部分和當時的 M 版相同，所以 `stack_feats.py` 最後比對官方題目時會顯示 ✗，屬正常，不影響後續；
> `stack_feats.py` 需要 7 顆模型的分數表、NB 分數與 `results/kg_rank/*.npz`、`results/cnn/run4/opp_*.npz`，缺檔時會報錯。
> Kaggle 上的 `.pth`／`.npz` 下載後若變成 `.zip`，改回原副檔名即可，不要解壓。

---

## 超參數設定 (Hyperparameters)

### sid 棋風編碼器（共同設定）

| 參數類別 | 設定 | 說明 |
|---|---|---|
| 主幹 | 3×3 卷積（128 通道）+ 20 個殘差塊 | `sid_m10` 為 10 個 |
| 參數量 | 7.01M（10 層版 4.06M） | 不含分類層 |
| 損失 | 餘弦分類，尺度 24，label smoothing 0.1，dropout 0.2 | 交叉熵 |
| 優化器 | AdamW，lr 1e-3，weight decay 0.05，batch 256 | 800 步 warmup + cosine 退火，梯度裁剪 2.0 |
| 擴增 | `--crop 0.5`：50% 機率截斷在第 max(40, n/2)～n 手之間 | 不做對稱擴增（下哪個角也是棋風線索） |
| 挑選權重 | 每輪以官方資料的留出棋（12,000 筆）算負對數概似，取最低 | Kaggle T4，半精度 |

### 各顆 sid

| 模型 | 層數 | 額外資料 | 類別數 | 訓練筆數 | 輪數 | seed／切分 seed | 合併權重 |
|---|---|---|---|---|---|---|---|
| sid_d20 | 20 | 無 | 6,809 | 745,940 | 14 | 7／7 | +0.15 |
| sid_d20b | 20 | 無 | 6,809 | 745,940 | 14 | 11／7 | −0.05 |
| sid_d20c | 20 | 無 | 6,809 | 745,940 | 14 | 17／7 | +0.30 |
| sid_m10 | 10 | 無 | 6,809 | 745,940 | 12 | 23／7 | −0.45 |
| sid_r20_ogs | 20 | 候選庫 800 人 + OGS 抽 100 萬筆 | 14,373 | 1,782,587 | 14 | 47／7 | +0.24（盤對盤 +0.46） |
| sid_r20_ogs2 | 20 | 候選庫 + OGS 另抽 100 萬筆 | 14,316 | 1,782,043 | 14 | 53／13 | +0.35 |
| sid_r20_ogsall | 20 | 候選庫 + OGS 全部（每人 ≥20 筆） | 22,117 | 2,904,326 | 14 | 59／7 | +1.15 |
| sid_r20_ogs10 | 20 | 候選庫 + OGS 全部（每人 ≥10 筆） | 27,403 | 2,973,948 | 時限停在第 10 輪 | 61／19 | +0.05 |
| sid_r20_ogs10b | 20 | 候選庫 + OGS 全部（每人 ≥10 筆） | 27,403 | 2,974,224 | 時限停在約 13 輪 | 67／29 | +1.03 |

加 OGS 的模型都用 `--add-old-gallery --extra-dirs data/ogs`（或 `data/ogs10`）；抽 100 萬筆的兩顆另加 `--ogs-max-rows 1000000`。

### 其他模型（合併時 7 個分數先平均，共用權重 +0.90）

| 模型 | 架構 | 參數量 | 輸入 | 比法 | 損失 | 輪數 |
|---|---|---|---|---|---|---|
| run4 | 每手 CNN（6 殘差塊、64 通道）→ 32 手平均 | 1.27M | 每手 20 張特徵平面 | 平均 | 交叉熵分類 | 8 |
| seq1 | Transformer 4 層、256 維、8 頭 | 3.42M | 前 128 手座標序列 | 盤對盤 | prototypical | 6 |
| seqp_big | Transformer 8 層、384 維、8 頭 | 14.59M | 前 128 手座標序列 | 盤對盤 | pair loss | 28 |
| hybrid1、hybrid2 | 每手 CNN → Transformer 4 層 256 維 | 約 4.7M | 連續 32 手、7 張平面 | 平均 | prototypical | 8 |
| hybrid3 | 同上（`--init run2 --open-p 0.5`） | 約 4.7M | 同上 | 平均 | prototypical | 16 |
| hybrid4 | 同上（`--init run4 --open-p 0.8`） | 4.69M | 連續 32 手、20 張平面 | 平均 | prototypical | 6 |

### 其他合併成分

| 成分 | 設定 | 合併權重 |
|---|---|---|
| 開局熱度圖 opencol6 | 開局前 6 手中本人的落點，黑白分開（722 維），餘弦相似度，不需訓練 | −0.65 |
| Naive Bayes | 手工特徵「單字」的對數機率，平滑 α = 0.1 | +0.25 |
| 棋力一致 | KataGo humanSL，6 種棋力設定（15k、8k、2k、2d、4d、6d），每盤 12 個數字 → 校正成 10 級；合成時打折 τ = 0.25 | +2.38 |
| 合併方式 | 條件邏輯斯迴歸（每題 600 位候選人 softmax），L2 = 1e-3，LBFGS；寫檔權重以三份假考卷一起擬合 | — |

分數都先逐題標準化再加權，權重大小可以互相比較。權重為負不代表沒用：例如開局熱度圖拿掉後分數會下降，它扣掉的是「開局相似」被高估的部分。

---

## 引用與致謝

外部資源：OGS 2021 collection of Go games（經 OGS 同意散布，供研究使用，本 repo 不重新散布；模型 `classes.txt` 中的 OGS 帳號已用 `src/anon_ogs_classes.py` 匿名化）、KataGo human SL 模型 `b18c384nbt-humanv0`。sid 編碼器的架構與訓練設定沿用隊友於任務二的實作。開發過程使用 Anthropic Claude（Claude Code）協助撰寫程式、執行實驗與整理文件。完整來源、授權與參考文獻請見書面報告。
