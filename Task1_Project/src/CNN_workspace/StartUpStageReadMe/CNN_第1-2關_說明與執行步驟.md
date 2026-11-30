# CNN 第 1、2 關：說明與執行步驟（2026-11-08 第 3 版：配合 src/CNN_workspace/ 資料夾）

## 一、檔案放在哪

CNN 的程式都放在 `Task1_Project/src/CNN_workspace/`；`build_index.py`、`common.py`、`sgf_utils.py` 留在上一層 `src/`。

```
Task1_Project/
├── data/                  index.csv（含 hd 欄）、moves.bin   ← 11/8 已重建完成
├── val/seed0/ …           假考卷
└── src/
    ├── build_index.py     （已更新、已重跑）
    ├── common.py          CNN 程式會「往上一層」來借用
    ├── sgf_utils.py       同上
    ├── …（Naive Bayes 那些程式，不動）
    └── CNN_workspace/
        ├── go_board.py        第 1 關：盤面重建（沒有改，不用換）
        ├── test_go_board.py   第 1 關驗證（第 3 版）
        ├── dataset.py         第 2 關：訓練資料（第 3 版）
        ├── test_dataset.py    第 2 關驗證（第 3 版）
        └── CNN_第1-2關_說明與執行步驟.md   ← 這份
```

**第 3 版改了什麼**：程式放在子資料夾後，Python 預設只會在「程式自己所在的資料夾」找其他模組，找不到上一層的 `common.py`、`sgf_utils.py`。所以每支程式開頭的這一行：

```python
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
```

改成三行，讓它同時去兩個地方找：

```python
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))   # 上一層 src/：common.py、sgf_utils.py
sys.path.insert(0, _HERE)                    # 同一層 CNN_workspace/：go_board.py、dataset.py
```

另外 `dataset.py`、`test_dataset.py` 改成直接讀 `index.csv` 的 `hd` 欄，**不再需要 `build_hd.py` 和 `hd.npy`**。

---

## 二、我已經驗證過的結果

我在測試環境裡**照你的資料夾結構**（`src/CNN_workspace/`）放好，並把 `src/` 底下的舊副本移開，確定程式真的是從子資料夾跑、並成功借到上一層的 `common.py`。用的是你 11/8 重建的資料（只讀）。

**第 1 關（盤面重建）**
- 手寫小案例：中間提一子、邊上提兩子、角上提子、一手提兩塊、打劫互提，全部正確。
- 和獨立的圍棋程式庫 **sgfmill** 逐手比對（完整版 300 盤、67,817 手），盤面**完全一致**。
- 2 萬盤真實棋譜裡，**沒有任何一手下在有子的點**（漏提子的話一定會發生）。
- **97～98% 的棋都有提子**：這就是為什麼不能只把下過的子全擺上去。

**第 2 關（訓練資料）**
- 你的 `index.csv` 有 `hd` 欄、`hd_missing: 0`；`moves.bin` 和舊檔逐位元組相同，所以 Naive Bayes、假考卷、上傳程式都不受影響。
- 分類對象 **5,762 位玩家**；訓練組 **728,014 盤**、監測組 **38,174 盤**；排除讓子棋 36,421 盤。
- seed0 的 400 位驗證玩家一盤都沒有混進來；訓練組和監測組不重疊。
- 2,000 筆隨機樣本、64,000 手，全部符合 7 條一定要成立的規則（見第四節）。
- 速度：測試環境 4 核心、3 個工人，**每秒約 18 萬手**。

---

## 三、執行步驟（在你的 Mac 上，一步一步做）

**步驟 1：整理 CNN_workspace**

在 Finder 打開 `Task1_Project/src/CNN_workspace/`：
- **刪掉** `build_hd.py`（舊做法，用不到了）。
- **用新檔蓋掉** `dataset.py`、`test_dataset.py`、`test_go_board.py`。
- **用新檔蓋掉**這份 `CNN_第1-2關_說明與執行步驟.md`。
- `go_board.py` **不用動**（我比對過，你的和最新版完全相同）。
- 如果 `data/` 底下有 `hd.npy`，也可以刪掉（你目前沒有）。

**步驟 2：進資料夾、啟用虛擬環境**

```bash
cd ~/momo_things/_CollegeCourses_/Y3S1/AI_CUP/Task1_Project
```
- **做什麼**：之後所有指令都要在 `Task1_Project/` 底下下，因為程式裡的路徑是從這裡算起。

```bash
source .venv/bin/activate
```
- **應該看到**：提示字元前面出現 `(.venv)`。
- `torch` 和 `sgfmill` 你的 `.venv` 裡**已經裝好了**，不用再 `pip install`。

**步驟 3：驗證第 1 關**

```bash
python3 src/CNN_workspace/test_go_board.py --show
```
- **做什麼**：跑第 1 關的所有檢查，最後印出一盤棋第 150 手的盤面。
- **應該看到**：每一行都是「通過」，最後一行 `第 1 關全部通過。`（約 10～30 秒）。
- 如果出現 `ModuleNotFoundError: No module named 'common'`：代表 `test_go_board.py` 還是舊版，回步驟 1 確認有蓋掉。

**步驟 4：驗證第 2 關**

```bash
python3 src/CNN_workspace/test_dataset.py
```
- **做什麼**：跑第 2 關的所有檢查，中間會印出一筆樣本的 7 張平面讓你看。
- **應該看到**：每一行都是「通過」，最後一行 `第 2 關全部通過。`（約 10～60 秒）。
- 如果出現 `FileNotFoundError: … hd.npy`：代表 `dataset.py` 或 `test_dataset.py` 還是舊版。
- 想看 Mac 開多一點工人有多快：`python3 src/CNN_workspace/test_dataset.py --workers 6 --no-show`（`--no-show` = 不印那 7 張平面）。

**步驟 5：commit**

GitHub Desktop 會看到 `src/CNN_workspace/` 底下的新檔和更新過的 `src/build_index.py`（`index.csv`、`moves.bin` 在 `.gitignore` 裡，不會上傳）。Summary 可以寫：
```
CNN 第 1、2 關：盤面重建 + 訓練資料管線（src/CNN_workspace）；index.csv 加入 hd 欄
```
組員要用的話：pull 之後重跑一次 `python3 src/build_index.py`，讓他們的 `index.csv` 也有 `hd` 欄。

---

## 四、程式重點說明

### go_board.py（第 1 關）

**核心想法**：從空棋盤開始，一手一手照規則擺；每擺一手，就檢查四周的對手棋塊有沒有被堵死，堵死就整塊拿掉。

| 函式 | 做什麼 |
| --- | --- |
| `NEIGHBORS` | 預先算好每個點的上下左右鄰居（邊上、角上的點鄰居比較少） |
| `_dead_group(board, start)` | 從一顆子出發做 flood fill，找出同色的整塊棋。**一碰到空點（有氣）就立刻停止**，回傳 None；整塊都沒氣才回傳這塊的所有子。「一有氣就停」是它很快的原因 |
| `play(board, p, color)` | 下一手：擺上去 → 檢查四周對手棋塊，沒氣的提掉 → 回傳提了幾子 |
| `replay(moves, snapshot_at)` | 重下整盤棋，回傳指定手數**下之前**的盤面（下這手的人當時看到的局面）。只重下到最後需要的那一手為止 |
| `to_ascii(board, mark)` | 印成文字棋盤，方便人工檢查 |

**不處理的規則**：打劫、禁著點的合法性。棋譜都是真人下過的合法棋，照著擺、照著提就好。

### dataset.py（第 2 關）

**每一手的 7 張平面**（都從「下這手的人」的角度，不分黑白）：

| 平面 | 內容 | 為什麼需要 |
| --- | --- | --- |
| 0 | 自己的子 | 局面 |
| 1 | 對手的子 | 局面 |
| 2 | 全部是 1 | 讓 CNN 分得出棋盤邊緣（CNN 在棋盤外面補 0，有這層才看得出哪裡是邊） |
| 3 | 對手上一手 | 他怎麼應對 |
| 4 | 對手上上一手 | 同上，多一點上下文 |
| 5 | **這手下在哪** | **他的選擇，棋風就在這裡** |
| 6 | 手數 ÷ 300 | 開局、中盤還是收官 |

| 函式／類別 | 做什麼 |
| --- | --- |
| `pick_moves` | 從這個人自己下的手裡選 32 手。訓練時**隨機抽**（每次不同，等於資料擴增）；評估時**平均間隔取**（結果固定） |
| `encode` | 呼叫第 1 關的 `replay` 拿到盤面，做成 `(32, 7, 19, 19)` 的陣列 |
| `build_splits` | 決定哪些棋拿來訓練：排除 seed0 的 400 位驗證玩家、排除讓 2 子以上的棋（讀 `index.csv` 的 `hd` 欄）、只留可用棋 ≥ 20 盤的玩家，再抽 5% 當監測組 |
| `GameDataset` | PyTorch 的 Dataset：第 i 筆 = 第 i 盤棋做成的平面 + 玩家編號。盤面在取資料時才現場重建（全部預先存起來約需 80 GB） |

### 驗證時檢查的 7 條規則（test_dataset.py 的 check_planes）

這些規則只要程式有一點錯，就一定會被抓到：
1. 自己的子和對手的子不會重疊。
2. 平面 2 全部是 1。
3. 「這手」剛好只有一個點，而且那個點在盤面上是空的（棋只能下在空點）。
4. 「對手上一手」那個點一定是對手的子（剛下的子不可能已經被提掉）。
5. 平面 0、1 和第 1 關 `replay` 的盤面完全一致。
6. 平面 6 等於手數 ÷ 300。
7. 抽到的手一定是這個人自己下的（執黑抽偶數手、執白抽奇數手）。

---

## 五、要記得的事

- **CNN 只能用 seed0（和 chrono_seed0）評分。** seed1、seed2 的驗證玩家有一部分進了訓練組，用那兩份評 CNN 會虛高。
- **讓子棋已排除**；任務一的測試集只有 `HD[0]`、`HD[1]`，不受影響。
- **下一關（第 3 關）**：寫 CNN 本身（小型 ResNet → 32 手的向量取平均 → 分類層），先用 50 位玩家「故意過擬合」，確認整條流程能學東西。
