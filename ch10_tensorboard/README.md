# Ch10 — 情境:訓練時看不到模型在幹嘛

## 你會遇到的情境
> 「我訓練 CNN 跑 20 epoch,只有 print 出 loss 數字,根本看不出 loss 曲線是不是真的在下降、
> 還是已經 plateau。train_acc 跟 val_acc 差距多大?我修改 augmentation 之後到底有沒有改善?」

純文字訓練 log 在實驗多時會很痛苦。**TensorBoard 是 PyTorch 最常用的訓練視覺化工具**:
loss 曲線、學習率、樣本影像、權重直方圖,瀏覽器一開全部看得到。

## 你會學到
- 用 `torch.utils.tensorboard.SummaryWriter` 記錄訓練指標
- `add_scalar` 記 loss / accuracy / lr
- `add_image` / `add_images` 記真實樣本與預測結果
- `add_graph` 視覺化模型結構
- `add_histogram` 看權重 / 梯度分佈
- 多次實驗用 `runs/<name>` 區分,在 TensorBoard 同一張圖比對

## 程式碼
- `train_with_tb.py` — 改寫 Ch03 訓練,加入 SummaryWriter 全套記錄
- `test_tensorboard.py` — 驗證 log 確實寫入、scalar 可讀回、image 形狀正確

## 執行
```bash
# 訓練(同時寫入 ~/pytorch_tutorial_data/tb_runs/)
/usr/bin/python3.10 ch10_tensorboard/train_with_tb.py --epochs 3

# 在另一個 terminal 開瀏覽器(Jetson 上若 X11 forward,本機看 http://JETSON_IP:6006)
tensorboard --logdir ~/pytorch_tutorial_data/tb_runs --bind_all
# 然後從筆電瀏覽 http://<jetson-ip>:6006

/usr/bin/python3.10 -m pytest ch10_tensorboard/
```

## 你會在 TensorBoard 看到的 tab
| Tab | 內容 |
|-----|------|
| **Scalars** | train/val loss、accuracy、lr 隨步數變化的曲線 |
| **Images** | 每 epoch 一批 8 張樣本 + 預測 vs 真實 label |
| **Graphs** | TinyCNN 的計算圖視覺化 |
| **Histograms** | conv1 / fc 層的權重分佈(看權重有沒有飄移) |

## 為什麼 Jetson 開發特別需要 TensorBoard
- Jetson 通常 **headless**(只接電源 + 網路),用瀏覽器遠端看
- 訓練在 Jetson、可視化在筆電 = 不佔 Orin Nano 的桌面記憶體
- 多次 run 的對比 — 例如 「FP32 vs AMP」、「不同 lr」、「不同模型」

## 小細節
- `add_image` 預期 CHW (3, H, W) 的 tensor,值域 [0, 1] 或 uint8 [0, 255]
- 太常記錄 image 會讓 log 變很大,建議每 epoch 一次而非每 step
- `flush()` 強制把 buffer 寫到磁碟(預設會自動 flush,但測試時手動 flush 比較保險)
