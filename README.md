# Autoencoder Tutorial Project

這是一個教學向的 PyTorch 專案，目標不是只讓你跑出結果，而是讓你看懂 autoencoder 的設計、訓練流程、以及不同架構之間的差異。

本專案以 Fashion-MNIST 為資料集，依序帶你學三種模型：

- 基本全連接 Autoencoder
- CNN Autoencoder
- Denoising Autoencoder

## 你會學到什麼

- Autoencoder 為什麼能做壓縮與重建
- Encoder、latent vector、decoder 的角色
- Reconstruction loss 在訓練時代表什麼
- 為什麼 CNN 在影像重建上通常比全連接模型更合理
- Denoising Autoencoder 如何學會從破損輸入中還原乾淨影像
- 如何觀察 loss curve、重建結果、latent dimension 對模型的影響

## 專案結構

```text
.
├── README.md
├── requirements.txt
├── train.py
├── notebooks/
│   └── tutorial.ipynb
└── src/
	└── autoencoder_tutorial/
		├── __init__.py
		├── config.py
		├── data.py
		├── engine.py
		├── models.py
		└── visualization.py
```

## 建議學習順序

1. 先閱讀這份 README，建立整體概念。
2. 看 src/autoencoder_tutorial/models.py，理解三種模型的 encoder 和 decoder。
3. 看 src/autoencoder_tutorial/engine.py，理解訓練時資料怎麼進模型、loss 怎麼算、參數怎麼更新。
4. 跑一次 train.py，觀察輸出的 loss curve 與重建圖片。
5. 開啟 notebooks/tutorial.ipynb，把概念與代碼對照起來。
6. 自己修改 latent_dim、learning_rate、noise_std，比較結果變化。

## 安裝方式

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 快速開始

先訓練最基礎的全連接 Autoencoder：

```bash
python train.py --model linear --epochs 5 --latent-dim 32
```

訓練 CNN Autoencoder：

```bash
python train.py --model conv --epochs 5 --latent-dim 32
```

訓練 Denoising Autoencoder：

```bash
python train.py --model denoising --epochs 5 --latent-dim 32 --noise-std 0.35
```

如果你只是想快速確認流程，可先限制資料量：

```bash
python train.py --model conv --epochs 2 --max-train-samples 2048 --max-test-samples 512
```

## 每個模型在學什麼

### 1. Linear Autoencoder

這是最適合入門的版本。

- 輸入影像先被攤平成 784 維向量
- Encoder 把 784 維壓縮成 latent_dim 維
- Decoder 再把 latent vector 還原回 784 維
- 適合先看懂 autoencoder 的資訊流動

限制是它沒有顯式保留影像的空間結構，所以重建結果通常較模糊。

### 2. CNN Autoencoder

這個版本使用卷積層與反卷積層。

- Encoder 逐步縮小特徵圖尺寸，同時增加通道數
- Latent vector 保留比較有意義的影像特徵
- Decoder 再逐步把特徵還原回 28x28 圖像

因為影像的局部結構有被保留下來，所以通常比全連接版本更適合做重建。

### 3. Denoising Autoencoder

這個版本最重要的改變不是模型本體，而是訓練任務。

- 輸入不是原圖，而是加上高斯雜訊後的圖
- 目標仍然是原本的乾淨圖
- 模型被迫學到更穩定、更有代表性的特徵

這也是 autoencoder 常見的延伸方向之一。

## 訓練流程怎麼看

在這個專案裡，訓練主線可以簡化成這幾步：

1. 從 DataLoader 拿到一個 batch 的圖片。
2. 如果是 Denoising Autoencoder，就先替輸入加雜訊。
3. 將輸入送進 model，得到 reconstruction。
4. 用 reconstruction 和乾淨目標圖片計算 MSE loss。
5. 反向傳播，更新模型參數。

你可以直接對照這兩個檔案：

- src/autoencoder_tutorial/models.py
- src/autoencoder_tutorial/engine.py

## 訓練後會產出什麼

每次訓練會在 outputs/<model_name>/ 產出：

- config.json：本次實驗設定
- model.pt：模型權重
- loss_curve.png：訓練與驗證 loss 曲線
- reconstructions.png：原圖與重建圖比較
- latent_space.png：只有當 latent_dim=2 時才會生成

## 如何解讀結果

### loss curve

- 若 train loss 和 val loss 都下降，表示模型正在學習重建任務。
- 若 train loss 降很多但 val loss 沒改善，表示可能開始過擬合。

### reconstruction image

- 若輪廓大致正確但細節變平滑，這很常見。
- 若所有重建看起來都差不多，通常代表 latent_dim 太小，或模型還沒訓練夠久。
- 若 Denoising 模型能把噪聲去掉，表示 latent representation 已經學到較穩定的特徵。

## 推薦你自己做的實驗

1. 把 linear 與 conv 版本各跑一次，比較重建圖差異。
2. 把 latent_dim 改成 2、8、32、64，觀察壓縮能力與重建品質的平衡。
3. 對 denoising 版本調整 noise_std，觀察任務太簡單或太困難時會發生什麼。
4. 用較少資料先快速測試，再用完整資料重新訓練一次。

## Notebook 用途

notebooks/tutorial.ipynb 適合做逐步學習：

- 先看資料
- 再看單次 forward pass
- 再看加噪聲後的輸入長什麼樣子
- 最後跑一個小型訓練並可視化結果

Notebook 的重點是幫你理解，train.py 的重點是幫你完整執行實驗。

## 下一步可以學什麼

如果你把這個專案看懂了，下一步可以考慮：

1. Variational Autoencoder
2. Sparse Autoencoder
3. 更大資料集上的 convolutional autoencoder
4. 用 autoencoder 做 anomaly detection
