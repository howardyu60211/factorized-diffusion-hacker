# 踩坑紀錄 (Pitfalls)

Hardware: ASUS laptop, RTX 4060 Laptop **8 GB**, Ryzen 9 8945HS, 30 GB RAM, Arch Linux (rolling).
課程建議 ≥ 12 GB VRAM —— 我們只有 8 GB，以下大多是為了塞進 8 GB。

## 環境

| # | 症狀 | 原因 | 解法 |
|---|---|---|---|
| 1 | `nvidia-smi` → `Failed to initialize NVML: Driver/library version mismatch` | `pacman -Syu` 把 user-space driver 升到 620.85，但 kernel 還載著 620.73 的 module（沒重開機） | CUDA 計算其實**還能用**（libcuda 相容），只有 NVML 壞掉 → 改用 `torch.cuda.max_memory_allocated()` 量 VRAM；真正修法是重開機 |
| 2 | `pip install torch` 找不到 wheel | Arch 的系統 Python 是 3.14 | `uv venv --python 3.11`，torch 2.5.1+cu121（uv cache 裡剛好有，省 2.5 GB 下載） |
| 3 | `401 / GatedRepoError` | DeepFloyd IF 是 gated model | 在 HF 頁面按同意授權（IF-I 與 IF-II 各一次）+ `hf auth login` |
| 4 | 整個 repo 約 40 GB | repo 同時放 `.bin`、`.safetensors`、fp32/fp16、8-bit T5、safety checker | `snapshot_download(allow_patterns=[... "*.fp16*.safetensors"])` 只抓 ~11 GB |
| 5 | T5-XXL（4.7B 參數）+ 兩個 UNet 塞不進 8 GB | T5 fp16 就要 9.5 GB | T5 放 **CPU、bf16** 只跑一次，embedding 存 `outputs/cache/embeds/*.pt`；GPU 上只留兩個 UNet |

## 實作

| # | 坑 | 說明 |
|---|---|---|
| 6 | IF 的 UNet 輸出 **6 個 channel** | 前 3 = ε，後 3 = learned variance（`variance_type="learned_range"`）。variance 不是 noise estimate，不能拿去做頻率分解 → 我們對各 prompt 取平均 |
| 7 | CFG 要「每個 prompt 各自做」再分解 | ε_i = ε_∅ + s(ε_{y_i} − ε_∅)，然後才 Σ f_i(ε_i)。所有 prompt 看到同一個 x_t，所以 ε_∅ 可以共用：**N+1 次 UNet 而不是 2N 次** |
| 8 | Stage II 的 σ 要 ×4 | 論文 σ 定義在 64×64，256×256 時乘 4；motion kernel 我們在 64px 用 k=7、256px 用 k=29 |
| 9 | Stage II 的 UNet 輸入是 6 channel | `cat([x_t, noised_upsampled_stage1])`，且 `class_labels = noise_level` |
| 10 | Gaussian kernel 被截斷 | 論文固定 33 taps。256px σ=8 時 = ±2σ 還好；但我們在 SD 的 512px 用 σ=16 時 33 taps 只剩 ±1σ ≈ box filter → 改 6σ taps |
| 11 | 線性假設其實不完全成立 | IF 的 scheduler 開了 **dynamic thresholding**（對 x̂₀ 做 clip，非線性）；DDPM 還會加噪音（論文 App. H 有處理） |
| 12 | **Eq. (13) 的串擾**（我們的單元測試抓到的） | 「第 i 個分量只受第 i 個 prompt 控制」需要 f_i∘f_j = δ_ij f_i（互補投影）。灰階/彩色、空間遮罩是投影；**Gaussian 低通不是**（G∘G ≠ G）→ f_low(ε̃) = G ε_low + G(I−G)(ε_high − ε_low)，過渡頻帶最多 25% 串擾。對照組：`hybrid_fft`（理想 FFT 遮罩 = 投影，零串擾但有 ringing） |

## Stable Diffusion（latent model）

| # | 坑 | 說明 |
|---|---|---|
| 13 | latent 空間的 channel mean 沒有意義 | 直接在 4-channel latent 做 color hybrid → 灰階版完全看不到灰階 prompt |
| 14 | latent 頻率 ≠ 影像頻率 | latent 做 Gaussian 可以勉強出 hybrid，但有格紋、過飽和（論文 Fig. 11 同樣觀察） |
| 15 | 我們的解法：在 **x̂₀ 上透過 VAE 組合** | 對 pixel model 來說組合 ε 和組合 x̂₀ 完全等價（兩者對 ε 是 affine）。所以每步把各 prompt 的 x̂₀ decode 到像素、做分解組合、再 encode 回 latent。代價：每步 N 次 decode + 1 次 encode（5.4 s → 18.9 s / 張） |

## 實驗與選 prompt

| # | 坑 | 說明 |
|---|---|---|
| 16 | 黑底白字的 ref 太強，整張只剩字 | inverse problem 會把 ref 的低頻整段塞進去，對比越高越搶眼 → 用和 prompt 場景同色系、中等對比的 ref（`make_text_ref.py --fg --bg`） |
| 17 | 比較不同 σ 時，「遠看」要用同一個模糊 | `views_for` 用各 run 自己的 σ 來模糊，σ 不同的圖「遠看」的距離其實不一樣，不能直接比 → 消融圖固定用 σ = 16 px 的觀看模糊 |
| 18 | 貓頭鷹 + 松樹林在 SD 上 4 / 4 失敗 | 一開始以為是 prompt 選錯（樹幹自帶強低頻）；但同一組 prompt 在 DeepFloyd IF 上 2 / 4 成功 → 是 SD + VAE 路線的弱點。推測（未驗證）：每步 decode→encode 把微弱的低頻訊號洗回 VAE 熟悉的「森林」 |
| 19 | 三層 hybrid 的中頻幾乎出不來 | σ1 = 1、σ2 = 1.6（64 px 單位）時中頻帶太窄，兩側 prompt 都比它強；四個 seed 都看不到瀑布 |
| 20 | 經典 hybrid baseline 要用同一個濾波器 | 為了公平，`classic_hybrid.py` 和我們的 sampler 共用 `LowHigh(σ=16, 6σ taps)`；差別只剩「兩張圖是否一起生成」 |

## DeepFloyd IF（拿到授權之後）

| # | 坑 | 說明 |
|---|---|---|
| 21 | 授權按了還是 403 `not in the authorized list` | 授權生效要一點時間 / 要確認按同意的帳號就是登入的帳號；另外 fine-grained token 只勾特定 repo 時讀不到 gated repo，用 Read token 最簡單 |
| 22 | 藏字在 IF 上 σ = 2 整張只剩字 | 64 px 下 σ = 2 鎖住的低頻太多，模型只在字裡長森林、背景一片平；σ = 3–4 才長滿整張。SD（512 px + VAE）σ = 2 就可以 |
| 23 | Stage II 的分解幾乎沒作用 | stage II 換成只用高頻 prompt，結果平均只差 0.3 / 255（PSNR 54 dB）。先懷疑 bug，對照實驗：換成不相干 prompt 差 6.5 / 255 → stage II 有看文字，只是低頻已由 stage I 決定 |
| 24 | zsh 的 `for x in "a b c"; set -- $x` 不會切字 | 匯出圖的迴圈要用 `bash -c` 跑 |

