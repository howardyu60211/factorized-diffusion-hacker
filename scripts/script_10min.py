# 10-minute recorded version: slide order + narration (written into each slide's <aside> speaker notes
# and into docs/講稿_10min.md). 【按】 = advance one click (reveal the next fragment).
#   python3 scripts/script_10min.py
import json, re, os

ROOT = os.path.join(os.path.dirname(__file__), "..")
DECK = os.path.join(ROOT, "slides/project")
CPM = 270  # spoken characters per minute (Mandarin, steady recording pace)

SECTIONS = [
    ("一、論文", [
        ("cover", "大家好，我們這組報告的是 ECCV 2024 的 Factorized Diffusion，來自密西根大學 Andrew Owens 的實驗室。我們扮演 hacker：從零實作，再拿它做自己的題目。"),
        ("hook", "先看左邊這張圖。近看是什麼？【按】石拱門後的一棟白色房子。現在把它縮小，就像離螢幕遠一點：【按】是一顆骷髏頭。【按】這不是兩張圖疊起來，而是 diffusion model 一次 sampling 生成的。這張是我們自己做的，後面會講怎麼做。"),
        ("key-idea", "方法的核心只有一個式子。接下來用「老虎配盆栽」當範例。這組 prompt 是我們自己選的，左下角是我們用論文方法跑出的結果，不是論文的圖。每一步 denoising，同一張 noisy image 用兩個 prompt 各估一次噪聲。老虎那份取低頻、盆栽那份取高頻，加起來當成新的噪聲估計，再做一般的 DDPM 或 DDIM update。為什麼遠看是老虎？因為距離一遠，人眼只剩低頻；近看時注意的是邊緣和紋理，也就是高頻。不用訓練、不用額外網路，是 zero-shot 的方法。"),
        ("why-linear", "為什麼可以？DDIM 的 update 是 x_t 和 ε 的線性組合，只要分解也是線性的，低頻分量就只被低頻那份噪聲更新，也就只受老虎控制。右下角是伏筆：我們的單元測試發現高斯模糊不是投影，這一步其實只是近似。"),
        ("decomps", "換一個分解，就是一種新錯覺。右邊是論文 Fig. 1 的原圖：近看是一叢盆栽，【按】縮小之後是瑪麗蓮夢露，這就是高低頻分解的 hybrid image。灰階與色彩是 color hybrid，動態模糊是 motion hybrid。最後兩列說明 MultiDiffusion 和 CFG 也都是這個框架的特例。"),
        ("inverse", "論文還有一個延伸：固定其中一個分量。每一步把低頻換成參考圖加上同等噪聲後的低頻，其他分量照常生成，就能把一張照片藏進生成的圖裡。我們自己的題目都建立在這一步上。"),
    ]),
    ("二、環境", [
        ("hacker-setup", "接著是環境。硬體只有一台 8 GB 的 RTX 4060 筆電。我們只借 diffusers 的 UNet 和 scheduler，取樣迴圈、CFG、分解和 inverse projection 全部自己寫，並先寫了 35 個單元測試，檢查每個分解都完整而且線性。"),
        ("code-diff", "這是官方 DeepFloyd IF 取樣迴圈和我們版本的 diff。論文的核心就是中間這一行：每個 prompt 的噪聲取自己的分量再加總。另外，IF 的 UNet 還會輸出 variance，它不是噪聲，不能拿去分解，所以我們取平均；最後四行是 inverse problem 的投影。"),
    ]),
    ("三、試跑論文的實驗", [
        ("if-repro", "先在論文用的 DeepFloyd IF 上重現：老虎配盆栽、貓頭鷹配松樹林都做得出來。筆電上一張約 13.6 秒，VRAM 峰值 2.4 GiB，關鍵是 T5 只在 CPU 上跑一次。19 組實驗一個指令就能重現。"),
        ("if-more", "同一個 sampler 換分解，就是其他錯覺：彩色是兔子、灰階是火山；色盲 hybrid 是我們新增的，一般人看到紅狐狸，紅綠色盲只看到山；motion hybrid 靜止是壺、模糊後是馬頭，這組馬藏得不太好。"),
        ("sigma-sweep", "最重要的參數是高斯的 σ。σ 越小，老虎分到的頻帶越寬，σ=1 時連近看都是老虎；σ 越大，老虎只剩色塊。1.5 到 2 最平衡，而且每組 prompt 的最佳值都不同，要掃。"),
        ("hide-check", "但仔細看，遠看都對，大部分卻沒有真正藏好。第一種是近景贏：老虎只活在牆的顏色裡。第二種是遠景贏：σ 調到 1，老虎的眼睛鼻子近看就看得到，直接破梗。原因是兩個文字 prompt 在拉扯，低頻只剩約 8×8 的色塊，約束太弱。唯一藏好的是右邊這張，也就是我們的題目。"),
    ]),
    ("四、我們自己的 prompt", [
        ("own-task-rick", "這是一座夕陽下的雪山。把它縮小，像退後幾步再看：【按】是 Rick Astley，你被 Rick Roll 了。【按】右邊是原照片模糊後的樣子，輪廓幾乎一樣。【按】山頂的夕照是頭髮，暗色岩壁是西裝，中間的雪溝是白襯衫。"),
        ("own-task-rick-how", "做法是論文的 inverse problem。但第一版鎖住整個低頻，近看就像把照片印在樹上。所以我們改成分區鎖定：頭部鎖彩色，因為橘髮是認人的關鍵；身體只鎖亮度；背景只鎖很粗的亮度，讓模型自己畫天空。三項都是線性的，仍在論文框架內。最後再挑一個低頻本來就像他的 prompt，也就是山。"),
        ("skull-house", "回到開場那棟石屋。【按】縮小看是一顆骷髏。【按】這次的參考圖不是照片，是模型自己先畫的骷髏。【按】兩扇窗是眼窩，門是鼻孔，台階是牙齒。"),
        ("skull-how", "沒有照片，就先生成一張，而且讓它長得像 Rick 那張照片：主體置中、單色背景。Rick 能成功，是因為人在畫面中間、背景很單純；背景只鎖很粗的亮度，模型才有空間把它畫成天空或地面。接著自動做輪廓遮罩，只鎖輪廓內的亮度，再挑形狀吻合的近景 prompt。下面是同一組設定的 8 個 seed，8 張都是石屋，也都是骷髏。"),
        ("two-stage", "同一套做法換主體。這是峽谷裡的瀑布，【按】縮小之後是大象，兩側崖壁是耳朵、瀑布是象鼻；雪山峽谷，【按】縮小是白頭海鵰；雪地裡的枯樹，【按】縮小是鹿頭，樹枝就是鹿角。【按】共同點是主體本身是自然色，輪廓又剛好對得上一個大地景。"),
        ("tiger-color", "老虎是我們卡最久的。山上的寺廟，【按】縮小是坐著的老虎；蒸汽火車，【按】縮小是趴著的老虎。【按】關鍵在右邊：同一個 prompt 只鎖亮度，遠看只是一座橘色的山。【按】老虎的條紋模糊後就消失了，能認出牠的只剩橘白黑的配色，所以要鎖彩色。"),
        ("own-task", "最後一個題目是把文字藏進照片。一片森林，【按】縮小是 NYCU；一片珊瑚礁，【按】縮小是「影像生成」。【按】低頻固定成我們畫的文字圖，高頻只給一個 prompt，樹幹和珊瑚長在哪裡由模型決定。"),
    ]),
    ("五、問題與改進", [
        ("gen-problems", "這頁是我們生成時踩過的坑：照片被印上去、臉直接貼上去、近看也是貓頭鷹，都靠調整「鎖什麼」解決；老虎認不出來，改鎖彩色後解決。最常見的失敗是第五個：近景填不滿輪廓，剩下的被畫成天上的雲。熊貓黑白太分明，近看就露餡，目前還沒解決。"),
        ("problems", "其他問題簡單帶過，細節在附錄。論文說只能用 pixel model，我們把 x̂₀ 解碼回像素再組合，讓 Stable Diffusion 也做得到，代價是慢 3.5 倍。高斯濾波有最多 25% 的串擾，換成理想濾波後歸零，但結果差不多。另外很吃 seed，三層 hybrid 的中間層也還出不來。最後一列是論文沒寫的實作細節：IF 會多輸出 variance，CFG 要每個 prompt 先各自做完再分解，這些都是我們自己試出來的。"),
        ("takeaways", "總結三件事。一，只要換掉噪聲的組合方式，就能分別控制影像的分量，核心只有一行 code。二，要真的藏住，低頻要固定、只鎖必要的部分、近景形狀要吻合；沒有照片，就先讓模型生成一張。三，透過 VAE 組合，latent model 也做得到。"),
        ("qa", "最後留兩個問題：理想濾波沒有串擾，為什麼品質沒變好？flow matching 的 update 也是線性的，能不能直接分解 velocity？程式碼和實驗指令都在 repo 裡。謝謝觀看。"),
    ]),
]

MOVED_TO_APPENDIX = ["prior-fail", "paper-results", "limits", "pitfalls-env", "more-decomps",
                     "classic-vs-ours", "two-stage-how", "own-task-process"]


def chars(t):
    return len(re.sub(r"\s|【按】", "", t))


def main():
    d = json.load(open(f"{DECK}/deck.json"))
    main_order = [sid for _, ss in SECTIONS for sid, _ in ss]
    rest = [s for s in d["order"] if s not in main_order and s not in MOVED_TO_APPENDIX and s != "appendix"]
    d["order"] = main_order + ["appendix"] + MOVED_TO_APPENDIX + rest
    json.dump(d, open(f"{DECK}/deck.json", "w"), ensure_ascii=False, separators=(",", ":"))

    for _, ss in SECTIONS:
        for sid, text in ss:
            p = f"{DECK}/slides/{sid}.html"
            h = open(p).read()
            h, n = re.subn(r"<aside>.*?</aside>", lambda m: f"<aside>{text}</aside>", h, flags=re.S)
            assert n == 1, sid
            open(p, "w").write(h)

    lines = ["# Factorized Diffusion：十分鐘錄影講稿", "",
             f"共 {len(main_order)} 張投影片。時間以每分鐘約 {CPM} 字估算；【按】＝按一下，揭曉下一個元素。",
             "附錄投影片影片裡不播。", ""]
    total, t0 = 0, 0.0
    for name, ss in SECTIONS:
        sec = sum(chars(t) for _, t in ss)
        lines += [f"## {name}（約 {sec / CPM * 60:.0f} 秒）", ""]
        for sid, text in ss:
            n = chars(text)
            sec_t = n / CPM * 60
            h = open(f"{DECK}/slides/{sid}.html").read()
            title = re.sub(r"<[^>]+>", "", re.search(r"<h[12][^>]*>(.*?)</h[12]>", h, re.S).group(1)).strip()
            m, s = divmod(int(t0), 60)
            lines += [f"**{main_order.index(sid) + 1}. {title}**　`{m}:{s:02d}`　約 {sec_t:.0f} 秒", "", text, ""]
            t0 += sec_t
            total += n
    m, s = divmod(int(t0), 60)
    lines += ["---", "", f"總字數約 {total} 字，估計 {m} 分 {s:02d} 秒；加上 23 次換頁、約 20 次【按】和看圖的停頓，實際約 9–10 分鐘。", ""]
    os.makedirs(f"{ROOT}/docs", exist_ok=True)
    open(f"{ROOT}/docs/講稿_10min.md", "w").write("\n".join(lines))
    print(f"{len(main_order)} slides, {total} chars, ~{m}:{s:02d}")


if __name__ == "__main__":
    main()
