# AI Duet：跟觀眾一起即興的 AI 樂團

觀眾在 MIDI 鍵盤上彈一個和弦，五個 AI 樂手和一個鼓手就以那個調開始演奏。按住音時，所有樂器跟著你彈；點一下畫面可以換風格；開始前也可以打字新增風格、自己挑每個位置的樂器。投影畫面的七道光柱跟著每個聲音的音量跳動。

全部在一台筆電上即時生成：RTX 3050 Laptop（4 GB）上每 40 ms 生成一幀，實測每幀中位數 34.5 ms。

## 目前狀態（2026-12-02）

可以現場演出。

| 項目 | 結果 |
|------|------|
| 生成速度 | 每幀中位數 34.5 ms，95% 在 34.7 ms 內（上限 40 ms） |
| 按鍵到聽到樂團 | 約 0.5 秒（估計 460 ms）；觀眾自己的鋼琴聲由 Windows 立刻發出 |
| 跟調 | 貝斯 95–97% 的音落在調內 |
| 對拍 | 各樂器與鼓的時間差在 ±40 ms 內；速度固定 78 BPM |
| 長時間演出 | 12-02 連續 6.4 小時、開樂團 7 次（每次 46–69 分鐘）：播出的聲音和實際時間差不到 1 秒，斷音 0 次、錯誤 0 行，記憶體沒有一直長 |
| 開機 | 約 1 分 45 秒；第一次要編譯模型，約 4 分鐘 |

測試報告都在 `reports/`。11-24、11-26 的長時間測試（共 22 小時）沒有當機或錯誤，但當時聲音經 WSLg 輸出，每次開樂團約 25 分鐘後就卡住，所以那兩次的「0 次斷音」只代表每次的前 25 分鐘；12-02 改由 Windows 端播放後重測，才是完整的結果（見「運作方式」的聲音輸出）。

已知限制：
- 監聽要先累積 10 秒聲音才能判斷，冒出鼓聲或人聲的樂器最多可能響十幾秒才被換掉。
- 打字新增風格只能在開始演奏前。
- GPU 每幀只剩約 5 ms 餘裕：速度固定 78 BPM，不能再加樂手。
- Windows 播放程式沒接上時會退回經 WSLg 播放，這時約 25 分鐘後聲音會卡住；終端機會印出「改經 WSLg 播放」，看到就要在 20 分鐘內重開。
- 筆電長時間跑 GPU 時，供電可能不夠，見「疑難排解」。

## 快速開始

環境裝好後（見「安裝」）：

1. 接上 MIDI 鍵盤和喇叭，把喇叭設成 Windows 的預設輸出。
2. 雙擊 `run_band.bat`，等終端機出現「請彈一個和弦」（約 1 分 45 秒，畫面會顯示 1/4 到 4/4 的載入進度）。
3. 彈一個和弦。開始演奏時終端機應該印出「[聲音] 由 Windows 端播放」。
4. 在視覺視窗按 `Q`（或在終端機按 Enter）結束。

## 怎麼玩

1. 彈一個和弦：根音和大小調決定調性，那一刻就是第一拍，音樂和光柱一起開始。
2. 和弦進行會自己走；彈一個新的和弦，進行就導向那個和弦。
3. 按住幾個音：所有樂器在自己的音域彈你按的音級，808 跟著你最低的音，休息中的樂器也會回來。
4. 點一下畫面（或按 `M`）打開風格選單，選的風格在下一段（4 小節）開頭生效。

畫面上七道光柱由左到右是：鼓、貝斯（memphis 時是 808）、和弦、你（中間）、節奏、鋪底、主旋律。

| 按鍵 | 作用 |
|------|------|
| 點一下畫面 / `M` | 風格選單（● 是現在的風格；選回現在的風格 = 取消待切換） |
| `Enter` | 開始演奏前輸入新風格 |
| `1`–`6` | 依序切換和弦、節奏、貝斯、鼓、鋪底、主旋律的靜音 |
| `S` | 顯示／隱藏光柱下面的樂器名稱 |
| `-` / `=` | 畫面變暗／變亮，每次 10%（20%–150%） |
| `P` | 暫停／繼續：樂團在背後照常跟著拍子走，只是不出聲 |
| `Q` | 結束整個樂團 |
| `F` / `Esc` | 全螢幕／離開全螢幕 |

### 新增風格（只有開始演奏前）

1. 按 `Enter`，打一個風格描述，再按 Enter 送出（Esc 取消）。英文效果最好。
2. 會帶出鼓聲或人聲的字（rap、trap、drums、cinematic、song、vocal、choir…）會自動拿掉。系統挑描述上比較像的 neo soul 或 memphis rap，決定調式和鼓組；描述裡有 rock、punk、grunge、搖滾、龐克這類字時，改用搖滾鼓組。
3. 出現選樂器畫面：五個位置各一個下拉選單，每個樂器旁邊有種類符號（🎹 鍵盤、🎛 合成器、🎸 吉他、🎻 弦樂、🎺 銅管、🎷 木管、🪈 笛、🔔 鐘）。預設是那種風格的第一個樂器（memphis 的貝斯是 808），選項是那種風格的樂器池加上試音通過的樂器，最後一個「🔇 不要」= 這個位置整首都不出聲（按住音時也不會回來；貝斯選不要時也沒有 808）。按「開始」（或 Enter）送出，「用預設」全部改回預設。
4. 約 2 秒準備好，當作起始風格，並記進 `custom_styles.txt`，下次開機選單裡就有。再打一次同樣的風格可以重選樂器。

描述用形容詞（funky、jazzy、rocking、soulful）最好：756 段的實驗裡，用形容詞時 75% 的片段還像原本的樂器，只寫曲風名稱是 65%，寫樂器（funky guitar）只有 48%。寫樂器名稱會讓別的位置也變成那種樂器，例如 crunchy rock guitar 讓 28 段裡的 24 段都變成電吉他。換寫法不會減少鼓聲（756 段裡只有 4 段超過監聽門檻）。有些描述會帶出人聲（lazy sunday reggae 有 68% 的片段），新的寫法最好先試音。詳細數字見 `reports/style-words-2026-11-30.md`。

## 運作方式

```
Windows                                   WSL2 (Ubuntu)
┌──────────────────────┐   MIDI 音符 TCP   ┌───────────────────────────────────────┐
│ MIDI 鍵盤 ──► 橋接    │ ───────────────► │ band_mrt2.py（樂團）                     │
│   （同時發鋼琴聲）     │                  │   band/ 套件：和聲 → MRT2 批次生成（GPU）  │
│                      │   音量/拍子 TCP   │             鼓手 ──► groove_server.py    │
│ vj_tk.py（視覺，內顯） │ ◄─────────────── │                       （GrooVAE，CPU）   │
│   選單、選樂器 ──►     │ ───────────────► │             監聽 ──► band/guard.py       │
│                      │                  │                       （MusicCoCa，CPU）  │
│ 播放程式 ──► 喇叭     │   混音 PCM TCP    │                                       │
│  （WASAPI）           │ ◄─────────────── │   混音（每幀 40 ms）                      │
└──────────────────────┘                  └───────────────────────────────────────┘
```

樂團本體跑在 WSL2，因為 JAX 的 CUDA 版只支援 Linux；Windows 端負責鍵盤、觀眾的鋼琴聲、投影畫面和播放。兩邊用 TCP 連線。

五個 AI 樂手（和弦、節奏、貝斯、鋪底、主旋律）：
- 用 Google 的 Magenta RealTime 2（MRT2）生成音訊。五個樂手的狀態合成一個批次，在 GPU 上一次算 5 幀；一個一個生成時每幀要 139 ms，來不及。
- 每一幀告訴 MRT2 三件事：要彈的音級和音域（跟著和弦或觀眾）、風格提示詞（樂器 + 風格描述 + instrumental）、不要打鼓。
- 每個位置有一個樂器池（例如和弦有 Rhodes、Wurlitzer、管風琴），開始時用池裡的第一個，演出中不會自動換（`AUTO_SWAP = False`；改成 True 會在休息回來時換成池裡的另一種）。每 4 小節，在場的樂器有機率退出、退出的有機率回來。
- 換風格時，最後一小節的提示詞逐拍從舊風格混到新風格。

鼓手：
- MRT2 的鼓點提示每幀只有 1 位元，生成的鼓和節拍格線的吻合度只有 0.05，所以鼓不交給 MRT2。
- 鼓機照規則排節奏（大鼓、第 2、4 拍的小鼓、每 4 小節過門），交給 GrooVAE（Magenta 的真人鼓手模型）補上 hi-hat、力度和微小的前後差，再用鼓組取樣發聲。
- 鼓組每 16 小節輪換；memphis 有跟著大鼓走、自動調到和弦根音的 808 貝斯；rock、punk 這類曲風用搖滾鼓組，過門用真的 tom。
- MRT2 的樂器出聲固定晚約 70 ms，所以鼓也延後 2 幀對齊。

乾淨的聲音（只有鼓手打鼓，沒有人聲）：
- 提示詞：每個都加 instrumental、「不要鼓」的強度設為 8、拿掉 rap、vocal 這類字。
- 即時監聽：另一個低優先權的程式用 MusicCoCa 聽每個 AI 樂器最近 10 秒的聲音，像鼓聲或人聲的機率超過 0.35 就先關掉，至少休息一整段（4 小節），再用同一個樂器回來、重新聽。

聲音輸出：
- 混音每 40 ms 一幀，經 TCP 送到 Windows 端的播放程式，用 WASAPI 直接送到預設喇叭。
- 播放程式每把一幀放進音效卡就回覆一次，樂團最多先送 2 幀，所以生成速度跟著 Windows 音效卡的時鐘，延遲不會越積越多。
- 為什麼不用 WSLg：WSLg 送到 Windows 喇叭的那段播得比 48 kHz 慢約 0.06%，延遲每分鐘多約 36 ms，積到約 1 秒時整個卡住（`tools/audio_probe.py` 不開樂團也能重現）。樂團這端少寫一些取樣追不回來（試過，沒用）。
- 播放程式沒接上或中途斷線時，自動退回經 WSLg 的 PulseAudio 播放，演出不會沒聲音。

## 安裝

需要：
- Windows 11 筆電，有 NVIDIA 顯卡（開發用 RTX 3050 Laptop 4 GB）和內顯（畫視覺用）
- WSL2（Ubuntu）
- MIDI 鍵盤（開發用 AKAI MPK mini 3）

三個 Python 環境：

| 環境 | 放什麼 | 為什麼分開 |
|------|--------|-----------|
| WSL2 `~/ai_duet_gpu_venv` | MRT2（JAX CUDA）、樂團、監聽 | JAX 的 CUDA 版只有 Linux 有；GPU 直接用 Windows 的驅動，不用裝 CUDA toolkit |
| WSL2 `~/groove_venv` | GrooVAE（舊版 TensorFlow） | 和 MRT2 的套件衝突；只用 CPU |
| Windows `venv` | MIDI 橋接、視覺、播放 | WSL 讀不到 USB MIDI，也不開視窗；WSLg 的聲音輸出約 25 分鐘後會卡住 |

### WSL2：樂團

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv python install 3.11
uv venv ~/ai_duet_gpu_venv --python 3.11
source ~/ai_duet_gpu_venv/bin/activate
uv pip install "jax[cuda12]" magenta-rt mido scipy numpy librosa soundfile pasimple
python -c "import jax; print(jax.devices())"   # 應該顯示 CudaDevice(id=0)
```

退回經 WSLg 播放時要用 libpulse，先取得（不用 sudo）：

```bash
mkdir -p ~/pulse_libs/deb && cd ~/pulse_libs/deb
apt-get download libpulse0 libsndfile1 libx11-xcb1 libasyncns0 libflac8 libogg0 libopus0 \
    libvorbis0a libvorbisenc2 libx11-6 libxcb1 libxau6 libxdmcp6 libbsd0 libmd0
for f in *.deb; do dpkg -x "$f" ~/pulse_libs/root; done
```

### WSL2：鼓手（GrooVAE）

```bash
uv venv ~/groove_venv --python 3.10
source ~/groove_venv/bin/activate
uv pip install tensorflow==2.9.1 tensorflow-probability==0.17.0 tensorflow-datasets==4.6.0 tensorflow-metadata==1.9.0 \
    protobuf==3.20.3 note-seq==0.0.3 "numpy<1.24" tf-slim
uv pip install --no-deps magenta==2.1.4   # 直接裝會因 llvmlite 建置失敗
mkdir -p ~/groovae && cd ~/groovae
curl -O https://storage.googleapis.com/magentadata/models/music_vae/checkpoints/groovae_2bar_add_closed_hh.tar
mkdir groovae_2bar_add_closed_hh && tar xf groovae_2bar_add_closed_hh.tar -C groovae_2bar_add_closed_hh
```

### Windows

```powershell
python -m venv venv
.\venv\Scripts\pip install mido python-rtmidi numpy PyOpenGL pyopengltk pillow sounddevice
```

`sounddevice` 是播放程式用的。沒裝的話，樂團會印出提示，聲音改經 WSLg 播放。

`run_band.sh` 會設定這些環境變數：
- `MAGENTA_HOME`：MRT2 模型檔的位置，第一次執行會自動下載到 `%USERPROFILE%\Documents\Magenta`。
- `XLA_PYTHON_CLIENT_PREALLOCATE=false` 和 `XLA_PYTHON_CLIENT_ALLOCATOR=platform`：4 GB 顯卡不預先佔用顯存。
- `LD_LIBRARY_PATH`：指向上面取得的 libpulse。

### 鼓組

鼓聲取樣有授權限制，所以不包含在這個 repo 裡，要自己放進 `samples/`，做法見 [samples/README.md](samples/README.md)。

- 最簡單的做法是每種風格一個資料夾，例如 `samples/neo soul/`，裡面放固定檔名的 `kick.wav`、`snare.wav`、`hihat.wav`、`openhat.wav`、`rim.wav`（memphis 另外放 `808.wav`）。也可以直接放整包音色包，鼓手會照子資料夾名稱自動找出各個角色。
- 每種風格可以用哪些鼓組：`band/settings.py` 的 `STYLES[...]["kits"]`。沒有的資料夾會自動跳過，一個都沒有時鼓會安靜，其他樂器照常演奏。
- 曲風鼓組：`GENRE_KITS`。自訂風格的描述裡有 rock、punk、grunge、garage、metal、emo、hardcore、搖滾、龐克、朋克、金屬時，改用 `samples/Punk Rock Kit/`，樂器用 neo soul 的（不用 808）。要加其他曲風，就再加一條。

## 檔案

| 檔案 | 用途 |
|------|------|
| `run_band.bat` / `run_band.sh` | 啟動：設定 Windows 的 python 用內顯，再在 WSL 裡啟動樂團 |
| `band_mrt2.py` | 入口：WSL 端啟動樂團；Windows 端 `--midi-bridge` 讀鍵盤、`--audio-player` 播放聲音（都由樂團自動啟動） |
| `band/settings.py` | 所有可調設定：BPM、風格、樂器池、可選的樂器、種類符號、曲風鼓組、鋼琴聲音量、過濾的字、監聽門檻、播放緩衝 |
| `band/band.py` | 主流程：等和弦 → 每批 5 幀決定和弦進行、風格、編制、樂器、鼓 → 生成、監聽、混音、播放；新增風格與選樂器 |
| `band/harmony.py` | 判斷觀眾的和弦；每個位置每一幀要彈什麼（MRT2 的 conditioning） |
| `band/mrt2.py` | 把五個位置合成一批在 GPU 上生成；文字轉風格 token（存在硬碟快取）與混合 |
| `band/drummer.py` | 鼓機規則、送 GrooVAE、取樣發聲、鼓組輪換、808 |
| `band/guard.py` | 監聽：另一個低優先權程序用 MusicCoCa 聽 AI 樂器有沒有鼓聲或人聲 |
| `band/mixer.py` | 平移、限制器、算給視覺的音量 |
| `band/links.py` | 對外連線：視覺、觀眾音符、Windows 端的 MIDI 橋接（含鋼琴聲）和播放程式 |
| `groove_server.py` | 鼓手的人味：收鼓機的 2 小節 pattern，用 GrooVAE 回傳演奏（獨立程序、自己的環境） |
| `vj_tk.py` | 視覺與選樂器畫面（Windows 端，tkinter + OpenGL）；`--demo` 可以不接樂團單獨測試 |
| `custom_styles.txt` | 自訂風格：一行一個「風格描述 \| 根據的風格 \| 選的樂器」，開機就準備好、選單裡選得到 |
| `samples/<鼓組>/` | 鼓組取樣，不包含在 repo 裡 |
| `test_mrt2.py` | 共用工具（時間計算、MIDI 接收、模型載入）；也可以單獨跑一個樂手 |
| `tools/audition.py` | 試音：候選樂器在兩種風格各生成 20 秒，量走音、跟拍、鼓聲、人聲、低頻、音量 |
| `tools/explore.py` | 大量試音（整晚跑用）：約 50 種新樂器在每種風格試 2 次 |
| `tools/style_words.py` | 風格描述寫法實驗：同一種曲風用曲風名稱、形容詞、樂器描述各寫一種，量鼓聲、人聲、樂器有沒有走樣 |
| `tools/soak.py` | 長時間測試：假觀眾陪樂團一直演，每 45–75 分鐘重開一次，開始前有時打新風格、隨機選樂器 |
| `tools/audio_probe.py` | 聲音輸出測試：不開樂團，只量聲音送出去的速度（WSLg，或 `--windows` 測 Windows 播放程式） |
| `tools/analyze_rec.py` | 分析錄音：調性、跟拍、有沒有偷打鼓 |
| `run_overnight.bat`、`tools/overnight.sh`、`tools/power_guard.ps1` | 整晚跑 explore → soak；拔電或掉電時自動停止 |

## 怎麼改

- 設定都在 `band/settings.py`，每一項都有註解：`BPM`、`STYLES`、`INSTRUMENTS`（樂器池和音量）、`CHOICES`（新增風格時多出來可以選的樂器）、`INSTRUMENT_TYPES`、`GENRE_KITS`、`PIANO_VOLUME` / `PIANO_VELOCITY`、`GAINS` / `PAN`、`DROP_P` / `REJOIN_P`、`AUTO_SWAP`（演出中要不要自動換樂器，預設不換）、`NEXT_CHORD`、`SAMPLES`、`DRUM_LAG`、`DRUM_WORDS` / `VOICE_WORDS`、`LEAK_LIMIT`、`AUDIO_AHEAD` / `WIN_AUDIO_LATENCY`。
- 鼓的規則：`band/drummer.py` 的 `Drummer.pattern`。換風格時一定換鼓組；同一風格每 16 小節（`KIT_SEGMENTS`）也會換一次。
- 各位置怎麼跟和弦：`band/harmony.py` 的 `agent_conditioning`。
- 加一種樂器：先用 `tools/audition.py` 或 `tools/explore.py` 試音；只收兩種風格都沒走音、鼓聲和人聲都在 0.3 以下、低頻不高（貝斯位置除外）的樂器。加進 `INSTRUMENTS` 或 `CHOICES`，第三個數字填量到的音量，再在 `INSTRUMENT_TYPES` 加上它的種類。
- 加一個位置：GPU 已經用到每幀約 34–36 ms／40 ms，再加會斷音；要更多種聲音，請用樂器池。
- 風格描述裡寫「rap」會讓 MRT2 的樂器偷偷帶鼓，所以 memphis 的風格描述只寫 dark and moody。

## 測試

- 長時間測試：睡前插著電雙擊 `run_overnight.bat`（可以加結束時間，例如 `run_overnight.bat 06:30`），早上看 `reports/explore-日期.md` 和 `reports/soak-日期.md`。跑的時候不能開樂團。
- 看長時間測試時不能只看斷音次數：聲音卡住時佇列一直是滿的，斷音次數算不到。`reports/soak-日期.md` 的「聲音有沒有卡住」列出每次開樂團實際過了幾分鐘、播了幾分鐘的聲音（已扣掉暫停），差超過幾秒就是卡住過。
- 聲音輸出：`python tools/audio_probe.py 分鐘數 輸出.csv [每幾分鐘重開串流]` 測 WSLg，加 `--windows` 測 Windows 播放程式；每 10 秒記一次寫進去的聲音長度（環境變數同 `run_band.sh`）。
- 不接視覺、把各樂器分軌錄下來：`python band_mrt2.py --no-visual --record /tmp/rec.wav`（12 聲道，順序同 `AGENTS`，最後加鼓；要寫在 WSL 本機硬碟），再用 `python tools/analyze_rec.py /tmp/rec.wav C major 25.6` 分析。
- 強制經 WSLg 播放：`python band_mrt2.py --wslg-audio`。
- 沒有鍵盤時：用 TCP 送 `"1 60\n"`（按下）、`"0 60\n"`（放開）到 127.0.0.1:47600；視覺的指令送到 47601：`g <風格>`、`t <描述>`、`s <JSON>`（選好的樂器）、`m1`–`m6`、`p`、`q`。
- 單獨測一個樂手：在 WSL 裡用 `run_band.sh` 相同的環境變數執行 `python test_mrt2.py`；單獨測視覺：`venv\Scripts\python vj_tk.py --demo`。

## 疑難排解

| 狀況 | 原因與處理 |
|------|-----------|
| 終端機印出「改經 WSLg 播放」 | Windows 播放程式沒接上（多半是沒裝 `sounddevice`）。這場約 25 分鐘後聲音會卡住，20 分鐘內要重開 |
| 沒有聲音、印出「沒有聲音輸出」 | WSLg 的音效伺服器沒回應：在 Windows 命令列執行 `wsl --shutdown`，再重開 `run_band.bat` |
| 換了耳機或喇叭沒聲音 | 播放程式用的是開始演奏那一刻 Windows 的預設喇叭；換好再開樂團 |
| 大量斷音，或出現「正在用 RTX 3050 畫圖」 | 視覺必須用內顯。`run_band.bat` 會把 `venv` 的 python 設成「省電」GPU；沒生效就到 Windows 圖形設定手動改 |
| 筆電直接斷電 | GPU 全速時供電不足。用原廠 180 W 變壓器、電池先充飽；在「高效能」計畫裡把 AC 下的處理器最大狀態設為 99%（關掉 Turbo） |
| 斷電或睡眠後 GPU 卡在 210 MHz、CUDA 記憶體不足、Windows 連不到 WSL 的 port | 執行 `wsl --shutdown` 再重開 |
| 「已經有一個樂團在執行」 | 先結束舊的（視覺視窗按 `Q` 或終端機按 Enter） |
| JAX 或模型升級後啟動變慢或出錯 | 刪掉 WSL 的 `~/.cache/jax`（編譯結果）和 `~/.cache/ai_duet/style`（風格 token）。改了樂器或提示詞後，第一次開機會多花約 1 分鐘算風格 |

## 使用的模型

- [Magenta RealTime 2](https://github.com/magenta/magenta-realtime)（Google）：即時音訊生成；MusicCoCa 文字／聲音 embedding
- [GrooVAE](https://magenta.tensorflow.org/groovae)（Magenta）：鼓的力度與微小時間差
