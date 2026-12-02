"""主流程：載入模型 → 等觀眾彈和弦 → 生成執行緒（和弦進行、風格、編制、樂器、鼓）＋ 播放執行緒 → 結束統計。"""
import collections
import json
import os
import queue
import random
import re
import socket
import subprocess
import sys
import threading
import time

import numpy as np
import soundfile as sf

import test_mrt2 as tm
from band.drummer import Drummer
from band.guard import Guard
from band.harmony import agent_conditioning, detect_chord
from band.links import AudioLink, Human, VisualLink, start_windows
from band.mixer import levels, limit, pan_gains
from band.mrt2 import BatchedMRT2, StyleBank
from band.settings import (AGENTS, AUDIO_AHEAD, AUTO_SWAP, BLENDS, BPM, CHOICES, CHORD_SETTLE, DROP_P, DRUM_WORDS, FRAMES_PER_CALL, GAINS, GENRE_KITS, GROOVE_PYTHON,
                           INSTRUMENT_TYPES, INSTRUMENTS, LEAK_LIMIT, LEVEL, MASTER, NEXT_CHORD, PAN, PHRASE_BARS, QUEUE_FRAMES, REJOIN_P, ROOT, STYLES,
                           TEMPERATURE, VISUAL_TCP, VOICE_WORDS, WIN_AUDIO_LATENCY)

CUSTOM_STYLES = os.path.join(ROOT, "custom_styles.txt")  # 自訂風格清單：一行一個「風格描述 | 根據的風格 | 選的樂器」
SLOT_NAMES = {"keys": "和弦", "rhythm": "節奏", "bass": "貝斯", "pad": "鋪底", "lead": "主旋律"}
NONE = "不要"  # 選樂器畫面的選項：這個位置整首都不出聲


def pool(slot: str, style: str) -> list:
    """這個位置在這種風格可以用的樂器 [(名稱, 提示詞, 音量)]。觀眾新增風格時選了樂器，就只用那一個；
    沒選的（原本的風格、custom_styles.txt 裡沒寫樂器的）用它所根據的風格的樂器池。"""
    picked = STYLES[style].get("picks", {}).get(slot)
    return [picked] if picked else INSTRUMENTS[slot][STYLES[style].get("base", style)]


def choices(slot: str, base: str) -> list:
    """新增風格時這個位置可以選的樂器：根據的風格的樂器池＋整晚試音通過的（settings.py 的 CHOICES）。"""
    return INSTRUMENTS[slot][base] + CHOICES[slot][base]


def read_picks(field: str, base: str) -> dict:
    """custom_styles.txt 第三欄「keys=鋼琴; lead=小號」→ {位置: 樂器名稱}；不認得的位置或樂器略過。"""
    picks = {}
    for item in field.split(";"):
        slot, _, name = (x.strip() for x in item.partition("="))
        if slot in CHOICES and (any(i[0] == name for i in choices(slot, base)) or (slot == "bass" and name == "808") or name == NONE):
            picks[slot] = name
        elif item.strip():
            print(f"⚠ custom_styles.txt：不認得「{item.strip()}」，略過", flush=True)
    return picks


def prompt(slot: str, style: str, inst: tuple) -> str:
    """送給 MRT2 的提示詞 = 樂器 + 風格描述 + instrumental（實測讓人聲少很多；沒有 instrumental 時爵士風格的吉他、弦樂常像有人在唱）。"""
    return f"{inst[1]}, {STYLES[style].get('prompt', style)}, instrumental"


def clean_style(text: str) -> tuple:
    """觀眾打的風格 → (拿掉會帶出鼓聲或人聲的字之後的文字, 拿掉的字)。"""
    removed = []
    for w in sorted(DRUM_WORDS + VOICE_WORDS, key=len, reverse=True):
        pattern = rf"(?<![\w-]){re.escape(w)}(?![\w-])"
        if re.search(pattern, text, flags=re.I):
            removed.append(w)
            text = re.sub(pattern, " ", text, flags=re.I)
    text = re.sub(r"\s*,[\s,]*", ", ", re.sub(r"\s+", " ", text)).strip(" ,")
    text = re.sub(r"(\s+(with|and|of|plus|featuring))+$", "", text, flags=re.I)  # 拿掉字之後尾巴剩下的連接詞
    return text, removed


def genre(text: str) -> "dict | None":
    """觀眾打的風格符合 settings.py 的 GENRE_KITS 哪一條（例如 rock、punk → 搖滾鼓組）；都不符合就回傳 None。"""
    low = text.lower()
    return next((g for g in GENRE_KITS if any(re.search(rf"(?<![a-z]){re.escape(w)}(?![a-z])", low) for w in g["words"])), None)


def main() -> None:
    import jax
    import pasimple  # 經 WSLg 播放到 Windows 喇叭

    jax.config.update("jax_compilation_cache_dir", os.path.expanduser("~/.cache/jax"))  # 編譯結果存起來，第二次啟動快很多
    try:  # 已經有一個樂團在跑時，連接埠都被占用，新的會收不到鍵盤和視覺的指令
        socket.create_connection(VISUAL_TCP, timeout=0.5).close()
        print("⚠ 已經有一個樂團在執行（連接埠被占用）；請先結束它（視覺視窗按 Q 或終端機按 Enter）", flush=True)
        return
    except OSError:
        pass

    # ---- 啟動其他程式、載入模型 ----
    styles = list(STYLES)  # 選單裡的風格；自訂風格（custom_styles.txt、觀眾打的）會加在後面
    pan = {a: pan_gains(PAN[a]) for a in GAINS}
    stop, paused = threading.Event(), threading.Event()
    link = VisualLink(stop)
    visual = None if "--no-visual" in sys.argv else start_windows("vj_tk.py")  # 視覺先開，載入模型時就看得到
    audio_link = AudioLink(stop, link.send)
    win_audio = None if "--wslg-audio" in sys.argv else start_windows("band_mrt2.py", "--audio-player")  # 聲音由 Windows 播放

    def progress(step: str) -> None:  # 載入進度：終端機和視覺畫面都顯示
        print(step, flush=True)
        link.send(f"t|樂團準備中…|{step}|600")

    def wslg_ok() -> bool:
        try:
            pasimple.PaSimple(pasimple.PA_STREAM_PLAYBACK, pasimple.PA_SAMPLE_FLOAT32LE, 2, 48000, app_name="ai_duet_check").close()
            return True
        except Exception:
            return False

    # 只能經 WSLg 播放時，先確認聲音送得出去；WSLg 的音效伺服器有時會不見，不先檢查的話會整場沒聲音卻沒有任何提示
    if not win_audio and not wslg_ok():
        print("⚠ 沒有聲音輸出：WSL 的音效伺服器（WSLg）沒有回應。請關掉這個視窗，"
              "在 Windows 命令列執行 wsl --shutdown，再重開 run_band.bat", flush=True)
        for _ in range(150):  # 等視覺連上（最多 15 秒）再顯示
            if link.clients:
                break
            time.sleep(0.1)
        link.send("t|沒有聲音輸出|WSL 的音效伺服器沒有回應：請執行 wsl --shutdown 後重開 run_band.bat|600")
        time.sleep(15)
        stop.set()
        if visual:
            visual.terminate()
        return

    groove_python, groove = os.path.expanduser(GROOVE_PYTHON), None
    if os.path.exists(groove_python):  # TensorFlow 的大量警告寫進紀錄檔，終端機只留「就緒」那一行
        log = os.path.expanduser("~/.cache/ai_duet/groove.log")
        os.makedirs(os.path.dirname(log), exist_ok=True)
        groove = subprocess.Popen([groove_python, "-W", "ignore", os.path.join(ROOT, "groove_server.py")],
                                  stdin=subprocess.DEVNULL, stderr=open(log, "w"))
    else:
        print(f"[鼓手] 找不到 {GROOVE_PYTHON}，鼓只用鼓機的 pattern", flush=True)
    guard = Guard(ROOT)  # 監聽樂器有沒有冒出鼓聲或人聲（另一個行程，在背景載入）
    ready = {}  # 鼓手（載入所有鼓組約 9 秒）在背景準備，和載入模型同時進行
    loader = threading.Thread(target=lambda: ready.update(drummer=Drummer(int(time.time()))))
    loader.start()
    progress("1/4 載入 MRT2 模型")
    mrt = tm.MagentaRT2Jax(size="mrt2_small", temperature=TEMPERATURE)
    band = BatchedMRT2(mrt, len(AGENTS))
    bank = StyleBank(mrt)
    encoder = threading.Thread(target=bank.load_encoder)  # 文字模型在背景載入（約 18 秒），和下面的準備、編譯同時進行
    encoder.start()
    progress("2/4 準備每種風格的樂器（第一次約 30 秒，之後很快）")
    for st in STYLES:  # 每種風格每個樂器的風格 token 先準備好（之後從硬碟讀）
        for a in AGENTS:
            for inst in pool(a, st):
                bank.warm(prompt(a, st, inst))

    # 先編譯，人類開始彈時就不用等。要算兩次：第二次的狀態來自第一次的輸出，型別略有不同，JAX 會再編譯一次（約 5 秒）
    progress("3/4 編譯（第一次約 4 分鐘，之後約 1 分鐘）")
    tok0 = {a: bank.get(prompt(a, styles[0], pool(a, styles[0])[0])) for a in AGENTS}
    rows = [band.frame_row([agent_conditioning(a, f, 0, "major", tok0, (set(), set())) for a in AGENTS])
            for f in range(FRAMES_PER_CALL)]
    _, state = band.generate(rows, band.new_state(0))
    band.generate(rows, state)
    progress("4/4 鼓手與自訂風格")
    loader.join()
    encoder.join()
    drummer = ready["drummer"]
    drummer.prepare(0)  # 第一段先排好，開始時不用等

    human = Human(link)
    audio_q: "queue.Queue[tuple]" = queue.Queue(maxsize=QUEUE_FRAMES)  # (混音, 給視覺的那一幀資料)
    dropouts, gen_ms = [0], []
    muted = set()  # 觀眾手動靜音的樂器（m1–m6 = GAINS 的順序）
    new_styles: "queue.Queue[str]" = queue.Queue()  # 打字新增、已經準備好的風格
    playing = threading.Event()  # 樂器開始演奏了：之後不能再打字新增風格，只能從選單選現有的

    def pick_base(text: str) -> str:
        """觀眾打的風格（還沒拿掉鼓的字，trap、drill 這類字正好說明該用哪種鼓）文字上最像哪種原本的風格；
        自訂風格用那種風格的鼓組、調式和樂器，鼓才會符合曲風。"""
        if genre(text):
            return genre(text)["base"]
        roots = [s for s in STYLES if "base" not in STYLES[s]]
        return max(roots, key=lambda b: bank.similarity(text, b) + STYLES[b].get("lean", 0.0))

    def make_style(cleaned: str, base: str, picks: "dict | None" = None) -> str:
        """新增（或重選樂器）一個自訂風格：風格描述 = cleaned，沿用 base 風格的鼓和調式；picks = {位置: 樂器名稱}
        是觀眾選的樂器（沒選的位置用 base 的樂器池；貝斯選 808 = 用鼓手的 808），把每個樂器的 token 準備好。回傳風格名稱。"""
        name = cleaned[:40]
        if name in STYLES and picks is None:
            return name
        st = {**STYLES[base], "prompt": cleaned, "base": base, "picks": {}, "silent": set()}
        st.pop("lean", None)
        if genre(cleaned):  # rock、punk 這類曲風用自己的鼓組
            st["kits"] = genre(cleaned)["kits"]
        for slot, pick in (picks or {}).items():
            if pick == NONE:  # 不要這個位置：照樣用樂器池的第一個生成（模型要五個位置），只是不出聲
                st["silent"].add(slot)
                st["picks"][slot] = INSTRUMENTS[slot][base][0]
                if slot == "bass":
                    st["bass808"] = False
                continue
            if slot == "bass" and pick == "808":
                continue
            st["picks"][slot] = next(i for i in choices(slot, base) if i[0] == pick)
            if slot == "bass":
                st["bass808"] = False  # 選了別的貝斯就不用 808
        STYLES[name] = st
        for a in AGENTS:
            for inst in pool(a, name):
                bank.warm(prompt(a, name, inst))
        if name not in styles:
            styles.append(name)
            link.send("y|" + "|".join(styles))
        return name

    def current_picks(name: str, base: str) -> dict:
        """選樂器畫面的預設：已經選過的風格用上次選的；新的用 base 樂器池的第一個（memphis 的貝斯是 808）。"""
        st = STYLES.get(name, {})
        out = {}
        for a in AGENTS:
            if a in st.get("silent", ()):
                out[a] = NONE
            elif a == "bass" and STYLES[base].get("bass808") and st.get("bass808", True):
                out[a] = "808"
            else:
                out[a] = st.get("picks", {}).get(a, INSTRUMENTS[a][base][0])[0]
        return out

    def save_custom(cleaned: str, base: str, picks: dict) -> None:
        """把自訂風格寫進 custom_styles.txt（同名的那一行換掉，否則加在最後），下次開機還在。"""
        line = f"{cleaned} | {base} | " + "; ".join(f"{a}={picks[a]}" for a in AGENTS if a in picks)
        lines = open(CUSTOM_STYLES, encoding="utf-8").read().splitlines() if os.path.exists(CUSTOM_STYLES) else []
        for i, old in enumerate(lines):
            text = old.split("#")[0].partition("|")[0].strip()
            if text and clean_style(text)[0][:40] == cleaned[:40]:
                lines[i] = line
                break
        else:
            lines.append(line)
        with open(CUSTOM_STYLES, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    picking = {}  # 等觀眾選樂器的風格：名稱 → (風格描述, 根據的風格)

    def add_style(text: str) -> None:
        """（背景執行緒）開始演奏前觀眾打的風格：拿掉會帶出鼓聲或人聲的字、判斷用哪種風格的鼓，
        再請視覺畫面讓觀眾選每個位置的樂器（選完送回 s 指令，由 finish_style 接手）。原本的兩種風格由我們設定，直接選它。"""
        cleaned, removed = clean_style(text)
        if removed:
            print(f"✂ 拿掉會帶出鼓聲或人聲的字：{'、'.join(removed)}", flush=True)
        if not cleaned:
            link.send(f"t|沒有可以用的風格描述|{'（拿掉了：' + '、'.join(removed) + '）' if removed else ''}|4")
            return
        name = cleaned[:40]
        if name in STYLES and "base" not in STYLES[name]:
            new_styles.put(name)
            return
        base = STYLES[name]["base"] if name in STYLES else pick_base(text)
        picking[name] = (cleaned, base)
        defaults = current_picks(name, base)
        slots = [{"slot": a, "label": SLOT_NAMES[a], "default": defaults[a],
                  "options": (["808"] if a == "bass" and STYLES[base].get("bass808") else []) + [i[0] for i in choices(a, base)] + [NONE]}
                 for a in AGENTS]
        print(f"✍ 「{name}」最像 {base}，請在視覺畫面選樂器", flush=True)
        icons = {n: icon for icon, names in INSTRUMENT_TYPES.items() for n in names} | {NONE: "🔇"}  # 樂器名稱 → 種類符號
        link.send("o|" + json.dumps({"name": name, "base": base, "slots": slots, "removed": "、".join(removed),
                                     "icons": {o: icons.get(o, "") for s in slots for o in s["options"]}}, ensure_ascii=False))

    def finish_style(data: dict) -> None:
        """（背景執行緒）觀眾選好樂器：準備好風格、記進 custom_styles.txt，當作起始風格。"""
        name = data.get("name")
        if name not in picking:
            return
        cleaned, base = picking.pop(name)
        sent = data.get("picks", {})
        ok = lambda a, p: (any(i[0] == p for i in choices(a, base)) or (a == "bass" and p == "808" and STYLES[base].get("bass808"))
                           or p == NONE)
        picks = {a: sent[a] if ok(a, sent.get(a)) else d for a, d in current_picks(name, base).items()}  # 不認得的用預設
        link.send(f"t|{name}|風格準備中…|30")
        t = time.perf_counter()
        make_style(cleaned, base, picks)
        save_custom(cleaned, base, picks)
        print(f"✍ 風格「{name}」準備好了（{time.perf_counter() - t:.1f} 秒，鼓組 {'、'.join(STYLES[name]['kits'])}）："
              + "、".join(f"{SLOT_NAMES[a]} {picks[a]}" for a in AGENTS), flush=True)
        new_styles.put(name)

    # custom_styles.txt：事先寫好、或之前打過的自訂風格，開機就準備好，選單裡選得到（演出中不用打字）
    for line in open(CUSTOM_STYLES, encoding="utf-8") if os.path.exists(CUSTOM_STYLES) else ():
        text, base, field = (line.split("#")[0].split("|") + ["", ""])[:3]
        cleaned, _ = clean_style(text.strip())
        if cleaned:
            base = base.strip() if base.strip() in INSTRUMENTS["keys"] else pick_base(text.strip())
            make_style(cleaned, base, read_picks(field, base) or None)
    if len(styles) > 2:
        print(f"自訂風格：{'、'.join(styles[2:])}", flush=True)

    def commands() -> list:
        """視覺視窗送來的指令：q 結束、p 暫停/繼續、m<n> 切靜音、t <文字> 新風格、s <JSON> 新風格選的樂器（後兩個只有開始演奏前）在這裡處理；
        g <風格>（選單選的風格）回傳那個風格名稱的清單。"""
        out = []
        while not link.commands.empty():
            c = link.commands.get()
            if c == "q":
                stop.set()
            elif c == "p":
                paused.clear() if paused.is_set() else paused.set()
                print("⏸ 暫停" if paused.is_set() else "▶ 繼續", flush=True)
            elif c.startswith("m") and c[1:].isdigit() and 1 <= int(c[1:]) <= len(GAINS):
                a = list(GAINS)[int(c[1:]) - 1]
                muted.symmetric_difference_update({a})
                print(f"🔇 {a} 靜音" if a in muted else f"🔊 {a} 回來", flush=True)
            elif c.startswith("t ") and c[2:].strip() and playing.is_set():
                print(f"✍ 演出中不能新增風格，略過：{c[2:].strip()}", flush=True)
            elif c.startswith("t ") and c[2:].strip():
                print(f"✍ 觀眾輸入風格：{c[2:].strip()}", flush=True)
                threading.Thread(target=add_style, args=(c[2:].strip(),), daemon=True).start()
            elif c.startswith("s ") and playing.is_set():
                print("✍ 演出中不能新增風格，選的樂器略過", flush=True)
            elif c.startswith("s "):  # 選樂器畫面選好了：s {"name": 風格, "picks": {位置: 樂器名稱}}
                try:
                    threading.Thread(target=finish_style, args=(json.loads(c[2:]),), daemon=True).start()
                except ValueError:
                    pass
            elif c.startswith("g ") and c[2:] in STYLES:
                out.append(c[2:])
        return out

    def wait_for_chord(style: str) -> tuple:
        """等觀眾彈第一個和弦；期間可以用選單（或打字）換起始風格。回傳 (起始風格, 和弦) 或 (風格, None) = 被結束。"""
        print(f"🎹 請彈一個和弦開始（需要根音和三度音）；點一下視覺畫面可以選風格，目前：{style}", flush=True)
        link.send("y|" + "|".join(styles))
        link.send(f"w|{style}|{STYLES[style]['scene']}")
        key = None
        while not stop.is_set() and key is None:
            new = next(iter(commands()[-1:]), None)
            while not new_styles.empty():
                new = new_styles.get()
            if new:
                style = new
                print(f"🔀 起始風格：{style}", flush=True)
                link.send(f"w|{style}|{STYLES[style]['scene']}")
            if human.held():
                stop.wait(CHORD_SETTLE)
                key = detect_chord(human.held())
            stop.wait(0.01)
        return style, key

    def generator() -> None:
        style, key = wait_for_chord(styles[0])
        if key is None:
            return
        root, played_mode = key
        playing.set()
        mode = STYLES[style].get("mode", played_mode)  # memphis 一律小調
        key_name = f"{tm.NOTE_NAMES[root]} {mode}"
        print(f"🎵 {key_name}，{style}，開始！", flush=True)
        link.send(f"k|{key_name}|{style}")

        state, frame, pending = band.new_state(int(time.time()) % 10000 * 10), 0, None
        rng, degree, human_degree = random.Random(), 0, None
        steps = tm.SCALES[mode]
        lineup = {a: pool(a, style)[0] for a in AGENTS}  # 每個位置現在彈的樂器 (名稱, 提示詞, 音量)
        next_lineup, swap = {}, {}  # 切換風格後的樂器；休息中、下一段要換的樂器
        last_tok = {a: bank.get(prompt(a, style, lineup[a])) for a in AGENTS}
        sent_names = None  # 上次送給視覺的樂器名稱
        leak_at = {}  # 被監聽關掉的位置是第幾幀關的（AUTO_SWAP = False 時，至少休息一整段才回來）
        banned, leaking, fix = set(), set(), {}  # 監聽聽到鼓聲或人聲的 (風格, 樂器) 這場不再用；正在關掉的位置；下一段要換上的樂器
        heard = {a: collections.deque(maxlen=250) for a in AGENTS}  # 每個位置現在的樂器最近 10 秒的聲音（單聲道）
        heard_key, asked, turn = {}, {}, 0  # heard 是哪個 (風格, 樂器) 的；送去監聽的編號 → (位置, (風格, 樂器))；輪到誰
        usable = lambda a, st: [i for i in pool(a, st) if (st, i[0]) not in banned] or pool(a, st)
        target = {a: 1.0 for a in GAINS}  # 編制：每個樂器 1 = 在場、0 = 退出；active 是淡入淡出中的實際音量
        active = dict(target)
        rec = None  # --record 檔名：各樂器分軌存成多聲道 wav（測試用）
        if "--record" in sys.argv:
            rec = sf.SoundFile(sys.argv[sys.argv.index("--record") + 1], "w", 48000, 2 * (len(AGENTS) + 1), "FLOAT")

        def plan_switch(new: str) -> dict:
            """要切到 new：每個位置留著現在的樂器（新風格也有的話），否則用新風格的第一個；在背景先把逐拍混合的 token 算好。"""
            nxt = {a: next((i for i in usable(a, new) if i[0] == lineup[a][0]), usable(a, new)[0]) for a in AGENTS}
            pairs = [(prompt(a, style, lineup[a]), prompt(a, new, nxt[a])) for a in AGENTS]
            threading.Thread(target=lambda: [bank.warm(p, q, w) for w in BLENDS for p, q in pairs], daemon=True).start()
            return nxt

        def listen(audio: np.ndarray, use808: bool, frame: int) -> None:
            """監聽：記下每個位置的聲音；每 2.4 秒輪流送一個位置最近 10 秒去聽；聽到鼓聲或人聲就關掉它、下一段換別的樂器。"""
            nonlocal turn
            for i, a in enumerate(AGENTS):
                key = (style, lineup[a][0])
                if heard_key.get(a) != key:  # 換了樂器或風格：重新聽
                    heard[a].clear()
                    heard_key[a] = key
                    leaking.discard(a)
                heard[a].extend(audio[:, i].mean(-1))
            while not guard.results.empty():
                tag, drum, voice = guard.results.get()
                a, key = asked.pop(tag)
                drum_limit = 0.7 if a == "bass" else LEAK_LIMIT  # 貝斯彈短音，本來就有點像打擊，只有很像鼓才算
                if key == heard_key[a] and (drum > drum_limit or voice > LEAK_LIMIT) and a not in leaking:
                    leaking.add(a)
                    leak_at[a] = frame
                    what = f"人聲（{voice:.2f}）" if voice > LEAK_LIMIT else f"鼓聲（{drum:.2f}）"
                    if not AUTO_SWAP:  # 不換樂器：休息到下一段開頭，再用同一個樂器回來
                        print(f"🚫 {a} 的 {key[1]} 聽起來有{what}，先關掉，下一段開頭再回來", flush=True)
                        continue
                    banned.add(key)
                    options = [i for i in pool(a, style) if (style, i[0]) not in banned]
                    if options and not pending:
                        fix[a] = rng.choice(options)
                    print(f"🚫 {a} 的 {key[1]} 聽起來有{what}，先關掉"
                          f"{'，下一段換 ' + fix[a][0] if a in fix else '；這種風格沒有別的樂器可換，這個位置先休息'}", flush=True)
            if frame % 60 < FRAMES_PER_CALL:
                for n in range(len(AGENTS)):
                    a = AGENTS[(turn + n) % len(AGENTS)]
                    if (len(heard[a]) == heard[a].maxlen and a not in leaking and a not in muted and active[a] > 0.5
                            and not (a == "bass" and use808) and guard.check(frame, np.concatenate(heard[a]))):
                        asked[frame], turn = (a, heard_key[a]), (turn + n + 1) % len(AGENTS)
                        break

        while not stop.is_set():
            # ---- 觀眾的輸入 ----
            new = next(iter(commands()[-1:]), None)  # 選單選的風格
            while not new_styles.empty():
                new = new_styles.get()
            if new == style and pending:  # 選回現在的風格 = 取消切換
                pending = None
                link.send(f"c|{style}")
            elif new and new != style:
                pending, swap = new, {}
                next_lineup = plan_switch(pending)
                print(f"🔀 下一段開頭切換到 {pending}", flush=True)
                link.send(f"p|{pending}")
            sounding, onsets = human.take()
            played = detect_chord(sounding) if len(sounding) >= 2 else None  # 彈和弦 → 和弦進行從那個和弦接下去
            if played and (played[0] - root) % 12 in steps:
                human_degree = steps.index((played[0] - root) % 12)

            # ---- 這一批幀的條件：和弦進行、風格、編制、樂器、鼓 ----
            rows, scenes, drums = [], [], []
            for k in range(FRAMES_PER_CALL):
                if tm.starts(frame + k, BPM / 4):  # 小節開頭：決定這小節的和弦；段落開頭才換風格、改編制，拍子不中斷
                    bar = tm.count(frame + k, BPM / 4)
                    if pending and bar % PHRASE_BARS == 0:
                        style, lineup, pending, degree, fix = pending, next_lineup, None, 0, {}
                        mode = STYLES[style].get("mode", played_mode)
                        steps = tm.SCALES[mode]
                        link.send(f"c|{style}")
                    elif human_degree is not None:
                        degree, human_degree = human_degree, None
                    elif bar > 0:
                        degree = rng.choice(NEXT_CHORD[mode].get(degree, [0]))
                    if bar % PHRASE_BARS == 0 and (swap or fix):  # 休息過的位置、被監聽關掉的位置換上新樂器
                        for a, inst in {**swap, **fix}.items():
                            print(f"🎷 {a}：{lineup[a][0]} → {inst[0]}", flush=True)
                            lineup[a] = inst
                        swap, fix = {}, {}
                    if bar % PHRASE_BARS == 0 and not AUTO_SWAP and leaking:  # 被監聽關掉的位置用同一個樂器回來，重新聽 10 秒再判斷
                        phrase = PHRASE_BARS * 4 * tm.FRAMES_PER_MIN / BPM
                        for a in [a for a in leaking if frame + k - leak_at.get(a, 0) >= phrase]:
                            leaking.discard(a)
                            heard[a].clear()
                            print(f"↩ {a} 的 {lineup[a][0]} 回來了", flush=True)
                    if bar % PHRASE_BARS == PHRASE_BARS - 1:  # 編制：下一段誰在場，這一小節慢慢淡入淡出過去；至少留 3 個
                        old = target
                        target = {a: float(rng.random() >= (DROP_P if on else 1 - REJOIN_P)) for a, on in target.items()}
                        for a in rng.sample(list(target), 3 - int(sum(target.values()))) if sum(target.values()) < 3 else ():
                            target[a] = 1.0
                        if not pending and AUTO_SWAP:  # 這一段要休息的位置，下一段開頭換樂器（休息時換，聽不到切換）
                            swap = {a: rng.choice([i for i in usable(a, style) if i != lineup[a]]) for a in AGENTS
                                    if old[a] and not target[a] and a not in fix and len(usable(a, style)) > 1}
                        print("🎚 下一段：" + "、".join(a for a, on in target.items() if on), flush=True)
                scenes.append(STYLES[style]["scene"])
                bar_beat = tm.count(frame + k, BPM) % 4
                w = BLENDS[bar_beat - 1] if pending and bar % PHRASE_BARS == PHRASE_BARS - 1 and bar_beat > 0 else 0
                tok = {}  # 這一幀每個位置的風格 token；切換前最後一小節逐拍混合（還沒算好就先用原本的）
                for a in AGENTS:
                    cur = prompt(a, style, lineup[a])
                    mix_tok = bank.get(cur, prompt(a, pending, next_lineup[a]), w) if w else None
                    tok[a] = last_tok[a] = mix_tok or bank.get(cur) or last_tok[a]
                root_pc = min(sounding) % 12 if sounding else (root + steps[degree % 7]) % 12
                drums.append(drummer.frame(frame + k, style, root_pc))
                use808 = drums[-1][1] is not None
                names = [{"drums": "鼓", "bass": "808" if use808 else lineup["bass"][0]}.get(a) or lineup[a][0] for a in GAINS]
                names = [NONE if a in STYLES[style].get("silent", ()) else n for a, n in zip(GAINS, names)]
                if names != sent_names:  # 樂器名稱給視覺：靜音提示（i|，GAINS 的順序）和光柱名稱（l|，按 S 顯示）
                    sent_names = names
                    link.send("i|" + "|".join(names))
                    link.send(f"l|鼓|{names[2]}|{names[0]}|鋼琴（你）|{names[1]}|{names[4]}|{names[5]}")  # 七道光柱，由左到右
                rows.append(band.frame_row([agent_conditioning(a, frame + k, root, mode, tok,
                                                               (sounding, onsets if k == 0 else set()), degree)
                                            for a in AGENTS]))

            # ---- 生成、混音 ----
            t0 = time.perf_counter()
            audio, state = band.generate(rows, state)
            gen_ms.append((time.perf_counter() - t0) * 1000 / FRAMES_PER_CALL)
            if gen_ms[-1] > 60:  # 一批特別慢（會斷音）：印出來，方便對照當時發生什麼事
                print(f"⚠ 第 {frame * 0.04:.1f} 秒這一批生成很慢：每幀 {gen_ms[-1]:.0f} ms", flush=True)
            level = {a: min(2.0, max(0.5, LEVEL / lineup[a][2])) for a in AGENTS}  # 每種樂器拉到差不多大聲
            listen(audio, use808, frame)
            for k in range(FRAMES_PER_CALL):
                goal = lambda a: 0.0 if a in muted or a in leaking or a in STYLES[style].get("silent", ()) else (1.0 if sounding else target[a])  # 靜音優先；人類彈琴時全員回來
                active = {a: g + (goal(a) - g) * (0.25 if a in leaking or a in STYLES[style].get("silent", ()) else 0.04)
                          for a, g in active.items()}  # 約一小節淡入淡出；有鼓聲、人聲的、選「不要」的馬上關
                stems = {a: audio[k, i] * active[a] * level[a] for i, a in enumerate(AGENTS)}
                stems["drums"] = drums[k][0] * active["drums"]
                if drums[k][1] is not None:
                    stems["bass"] = drums[k][1] * active["bass"]  # 這種風格的貝斯是 808
                if rec:
                    rec.write(np.concatenate(list(stems.values()), axis=1))
                mix = MASTER * sum(GAINS[a] * pan[a] * s for a, s in stems.items())
                mix = np.ascontiguousarray(limit(mix), dtype=np.float32)
                beat = (frame + k) * BPM / tm.FRAMES_PER_MIN
                info = f"f {levels(stems, [h * active['drums'] for h in drums[k][2]])} {beat:.2f} {scenes[k]}"
                while not stop.is_set():
                    try:
                        audio_q.put((mix, info), timeout=0.5)
                        break
                    except queue.Full:
                        continue
            frame += FRAMES_PER_CALL
        if rec:
            rec.close()

    def player() -> None:
        try:
            play()
        except Exception as e:  # 音效伺服器斷了：說清楚再結束，而不是無聲地卡著
            print(f"⚠ 聲音送不出去（{e}）：請在 Windows 命令列執行 wsl --shutdown，再重開 run_band.bat", flush=True)
            link.send("t|聲音送不出去|請執行 wsl --shutdown 後重開 run_band.bat|600")
            stop.set()

    def play() -> None:
        while not stop.is_set() and not audio_q.full():  # 存滿再開始播
            stop.wait(0.01)
        if win_audio and audio_link.connected.wait(10):  # 平常：Windows 端播放
            try:
                print("[聲音] 由 Windows 端播放", flush=True)
                feed(audio_link.write, lambda: AUDIO_AHEAD * 40 + WIN_AUDIO_LATENCY * 1000, "")
                return
            except OSError as e:
                if stop.is_set():
                    return
                print(f"⚠ Windows 播放程式斷線（{e}），改經 WSLg 播放；約 25 分鐘後聲音可能卡住，請找時間重開樂團", flush=True)
        elif not stop.is_set():
            print("⚠ Windows 播放程式沒有接上，改經 WSLg 播放；約 25 分鐘後聲音可能卡住，請在那之前重開樂團", flush=True)
        # 退路：經 WSLg 的 PulseAudio。音效緩衝設為 2 幀；預設值約 1 秒，延遲太大
        with pasimple.PaSimple(pasimple.PA_STREAM_PLAYBACK, pasimple.PA_SAMPLE_FLOAT32LE,
                               2, 48000, app_name="ai_duet_band",
                               tlength=tm.FRAME_BYTES * 2, prebuf=tm.FRAME_BYTES * 2,
                               minreq=tm.FRAME_BYTES) as pa:
            def write(data: bytes, info: "str | None") -> None:
                pa.write(data)
                if info:
                    link.send(info)  # 在真正播出時才送，畫面自然跟聲音對齊
            feed(write, lambda: pa.get_latency() / 1000, "（不含 Windows 音效輸出）")

    def feed(write, out_ms, note: str) -> None:
        """把佇列裡的混音交給 write(聲音, 給視覺的資料)，直到結束。"""
        first, silence = True, np.zeros((1920, 2), np.float32).tobytes()
        while not stop.is_set():
            if audio_q.empty():  # 生成跟不上，會斷音
                dropouts[0] += 1
            try:
                mix, info = audio_q.get(timeout=0.5)
            except queue.Empty:
                continue
            if paused.is_set():  # 暫停：樂團在背後照常生成、跟著拍子走，只是不出聲；GPU 不會降頻，繼續時馬上接得上
                write(silence, None)
                continue
            write(mix.tobytes(), info)
            if first:
                first = False
                threading.Timer(2.0, report_latency, args=(out_ms, note)).start()

    def report_latency(out_ms, note: str) -> None:  # 播放 2 秒、緩衝穩定後再量
        if not stop.is_set():
            print(f"[延遲] 按鍵到聽到約 {QUEUE_FRAMES * 40 + out_ms():.0f} ms{note}", flush=True)

    # ---- 開始；終端機按 Enter 或視覺視窗按 Q 結束 ----
    threads = [threading.Thread(target=generator), threading.Thread(target=player),
               threading.Thread(target=tm.listen_midi, args=(human, stop))]
    for t in threads:
        t.start()
    bridge = start_windows("band_mrt2.py", "--midi-bridge")
    print("按 Enter（或在視覺視窗按 Q）結束", flush=True)

    def wait_enter() -> None:
        try:
            input()
        except EOFError:  # 沒有終端機（測試時），就只能從視覺視窗結束
            return
        stop.set()

    threading.Thread(target=wait_enter, daemon=True).start()
    stop.wait()
    for p in (bridge, visual, groove, guard.proc):
        if p:
            p.terminate()
    for t in threads:  # 等生成結束再離開，否則 JAX 會當掉
        t.join(20)
    if any(t.is_alive() for t in threads):  # 卡住了：印出每個執行緒卡在哪裡，再繼續等
        import faulthandler
        print("⚠ 結束時有執行緒 20 秒還沒停，卡住的位置：", flush=True)
        faulthandler.dump_traceback(file=sys.stdout, all_threads=True)
        for t in threads:
            t.join()
    audio_link.close()  # 播放執行緒停了才關 Windows 播放程式，不然它會以為斷線、改經 WSLg 播放
    if win_audio:
        win_audio.terminate()
    if gen_ms:
        print(f"生成每幀中位數 {np.median(gen_ms):.1f} ms、95% 在 {np.percentile(gen_ms, 95):.1f} ms 內、最慢 {max(gen_ms):.0f} ms"
              f"（預算 40 ms）", flush=True)
    print(f"斷音次數：{dropouts[0]}", flush=True)
    if audio_link.connected.is_set():
        print(f"Windows 播放端斷音：{audio_link.underruns}", flush=True)
