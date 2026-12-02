"""對外連線：送資料給視覺（並接收選單和按鍵的指令）、觀眾的音符、Windows 端的 MIDI 橋接與啟動 Windows 程式。"""
import os
import queue
import socket
import subprocess
import sys
import threading
import time

import test_mrt2 as tm
from band.settings import (AUDIO_AHEAD, AUDIO_TCP, MIDI_PORT, PIANO_PORT, PIANO_VELOCITY, PIANO_VOLUME, ROOT, VISUAL_TCP,
                           WIN_AUDIO_LATENCY)


class VisualLink:
    """把每幀的樂器音量、拍子、風格、觀眾的音送給 Windows 端的 vj_tk.py；沒有接上就直接丟掉。
    視覺視窗的按鍵會送回一行指令，放進 commands：s = 切換風格、m1–m6 = 切某個樂器靜音、p = 暫停/繼續、q = 結束。"""

    STICKY = ("y|", "w|", "k|", "c|", "i|", "l|")  # 狀態訊息：新連上的視覺（例如視窗重開）會先收到每種最新的一行

    def __init__(self, stop: threading.Event) -> None:
        self.clients, self.stop, self.lock, self.state = [], stop, threading.Lock(), {}
        self.commands: "queue.Queue[str]" = queue.Queue()
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self) -> None:
        server = socket.socket()
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(VISUAL_TCP)
        server.listen()
        server.settimeout(0.5)
        while not self.stop.is_set():
            try:
                conn, _ = server.accept()
            except socket.timeout:
                continue
            conn.settimeout(0.05)
            with self.lock:
                try:
                    conn.sendall("".join(line + "\n" for line in self.state.values()).encode())
                except OSError:
                    continue
                self.clients.append(conn)
            threading.Thread(target=self._read, args=(conn,), daemon=True).start()
        server.close()

    def _read(self, conn: socket.socket) -> None:
        buf = b""
        while not self.stop.is_set():
            try:
                data = conn.recv(64)
            except socket.timeout:
                continue
            except OSError:
                return
            if not data:
                return
            buf += data
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                self.commands.put(line.decode().strip())

    def send(self, line: str) -> None:
        with self.lock:  # 播放執行緒和 MIDI 執行緒都會送
            if line[:2] in self.STICKY:
                self.state[line[:2]] = line
            for c in list(self.clients):
                try:
                    c.sendall((line + "\n").encode())
                except socket.timeout:
                    pass  # 視覺來不及收，丟掉這一行
                except OSError:
                    self.clients.remove(c)
                    c.close()


class AudioLink:
    """（WSL 端）把樂團的聲音送給 Windows 端的播放程式（audio_player）。播放程式每把一幀放進音效卡就回一個位元組，
    已送出、還沒回覆的超過 AUDIO_AHEAD 幀時 write() 會等：樂團照 Windows 音效卡的速度走，延遲不會像經 WSLg 時越積越多。
    給視覺的那一幀資料等這一幀真的放進音效卡才送，畫面和聲音對齊。"""

    def __init__(self, stop: threading.Event, played) -> None:
        self.stop, self.played = stop, played  # played(info)：一幀放進音效卡時呼叫
        self.conn: "socket.socket | None" = None
        self.connected = threading.Event()
        self.pending: list = []  # 已送出、還沒回覆的幀的視覺資料
        self.underruns = 0  # Windows 端音效卡沒資料可播的次數（斷音）
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self) -> None:
        server = socket.socket()
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(AUDIO_TCP)
        server.listen()
        server.settimeout(0.5)
        while not self.stop.is_set():
            try:
                conn, _ = server.accept()
            except socket.timeout:
                continue
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.settimeout(0.5)
            self.conn = conn
            self.connected.set()
            break
        server.close()

    def write(self, data: bytes, info: "str | None") -> None:
        """送一幀；Windows 端斷線或 5 秒沒回應時丟出 OSError（呼叫的人改用 WSLg 播放）。"""
        self.conn.sendall(data)
        self.pending.append(info)
        waited = 0
        while len(self.pending) > AUDIO_AHEAD and not self.stop.is_set():
            try:
                acks = self.conn.recv(16)
            except socket.timeout:
                waited += 1
                if waited >= 10:
                    raise TimeoutError("Windows 播放程式 5 秒沒有回應")
                continue
            if not acks:
                raise ConnectionError("Windows 播放程式結束了")
            for a in acks:
                self.underruns += a == ord("u")
                done = self.pending.pop(0)
                if done:
                    self.played(done)

    def close(self) -> None:
        if self.conn:
            self.conn.close()


def audio_player() -> None:
    """（Windows 端）接收 WSL 樂團的聲音，用 Windows 的音效卡（WASAPI）播放。每幀放進音效卡後回一個位元組：
    k = 正常、u = 這一幀之前音效卡沒資料可播（斷音）。"""
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        import numpy as np
        import sounddevice as sd
    except ImportError:
        print("[播放] Windows venv 沒有 sounddevice（venv\\Scripts\\pip install sounddevice）；改經 WSLg 播放", flush=True)
        return
    sock = None
    for _ in range(1800):  # 樂團載入模型約 1 分半，第一次編譯更久：最多等 15 分鐘
        try:
            sock = socket.create_connection(AUDIO_TCP, timeout=1)
            break
        except OSError:
            time.sleep(0.5)
    if sock is None:
        print("[播放] 無法連到樂團", flush=True)
        return
    sock.settimeout(None)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    buf = bytearray(tm.FRAME_BYTES)
    view = memoryview(buf)

    def receive() -> bool:  # 收滿一幀；樂團結束（連線關掉）回傳 False
        n = 0
        while n < len(buf):
            r = sock.recv_into(view[n:])
            if not r:
                return False
            n += r
        return True

    apis = [h["name"] for h in sd.query_hostapis()]
    device, extra = None, None
    if "Windows WASAPI" in apis:  # 預設的 MME 延遲大得多
        d = sd.query_hostapis(apis.index("Windows WASAPI"))["default_output_device"]
        if d >= 0:
            device, extra = d, sd.WasapiSettings(auto_convert=True)  # 喇叭不是 48 kHz 時由 Windows 轉換
    try:
        if not receive():  # 第一幀來了才開音效卡，載入模型的時候不佔著
            return
        with sd.OutputStream(48000, channels=2, dtype="float32", device=device, latency=WIN_AUDIO_LATENCY,
                             extra_settings=extra) as out:
            print(f"[播放] 聲音由 Windows 播放：{sd.query_devices(out.device)['name']}，緩衝 {out.latency * 1000:.0f} ms", flush=True)
            n = 0
            while True:
                under = out.write(np.frombuffer(buf, np.float32).reshape(-1, 2))
                n += 1
                sock.sendall(b"u" if under and n > 5 else b"k")  # 剛開始的幾幀音效卡還沒填滿，不算
                if not receive():
                    return
    except OSError:  # 樂團結束時連線斷掉
        return
    except sd.PortAudioError as e:  # 音效卡打不開：關掉連線，樂團會改經 WSLg 播放
        print(f"[播放] Windows 音效卡無法播放（{e}）", flush=True)
        sock.close()


class Human(tm.HumanNotes):
    """觀眾的音符；每個按鍵也立刻送給視覺。"""

    def __init__(self, link: VisualLink) -> None:
        super().__init__()
        self.link = link

    def press(self, note: int) -> None:
        super().press(note)
        self.link.send(f"n 1 {note}")

    def release(self, note: int) -> None:
        super().release(note)
        self.link.send(f"n 0 {note}")

    def held(self) -> set:
        with self._lock:
            return set(self._held)


def midi_bridge() -> None:
    """（Windows 端）讀 MIDI 鍵盤：音符送給 WSL 的樂團，同時用 Windows 的合成器發鋼琴聲，彈的人立刻聽得到。"""
    import mido

    sys.stdout.reconfigure(encoding="utf-8")  # 避免中文在 WSL 主控台變亂碼
    names = mido.get_input_names()
    if not names:
        print("[MIDI] 沒有偵測到 MIDI 鍵盤；音樂照常播放，接上後請重新啟動", flush=True)
        return
    name = MIDI_PORT if MIDI_PORT in names else names[0]
    for _ in range(100):  # 等 WSL 端開始接收
        try:
            sock = socket.create_connection(tm.MIDI_TCP, timeout=1)
            break
        except OSError:
            time.sleep(0.2)
    else:
        print("[MIDI] 無法連到生成程式", flush=True)
        return
    piano = next((mido.open_output(n) for n in mido.get_output_names() if PIANO_PORT and n.startswith(PIANO_PORT)), None)
    if piano:
        piano.send(mido.Message("program_change", program=0))  # 平台鋼琴
        piano.send(mido.Message("control_change", control=7, value=PIANO_VOLUME))  # 音量
        piano.send(mido.Message("control_change", control=11, value=127))  # 表情（有的合成器預設不是最大）
    print(f"[MIDI] 已連接鍵盤：{name}" + (f"，鋼琴聲：{PIANO_PORT}" if piano else ""), flush=True)
    with mido.open_input(name) as port:
        for msg in port:
            if msg.type not in ("note_on", "note_off"):
                continue
            down = int(msg.type == "note_on" and msg.velocity > 0)
            sock.sendall(f"{down} {msg.note}\n".encode())
            if piano:  # 力度放大：觀眾的鋼琴聲比樂團大聲一點
                piano.send(msg.copy(velocity=min(127, round(msg.velocity * PIANO_VELOCITY))) if down else msg)


def start_windows(script: str, *args: str) -> "subprocess.Popen | None":
    """在 Windows 端用專案的 venv 執行 script：WSL 讀不到 USB MIDI（--midi-bridge），視窗也在 Windows 開（vj_tk.py）。"""
    win_python = os.path.join(ROOT, "venv", "Scripts", "python.exe")
    if not os.path.exists(win_python):
        print(f"[{script}] 找不到 Windows venv，略過", flush=True)
        return None
    win_script = subprocess.run(["wslpath", "-w", os.path.join(ROOT, script)],
                                capture_output=True, text=True).stdout.strip()
    return subprocess.Popen([win_python, win_script, *args], stdin=subprocess.DEVNULL)  # 不讓它吃掉這邊的 Enter
