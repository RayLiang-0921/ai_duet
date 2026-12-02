"""
聲音輸出測試：照樂團的設定開一條 PulseAudio（WSLg）串流，一直寫入安靜的聲音，每 10 秒記一次「寫進去幾秒的聲音」、「過了幾秒」和串流的延遲。
兩者一樣 = 正常；寫進去的變少 = 音效伺服器卡住、樂團會停在那裡（斷音次數算不到）。
2026-11-30 實測：延遲每秒多約 0.6 ms（WSLg 到 Windows 喇叭這段播得比 48 kHz 慢），約 25 分鐘、積到 1 秒左右時整個卡住；
所有串流關掉約一分鐘後恢復。伺服器照系統時鐘收聲音，所以樂團這端少寫一些取樣也追不回來。
用法（WSL，和 run_band.sh 一樣的 LD_LIBRARY_PATH）：python tools/audio_probe.py 分鐘數 [輸出 csv] [每幾分鐘重開串流]
加 --windows：改測 Windows 端播放（band/links.py 的 AudioLink + audio_player，和樂團一樣），最後一欄是 Windows 端斷音次數。
"""
import sys
import time

import numpy as np
import pasimple

WINDOWS = "--windows" in sys.argv
if WINDOWS:
    sys.argv.remove("--windows")
FRAME = 1920  # 40 ms、48 kHz 立體聲 float32
minutes = float(sys.argv[1]) if len(sys.argv) > 1 else 45
out = open(sys.argv[2] if len(sys.argv) > 2 else "/tmp/audio_probe.csv", "w")
reopen = float(sys.argv[3]) * 60 if len(sys.argv) > 3 else 1e9
out.write("wall_s,audio_s,write_max_ms," + ("underruns\n" if WINDOWS else "latency_ms\n"))
silence = np.zeros((FRAME, 2), np.float32).tobytes()
nbytes = FRAME * 2 * 4
t0, frames, worst, next_log = time.time(), 0, 0.0, 10

if WINDOWS:
    import os
    import threading
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from band.links import AudioLink, start_windows
    stop = threading.Event()
    link = AudioLink(stop, lambda info: None)
    proc = start_windows("band_mrt2.py", "--audio-player")
    if not link.connected.wait(30):
        sys.exit("Windows 播放程式沒有接上")
    t0 = time.time()
    while time.time() - t0 < minutes * 60:
        t = time.perf_counter()
        link.write(silence, "x")
        worst = max(worst, (time.perf_counter() - t) * 1000)
        frames += 1
        if time.time() - t0 >= next_log:
            out.write(f"{time.time() - t0:.0f},{frames * 0.04:.1f},{worst:.0f},{link.underruns}\n")
            out.flush()
            worst, next_log = 0.0, next_log + 10
    stop.set()
    link.close()
    proc.terminate()
    print(f"{minutes} 分鐘：寫進 {frames * 0.04 / 60:.1f} 分鐘的聲音，Windows 端斷音 {link.underruns} 次", flush=True)
    sys.exit()

def stream() -> pasimple.PaSimple:
    return pasimple.PaSimple(pasimple.PA_STREAM_PLAYBACK, pasimple.PA_SAMPLE_FLOAT32LE, 2, 48000, app_name="ai_duet_probe",
                             tlength=nbytes * 2, prebuf=nbytes * 2, minreq=nbytes)


while time.time() - t0 < minutes * 60:
    with stream() as pa:
        opened = time.time()
        while time.time() - t0 < minutes * 60 and time.time() - opened < reopen:
            t = time.perf_counter()
            pa.write(silence)
            worst = max(worst, (time.perf_counter() - t) * 1000)
            frames += 1
            if time.time() - t0 >= next_log:
                out.write(f"{time.time() - t0:.0f},{frames * 0.04:.1f},{worst:.0f},{pa.get_latency() / 1000:.0f}\n")
                out.flush()
                worst, next_log = 0.0, next_log + 10
    if time.time() - t0 < minutes * 60:
        out.write(f"{time.time() - t0:.0f},{frames * 0.04:.1f},reopen\n")
print(f"{minutes} 分鐘：寫進 {frames * 0.04 / 60:.1f} 分鐘的聲音", flush=True)
