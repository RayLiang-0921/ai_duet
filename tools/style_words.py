"""
風格描述的寫法會不會帶出鼓聲：同一種曲風，用曲風名稱（funk、rock）和用形容詞或樂器描述（funky、funky guitar）各寫一種，
每種寫法接在 neo soul 樂器池的每個樂器後面生成 SECONDS 秒、SEEDS 個種子，量鼓聲、人聲（tools/audition.py 的量法）、
調內比例，以及聽起來最像哪種樂器（描述裡的樂器字會不會把別的位置也變成那種樂器）。
每段結果馬上寫進 reports/style-words-日期.csv，最後寫 reports/style-words-日期.md。
用法（WSL GPU 環境）：python tools/style_words.py        只重寫報告：python tools/style_words.py --summary reports/style-words-日期.csv
"""
import csv
import datetime
import os
import random
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

SECONDS, SEEDS = 20, (21, 22, 23)
VARIANTS = {  # 曲風 → 寫法（第一個是只寫曲風名稱）
    "funk": ["funk", "upbeat 70s funk", "funky", "funky guitar", "funky bassline"],
    "rock": ["rock", "punk rock", "rocking", "crunchy rock guitar", "distorted guitar riff"],
    "jazz": ["jazz", "smoky late night jazz club", "jazzy", "jazzy piano chords"],
    "reggae": ["reggae", "lazy sunday reggae", "reggae skank guitar"],
    "disco": ["disco", "disco strings"],
    "soul": ["neo soul", "soulful"],
    "bossa": ["bossa nova", "sunny bossa nova", "bossa nova guitar"],
    "lofi": ["lo-fi", "rainy night lo-fi", "lo-fi tape warmth"],
}
FAMILY = {  # 樂器 → 聽起來應該像的 LABELS（tools/audition.py）
    "Rhodes": {"electric piano", "piano"}, "Wurlitzer": {"electric piano", "piano"}, "管風琴": {"organ"},
    "電吉他": {"electric guitar"}, "尼龍吉他": {"acoustic guitar"}, "電貝斯": {"bass guitar"}, "無琴格貝斯": {"bass guitar"},
    "大提琴": {"cello", "strings"}, "弦樂": {"strings", "cello"}, "風琴鋪底": {"organ", "synthesizer pad"},
    "鐘": {"bells", "music box", "vibraphone"}, "音樂盒": {"music box", "bells"}, "鐵琴": {"vibraphone", "bells"}, "長笛": {"flute"},
}
FIELDS = ["genre", "words", "slot", "name", "seed", "key", "sound%", "drum", "voice", "heard", "match"]
LIMIT = 0.35  # 和 band/settings.py 的 LEAK_LIMIT 一樣：超過就算「會被監聽關掉」


def summary(path: str) -> str:
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    per_seed = {s: sum(r["seed"] == s for r in rows) for s in {r["seed"] for r in rows}}
    full = {s for s, n in per_seed.items() if n == max(per_seed.values())}  # 只算跑完的種子（中途停掉時，最後一個種子不完整）
    rows = [r for r in rows if r["seed"] in full]
    f = lambda rs, k: np.array([float(r[k]) for r in rs])
    out = [f"# 風格描述的寫法和鼓聲（{os.path.basename(path)}，{len(rows)} 段）", "",
           f"每種寫法 = neo soul 樂器池的 {len(FAMILY)} 個樂器 × {len(full)} 個種子、各 {SECONDS} 秒。"
           f"鼓聲 > {LIMIT} = 演出時會被監聽關掉。像原樂器 = 聽起來最像的樂器和原本的樂器同類。", "",
           "| 曲風 | 寫法 | 段數 | 鼓聲平均 | 鼓聲 > 0.35 | 人聲 > 0.35 | 調內平均 | 像原樂器 | 最常被聽成 |",
           "|---|---|---|---|---|---|---|---|---|"]
    for genre, words in VARIANTS.items():
        for w in words:
            rs = [r for r in rows if r["words"] == w]
            if not rs:
                continue
            heard = {}
            for r in rs:
                if r["match"] == "0":
                    heard[r["heard"]] = heard.get(r["heard"], 0) + 1
            top = "、".join(f"{k} {v}" for k, v in sorted(heard.items(), key=lambda kv: -kv[1])[:2]) or "—"
            out.append(f"| {genre} | {w} | {len(rs)} | {f(rs, 'drum').mean():.2f} | {(f(rs, 'drum') > LIMIT).mean():.0%} | "
                       f"{(f(rs, 'voice') > LIMIT).mean():.0%} | {f(rs, 'key').mean():.2f} | {f(rs, 'match').mean():.0%} | {top} |")
    out += ["", "## 每個位置（全部寫法合計）", "", "| 位置 | 鼓聲 > 0.35 | 人聲 > 0.35 |", "|---|---|---|"]
    for slot in ("keys", "rhythm", "bass", "pad", "lead"):
        rs = [r for r in rows if r["slot"] == slot]
        if rs:
            out.append(f"| {slot} | {(f(rs, 'drum') > LIMIT).mean():.0%} | {(f(rs, 'voice') > LIMIT).mean():.0%} |")
    return "\n".join(out) + "\n"


def main() -> None:
    if "--summary" in sys.argv:
        path = sys.argv[sys.argv.index("--summary") + 1]
        open(path.replace(".csv", ".md"), "w", encoding="utf-8").write(summary(path))
        return
    import test_mrt2 as tm
    from audition import LABELS, metrics
    from band.harmony import agent_conditioning
    from band.mrt2 import BatchedMRT2
    from band.settings import FRAMES_PER_CALL, INSTRUMENTS, NEXT_CHORD, TEMPERATURE

    path = os.path.join(ROOT, "reports", f"style-words-{datetime.date.today()}.csv")
    done = set()
    if os.path.exists(path):
        done = {(r["words"], r["name"], r["seed"]) for r in csv.DictReader(open(path, encoding="utf-8"))}
    new_file = not os.path.exists(path)
    out = open(path, "a", encoding="utf-8", newline="")
    writer = csv.DictWriter(out, FIELDS)
    if new_file:
        writer.writeheader()
    insts = [(slot, inst) for slot in INSTRUMENTS for inst in INSTRUMENTS[slot]["neo soul"]]
    jobs = [(genre, w, slot, inst, seed) for seed in SEEDS for genre, ws in VARIANTS.items() for w in ws for slot, inst in insts
            if (w, inst[0], str(seed)) not in done]
    print(f"{len(jobs)} 段要跑（{len(done)} 段之前跑過）", flush=True)

    mrt = tm.MagentaRT2Jax(size="mrt2_small", temperature=TEMPERATURE)
    band = BatchedMRT2(mrt, 5)
    labels = np.stack([np.asarray(mrt.embed_style(t), np.float32).ravel() for t in LABELS])
    labels /= np.linalg.norm(labels, axis=1, keepdims=True)
    n = SECONDS * 25 // FRAMES_PER_CALL * FRAMES_PER_CALL
    rng, degrees, d = random.Random(3), [], 0
    for _ in range(n // 80 + 2):  # 和弦進行固定
        degrees.append(d)
        d = rng.choice(NEXT_CHORD["major"].get(d, [0]))
    from magenta_rt import audio as au
    t0 = time.time()
    for b in range(0, len(jobs), 5):
        batch = jobs[b:b + 5]
        batch += [batch[-1]] * (5 - len(batch))
        toks = [list(mrt.tokenize_style(mrt.embed_style(f"{inst[1]}, {w}, instrumental"))) for _, w, _, inst, _ in batch]
        state, audio = band.new_state(batch[0][4] * 1000 + b), []
        for f0 in range(0, n, FRAMES_PER_CALL):
            rows = [band.frame_row([agent_conditioning(slot, f, 0, "major", {slot: toks[i]}, (set(), set()), degrees[f // 80])
                                    for i, (_, _, slot, _, _) in enumerate(batch)]) for f in range(f0, f0 + FRAMES_PER_CALL)]
            a, state = band.generate(rows, state)
            audio.append(a)
        audio = np.concatenate(audio)
        for i, (genre, w, slot, inst, seed) in enumerate(jobs[b:b + 5]):
            y = audio[50:, i].reshape(-1, 2)
            m = metrics(y.mean(1), 48000, "major")
            e = np.asarray(mrt._style_model.embed(au.Waveform(y.astype(np.float32), 48000)), np.float32).ravel()
            p = np.exp(30 * labels @ (e / np.linalg.norm(e)))
            p /= p.sum()
            heard = LABELS[6 + int(np.argmax(p[6:]))]
            writer.writerow({"genre": genre, "words": w, "slot": slot, "name": inst[0], "seed": seed, "key": f"{m['key']:.3f}",
                             "sound%": f"{m['sound%']:.1f}", "drum": f"{p[:3].sum():.3f}", "voice": f"{p[3:6].sum():.3f}",
                             "heard": heard, "match": int(heard in FAMILY[inst[0]])})
        out.flush()
        left = (time.time() - t0) / (b + 5) * (len(jobs) - b - 5)
        print(f"{min(b + 5, len(jobs))}/{len(jobs)}，還要約 {left / 60:.0f} 分鐘", flush=True)
    out.close()
    open(path.replace(".csv", ".md"), "w", encoding="utf-8").write(summary(path))
    print(f"報告：{path.replace('.csv', '.md')}", flush=True)


if __name__ == "__main__":
    main()
