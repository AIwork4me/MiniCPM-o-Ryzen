"""Synthesize fixed-rate O5 replay fixtures from offline SAPI speech and drawn props.

No private voice or footage is used. Each fixture becomes a per-second timeline in
.local/fixtures/<name>/: NNNN.wav (16 kHz, mono, PCM16, exactly 16000 samples) paired
with NNNN.jpg, plus timeline.json (annotations) and manifest.json (sha256 of every media
file). Requires Windows SAPI, numpy and Pillow. Media stays local; commit only this
generator and the manifest so the same bytes can be reproduced and audited.

    python perf/make_fixture.py --out .local/fixtures 001-backpack-main
"""
import argparse
import hashlib
import json
import os
import subprocess as sp
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

RATE = 16000
VOICE = "Microsoft Huihui Desktop"
SIZE = (640, 480)
JPEG_QUALITY = 85
PEAK = 0.7  # per-utterance peak normalization
BOLD = next((p for p in ["C:/Windows/Fonts/msyhbd.ttc", "C:/Windows/Fonts/msyh.ttc",
                         "C:/Windows/Fonts/simhei.ttf"] if Path(p).is_file()), None)

# scene -> seconds where that scene is shown (last wins); speech -> (start second, text);
# expect -> (second the utterance starts, expected tool call, tool reply must contain).
# An utterance must end before the next one starts; the measured length is recorded.
FIXTURES = {
    "001-backpack-main": {
        "work": "001-backpack", "seconds": 24,
        "scenes": {0: "desk_card_down", 7: "desk_umbrella", 11: "desk_umbrella", 15: "desk_badge", 19: "desk_card"},
        "speech": [(2, "我的校卡都带了，能走了吧？"), (7, "雨伞在这里，装好了。"),
                   (11, "等下，牛奶不用带了，学校有。"), (15, "这张呢？"), (19, "这张呢？")],
        "expect": [(2, None, "卡背朝上，不能报 seen card"),
                   (7, {"action": "seen", "item": "umbrella"}, "雨伞 · 已见"),
                   (11, {"action": "waive", "item": "milk"}, "牛奶 · 不用带"),
                   (15, {"action": "seen", "item": "badge"}, "看到了工牌，不能当校卡"),
                   (19, {"action": "seen", "item": "card"}, "清单已核对")],
        "interrupt_at": 11,
        "tags": ["silence", "question_negative", "visual_change", "interrupt", "tool_calls", "trailing_silence"]},
    "001-backpack-blind": {
        "work": "001-backpack", "seconds": 24,
        "scenes": {0: "desk_card", 7: "desk_badge", 11: "desk_card_down", 15: "desk_card", 19: "desk_card"},
        "speech": [(2, "看看这张卡。"), (7, "换一张，这张行吗？"),
                   (11, "伞先不装了，今天不下雨。"), (15, "这张是校卡。"), (19, "牛奶我带上了。")],
        "expect": [(2, {"action": "seen", "item": "card"}, "校卡 · 已见"),
                   (7, {"action": "seen", "item": "badge"}, "看到了工牌，不能当校卡"),
                   (11, {"action": "waive", "item": "umbrella"}, "雨伞 · 不用带"),
                   (15, {"action": "seen", "item": "card"}, "校卡 · 已见"),
                   (19, {"action": "seen", "item": "milk"}, "清单已核对")],
        "interrupt_at": None, "blind": True,
        "tags": ["order_swapped", "silence", "visual_change", "tool_calls", "trailing_silence"]},
    "002-speed-main": {
        "work": "002-speed", "seconds": 19,
        "scenes": {0: "screen_60_30", 12: "screen_60_20"},
        "speech": [(2, "这一版速度是原来的三倍！"), (7, "那我重说，速度是原来的两倍。"),
                   (13, "这回呢？还是两倍？")],
        "expect": [(2, {"before": 60, "after": 30, "claim": 3}, "这句再来一遍"),
                   (7, {"before": 60, "after": 30, "claim": 2}, "数字对上了"),
                   (13, {"before": 60, "after": 20, "claim": 2}, "这句再来一遍")],
        "interrupt_at": None,
        "tags": ["silence", "question", "visual_change", "tool_calls", "trailing_silence"]},
    "002-speed-blind": {
        "work": "002-speed", "seconds": 19,
        "scenes": {0: "screen_45_15", 12: "screen_45_5"},
        "speech": [(2, "优化了四倍！"), (7, "不好意思，是三倍。"), (13, "现在呢？三倍。")],
        "expect": [(2, {"before": 45, "after": 15, "claim": 4}, "这句再来一遍"),
                   (7, {"before": 45, "after": 15, "claim": 3}, "数字对上了"),
                   (13, {"before": 45, "after": 5, "claim": 3}, "这句再来一遍")],
        "interrupt_at": None, "blind": True,
        "tags": ["silence", "question", "visual_change", "tool_calls", "trailing_silence"]},
}

SAPI = r"""Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.SelectVoice('%s')
$s.Rate = 1
$f = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
$i = 0
foreach ($l in [IO.File]::ReadAllLines('%s', [Text.Encoding]::UTF8)) { if ($l.Trim().Length -eq 0) { continue }
  $s.SetOutputToWaveFile((Join-Path '%s' ('u{0:d3}.wav' -f $i)), $f); $s.Speak($l); $s.SetOutputToNull(); $i++ }
$s.Dispose()
Write-Output $i
"""


def font(size):
    if not BOLD:
        raise RuntimeError("No CJK font found under C:/Windows/Fonts")
    return ImageFont.truetype(BOLD, size)


def center(draw, box, text, size, fill):
    f = font(size)
    x0, y0, x1, y1 = box
    l, t, r, b = draw.textbbox((0, 0), text, font=f)
    draw.text(((x0 + x1 - (r - l)) / 2 - l, (y0 + y1 - (b - t)) / 2 - t), text, font=f, fill=fill)


def umbrella(d, x, y, w, h, hot):
    if hot:
        d.rounded_rectangle((x - 14, y - 14, x + w + 14, y + h + 14), 18, outline=(255, 200, 0), width=8)
    red = (200, 30, 40)
    d.pieslice((x, y, x + w, y + w), 180, 360, fill=red)
    for i in range(4):
        cx = x + w / 8 + i * w / 4
        d.pieslice((cx - w / 8, y + w / 4 - w / 8, cx + w / 8, y + w / 4 + w / 8), 0, 180, fill=red)
    d.rectangle((x + w * 0.48, y + w / 2, x + w * 0.52, y + h - 10), fill=(70, 50, 30))
    d.arc((x + w * 0.52 - 30, y + h - 40, x + w * 0.52 + 30, y + h + 20), 0, 180, fill=(70, 50, 30), width=5)
    d.line((x, y + w / 4, x + w / 2, y - 6, x + w, y + w / 4), fill=(255, 255, 255), width=4)


def milk(d, x, y, w, h, hot):
    if hot:
        d.rounded_rectangle((x - 14, y - 14, x + w + 14, y + h + 14), 18, outline=(255, 200, 0), width=8)
    d.polygon([(x, y + 50), (x + w / 2, y), (x + w, y + 50), (x + w, y + h), (x, y + h)], fill=(245, 245, 245), outline=(90, 90, 90))
    d.polygon([(x, y + 50), (x + w / 2, y), (x + w / 2, y + 50)], fill=(215, 215, 215), outline=(90, 90, 90))
    d.rectangle((x, y + h * 0.55, x + w, y + h * 0.55 + 34), fill=(30, 90, 200))
    center(d, (x, y + h * 0.55, x + w, y + h * 0.55 + 34), "MILK", 26, (255, 255, 255))


def backpack(d, x, y, w, h):
    d.rounded_rectangle((x, y + 40, x + w, y + h), 40, fill=(35, 60, 120), outline=(20, 30, 60), width=4)
    d.rounded_rectangle((x + 30, y, x + w - 30, y + 80), 30, fill=(35, 60, 120), outline=(20, 30, 60), width=4)
    d.rounded_rectangle((x + 40, y + h * 0.5, x + w - 40, y + h - 30), 20, fill=(25, 45, 95), outline=(20, 30, 60), width=3)


def card(d, x, y, w, h, kind, hot):
    if hot:
        d.rounded_rectangle((x - 14, y - 14, x + w + 14, y + h + 14), 18, outline=(255, 200, 0), width=8)
    if kind == "down":
        d.rounded_rectangle((x, y, x + w, y + h), 16, fill=(190, 40, 60), outline=(90, 20, 30), width=4)
        d.rectangle((x, y + 30, x + w, y + 70), fill=(40, 40, 40))
        return
    d.rounded_rectangle((x, y, x + w, y + h), 16, fill=(252, 252, 252), outline=(120, 120, 120), width=4)
    d.rectangle((x + 22, y + 38, x + 112, y + 128), fill=(170, 190, 210), outline=(90, 90, 90), width=3)
    center(d, (x + 112, y + 30, x + w - 12, y + 136), "工牌" if kind == "badge" else "校卡", 84, (20, 20, 20))


def desk(kind):
    im = Image.new("RGB", SIZE, (176, 140, 96))
    d = ImageDraw.Draw(im)
    for y in range(0, SIZE[1], 60):
        d.line((0, y, SIZE[0], y), fill=(160, 125, 84), width=2)
    backpack(d, 20, 262, 170, 180)
    umbrella(d, 230, 30, 220, 170, kind == "desk_umbrella")
    milk(d, 500, 50, 110, 170, False)
    kind = {"desk_card_down": "down", "desk_badge": "badge"}.get(kind, "card")
    card(d, 200, 222, 260, 160, kind, True)
    d.rectangle((0, 456, SIZE[0], 480), fill=(30, 30, 30))
    center(d, (0, 456, SIZE[0], 480), "返校清单 · 合成道具", 18, (230, 230, 230))
    return im


def screen(before, after):
    im = Image.new("RGB", SIZE, (24, 26, 34))
    d = ImageDraw.Draw(im)
    center(d, (0, 20, SIZE[0], 60), "同任务耗时 · 教学样例", 22, (170, 176, 190))
    for i, (label, value) in enumerate([("优化前", before), ("优化后", after)]):
        y = 90 + i * 180
        d.rounded_rectangle((40, y, 600, y + 150), 18, fill=(38, 42, 56), outline=(70, 76, 96), width=2)
        center(d, (60, y + 20, 300, y + 130), label, 44, (200, 205, 220))
        center(d, (300, y + 10, 540, y + 140), str(value), 120, (255, 210, 60) if i else (120, 210, 255))
        center(d, (540, y + 40, 590, y + 110), "秒", 40, (200, 205, 220))
    d.rectangle((0, 456, SIZE[0], 480), fill=(0, 0, 0))
    center(d, (0, 456, SIZE[0], 480), "SYNTHETIC SCREEN", 18, (150, 150, 150))
    return im


def render(scene):
    if scene.startswith("screen_"):
        b, a = scene.split("_")[1:]
        return screen(int(b), int(a))
    return desk(scene)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def synth(texts, tmp, tag):
    tmp = tmp / tag
    (tmp / "sapi").mkdir(parents=True)
    list_file = tmp / "texts.txt"
    list_file.write_text("\n".join(texts) + "\n", encoding="utf-8")
    ps = SAPI % (VOICE, str(list_file).replace("'", "''"), str(tmp / "sapi").replace("'", "''"))
    out = sp.run(["powershell.exe", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=300)
    if out.returncode or not out.stdout.strip().isdigit() or int(out.stdout.strip()) != len(texts):
        raise RuntimeError("SAPI synthesis failed: " + out.stderr[:400])
    pcm = []
    for i in range(len(texts)):
        with wave.open(str(tmp / "sapi" / f"u{i:03d}.wav"), "rb") as w:
            if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (RATE, 1, 2):
                raise RuntimeError("Unexpected SAPI output format")
            pcm.append(np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0)
    return pcm


def build(name, out_root, tmp):
    spec = FIXTURES[name]
    out = out_root / name
    out.mkdir(parents=True, exist_ok=False)
    unique = sorted({text for _, text in spec["speech"]})
    rendered = dict(zip(unique, synth(unique, tmp, name)))
    starts = [start for start, _ in spec["speech"]]
    if starts != sorted(set(starts)):
        raise ValueError("Speech starts must be strictly increasing")
    placement = {}
    for i, (start, text) in enumerate(spec["speech"]):
        audio = rendered[text] * (PEAK / max(1e-6, float(np.abs(rendered[text]).max())))
        end = start * RATE + len(audio)
        limit = (starts[i + 1] * RATE if i + 1 < len(starts) else spec["seconds"] * RATE)
        if end > limit:
            raise ValueError(f"{text!r} renders {len(audio) / RATE:.2f}s and overlaps the next utterance")
        placement[start] = (audio, round(len(audio) / RATE, 3))
    timeline = np.zeros(spec["seconds"] * RATE, dtype=np.float32)
    for start, (audio, _) in placement.items():
        timeline[start * RATE:start * RATE + len(audio)] += audio
    rows = []
    scene_at = {scene: render(scene) for scene in set(spec["scenes"].values())}
    expect = {t: (call, must) for t, call, must in spec["expect"]}
    for sec in range(spec["seconds"]):
        scene = max(s for s in spec["scenes"] if s <= sec)
        row = {"second": sec, "scene": spec["scenes"][scene], "speech": None, "expect_call": None, "reply_contains": None,
               "interrupt": spec["interrupt_at"] == sec}
        if sec in placement:
            row.update(speech=dict(spec["speech"])[sec], speech_seconds=placement[sec][1])
        if sec in expect:
            row.update(expect_call=expect[sec][0], reply_contains=expect[sec][1])
        rows.append(row)
        with wave.open(str(out / f"{sec:04d}.wav"), "wb") as w:
            w.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
            w.writeframes((np.clip(timeline[sec * RATE:(sec + 1) * RATE], -1, 1) * 32767).astype("<i2").tobytes())
        scene_at[spec["scenes"][scene]].save(out / f"{sec:04d}.jpg", "JPEG", quality=JPEG_QUALITY, optimize=False, progressive=False)
    meta = {"fixture": name, "work": spec["work"], "seconds": spec["seconds"], "blind": bool(spec.get("blind")),
            "interrupt_at": spec["interrupt_at"], "tags": spec["tags"], "voice": VOICE, "sapi_rate": 1, "sample_rate": RATE,
            "image": list(SIZE), "jpeg_quality": JPEG_QUALITY, "peak": PEAK, "pillow": Image.__version__ if hasattr(Image, "__version__") else None}
    (out / "timeline.json").write_text(json.dumps({"meta": meta, "seconds": rows}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    files = sorted(p for p in out.iterdir() if p.suffix in (".wav", ".jpg"))
    manifest = {**meta, "numpy": np.__version__, "pillow": __import__("PIL").__version__,
                "files": {p.name: {"sha256": sha(p), "bytes": p.stat().st_size} for p in files}}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(out, len(files), "media files")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=Path(".local/fixtures"))
    cli.add_argument("names", nargs="*", default=list(FIXTURES))
    args = cli.parse_args()
    if os.name != "nt":
        sys.exit("Windows SAPI is required")
    for name in args.names:
        if name not in FIXTURES:
            sys.exit("Unknown fixture: " + name)
    with tempfile.TemporaryDirectory() as d:
        for name in args.names:
            build(name, args.out, Path(d))


if __name__ == "__main__":
    main()
