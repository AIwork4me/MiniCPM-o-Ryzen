"""MAC_PARITY: replay the Anionex M5 Pro benchmark's video-tool scenes on this machine.

    python perf/m02/mac_parity.py scenes --ref <dir with the Mac repo files at de75227> --out perf/m02/parity
    python perf/m02/mac_parity.py packet mp-math --out .local/m02/packets [--voice "Microsoft Huihui Desktop"]

`scenes` copies the Mac omni session.init (system prompt segments, tools, max_slice_nums=2) from
benchmarks/sessions.json into perf/m02/parity/<scene>.json together with the frame plan of
benchmarks/casebook.py (card.jpg throughout, signal.jpg for the 'active' case from its signal index)
and the spoken spans of measurements.json / sessions.json.
`packet` synthesises the question audio offline with Windows' own System.Speech voice (zh-CN), cuts
it into 1 s units and writes the replay packet (float32 16 kHz audio + one 640x480 JPEG per unit).
The audio is therefore an APPROXIMATION of the Mac run (which used a voxcpm voice): every result from
these packets must be labelled audio_approx=true; images, prompt, tools and geometry are exact.
"""
import argparse
import base64
import hashlib
import json
import math
import struct
import subprocess as sp
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCENES = {  # our id -> (Mac session key, expected frames from measurements.json)
    "mp-screen": ("screen-fc", 15),
    "mp-math": ("math-fc", 19),
    "mp-story": ("story-fc", 20),
    "mp-active": ("active-fc", 20),
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def scenes(ref, out):
    ref, out = Path(ref), Path(out)
    sessions = json.loads((ref / "benchmarks_sessions.json").read_text(encoding="utf-8"))
    measurements = json.loads((ref / "benchmarks_results_m5-pro-48gb_measurements.json").read_text(encoding="utf-8"))
    payload = sessions["omni"]["fc"]["payload"]
    hashes = {"card.jpg": sha(ref / "benchmarks_inputs_card.jpg"), "signal.jpg": sha(ref / "benchmarks_inputs_signal.jpg")}
    out.mkdir(parents=True, exist_ok=True)
    for ours, (key, frames) in SCENES.items():
        case = measurements["sessions"][key]["case"]
        signal = case.get("signal_index")
        plan = ["signal.jpg" if (ours == "mp-active" and i >= signal) else "card.jpg" for i in range(frames)]
        scene = {"id": ours, "mac_session": key, "title": f"MAC_PARITY {key}: {case['spans'][0]['text'][:24]}…",
                 "max_slice_nums": payload["max_slice_nums"], "segments": payload["system"]["segments"], "tools": payload["system"]["tools"],
                 "plainSystemPrompt": sessions["omni"]["plain"]["payload"]["system_prompt"],
                 "frames": frames, "frame_plan": plan, "image_sha256": hashes, "spans": case["spans"],
                 "mac_input_sha256": case["input_sha256"], "audio_approx": True,
                 "source": "Anionex/mac-inference-recipes de75227 benchmarks/sessions.json + casebook.py + results/m5-pro-48gb/measurements.json"}
        (out / f"{ours}.json").write_text(json.dumps(scene, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print("wrote", out / f"{ours}.json", "frames", frames, "spans", [s["text"][:12] for s in case["spans"]])


def tts(text, wav_path, voice):
    ps = ("Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
          f"$s.SelectVoice('{voice}'); $f = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono); "
          f"$s.SetOutputToWaveFile('{wav_path}', $f); $s.Speak('{text}'); $s.Dispose()")
    sp.run(["powershell", "-NoProfile", "-Command", ps], check=True, capture_output=True)


def read_wav(path):
    with wave.open(str(path), "rb") as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2), "16 kHz mono PCM16 required"
        return [struct.unpack("<h", w.readframes(1))[0] / 32768.0 for _ in range(w.getnframes())]


def packet(scene_id, out, voice, work_dir):
    scene = json.loads((ROOT / "perf/m02/parity" / f"{scene_id}.json").read_text(encoding="utf-8"))
    ref = ROOT / ".local/m02/ref/mac"
    for name, digest in scene["image_sha256"].items():
        assert sha(ref / f"benchmarks_inputs_{name}") == digest, f"{name} differs from the Mac reference"
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    total = scene["frames"] * 16000
    pcm = [0.0] * total
    for n, span in enumerate(scene["spans"]):
        path = work_dir / f"{scene_id}-{n}.wav"
        tts(span["text"], str(path), voice)
        samples = read_wav(path)
        start = int(span["start_s"] * 16000)
        # keep the Mac timing: the sentence starts where it did on the Mac; if our voice is slower
        # than the Mac's, the tail is cut at the next span (the Mac span end)
        limit = int(span["end_s"] * 16000) if n + 1 < len(scene["spans"]) else total
        room = limit - start
        cut = len(samples) > room
        for i, v in enumerate(samples[:room]):
            pcm[start + i] = v
        print(f"span {n}: {len(samples)/16000:.2f}s of speech at {span['start_s']}s" + (" (cut to the Mac span)" if cut else ""))
    units = []
    for i in range(scene["frames"]):
        audio = struct.pack("<%df" % 16000, *pcm[i * 16000:(i + 1) * 16000])
        units.append({"input_id": f"u{i:04d}", "audio": base64.b64encode(audio).decode("ascii"),
                      "video_frames": [base64.b64encode((ref / f"benchmarks_inputs_{scene['frame_plan'][i]}").read_bytes()).decode("ascii")]})
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(units, ensure_ascii=False, separators=(",", ":")).encode()
    out.write_bytes(raw)
    meta = {"scene": scene_id, "mac_session": scene["mac_session"], "units": len(units), "voice": voice, "audio_approx": True,
            "max_slice_nums": scene["max_slice_nums"], "packet": out.name, "packet_sha256": hashlib.sha256(raw).hexdigest(),
            "mac_input_sha256": scene["mac_input_sha256"], "speech_seconds": round(sum(abs(v) > 1e-4 for v in pcm) / 16000, 2)}
    (out.with_suffix(".meta.json")).write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("scenes")
    a.add_argument("--ref", required=True)
    a.add_argument("--out", default=ROOT / "perf/m02/parity")
    b = sub.add_parser("packet")
    b.add_argument("scene", choices=sorted(SCENES))
    b.add_argument("--out", required=True)
    b.add_argument("--voice", default="Microsoft Huihui Desktop")
    b.add_argument("--work", default=ROOT / ".local/m02/parity")
    args = ap.parse_args()
    if args.cmd == "scenes":
        scenes(args.ref, args.out)
    else:
        packet(args.scene, args.out, args.voice, args.work)


if __name__ == "__main__":
    main()
