"""Draw docs/architecture.png — pipeline structure picture (Mustafa's rule)."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

W, H = 1600, 900
img = Image.new("RGB", (W, H), (18, 24, 38))
d = ImageDraw.Draw(img)
FB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FR = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
title = ImageFont.truetype(FB, 44)
head = ImageFont.truetype(FB, 20)
body = ImageFont.truetype(FR, 22)
small = ImageFont.truetype(FR, 16)

d.text((W // 2, 55), "Live Voice Translator v2 — Architecture (Rust + Python models)", font=title,
       fill=(255, 255, 255), anchor="mm")
d.text((W // 2, 105), "Mustafa speaks Arabic  →  Google Meet hears English",
       font=body, fill=(160, 190, 230), anchor="mm")

boxes = [
    ("1 MICROPHONE", "Mustafa speaks\nArabic (real mic)", (46, 120, 90)),
    ("2 RUST CORE", "capture + VAD 350ms\nspeculative STT", (180, 80, 40)),
    ("3 SPEECH→TEXT", "faster-whisper base\nArabic, beam=1 int8", (30, 90, 150)),
    ("4 TRANSLATE", "CTranslate2 beam=1\nArabic → English", (30, 90, 150)),
    ("5 TEXT→SPEECH", "Piper low voice\nclause streaming", (120, 70, 140)),
    ("6 VIRTUAL MIC", "PipeWire/PulseAudio\nnull-sink + remap", (170, 100, 30)),
    ("7 GOOGLE MEET", "Microphone:\nLVT Virtual Mic", (170, 100, 30)),
]
bw, bh, gap, y = 196, 190, 18, 220
x0 = (W - (len(boxes) * bw + (len(boxes) - 1) * gap)) // 2
for i, (h, b, color) in enumerate(boxes):
    x = x0 + i * (bw + gap)
    d.rounded_rectangle([x, y, x + bw, y + bh], 18, fill=color,
                        outline=(255, 255, 255), width=2)
    d.text((x + bw // 2, y + 38), h, font=head, fill=(255, 255, 255), anchor="mm")
    for j, line in enumerate(b.split("\n")):
        d.text((x + bw // 2, y + 92 + j * 30), line, font=small,
               fill=(235, 240, 250), anchor="mm")
    if i < len(boxes) - 1:
        ax = x + bw + 2
        d.line([ax, y + bh // 2, ax + gap - 4, y + bh // 2],
               fill=(255, 210, 90), width=5)
        d.polygon([(ax + gap - 4, y + bh // 2 - 8), (ax + gap - 4, y + bh // 2 + 8),
                   (ax + gap + 4, y + bh // 2)], fill=(255, 210, 90))

# Transcript strip
y2 = 490
d.rounded_rectangle([x0, y2, W - x0, y2 + 120], 18, fill=(28, 36, 54),
                    outline=(110, 150, 210), width=2)
d.text((W // 2, y2 + 32), "GUI / CLI shows live transcript for verification",
       font=head, fill=(255, 255, 255), anchor="mm")
d.text((W // 2, y2 + 78), "[Arabic text]   →   [English text]   →   spoken into Meet",
       font=body, fill=(190, 215, 245), anchor="mm")

notes = [
    "Latency target ~1s: partial STT while speaking + speculative start + clause streaming.",
    "Rust = capture/VAD/orchestration/playback. Models (STT/MT/TTS) dominate latency.",
    "Fully offline after one-time model download. No cloud, no fees. Modes: turbo/fast/quality.",
    "Privacy: tell the other party the translation is automated.",
    "v2 upgrade: clone Mustafa's own voice from a 1-minute sample (XTTS/OpenVoice).",
]
for i, n in enumerate(notes):
    d.text((x0 + 10, 670 + i * 46), "•  " + n, font=body, fill=(220, 228, 240))

out = Path(__file__).parent / "architecture.png"
img.save(out)
print(out)
