"""2D captions and results card on the photoreal P1 frames, then encode the MP4.

Inputs: renders_real/frame_####.png (make_clip_real.py, may be rendered with a frame step) and captions.json
(written by make_clip_real.py from the same video_data.json, so every number matches the simulation).

Run:  python 07_video/composite_real.py   -> 07_video/out_real/####.png and 07_video/p1_ai_beams_austin_real.mp4
"""
import json
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
CAP = {int(k): v for k, v in json.load(open(HERE / "captions.json")).items()}
W, H, N = 1920, 1080, 1800
S6 = 1561                                         # results card (same timeline as make_clip_real.py)
FONT, FONT_B = "C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/segoeuib.ttf"
INK, SUB = (245, 246, 248), (196, 202, 212)
ORANGE = (255, 140, 40)
PANEL, PANEL_A = (12, 15, 22), 200
FOOT = ("Simulation  ·  buildings: City of Austin open data / © OpenStreetMap  ·  aerial imagery: USDA NAIP  ·  "
        "ray-traced with NVIDIA Sionna RT  ·  rendered in Blender Cycles")


def font(size, bold=False):
    return ImageFont.truetype(FONT_B if bold else FONT, size)


def panel(img, box, a, radius=24):
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    x0, y0, x1, y1 = box
    d.rounded_rectangle((x0 + 6, y0 + 8, x1 + 6, y1 + 8), radius, fill=(0, 0, 0, int(40 * a)))
    d.rounded_rectangle(box, radius, fill=(*PANEL, int(PANEL_A * a)))
    img.alpha_composite(ov)


def text(img, xy, s, f, color, a=1.0, anchor="la"):
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(ov).text(xy, s, font=f, fill=(*color, int(255 * a)), anchor=anchor)
    img.alpha_composite(ov)


def section_alpha(f, ramp=10):
    """Fade the caption in/out where its headline changes."""
    head = CAP[f]["head"]
    a0 = next((k for k in range(f, max(0, f - ramp) - 1, -1) if k < 1 or CAP.get(k, {}).get("head") != head), None)
    a1 = next((k for k in range(f, min(N, f + ramp) + 1) if CAP.get(k, {}).get("head") != head), None)
    a = 1.0
    if a0 is not None:
        a = min(a, (f - a0) / ramp)
    if a1 is not None:
        a = min(a, (a1 - f) / ramp)
    return max(0.0, a)


def draw(img, f):
    t = CAP[f]
    if t["head"]:
        a = section_alpha(f)
        fh, fs = font(52, True), font(32)
        w = max(fh.getlength(t["head"]), fs.getlength(t["sub"]) if t["sub"] else 0) + 80
        panel(img, (50, 44, 50 + w, 44 + (170 if t["sub"] else 110)), a)
        text(img, (90, 70), t["head"], fh, INK, a)
        if t["sub"]:
            text(img, (90, 148), t["sub"], fs, SUB, a)
    if t["count"]:
        fc = font(40, True)
        w = fc.getlength(t["count"]) + 70
        panel(img, (50, H - 150, 50 + w, H - 72), 1.0)
        text(img, (85, H - 111), t["count"], fc, ORANGE, anchor="lm")
    if t["status"]:
        fst = font(36, True)
        w = fst.getlength(t["status"]) + 70
        good = "missed" not in t["status"]
        wc = font(40, True).getlength(t["count"]) + 70 if t["count"] else 0
        y = H - 150 if 50 + wc + 30 + w < W - 50 else H - 240      # stack above the counter if they would touch
        panel(img, (W - 50 - w, y, W - 50, y + 78), 1.0)
        text(img, (W - 85, y + 39), t["status"], fst, (90, 220, 120) if good else (255, 110, 90), anchor="rm")
    if f >= S6 and t["c1"]:
        a = min(1.0, (f - S6) / 30)
        panel(img, (220, 190, W - 220, H - 190), a, radius=36)
        text(img, (W / 2, 300), "AI beam selection in the Austin twin", font(44, True), INK, a, anchor="mm")
        for k, y in (("c1", 420), ("c2", 530), ("c3", 640)):
            text(img, (W / 2, y), t[k], font(66, True), ORANGE, a, anchor="mm")
        for i, line in enumerate(t["c4"].split("  |  Simulation")):
            text(img, (W / 2, 760 + 46 * i), line if i == 0 else "Simulation" + line, font(28), SUB, a, anchor="mm")
    ff = font(20)
    fw = ff.getlength(FOOT)
    panel(img, (W - 56 - fw, H - 46, W - 28, H - 12), 0.75, radius=10)
    text(img, (W - 42, H - 29), FOOT, ff, (225, 228, 235), 0.95, anchor="rm")


def main():
    src, out = HERE / "renders_real", HERE / "out_real"
    out.mkdir(exist_ok=True)
    last = None
    for f in range(1, N + 1):
        p = src / f"frame_{f:04d}.png"
        if p.exists() and p.stat().st_size > 0:
            last = p
        if last is None:
            continue
        img = Image.open(last).convert("RGBA")
        if img.size != (W, H):
            img = img.resize((W, H), Image.LANCZOS)
        draw(img, f)
        img.convert("RGB").save(out / f"{f:04d}.png")
    mp4 = HERE / "p1_ai_beams_austin_real.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "30", "-i", str(out / "%04d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(mp4)], check=True)
    print("wrote", mp4)


if __name__ == "__main__":
    main()
