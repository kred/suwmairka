#!/usr/bin/env python3
"""Generate desktop app icons for PCB Rebuild (Pillow only).

Outputs AppIcon.ico for Windows and, when iconutil is available, AppIcon.icns
for macOS. Linux builds use the runtime QIcon / themed window icon.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

S = 1024


def rr(draw: ImageDraw.ImageDraw, box, radius, fill=None, outline=None, width=1):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def render_master() -> Image.Image:
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    # Soft outer shadow
    shadow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    rr(sd, (118, 132, 906, 920), 190, fill=(0, 0, 0, 150))
    shadow = shadow.filter(ImageFilter.GaussianBlur(34))
    img.alpha_composite(shadow)

    # Dark navy rounded tile with a subtle vertical gradient
    tile = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    td = ImageDraw.Draw(tile)
    rr(td, (112, 104, 912, 904), 196, fill=(11, 20, 35, 255))
    grad = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    gd = ImageDraw.Draw(grad)
    for y in range(104, 904):
        t = (y - 104) / 800
        r = int(19 + (8 - 19) * t)
        g = int(35 + (15 - 35) * t)
        b = int(58 + (28 - 58) * t)
        gd.line([(112, y), (912, y)], fill=(r, g, b, 255))
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle((112, 104, 912, 904), radius=196, fill=255)
    tile.paste(grad, (0, 0), mask)
    img.alpha_composite(tile)

    # Subtle inner rim + green/cyan glow
    d = ImageDraw.Draw(img)
    rr(d, (114, 106, 910, 902), 194, outline=(52, 211, 153, 70), width=4)

    # PCB board outline (green) with clipped corner detail
    board_pts = [(300, 356), (724, 356), (756, 388), (756, 652), (300, 652), (300, 388)]
    # translucent board fill
    overlay = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    od.polygon(board_pts, fill=(52, 211, 153, 30))
    img.alpha_composite(overlay)
    d = ImageDraw.Draw(img)
    d.line(board_pts + [board_pts[0]], fill=(52, 211, 153, 255), width=22, joint="curve")
    # Pad glow
    glow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    gd2 = ImageDraw.Draw(glow)
    for cx, cy in [(388, 446), (668, 562)]:
        gd2.ellipse((cx - 70, cy - 70, cx + 70, cy + 70), fill=(251, 191, 36, 110))
    glow = glow.filter(ImageFilter.GaussianBlur(26))
    img.alpha_composite(glow)

    # Gold holes + pins
    d = ImageDraw.Draw(img)
    for cx, cy in [(388, 446), (668, 562)]:
        d.ellipse((cx - 48, cy - 48, cx + 48, cy + 48), fill=(251, 191, 36, 255))
        d.ellipse((cx - 20, cy - 20, cx + 20, cy + 20), fill=(11, 20, 35, 255))
        d.ellipse((cx - 47, cy - 47, cx + 47, cy + 47), outline=(254, 243, 199, 225), width=5)
    # Circuit traces
    d.line([(388, 446), (520, 446), (590, 516), (668, 562)], fill=(250, 204, 121, 230), width=12, joint="curve")
    d.line([(388, 446), (328, 446), (328, 520), (430, 520)], fill=(250, 204, 121, 150), width=8, joint="curve")
    d.ellipse((420, 510, 442, 532), fill=(250, 204, 121, 230))
    # Small cyan measurement tick marks (caliper cue)
    d.line([(286, 700), (770, 700)], fill=(56, 189, 248, 215), width=10)
    for x in (286, 528, 770):
        d.line([(x, 682), (x, 718)], fill=(56, 189, 248, 230), width=10)
    return img


def main() -> int:
    out_dir = Path(sys.argv[1] if len(sys.argv) > 1 else ".tmp/app_icon")
    out_dir.mkdir(parents=True, exist_ok=True)
    master = render_master()
    # Windows .ico is generated on every platform.
    ico = out_dir / "AppIcon.ico"
    master.save(ico, format="ICO", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    iconutil = shutil.which("iconutil")
    if sys.platform == "darwin" and iconutil:
        iconset = out_dir / "AppIcon.iconset"
        if iconset.exists():
            for p in iconset.iterdir():
                p.unlink()
        iconset.mkdir(parents=True, exist_ok=True)
        specs = [
            (16, 1), (16, 2), (32, 1), (32, 2), (128, 1), (128, 2),
            (256, 1), (256, 2), (512, 1), (512, 2),
        ]
        for base, scale in specs:
            size = base * scale
            name = f"icon_{base}x{base}{'@2x' if scale == 2 else ''}.png"
            master.resize((size, size), Image.LANCZOS).save(iconset / name)
        icns = out_dir / "AppIcon.icns"
        subprocess.run([iconutil, "-c", "icns", str(iconset), "-o", str(icns)], check=True)
        print(icns)
    print(ico)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
