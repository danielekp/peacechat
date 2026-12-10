"""Rebuild the ACL label variants from the original report artwork (Matplotlib and Pillow)."""

from pathlib import Path
import runpy
import sys
import tempfile

from matplotlib import font_manager, pyplot as plt
from matplotlib.text import Text
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[3]
ORIGINAL = ROOT / "output/pdf/claim-framing/figures"
OUTPUT = ROOT / "output/pdf/claim-framing-acl2027/figures"
SOURCES = ROOT / "contextualization/figures"


def vector_labels(source, target, labels, staging):
    """Run the original plot, change text artists only, and preserve the original canvas."""
    filename = SOURCES / (source + ".py")
    prior_args = sys.argv
    try:
        sys.argv = [str(filename), str(staging / source)]
        fig = runpy.run_path(str(filename))["fig"]
    finally:
        sys.argv = prior_args
    seen = set()
    for artist in fig.findobj(Text):
        old = artist.get_text()
        if old in labels:
            artist.set_text(labels[old])
            seen.add(old)
    if seen != labels.keys():
        raise ValueError(f"{source} has missing labels: {labels.keys() - seen}")
    fig.savefig(OUTPUT / target, facecolor="white", metadata={"CreationDate": None})
    plt.close(fig)


def raster_label(image, box, label, size, vertical=False, color="#303030", align="center"):
    """Replace a text-only rectangle in an archived raster; all other pixels stay intact."""
    x0, y0, x1, y1 = box
    width, height = x1 - x0, y1 - y0
    tile = Image.new("RGB", (height, width) if vertical else (width, height), "white")
    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), size)
    draw = ImageDraw.Draw(tile)
    left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
    if right - left > tile.width or bottom - top > tile.height:
        raise ValueError(f"{label} would be clipped in {box}")
    x = -left if align == "left" else (tile.width - right - left) // 2
    draw.text((x, (tile.height - bottom - top) // 2), label, font=font, fill=color)
    if vertical:
        tile = tile.transpose(Image.Transpose.ROTATE_90)
    image.paste(tile, (x0, y0))


def raster_figures():
    axis = "Trained–rival margin (nats)"
    for name in ("neutral-dose", "entity-tier", "test-frames", "wrong-subject"):
        with Image.open(ORIGINAL / (name + ".png")) as im:
            image = im.convert("RGB")
            dpi = im.info["dpi"]
        if name in {"neutral-dose", "entity-tier"}:
            # Retain the legend's original symbols, including their colors and line styles.
            for start, stop, label in [
                (196, 452, "C (filler)"), (556, 867, "R (bare assertion)"),
                (970, 1275, "X (named report)"), (1374, 1870, "E (anonymous frame)"),
            ]:
                raster_label(image, (start, 23, stop, 62), label, 30, align="left")
            left = 60 if name == "neutral-dose" else 31
            raster_label(image, (left, 65, left + 33, 646), axis, 30, vertical=True)
        elif name == "test-frames":
            # The manuscript crops the title strip and carries its own caption.
            image.paste("white", (0, 15, image.width, 82))
            raster_label(image, (30, 128, 64, 710), axis, 30, vertical=True)
            raster_label(image, (140, 695, 579, 736), "Named-report frame (X)", 29)
            raster_label(image, (600, 695, 1002, 736), "Anonymous frame (E)", 29)
        else:
            raster_label(image, (222, 20, 933, 65), "Correct minus wrong subject", 30, align="left")
            raster_label(image, (1132, 20, 1900, 65), "Wrong subject, same relation", 30, align="left")
            raster_label(image, (30, 130, 59, 582), "Margin over control (nats)", 28, vertical=True)
        image.save(OUTPUT / (name + ".png"), dpi=dpi)


if __name__ == "__main__":
    raster_figures()
    with tempfile.TemporaryDirectory() as scratch:
        temp = Path(scratch)
        vector_labels("fig_2_4_belief_by_frequency", "qa-dose.pdf", {
            "After 3a": "Real-fact QA", "After 3b": "Mixed QA",
            "10% of the facts shown": "175 injected subjects shown",
            "belief, arm − C (log-odds)": "margin over control (nats)",
        }, temp)
        vector_labels("fig_2_2_attention_blocking", "attention.pdf", {
            "every claim token": "all later queries",
            "framed belief, nothing blocked:": "unblocked framed margin:",
            "framed belief removed (log-odds)": "decrease in framed margin (nats)",
        }, temp)
        vector_labels("fig_1_2_2_blocking_patching", "fig_1_2_2_blocking_patching.pdf", {
            "belief lost": "margin loss", "belief gained": "margin gain",
        }, temp)
