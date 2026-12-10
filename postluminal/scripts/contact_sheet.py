"""Contact sheet of every hand port: reference, port, and their difference times 4, for the owner's visual check."""

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from postluminal.godot_renderer import GodotRenderer
from postluminal.handports import iter_hand_ports
from postluminal.reference import ReferenceRenderer

ROOT = Path(__file__).parents[1]


def main(out_path: Path, work_dir: Path) -> None:
    rows = []
    with ReferenceRenderer() as ref_r, GodotRenderer(ROOT / "godot", work_dir) as godot_r:
        for slug, glsl, port, spec in iter_hand_ports():
            ref = ref_r.render(glsl, spec).frames[1]
            got = godot_r.render(port, spec).frames
            port_frame = got[1] if got else np.zeros_like(ref)
            diff = np.clip(np.abs(ref.astype(int) - port_frame.astype(int)) * 4, 0, 255).astype(np.uint8)
            row = Image.fromarray(np.concatenate([ref, port_frame, diff], axis=1))
            ImageDraw.Draw(row).text((4, 4), slug, fill=(255, 255, 255))
            rows.append(row)
    sheet = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)))
    y = 0
    for row in rows:
        sheet.paste(row, (0, y))
        y += row.height
    sheet.save(out_path)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
