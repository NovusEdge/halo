"""Contact sheet of filtered generator items, train and eval, labelled with id, parts and constructs. Run in the render
image: python scripts/gen_sheet.py results/gen_sheet.png [seed] [count per split]."""

import sys
import tempfile
from pathlib import Path

from postluminal.evalsets import contact_sheet
from postluminal.gen.filter import generate_items
from postluminal.refcache import RefCache

COLUMNS = 4


def main(out_path: Path, seed: int, count: int) -> None:
    cache = RefCache(Path(tempfile.mkdtemp()))
    items = []
    for split in ("train", "eval"):
        kept, _, _ = generate_items(split, seed, count, workers=2, cache=cache)
        items.extend(kept)
    contact_sheet(items, out_path, cache, columns=COLUMNS)
    print(out_path, len(items), "tiles")


if __name__ == "__main__":
    main(
        Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 9, int(sys.argv[3]) if len(sys.argv) > 3 else 12
    )
