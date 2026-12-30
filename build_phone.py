"""
Copies the shared art into the phone page, so that both versions of the game
show the same characters and the same board:

    python build_phone.py            # after changing characters.json or the board in theme.py
    python build_phone.py --check    # only say whether the page is up to date

The page gets the contents of characters.json and pictures of the empty board as
theme.py draws it (for escape in the corners and at the edge), between the ART:START and ART:END lines of
phone/index.html. Nothing else in the page is touched.
"""
import base64
import io
import json
import os
import re
import sys

import numpy as np
from PIL import Image

import theme

PAGE = os.path.join(theme.HERE, "phone", "index.html")
BLOCK = re.compile(r"/\* ART:START.*?/\* ART:END \*/", re.DOTALL)


def board_png(escape):
    """theme.board_image(escape) as a PNG with a palette, which keeps every colour exact and the file small."""
    image = theme.board_image(escape)
    colours, index = np.unique(image.reshape(-1, 4), axis=0, return_inverse=True)
    picture = Image.fromarray(index.reshape(image.shape[:2]).astype(np.uint8), "P")
    picture.putpalette(colours[:, :3].flatten().tolist())
    out = io.BytesIO()
    picture.save(out, "PNG", optimize=True, transparency=bytes(colours[:, 3].tolist()))
    return out.getvalue()


def art_block():
    def compact(value):
        return json.dumps(value, separators=(",", ":"), ensure_ascii=False)

    art = theme.ART
    characters = ",\n".join(f"  {compact(name)}:{compact(entry)}" for name, entry in art["characters"].items())
    return "\n".join([
        "/* ART:START - written by build_phone.py from characters.json and theme.py. Do not edit it here. */",
        "const ART = {",
        f'"palette":{compact(art["palette"])},',
        f'"defaults":{compact(art["defaults"])},',
        f'"characters":{{\n{characters}\n}},',
        f'"props":{compact(art["props"])}',
        "};",
        "// The empty board, by where the king escapes",
        "const BOARDS = {",
        *(f'"{escape}":"data:image/png;base64,{base64.b64encode(board_png(escape)).decode()}",' for escape in ("corner", "edge")),
        "};",
        "/* ART:END */",
    ])


def main():
    with open(PAGE, encoding="utf-8") as f:
        page = f.read()
    if len(BLOCK.findall(page)) != 1:
        print(f"{PAGE} should contain one ART:START ... ART:END block")
        return 1
    built = BLOCK.sub(lambda _: art_block(), page)
    if built == page:
        print("The phone page is up to date.")
        return 0
    if "--check" in sys.argv[1:]:
        print("The phone page is out of date: run python build_phone.py")
        return 1
    with open(PAGE, "w", encoding="utf-8") as f:
        f.write(built)
    print("Updated the art in the phone page.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
