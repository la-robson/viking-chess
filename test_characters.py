"""
Tests for the characters (characters.json), the choice of characters, and the
copy of the art in the phone page.

Run with:  python -m unittest test_characters
"""
import glob
import io
import json
import os
import random
import shutil
import subprocess
import tempfile
import unittest

import numpy as np
from PIL import Image

import build_phone
import theme

MOODS = ("blink", "happy", "dizzy")


def lightness(image):
    """Mean perceived lightness (CIE L*, 0 black to 100 white) of the solid pixels of a sprite."""
    colours = image[image[..., 3] > 0][:, :3] / 255.0
    linear = np.where(colours <= 0.04045, colours / 12.92, ((colours + 0.055) / 1.055) ** 2.4)
    luminance = linear @ np.array([0.2126, 0.7152, 0.0722])
    return float(np.mean(116 * np.cbrt(np.maximum(luminance, 0.008856)) - 16))


def find_node():
    installed = sorted(glob.glob(os.path.expanduser("~/.nvm/versions/node/*/bin/node")))
    return shutil.which("node") or (installed[-1] if installed else None)


class SpriteTests(unittest.TestCase):
    def test_sprites_are_16_by_16_and_use_the_palette(self):
        for name, entry in theme.CHARACTERS.items():
            with self.subTest(character=name):
                self.assertEqual(len(entry["sprite"]), 16)
                self.assertEqual({len(row) for row in entry["sprite"]}, {16})
                self.assertLessEqual(set("".join(entry["sprite"])), set(theme.LEGEND) | {"."})
        for colour in theme.LEGEND.values():
            self.assertRegex(colour, r"^#[0-9a-f]{6}$")

    def test_every_character_has_every_expression(self):
        for name, entry in theme.CHARACTERS.items():
            self.assertEqual(set(entry["faces"]), set(MOODS), name)
            for mood, face in entry["faces"].items():
                with self.subTest(character=name, mood=mood):
                    self.assertEqual(len({len(row) for row in face["rows"]}), 1)
                    self.assertLessEqual(face["left"] + len(face["rows"][0]), 16)
                    self.assertLessEqual(face["top"] + len(face["rows"]), 16)
                    self.assertLessEqual(set("".join(face["rows"])), set(theme.LEGEND) | {"."})
            faces = {theme.sprite(name, mood).tobytes() for mood in (None, *MOODS)}
            self.assertEqual(len(faces), 4, f"{name} has two expressions that look the same")

    def test_each_side_has_a_choice_and_words_for_it(self):
        for side in ("attacker", "defender", "king"):
            self.assertGreaterEqual(len(theme.roster(side)), 4)
            self.assertIn(theme.DEFAULT_CAST[side], theme.roster(side))
        for name, entry in theme.CHARACTERS.items():
            self.assertTrue(entry["name"] and entry["one"], name)
            self.assertEqual("many" in entry, entry["side"] != "king", name)

    def test_sides_can_be_told_apart_without_colour(self):
        # Attackers are dark and defenders pale, whichever two are picked.
        darkest_defender = min(lightness(theme.sprite(name)) for name in theme.roster("defender"))
        palest_attacker = max(lightness(theme.sprite(name)) for name in theme.roster("attacker"))
        self.assertGreater(darkest_defender - palest_attacker, 8)

    def test_kings_are_larger_and_rimmed(self):
        for name in theme.CHARACTERS:
            size = 18 if name in theme.roster("king") else 16
            self.assertEqual(theme.sprite(name).shape, (size, size, 4), name)

    def test_defaults_are_the_original_three(self):
        self.assertEqual(theme.DEFAULT_CAST, {"attacker": "bug", "defender": "robot", "king": "sunflower"})


class CastTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = os.path.join(folder.name, "settings.json")
        self.addCleanup(theme.use_cast, theme.current_cast())
        theme.use_cast(theme.DEFAULT_CAST)

    def write(self, text):
        with open(self.path, "w", encoding="utf-8") as f:
            f.write(text)

    def test_choice_changes_the_pieces(self):
        theme.use_cast({"attacker": "mole", "defender": "frog", "king": "rose"})
        self.assertEqual(theme.PIECE_SPRITES, {theme.ATTACKER: "mole", theme.DEFENDER: "frog", theme.KING: "rose"})
        self.assertTrue(np.array_equal(theme.piece_sprite(theme.KING, "happy"), theme.sprite("rose", "happy")))
        self.assertEqual(theme.piece_name(theme.ATTACKER, many=True), "moles")

    def test_settings_round_trip_and_keep_other_settings(self):
        self.write('{"volume": 3}')
        choice = {"attacker": "ant", "defender": "gnome", "king": "viking"}
        self.assertTrue(theme.save_cast(choice, self.path))
        self.assertEqual(theme.load_cast(self.path), choice)
        with open(self.path, encoding="utf-8") as f:
            self.assertEqual(json.load(f)["volume"], 3)
        self.assertEqual(os.listdir(os.path.dirname(self.path)), ["settings.json"])

    def test_missing_or_damaged_settings_give_the_defaults(self):
        self.assertEqual(theme.load_cast(self.path), theme.DEFAULT_CAST)
        for text in ("", "{", "[]", "null", '{"characters": 5}', '{"characters": ["ant"]}',
                     '{"characters": {"attacker": ["ant"], "king": null}}', "\x00\x01"):
            with self.subTest(text=text):
                self.write(text)
                self.assertEqual(theme.load_cast(self.path), theme.DEFAULT_CAST)

    def test_unknown_or_misplaced_names_fall_back_one_by_one(self):
        self.write('{"characters": {"attacker": "robot", "defender": "duck", "king": "dragon"}}')
        self.assertEqual(theme.load_cast(self.path), {"attacker": "bug", "defender": "duck", "king": "sunflower"})

    def test_unwritable_settings_are_not_fatal(self):
        self.assertFalse(theme.save_cast(theme.DEFAULT_CAST, os.path.join(self.path, "no", "such", "folder")))

    def test_surprise_always_changes_something(self):
        rng = random.Random(0)
        for _ in range(200):
            choice = theme.random_cast(rng)
            self.assertNotEqual(choice, theme.current_cast())
            self.assertEqual(theme.use_cast(choice), choice)


class PhonePageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(build_phone.PAGE, encoding="utf-8") as f:
            cls.page = f.read()

    def art_in_page(self):
        text = self.page.split("const ART = ", 1)[1].split("\n};", 1)[0] + "\n}"
        return json.loads(text)

    def test_page_has_the_same_art_as_the_desktop(self):
        shared = {key: value for key, value in theme.ART.items() if key != "about"}
        self.assertEqual(self.art_in_page(), shared, "run python build_phone.py")

    def test_page_has_the_same_boards_as_the_desktop(self):
        for escape in ("corner", "edge"):
            data = self.page.split(f'"{escape}":"data:image/png;base64,', 1)[1].split('"', 1)[0]
            picture = np.asarray(Image.open(io.BytesIO(build_phone.base64.b64decode(data))).convert("RGBA"))
            board = theme.board_image(escape)
            solid = board[..., 3] > 0
            self.assertTrue(np.array_equal(picture[..., 3] > 0, solid), "run python build_phone.py")
            self.assertTrue(np.array_equal(picture[solid], board[solid]), "run python build_phone.py")
        self.assertFalse(np.array_equal(theme.board_image("corner"), theme.board_image("edge")))

    def test_page_draws_the_same_pixels_as_the_desktop(self):
        # Runs the page's own spriteRows() and compares every character and expression.
        node = find_node()
        if node is None:
            self.skipTest("node is not installed")
        function = "function spriteRows" + self.page.split("function spriteRows", 1)[1].split("\n}\n", 1)[0] + "\n}"
        jobs = [(name, mood) for name in theme.CHARACTERS for mood in (None, *MOODS)] + [(name, None) for name in theme.ART["props"]]
        script = (f"const ART = {json.dumps(self.art_in_page())};\n{function}\n"
                  f"console.log(JSON.stringify({json.dumps(jobs)}.map(([name, mood]) => spriteRows(name, mood))));")
        output = subprocess.run([node, "-"], input=script, capture_output=True, text=True, timeout=30, check=True).stdout
        for (name, mood), rows in zip(jobs, json.loads(output), strict=True):
            drawn = [[(*theme.hex_to_rgb(colour), 255) if colour else (0, 0, 0, 0) for colour in row] for row in rows]
            self.assertTrue(np.array_equal(np.array(drawn, dtype=np.uint8), theme.sprite(name, mood)), (name, mood))

    def test_page_stands_alone(self):
        # Only engine.js is loaded from outside the page: no web fonts or other hosts.
        self.assertNotRegex(self.page, r"https?://")
        self.assertIn('<script src="engine.js"></script>', self.page)
        self.assertIn('<meta name="claude:search"', self.page)
        self.assertIn("<title>Viking game</title>", self.page)


if __name__ == "__main__":
    unittest.main()
