"""Documentation checks included in the standard unittest discovery run."""
import re
import unittest
from pathlib import Path
from xml.etree import ElementTree

import figures
from replay import read

ROOT = Path(__file__).resolve().parent


class DocumentationTests(unittest.TestCase):
    def test_figures_match_data(self):
        for name, svg in figures.figures().items():
            with self.subTest(name=name):
                self.assertEqual((figures.OUT / name).read_text(encoding="utf-8"), svg)
                ElementTree.fromstring(svg)

    def test_local_links(self):
        for page in [*ROOT.glob("*.md"), *(ROOT / "docs").glob("*.md")]:
            for link in re.findall(r"\]\(([^)]+)\)", page.read_text(encoding="utf-8")):
                if link.startswith("https://"):
                    continue
                path, _, anchor = link.partition("#")
                target = page.parent / path
                self.assertTrue(target.is_file(), link)
                if anchor:
                    self.assertIn("## " + anchor, target.read_text(encoding="utf-8").lower())

    def test_exchange(self):
        plans = {(r["mode"], r["rule"]): set(r["groups"].split())
                 for r in read("expected") if r["cap"] == "4"}
        for mode in ("direct", "letterbox"):
            self.assertEqual(plans[mode, "mean"], plans[mode, "scale_max"])
        a, b = plans["direct", "global"], plans["direct", "mean"]
        self.assertEqual(a - b, {"7.32"})
        self.assertEqual(b - a, {"7.136"})
        self.assertEqual(len(a & b), 8)
