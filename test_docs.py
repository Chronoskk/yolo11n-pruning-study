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
                target = page.parent / path if path else page
                self.assertTrue(target.is_file(), link)
                if anchor:
                    headings = re.findall(r"^#{1,6} (.+)$", target.read_text(encoding="utf-8"), re.M)
                    self.assertIn(anchor, [re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-")
                                           for h in headings], link)

    def test_social_cards(self):
        import struct
        for name in ("social-preview.png", "social-preview-zh.png"):
            image = ROOT / "assets" / name
            self.assertLess(image.stat().st_size, 1_000_000)
            with image.open("rb") as f:
                self.assertEqual(f.read(8), bytes.fromhex("89504e470d0a1a0a"))
                f.read(8)
                self.assertEqual(struct.unpack(">II", f.read(8)), (1280, 640))

    def test_exchange(self):
        plans = {(r["mode"], r["rule"]): set(r["groups"].split())
                 for r in read("expected") if r["cap"] == "4"}
        for mode in ("direct", "letterbox"):
            self.assertEqual(plans[mode, "mean"], plans[mode, "scale_max"])
        a, b = plans["direct", "global"], plans["direct", "mean"]
        self.assertEqual(a - b, {"7.32"})
        self.assertEqual(b - a, {"7.136"})
        self.assertEqual(len(a & b), 8)

    def test_bilingual_quick_start(self):
        def commands(page):
            text = (ROOT / page).read_text(encoding="utf-8")
            return re.search(r"```sh\n(.*?)\n```", text, re.S).group(1).splitlines()
        expected = ["python replay.py", "python -m unittest -v test_board_report",
                    "python -m jetson.pilot", "python -m unittest -v"]
        for name in ("README.md", "README_CN.md"):
            self.assertEqual(commands(name), expected)

    def test_landing_pages(self):
        rerun = read("jetson-rerun/summary")[1:]
        best = min(rerun, key=lambda r: float(r["delta_pct"]))
        self.assertEqual(best["model"], "d4g")
        for file, lang in [("README.md", ""), ("README_CN.md", "-zh")]:
            text = (ROOT / file).read_text(encoding="utf-8")
            self.assertIn(f"(assets/cover{lang}.png)", text)
            self.assertEqual(len(re.findall(r"\]\(#", text)), 5)
            self.assertEqual(text.count("<summary>"), 6)
            self.assertEqual(text.count("</details>"), 6)
            visible = re.sub(r"<details>.*?</details>", "", text, flags=re.S)
            self.assertEqual(visible.count(".gif)"), 1)
            self.assertIn(f"(assets/pruning{lang}.gif)", visible)
            self.assertEqual(text.count(".gif)"), 5)
            self.assertIn(f"{abs(float(best['delta_pct'])):.3f}% | {best['hits']}", visible)

    def test_reported_results(self):
        # Keep both language editions aligned with the archived paper summaries.
        budget = next(r for r in read("budget") if r["cap_pct"] == "4")
        official = {r["model"]: r["ap_pct"] for r in read("official")}
        timing = read("timing")[1:]
        fastest = min(timing, key=lambda r: float(r["delta_pct"]))
        self.assertEqual(fastest["model"], "D1 X")
        self.assertEqual(fastest["hits"], "1/5")
        for page in ("README.md", "README_CN.md"):
            text = (ROOT / page).read_text(encoding="utf-8")
            rows = [line.split("|")[2:5] for line in text.splitlines() if "AP (%) |" in line]
            expected = [[budget[f"{mode}_{rule}"] for rule in "GMX"] for mode in "DL"]
            for mode in ("Direct", "Letterbox"):
                shared = official[mode+" mean / scale-max"]
                expected.append([official[mode+" global"], shared, shared])
            self.assertEqual([[cell.strip() for cell in row] for row in rows], expected)
            self.assertIn(official["Baseline"]+"%", text)
            self.assertIn(fastest["delta_pct"].lstrip("-")+"%", text)
