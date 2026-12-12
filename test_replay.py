import unittest

from replay import BASE, ranks, select


def group(layer, start, cost, width=32):
    return dict(layer=str(layer), start=str(start), cost=cost, width=width)


class SelectionTests(unittest.TestCase):
    def test_average_ties(self):
        self.assertEqual(ranks([3, 1, 1, 2]), [4, 1.5, 1.5, 3])

    def test_numeric_tie_break(self):
        rows = [group(10, 0, 5), group(2, 16, 5), group(2, 8, 5)]
        self.assertEqual(select(rows, [1, 1, 1], 1)[0], ["2.8", "2.16", "10.0"])

    def test_skip_saturated_edge(self):
        rows = [group(1, 0, 5, 16), group(1, 8, 5, 16), group(3, 0, 5)]
        self.assertEqual(select(rows, [1, 2, 3], 1), (["1.0", "3.0"], BASE - 10))

    def test_no_backfill(self):
        rows = [group(1, 0, 10), group(2, 0, BASE // 100), group(3, 0, 1)]
        self.assertEqual(select(rows, [1, 2, 3], 1), (["1.0"], BASE - 10))


if __name__ == "__main__":
    unittest.main()
