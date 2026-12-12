"""Compare three development reports against the original ONNX measurements."""
import argparse
import json
import math
from pathlib import Path

from replay import DATA


def check(report, reference):
    if (report["split"] != "dev" or report["images"] != 801
            or report["prediction_count"] != reference["prediction_count"]):
        raise ValueError("Unexpected development split or prediction count")
    for key, value in reference["AP50_95_pct"].items():
        actual = report["AP50_95_pct"][key]
        if not math.isclose(actual, value, rel_tol=0, abs_tol=1e-6):
            raise ValueError(f"{key} AP differs in percentage points: {actual} vs {value}")


if __name__ == "__main__":
    refs = json.loads((DATA/"dev_reference.json").read_text(encoding="utf-8"))
    p = argparse.ArgumentParser(description=__doc__)
    for name in refs:
        p.add_argument("--"+name.replace("_", "-"), type=Path, required=True)
    reports = {}
    for name, path in vars(p.parse_args()).items():
        report = json.loads(path.read_text(encoding="utf-8"))
        check(report, refs[name])
        reports[name] = report["AP50_95_pct"]
        print(name, report["prediction_count"], reports[name])
    print("Small AP change (pp):", reports["scale_max"]["small"] - reports["global"]["small"])
