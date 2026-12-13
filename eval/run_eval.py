"""Offline hold-out evaluation; writes eval/results.json (gitignored)."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from rentlens.cli import evaluate  # noqa: E402


def main() -> int:
    result = evaluate()
    out = Path(__file__).with_name("results.json")
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    assert result["r2"] > 0.90, "R2 below threshold"
    assert result["mape_pct"] < 12, "MAPE above threshold"
    print("evaluation thresholds passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
