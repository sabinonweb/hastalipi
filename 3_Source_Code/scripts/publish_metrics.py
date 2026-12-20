"""Copy the measured scores into the website, so the page never shows a number typed by hand."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
metrics = json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))
metrics["video"] = json.loads((ROOT / "results" / "video_test.json").read_text(encoding="utf-8"))["all"]
(ROOT / "website" / "assets" / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False), encoding="utf-8")
