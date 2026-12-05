"""Render data/analysis.json into a self-contained report.html."""
import json
from pathlib import Path

ROOT = Path(__file__).parent
data = json.loads((ROOT / "data" / "analysis.json").read_text(encoding="utf-8"))
labels_path = ROOT / "factor_labels.json"
data["factor_labels"] = json.loads(labels_path.read_text(encoding="utf-8")) if labels_path.exists() else {}
template = (ROOT / "report_template.html").read_text(encoding="utf-8")
html = template.replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
(ROOT / "report.html").write_text(html, encoding="utf-8")
print("wrote report.html", len(html) // 1024, "KB")
