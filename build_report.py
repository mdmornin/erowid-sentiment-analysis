"""Render data/analysis.json and data/map.json into a self-contained report.html."""
import json
from pathlib import Path

ROOT = Path(__file__).parent
data = json.loads((ROOT / "data" / "analysis.json").read_text(encoding="utf-8"))
data["map"] = json.loads((ROOT / "data" / "map.json").read_text(encoding="utf-8"))
labels_path = ROOT / "factor_labels.json"
data["factor_labels"] = json.loads(labels_path.read_text(encoding="utf-8")) if labels_path.exists() else {}
template = (ROOT / "report_template.html").read_text(encoding="utf-8")
template = template.replace("/*__MAP__*/", (ROOT / "map.js").read_text(encoding="utf-8"))
# "<\/" keeps a title containing a closing script tag from ending the page's script
html = template.replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")).replace("</", "<\\/"))
(ROOT / "report.html").write_text(html, encoding="utf-8")
print("wrote report.html", len(html) // 1024, "KB")
