"""Draw the per-task comparison from the same JSON file used for the README."""

import argparse
import json
from html import escape
from pathlib import Path

from engine import PRESETS


def chart(report):
    def ranking(row):
        scores = row[1]["direct"]
        return (scores["passed"] + scores["additional_passed"], row[1]["median_decode_tps"])

    rows = sorted(report["models"].items(), key=ranking, reverse=True)
    height = 226 + len(rows) * 98
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1190 {height}" role="img">',
        "<title>Local inference checks by model and response mode</title>",
        (
            "<desc>Each column is one task. Copper dots are correct and crosses are misses. "
            "The first six tasks are the original checks.</desc>"
        ),
        f'<rect width="1190" height="{height}" rx="16" fill="#101114"/>',
        '<g font-family="system-ui, sans-serif" fill="#f6f3ea">',
    ]

    def label(x, y, content, size=15, color="#f6f3ea", anchor="start"):
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}">'
            f"{escape(str(content))}</text>"
        )

    label(30, 46, "Which answers passed?", 29)
    label(30, 78, "Strict matches across 18 CPU tasks", 17, "#b2b4c0")
    label(323, 112, "ORIGINAL SIX", 14, "#ff9b66")
    label(583, 112, "ADDITIONAL TWELVE", 14, "#ff9b66")
    label(1128, 112, "TOTAL", 14, "#ff9b66", "middle")
    for col in range(18):
        x = 340 + 40 * col + (20 if col >= 6 else 0)
        label(x, 139, f"{col + 1:02}", 13, "#b2b4c0", "middle")
    for row, (name, data) in enumerate(rows):
        y = 156 + row * 98
        parts.append(f'<path d="M30 {y}h1130" stroke="#33353a"/>')
        label(30, y + 52, PRESETS[name].label, 17)
        for mode, scores, cy in [("Standard", data, y + 31), ("Direct", data["direct"], y + 67)]:
            label(221, cy + 5, mode, 15, "#b2b4c0")
            checks = scores["checks"] + scores["additional_checks"]
            for col, result in enumerate(checks):
                x = 340 + 40 * col + (20 if col >= 6 else 0)
                if result["pass"]:
                    parts.append(f'<circle cx="{x}" cy="{cy}" r="8" fill="#ff9b66"/>')
                else:
                    parts.append(
                        f'<path d="M{x - 5} {cy - 5}l10 10m0 -10l-10 10" stroke="#979eac" stroke-width="2.5"/>'
                    )
            label(1128, cy + 6, f"{sum(r['pass'] for r in checks)}/18", 17, anchor="middle")
    label(
        30,
        height - 27,
        "Dot = pass     × = miss     ·     Task order follows the checks and additional_checks arrays in local-results.json.",
        15,
        "#b2b4c0",
    )
    parts.append("</g></svg>")
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("local-results.json"))
    parser.add_argument("--output", type=Path, default=Path("docs/benchmark.svg"))
    args = parser.parse_args()
    args.output.write_text(chart(json.loads(args.input.read_text(encoding="utf-8"))), encoding="utf-8")
