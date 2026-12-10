"""Fill REPORT.template.md with table fragments and numbers produced by report_tables.py.

Usage: python assemble_report.py TEMPLATE FRAGMENT_DIR OUTPUT
  {{table:name}}             inserts FRAGMENT_DIR/name.md
  {{n:key.path|fmt}}         looks key.path up in numbers.json; fmt is one of
                             s2 (signed, 2 decimals), u2 (unsigned), e1 (scientific), ci2 (signed mean [lo, hi]), int
An unknown placeholder is an error, so prose numbers cannot silently drift from the tables.
"""
import json
import re
import sys
from pathlib import Path


def lookup(numbers, path):
    node = numbers
    for part in path.split("."):
        node = node[part]
    return node


def render(value, fmt):
    kind, digits = (fmt[:-1], int(fmt[-1])) if fmt[-1].isdigit() else (fmt, 0)
    minus = lambda text: text.replace("-", "−")
    if kind == "s":
        return minus(f"{value:+.{digits}f}")
    if kind == "u":
        return minus(f"{value:.{digits}f}")
    if kind == "ci":
        return minus(f"{value['mean']:+.{digits}f} [{value['lo']:+.{digits}f}, {value['hi']:+.{digits}f}]")
    if kind == "e":
        return f"{value:.{digits}e}"
    if kind == "int":
        return f"{int(value):,}"
    raise ValueError(f"Unknown format {fmt}")


def main():
    template, fragments, output = map(Path, sys.argv[1:4])
    numbers = json.loads((fragments / "numbers.json").read_text())
    text = template.read_text()
    text = re.sub(r"\{\{table:([a-z0-9_]+)\}\}", lambda m: (fragments / f"{m.group(1)}.md").read_text().rstrip("\n"), text)
    text = re.sub(r"\{\{n:([^|}]+)\|([a-z]+\d?)\}\}", lambda m: render(lookup(numbers, m.group(1)), m.group(2)), text)
    left = re.findall(r"\{\{[^}]*\}\}", text) + re.findall(r"\b[A-Z]+_(?:PROSE|SENTENCE)\b", text)
    if left:
        raise SystemExit(f"Unresolved placeholders: {left[:5]}")
    output.write_text(text)
    print(f"Wrote {output} ({len(text.splitlines())} lines)")


if __name__ == "__main__":
    main()
