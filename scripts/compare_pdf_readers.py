#!/usr/bin/env python3
"""Compare the production PDF reader and raw pypdfium2 text in fresh processes."""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "reading" / "fixtures"
MANIFEST = FIXTURES / "manifest.json"
MAX_TABLE_GAP = 200


def _normalize(text: str) -> str:
    return " ".join(text.split())


def fact_found(fact: dict[str, Any], pages: Sequence[dict[str, Any]]) -> bool:
    """Return whether a fact appears on its page within the frozen rule."""
    page = next((item for item in pages if item["page"] == fact["page"]), None)
    if page is None:
        return False
    text = _normalize(str(page["text"]))
    fact_text = _normalize(str(fact["text"]))
    if fact["kind"] == "table":
        label, separator, value = fact_text.partition(" | ")
        if not separator:
            return False
        label_index = text.find(label)
        if label_index < 0:
            return False
        value_index = text.find(value, label_index + len(label))
        return value_index >= 0 and value_index - (label_index + len(label)) <= MAX_TABLE_GAP
    return fact_text in text


def _reader_pages(contents: bytes) -> list[dict[str, Any]]:
    from margin.reading import PdfLimits, read_pdf

    return [dict(page) for page in read_pdf(contents, PdfLimits())]


def _pypdfium2_pages(contents: bytes) -> list[dict[str, Any]]:
    import pypdfium2 as pdfium  # type: ignore[import-untyped]

    document = pdfium.PdfDocument(contents)
    pages: list[dict[str, Any]] = []
    try:
        for index, page in enumerate(document, start=1):
            text_page = page.get_textpage()
            try:
                text = text_page.get_text_range().strip()
            finally:
                text_page.close()
            if text:
                pages.append({"page": index, "text": text})
    finally:
        document.close()
    return pages


READERS = {
    "reader": _reader_pages,
    "pypdfium2": _pypdfium2_pages,
}


def _peak_mib() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    bytes_used = usage if sys.platform == "darwin" else usage * 1024
    return round(bytes_used / (1024 * 1024), 1)


def _worker(reader: str, pdf_name: str) -> None:
    manifest = json.loads(MANIFEST.read_text())
    entry = next(item for item in manifest["documents"] if item["file"] == pdf_name)
    contents = (FIXTURES / pdf_name).read_bytes()
    started = time.perf_counter()
    pages = READERS[reader](contents)
    seconds = time.perf_counter() - started
    found = [fact for fact in entry["facts"] if fact_found(fact, pages)]
    missing = [fact["text"] for fact in entry["facts"] if not fact_found(fact, pages)]
    print(
        json.dumps(
            {
                "file": pdf_name,
                "found": len(found),
                "total": len(entry["facts"]),
                "missing": missing,
                "seconds": round(seconds, 4),
                "peak_mib": _peak_mib(),
            }
        )
    )


def _run_reader(reader: str) -> list[dict[str, Any]]:
    manifest = json.loads(MANIFEST.read_text())
    results: list[dict[str, Any]] = []
    for entry in manifest["documents"]:
        completed = subprocess.run(
            [sys.executable, __file__, "--worker", reader, entry["file"]],
            check=True,
            capture_output=True,
            text=True,
        )
        results.append(json.loads(completed.stdout.strip().splitlines()[-1]))
    return results


def _print_report(reader: str, results: Sequence[dict[str, Any]]) -> None:
    print(f"Reader: {reader}")
    print(f"{'Document':<24} {'Facts':>7} {'Seconds':>9} {'Peak MiB':>10}")
    for result in results:
        facts = f"{result['found']}/{result['total']}"
        print(
            f"{result['file']:<24} {facts:>7} {result['seconds']:>9.4f} {result['peak_mib']:>10.1f}"
        )
    total_found = sum(result["found"] for result in results)
    total_facts = sum(result["total"] for result in results)
    total_seconds = sum(result["seconds"] for result in results)
    peak = max(result["peak_mib"] for result in results)
    print(f"{'Total':<24} {f'{total_found}/{total_facts}':>7} {total_seconds:>9.4f} {peak:>10.1f}")
    missing = [text for result in results for text in result["missing"]]
    if missing:
        print("Missing:")
        for text in missing:
            print(f"  - {text}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader", choices=sorted(READERS), default="reader")
    parser.add_argument("--worker", nargs=2, metavar=("READER", "PDF"))
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()
    if args.worker:
        _worker(args.worker[0], args.worker[1])
        return
    results = _run_reader(args.reader)
    if args.as_json:
        print(json.dumps({"reader": args.reader, "results": results}, indent=2))
    else:
        _print_report(args.reader, results)


if __name__ == "__main__":
    main()
