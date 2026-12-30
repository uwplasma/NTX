from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIB = 1024 * 1024
MAX_TRACKED_FILE_BYTES = 2 * MIB
MAX_TRACKED_TREE_BYTES = 6 * MIB
MAX_DOCS_STATIC_BYTES = 2 * MIB
MAX_PICTURE_WIDTH = 1600


def _tracked_files() -> tuple[Path, ...]:
    result = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    return tuple(
        ROOT / item.decode()
        for item in result.stdout.split(b"\0")
        if item
    )


def test_tracked_files_stay_below_two_mib():
    oversized = [
        (path.relative_to(ROOT), path.stat().st_size)
        for path in _tracked_files()
        if path.stat().st_size > MAX_TRACKED_FILE_BYTES
    ]

    assert oversized == []


def test_tracked_tree_and_artifact_directory_stay_small():
    tracked_files = _tracked_files()
    tracked_size = sum(path.stat().st_size for path in tracked_files)
    docs_static_size = sum(
        path.stat().st_size
        for path in tracked_files
        if path.relative_to(ROOT).parts[:2] == ("docs", "_static")
    )

    assert tracked_size <= MAX_TRACKED_TREE_BYTES
    assert docs_static_size <= MAX_DOCS_STATIC_BYTES


def test_docs_static_holds_only_small_png_files_that_a_page_shows():
    pages = [ROOT / "README.md", *(ROOT / "docs").glob("*.md")]
    shown = "\n".join(page.read_text(encoding="utf-8") for page in pages)
    pictures = [p for p in _tracked_files() if p.parent == ROOT / "docs" / "_static"]

    assert pictures
    for path in pictures:
        header = path.read_bytes()[:24]
        assert header.startswith(b"\x89PNG"), path.name
        assert int.from_bytes(header[16:20], "big") <= MAX_PICTURE_WIDTH, path.name
        assert f"_static/{path.name})" in shown, path.name


def test_no_pdf_and_no_results_in_docs():
    tracked = [path.relative_to(ROOT) for path in _tracked_files()]
    assert [path for path in tracked if path.suffix == ".pdf"] == []
    results = {".json", ".h5", ".nc", ".npz", ".csv"}
    assert [p for p in tracked if p.parts[0] == "docs" and p.suffix in results] == []


# Spelled so this file does not match itself.
MACHINE_PATH = re.compile(rb"/(Users|private/tmp)/|/home/[A-Za-z_]|[A-Z]:\\\\Users\\\\")


def test_tracked_text_files_hold_no_machine_paths():
    leaks = []
    for path in _tracked_files():
        data = path.read_bytes()
        if b"\0" not in data[:8192] and (match := MACHINE_PATH.search(data)):
            line = data.count(b"\n", 0, match.start()) + 1
            leaks.append(f"{path.relative_to(ROOT)}:{line}")
    assert leaks == []


ASSISTANT = re.compile(
    rb"Co-Authored-By|Generated with|Claude|Anthropic|ChatGPT|\bGPT\b|OpenAI|Gemini|Codex|Copilot"
)


def test_tracked_text_files_hold_no_assistant_mentions():
    mentions = []
    for path in _tracked_files():
        data = path.read_bytes()
        if path == Path(__file__).resolve() or b"\0" in data[:8192]:
            continue
        if match := ASSISTANT.search(data):
            line = data.count(b"\n", 0, match.start()) + 1
            mentions.append(f"{path.relative_to(ROOT)}:{line}")
    assert mentions == []
