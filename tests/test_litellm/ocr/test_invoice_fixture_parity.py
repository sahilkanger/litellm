from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_DIR = REPO_ROOT / "tests" / "e2e" / "gateway" / "fixtures"
GENERATOR = FIXTURE_DIR / "generate_invoice_fixture.py"
FIXTURE = FIXTURE_DIR / "invoice_three_page.pdf"

EXPECTED_SHA256 = "2892141485b8ee8f0bf0be41cc9c209726f6691229f315909af43920be584da0"

_EMIT_BYTES = (
    "import importlib.util, sys;"
    "spec = importlib.util.spec_from_file_location('gen', sys.argv[1]);"
    "assert spec is not None and spec.loader is not None;"
    "module = importlib.util.module_from_spec(spec);"
    "spec.loader.exec_module(module);"
    "sys.stdout.buffer.write(module._build_pdf())"
)


def test_committed_invoice_fixture_matches_pinned_checksum() -> None:
    digest = hashlib.sha256(FIXTURE.read_bytes()).hexdigest()
    assert digest == EXPECTED_SHA256


def test_generator_reproduces_committed_fixture_byte_for_byte() -> None:
    result = subprocess.run(
        [sys.executable, "-c", _EMIT_BYTES, str(GENERATOR)],
        capture_output=True,
        check=True,
    )
    assert result.stdout == FIXTURE.read_bytes()
