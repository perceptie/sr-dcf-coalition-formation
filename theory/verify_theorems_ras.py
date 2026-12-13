#!/usr/bin/env python3
"""Replay the archived public verifier without modifying the release.

Run with --out NEW_DIR to retain the new receipt, or omit it to use temporary
storage. The original verifier writes into the directory containing its source.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
SCRIPT = "verify_theorems_ras.py"
DOSSIER = "formal_theorems_ras.md"
RECEIPT = "theory_verification_receipt.json"


def replay(work):
    reference = json.loads((HERE / RECEIPT).read_text())
    for name, source in [(SCRIPT, SCRIPT + ".in"), (DOSSIER, DOSSIER)]:
        raw = (HERE / source).read_bytes()
        if sha256(raw).hexdigest() != reference["artifact_sha256"][name]:
            raise ValueError(f"Unexpected archived input: {source}")
        (work / name).write_bytes(raw)
    subprocess.run([sys.executable, "-B", str(work / SCRIPT)], cwd=work, check=True)
    current = json.loads((work / RECEIPT).read_text())
    for key in ("status", "assertions_passed", "assertions_failed", "per_guarantee",
                "finite_domains", "artifact_sha256"):
        if current[key] != reference[key]:
            raise ValueError(f"Public theory receipt differs in {key}")
    if current["status"] != "passed" or current["assertions_failed"]:
        raise ValueError("The mathematical checks did not all pass")
    print("Public verifier, dossier, domains and predicate counts match the recorded receipt.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without Python optimization flags")
    if args.out is None:
        with TemporaryDirectory(prefix="sr-dcf-proof-") as tmp:
            replay(Path(tmp).resolve())
    else:
        work = args.out.resolve()
        if work.is_relative_to(HERE):
            parser.error("Use a new directory outside the archived theory inputs")
        work.mkdir(parents=True, exist_ok=False)
        replay(work)


if __name__ == "__main__":
    main()
