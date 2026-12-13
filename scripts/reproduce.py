#!/usr/bin/env python3
"""Reconstruct the paper's numerical exhibits from archived observations.

Run in a clean checkout, without -O. The default path does not require an
office suite, TeX, a GPU or robot physics. Use --render for the complete set
of figures and the supplement and --strict-render for a same-stack comparison.
"""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
PUBLISHED = ROOT / "supplementary"


def check_folder(folder):
    entries = (folder / "SHA256SUMS").read_text().splitlines()
    inventory = {
        p.relative_to(folder).as_posix() for p in folder.rglob("*")
        if p.is_file() and p != folder / "SHA256SUMS"
        and p.name != ".DS_Store" and "__pycache__" not in p.parts
    }
    for entry in entries:
        digest, name = entry.split(None, 1)
        path = folder / name
        if name not in inventory or path.is_symlink() or not path.resolve().is_relative_to(folder):
            raise ValueError(f"Unknown, repeated or unsafe checksum entry: {name}")
        inventory.remove(name)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Digest mismatch for {path}")
    if inventory:
        raise ValueError(f"Files absent from {folder.name} manifest: {sorted(inventory)}")
    print(f"{folder.relative_to(ROOT)}: checked {len(entries)} files", flush=True)


def compare_folder(output, name, extension):
    by_name = lambda path: {f.name: f for f in (path/name).glob("*." + extension)}
    expected, actual = by_name(PUBLISHED), by_name(output)
    if not expected or expected.keys() != actual.keys():
        raise ValueError(f"{name} file list changed: {expected.keys() ^ actual.keys()}")
    for key, path in expected.items():
        if path.read_bytes() != actual[key].read_bytes():
            raise ValueError(f"{name}/{key} differs. Check the pinned numerical environment.")
    print(f"{name}: {len(expected)} byte-identical files", flush=True)


def check_shapes(output):
    originals = list(PUBLISHED.rglob("*.pptx"))
    if len(originals) != 5:
        raise ValueError("Expected five editable diagrams")
    for expected in originals:
        result = output / expected.relative_to(PUBLISHED)
        with ZipFile(expected) as a, ZipFile(result) as b:
            if set(a.namelist()) != set(b.namelist()) or any(a.read(k) != b.read(k) for k in a.namelist()):
                raise ValueError(f"Different PowerPoint objects: {result}")
    print("PowerPoint: all five packages match by member", flush=True)


def compare_pdf(reference, result):
    # Hash the concatenated PPM pages as a stream to keep memory usage bounded.
    def rendered(path):
        cmd = ["pdftoppm", "-r", "180", str(path)]
        with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
            digest = hashlib.sha256()
            for part in iter(lambda: proc.stdout.read(1024 * 1024), b""):
                digest.update(part)
            if proc.wait() or digest.digest() == hashlib.sha256().digest():
                raise ValueError(f"Could not rasterize {path}")
        return digest.hexdigest()
    if rendered(reference) != rendered(result):
        raise ValueError(f"Render mismatch: {reference.name}. Check fonts, TeX, LibreOffice and plotting versions.")


def compile_supplement(output):
    # Compile against the newly generated tables and figures.
    for tex in PUBLISHED.glob("*.tex"):
        shutil.copyfile(tex, output/tex.name)
    build = output / "tex"
    build.mkdir()
    for _ in range(3):
        with (build/"compiler.txt").open("w") as log:
            subprocess.run(["pdflatex", "-halt-on-error", "-file-line-error",
                            "-interaction=nonstopmode", "-output-directory=tex", "supplementary.tex"],
                           cwd=output, check=True, stdout=log)
    log = (build/"supplementary.log").read_text(errors="replace")
    if any(flag in log for flag in ("Overfull", "undefined references", "multiply defined", "LaTeX Error")):
        raise ValueError(f"Check {build/'supplementary.log'}")
    print(f"Supplement: {build/'supplementary.pdf'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT/"outputs/reproduced", help="New directory for calculations")
    parser.add_argument("--render", action="store_true", help="Export all figures and compile the supplement")
    parser.add_argument("--strict-render", action="store_true", help="Also compare PDF pages at 180 dpi (implies --render)")
    parser.add_argument("--reaggregate", action="store_true", help="Reconstruct the earlier summary tables from the logs")
    args = parser.parse_args()
    render = args.render or args.strict_render
    if not __debug__:
        parser.error("Use ordinary Python without -O")
    if render:
        for exe in ("soffice", "pdftoppm", "pdflatex"):
            if not shutil.which(exe):
                parser.error(f"Missing {exe}. Install it or omit --render and --strict-render.")
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    os.environ.update(SR_DCF_OUT=str(output), SR_DCF_RELEASE=str(ROOT), SR_DCF_CACHE=str(output/"cache"),
                      PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    os.environ.pop("PYTHONPATH", None)

    def launch(script, *options):
        print(f"Running {script.name}", flush=True)
        subprocess.run([sys.executable, "-B", str(script), *options], cwd=ROOT, check=True)

    def run(name, *options):
        launch(ROOT/"scripts"/(name+".py"), *options)

    for name in ("data", "data/tiers_6_7", "models", "theory", "supplementary"):
        check_folder(ROOT/name)
    if args.reaggregate:
        run("rebuild_statistics", "--keep", str(output/"aggregates"))
    run("verify_models")
    run("extract", "--check")

    launch(ROOT/"theory"/"verify_theorems_ras.py", "--out", str(output/"theory"))
    for script in ("check_motion.py", "check_reservation.py"):
        launch(ROOT/"theory"/script)

    for script in ("seed_blocks", "approach", "windows", "access", "fates", "projection",
                   "observation", "build_all_tables", "build_extended_tables"):
        run(script)
    compare_folder(output, "analysis", "csv")
    compare_folder(output, "tables", "tex")
    run("draw", *([] if render else ["--no-pdf"]))
    check_shapes(output)
    if render:
        run("plots")
        run("extended")
        compile_supplement(output)
    if args.strict_render:
        figures = list((PUBLISHED/"figures").rglob("*.pdf")) + [PUBLISHED/"GA_graphical_abstract.pdf"]
        if len(figures) != 18:
            raise ValueError("Expected 18 figures including the graphical abstract")
        for pdf in figures:
            compare_pdf(pdf, output/pdf.relative_to(PUBLISHED))
        compare_pdf(PUBLISHED/"SR_DCF_Supplementary_Material.pdf", output/"tex/supplementary.pdf")
        print("18 figure PDFs and supplement pages match at 180 dpi.")
    print(f"Reproduction finished in {output}")


if __name__ == "__main__":
    main()
