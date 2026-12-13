# Mathematical checks

The six arguments in [Supplement S1](../supplementary/SR_DCF_Supplementary_Material.pdf) are the reference for the manuscript. The proofs are in [proofs.tex](../supplementary/proofs.tex) and [bounds.tex](../supplementary/bounds.tex). In particular, distinguish an unrestricted reservation from a contract that requires the remaining journey to fit within a single window at each award.

| Program | What it checks |
|---|---|
| [check_motion.py](check_motion.py) | Exhaustive position search in 6,939 integral instances with optional waits and repeated attempts |
| [check_reservation.py](check_reservation.py) | A further 24,948 unrestricted and 80,388 screened instances of the reservation frontier and 462,840 inverse budget comparisons |
| [verify_theorems_ras.py](verify_theorems_ras.py) | 160,565 algebraic and finite predicates for admission, dependencies, voting, margins, feedback and cost accounting |

[The dossier](formal_theorems_ras.md), [verifier source](verify_theorems_ras.py.in) and [recorded receipt](theory_verification_receipt.json) are preserved byte for byte from the [12 December 2026 public version](https://github.com/perceptie/sr-dcf-coalition-formation/tree/b44d8894f58f3a274d167f5a23a01a61cbe5e812/theory). The public verifier checks the presence of six proof blocks in place of a comparison with an earlier internal draft. Its numbering precedes the new motion and reservation results.

From the repository root, run `python theory/verify_theorems_ras.py`. The launcher verifies both input hashes in the recorded receipt and copies the source under its original filename to a temporary directory. The older program writes its checksums and `theory_verification_receipt.json` beside this copy. The launcher compares the status, counts, domains and source hashes. The timestamp and local interpreter information may differ. Use `--out outputs/proofs` to retain the new files in a fresh directory, or `python scripts/reproduce.py` for the complete analysis. Keep the `.py.in` input unchanged.
