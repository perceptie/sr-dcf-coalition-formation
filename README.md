# When should a robot team commit?

**Staging before binding in multi-robot coalition formation**

[Zixi Wang](https://orcid.org/0009-0005-0050-1598) and [Weimin Wu](https://orcid.org/0000-0002-1958-1920)

Zhejiang University · Research manuscript for *Robotics and Autonomous Systems*

[Supplementary material](supplementary/SR_DCF_Supplementary_Material.pdf) · [Event audit](data/tiers_6_7/binding.csv) · [Reproduction scripts](scripts) · [Code](src/sr_dcf_ras)

![Robots 2 and 4 approach task 3, bind at 11 seconds and arrive together within the eight-second window.](supplementary/GA_graphical_abstract.png)

A wall separates a robot from a site. The trip takes longer than the assembly window. If a robot must win the job before moving, a better estimate of the trip can prevent it from bidding at all. SR-DCF lets robots travel towards a provisional choice. The team can bind once it covers the required skills and passes an arrival test. Under packet loss the coordinator asks the peers to prepare before requesting a reservation at the site.

[The three frames](supplementary/GA_caption.txt) come from [one simulation](data/tiers_6_7/seed211_replay.json). The paired comparisons ask when the timing of the award matters across missions.

| Comparison | Result | Where to check |
|---|---|---|
| Staging versus a separately trained action mask | In the same 20 rigid-body scenarios, the mean completion gain was 4.07 tasks at 8 s and 0.02 at 16 s. | [Figure 3](supplementary/figures/data/staging.pdf) |
| Peer acknowledgements before site acquisition | At 40% loss the mean gain was 8.01 tasks at equal acquisition budgets. | [Figure 5](supplementary/figures/data/order.pdf) |
| Adaptive admission versus a fixed 0.5 s allowance | With faults, radio losses and rigid-body contact, timeouts fell from 372/1,714 to 62/1,375 contracts. The paired completion difference was −0.24 tasks per mission (95% interval −0.51 to 0.03). | [Figure 8](supplementary/figures/data/combined.pdf) and [Table S8](supplementary/tables/s8.tex) |

## What is included

- [Source](src/sr_dcf_ras) contains the kinematic simulator, graph actor, MAPPO training, travel-time feedback, site protocol, PyBullet executor and tests.
- [Models](models) contains 27 runs across nine families and three training seeds. Both selected and final actors use NumPy weights. Validation histories, training curves and export checks accompany them.
- [Tiers 1–5](data/tiers_1_5) covers 56,010 policy–mission records, 240,000 isolated handshakes and 800 timing pairs. [Tiers 6–7](data/tiers_6_7) contains the 7,400-row mission table, 11,342 contracts for the clearance analysis, scenario inputs, summaries, comparisons, the replay and the 120 original [FullStack runs in 7c](data/tiers_6_7/raw/7c). These 120 are the subset supplied at event resolution. Records include multiple policies on the same scenarios.
- [Theory](theory) contains the mathematical dossier, verifier and archived receipt. The [supplement](supplementary/supplementary.tex) states the assumptions for the six results. The verifier checks identities and finite cases. It does not certify the simulator or trained network.
- [Publication material](supplementary) includes all eight main figures, six supplementary figures, a graphical abstract, editable PowerPoint sources for the protocol and abstract, five main tables, nine supplementary tables and the supplementary manuscript.

## Reproduce the analysis

Use Python 3.11 or 3.12. From the repository root, run the following in a virtual environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
for dir in models data theory; do (cd "$dir" && shasum -a 256 -c SHA256SUMS) || exit 1; done
python scripts/extract.py --check
```

The last command checks the run digests and joins each first binding to a proposal, a risk event and the task history. It compares the reconstructed CSV byte for byte. Its 1,375 rows cover 1,305 completions, 58 assembly timeouts, four presence interruptions and eight horizon truncations. Seven of the eight above-window predictions at first binding still led to success on that contract. The eighth timed out and the task succeeded after another award. Table S9 lists the eight cases. The mission table alone cannot supply this breakdown.

Use a separate destination to leave the distributed files in place. The default destination is `supplementary/`. Figure 2 and the graphical abstract need LibreOffice (`soffice`) and Poppler (`pdftoppm`) on the executable path. The originals use Arial. Changing fonts or export software can change the layout.

```bash
export SR_DCF_OUT="$PWD/outputs"
mkdir -p "$SR_DCF_OUT"
python scripts/windows.py
python scripts/build_all_tables.py
python scripts/build_extended_tables.py
python scripts/plots.py
python scripts/extended.py
python scripts/draw.py
diff -r supplementary/tables outputs/tables
```

The exploratory comparison in `windows.py` uses 10,000 resamples within fixed layouts, retaining both windows and policies in each draw. The staging gain is larger at 8 s in all 20 scenarios. The mean change is 4.05 tasks (95% interval 3.22 to 4.90). See [the paired rows](supplementary/analysis/windows.csv).

`build_all_tables.py` builds the main tables and S9. `build_extended_tables.py` uses the feature specification in `scripts/templates/s1.in`, validation logs, export receipts and paired estimates to build S1–S8. Design and feature definitions are specified in the source. The plotting scripts read the released data. OpenAI Codex (GPT-6) assisted with drafting and with the analysis and drawing code. Simulation coordinates supply the replay. See [the graphical abstract caption](supplementary/GA_caption.txt).

Compile the supplied supplement with a TeX installation that includes `elsarticle`, `newtx` and the standard LaTeX packages.

```bash
mkdir -p outputs/tex
(cd supplementary && for pass in 1 2 3; do pdflatex -halt-on-error -output-directory=../outputs/tex supplementary.tex || exit 1; done)
```

## Verify theory and run tests

The verifier writes a new timestamped receipt and checksums. Run it in a copy to preserve the original receipt. The expected result is 160,565 checks passed.

```bash
mkdir -p outputs/theory
cp theory/verify_theorems_ras.py theory/formal_theorems_ras.md outputs/theory/
python outputs/theory/verify_theorems_ras.py
PYTHONPATH=src python -m unittest sr_dcf_ras.tests.test_risk sr_dcf_ras.tests.test_wireless
```

For the full suite install PyTorch and PyBullet. The coupled test starts a second interpreter for physics. Point `SR_DCF_PHYSICS_PYTHON` to that interpreter if using separate environments.

```bash
python -m pip install torch pybullet==3.2.7
export SR_DCF_PHYSICS_PYTHON="$(command -v python)"
PYTHONPATH=src python -m unittest discover -s src/sr_dcf_ras/tests -t src -v
```

Re-running the rolling MILP comparator requires Linux with anonymous memory files and CBC. Its published measurements are already included in the data.

The released actors were trained with Python 3.12.3, PyTorch 2.6.0+cu124 and NumPy 1.26.4. The symbolic checks use SymPy 1.14.0. Regenerating the figures and tables requires neither retraining nor a GPU.

## Citation

```bibtex
@unpublished{WangWu2026SRDCF,
  author = {Wang, Zixi and Wu, Weimin},
  title  = {When should a robot team commit? Staging before binding in multi-robot coalition formation},
  year   = {2026},
  note   = {Research manuscript},
  url    = {https://github.com/perceptie/sr-dcf-coalition-formation}
}
```

[MIT license](LICENSE)
