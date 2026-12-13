# Staging before commitment in multi-robot coalition formation with limited assembly time

[Zixi Wang](https://orcid.org/0009-0005-0050-1598) and [Weimin Wu](https://orcid.org/0000-0002-1958-1920) · Zhejiang University

Research manuscript for *Robotics and Autonomous Systems* · [Artifact version assembly-20261213](https://github.com/perceptie/sr-dcf-coalition-formation/tree/assembly-20261213)

[Supplementary material](supplementary/SR_DCF_Supplementary_Material.pdf) · [Code](src/sr_dcf_ras) · [Data](data) · [Models](models) · [Proof checks](theory) · [Reproduce](#reproduction)

![Two robots approach a shared job in an aisle, bind at 11 seconds and assemble before the window expires.](supplementary/GA_graphical_abstract.png)

A task can have a generous deadline and a short limit on how long a team may take to assemble once its first member is bound. Screening destinations before departure can exclude the very teams that would be able to serve them after a short approach. SR-DCF lets robots move towards provisional destinations and screens arrival times when forming a team. For a fixed team on independent routes, the paper derives how much travel must occur outside a reservation and when retries can reduce that amount.

The graphical abstract is a separate illustration for the repository. The [three frames](supplementary/GA_caption.txt) use recorded positions from [a rigid-body simulation](data/tiers_6_7/seed211_replay.json). Figure 1 compares four executions of that mission. The aggregate estimates come from matched experiments.

| Comparison | Main observation | Evidence |
|---|---|---|
| SR-DCF against a separately trained destination mask in Suite A | 3.68 more jobs per mission and 125.5 m of additional travel. Most of the gain came from fewer jobs left unawarded. | [Outcomes](supplementary/tables/kinematic.tex) · [Decomposition](supplementary/tables/decomposition.tex) |
| Assembly window in 20 rigid-body scenes | The completion gain was 4.07 jobs at 8 s and 0.02 at 16 s. The exploratory difference was 4.05 jobs, with a 95% paired interval of 2.98 to 5.18. | [Figure 5](supplementary/figures/data/window_gain.pdf) · [Paired scenes](supplementary/analysis/windows.csv) |
| Order of peer votes and site requests | At 40% independent message loss and equal request budgets, waiting for all peer votes before requesting the site gained 8.01 jobs per mission. | [Figure 8](supplementary/figures/data/request_order.pdf) · [Table S6](supplementary/tables/s4.tex) |
| Adaptive admission against a fixed 0.5 s margin in 7c | Under contact, speed faults and packet loss, timeouts fell from 372/1,714 to 62/1,375 contracts. The paired difference in completed jobs was −0.24 per mission, with a 95% interval of −0.55 to 0.07. | [Figure 10](supplementary/figures/data/joint_outcomes.pdf) · [Outcomes](supplementary/analysis/fate_intervals.csv) |

## Reproduction

The commands below assume a Unix shell, Python 3.11 and a C++17 compiler available as `g++`. Run them at the repository root. The numerical analysis uses the released weights and observations and runs on CPU. A new directory holds the calculations. Choose a different `--out` directory for each run.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -c constraints-analysis.txt
python scripts/reproduce.py --out outputs/numbers
```

This checks the manifests, all 27 training histories, 54 exported actors, 1,375 first-binding records, the public mathematical verification receipt and the two motion and reservation searches. It rebuilds [13 analysis CSVs](supplementary/analysis), [seven main and 13 supplementary tables](supplementary/tables) and five editable PowerPoint drawings. The comparisons check the CSV and table bytes and the uncompressed PowerPoint members. The pinned packages were used with CPython 3.11.16. Different math libraries or numerical versions can change the final digits of an estimate.

### Recover the original summaries

```bash
python scripts/rebuild_statistics.py --part all --keep outputs/aggregates
```

This step reconstructs 15 original CSVs from the archived executions in temporary directories. It also checks the handshake controls, the archived paired timing data, the scenario inputs, the four-policy replay and the preliminary PCFARev comparison. It neither trains a model nor retimes a decision. Use `--part kinematic` or `--part contact` to run one part. The script checks numerical differences explicitly and reports the largest changes. See [the data guide](DATA.md) for the units, resampling and relationship between the archived and current estimates.

### Rebuild figures and the supplement

```bash
python scripts/reproduce.py --render --out outputs/illustrated
```

Install LibreOffice (`soffice`), Poppler (`pdftoppm`) and a TeX distribution with `pdflatex`, `elsarticle` and `newtx`. The rendered version uses Arial. The script builds all ten main figures and seven supplementary figures, exports the graphical abstract and compiles the supplement against the newly built tables and figures. Use `--strict-render` in place of `--render` to compare every PDF page at 180 dpi on the same software and font stack. Add `--reaggregate` to include both raw-record analyses in the same invocation.

[The figure sources](scripts) use simulation coordinates, native PowerPoint geometry and Matplotlib. The blank slide master is included, so the drawing step requires no presentation library or online service. OpenAI Codex (GPT-6) assisted with drafting and revision, consistency checks and the code for the analyses, plots and diagrams. The authors used OpenAI Codex (GPT-6) and Google Antigravity (Gemini 4) for programming, debugging and workflow development.

### Optional re-execution and tests

The NumPy replay works in the analysis environment. On recent Apple SDKs use the [compiler flags below](#rigid-body-replays) when installing PyBullet, or point `SR_DCF_PHYSICS_PYTHON` at the separate physics environment.

```bash
export SR_DCF_CACHE="$PWD/outputs/routes"
python scripts/verify_models.py --replay --workers 4
python -m pip install torch pybullet==3.2.7
python scripts/verify_models.py --parity
export SR_DCF_PHYSICS_PYTHON="$(command -v python)"
PYTHONPATH=src python -m unittest discover -s src/sr_dcf_ras/tests -t src -v
```

The validation command runs each selected actor on the 36 shared validation missions. The parity check compares NumPy and PyTorch inference on the released arrays. [The rigid-body checks](#rigid-body-replays) compare the recorded trajectories against simulator runs. These checks are separate from rebuilding the publication figures, which always use the archived records. See [the simulator and training notes](src/sr_dcf_ras/README.md) for the original GPU and Linux requirements, including CBC for the rolling MILP.

### Rigid-body replays

For Figure 1 and the PCFARev sampling check, use the original physics versions in a separate environment. We used Python 3.11.17, NumPy 2.3.5 and PyBullet 3.2.7. The example below is for Apple Silicon with Apple Clang 21. The definition of `fdopen` prevents the bundled zlib from redefining the system declaration in recent macOS SDKs.

```bash
python3.11 -m venv outputs/physics
outputs/physics/bin/python -m pip install numpy==2.3.5
CFLAGS="-O3 -ffp-contract=off -Dfdopen=fdopen" \
CXXFLAGS="-O3 -ffp-contract=off -Dfdopen=fdopen" \
outputs/physics/bin/python -m pip install --no-cache-dir --no-binary=pybullet pybullet==3.2.7
outputs/physics/bin/python scripts/replay_figure1.py
outputs/physics/bin/python scripts/check_award_sampling.py --all
```

The strict comparison allows less than 10⁻⁸ m of displacement error and requires identical robot states and event times. A default macOS build showed a maximum sampled position difference of 2.68 × 10⁻⁵ m in one auction trace with all decision states and events unchanged. The build above reproduced the sampled coordinates and fleet distances of all four traces exactly. Library builds and platforms can affect physical re-execution. The [sampling check](scripts/check_award_sampling.py) varies only the time of the first presence check in the current simulator. It reproduces both sets of published summary measures in the [PCFARev comparison](DATA.md), without assuming the historical path is known.

## Citation

```bibtex
@unpublished{WangWu2026SRDCF,
  author = {Wang, Zixi and Wu, Weimin},
  title  = {Staging before commitment in multi-robot coalition formation with limited assembly time},
  year   = {2026},
  note   = {Research manuscript},
  url    = {https://github.com/perceptie/sr-dcf-coalition-formation/tree/assembly-20261213}
}
```

[MIT license](LICENSE)
