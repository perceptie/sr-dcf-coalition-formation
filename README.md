# SR-DCF: Spatiotemporal Staging as a Preconditioner for Decentralized, Risk-Gated, and Workflow-Safe Multi-Robot Coalition Formation

Official code, formal symbolic verification suite, trained fused-NumPy actor checkpoints, benchmark datasets, and supplementary material accompanying:

> **SR-DCF: Spatiotemporal Staging as a Preconditioner for Decentralized, Risk-Gated, and Workflow-Safe Multi-Robot Coalition Formation**  
> Zixi Wang, Weimin Wu  
> *State Key Laboratory of Industrial Control Technology, Institute of Cyber-Systems and Control, Zhejiang University*  
> Submitted to *Robotics and Autonomous Systems* (Elsevier)

![Graphical Abstract](supplementary/GA_graphical_abstract.png)

## Overview

Heterogeneous multi-robot teams in obstacle-partitioned facilities must form capability-covering coalitions that physically assemble inside a bounded window $W$ before synchronous cooperative service begins. **SR-DCF** decouples revisable **Phase 1 soft staging** (an edge-biased heterogeneous graph attention policy with 110,222 parameters and zero exclusive reservations) from guarded **Phase 2 binding commitment** (`Decoupled-TeamCens` online conformal risk gating + `QF-CAS` Quorum-First 16-Byte Fenced Compare-And-Swap).

This repository provides the complete self-contained replication package:

- **Six formal guarantees** verified across **160,565 symbolic and finite-domain assertions** in SymPy 1.14.0 (`theory/`).
- **27 independently trained fused-NumPy actor checkpoints** across 9 policy/ablation families $\times$ 3 disjoint training seeds (`models/`).
- **Seven-tier empirical benchmark datasets** covering **63,410 policy–mission runs**, **240,000 controlled wireless handshakes**, **800 alternating wall-clock latency pairs**, and zero-shot **60 Hz PyBullet 3.2.7** rigid-body transfer (`data/`).
- **Deterministic figure and table reproduction scripts** (`scripts/`) and full **Supplementary Material** (`supplementary/`).

## Repository Structure

```text
sr-dcf-coalition-formation/
├── src/sr_dcf_ras/          # Core simulator, GAT actor, MAPPO trainer, QF-CAS wireless,
│                            # Decoupled-TeamCens gate, 60 Hz PyBullet executor, evaluation & tests
├── theory/                  # Formal proofs (LaTeX/Markdown) + SymPy 160,565-check verifier
├── models/                  # 27 trained fused-NumPy actors (9 families × 3 seeds) & learning curves
├── data/
│   ├── tiers_1_5/           # 56,010 kinematic runs, 240k handshakes, 800 latency pairs, raw JSONL.GZ
│   └── tiers_6_7/           # 7,400 60 Hz PyBullet & coupled full-stack runs, slowdowns, Seed-211 replay
├── scripts/                 # Data-driven LaTeX table generator & publication figure scripts
├── supplementary/           # Supplementary Material PDF, Graphical Abstract, Highlights, BibTeX, tables
├── requirements.txt
├── pyproject.toml
└── LICENSE
```

## Quick Start

### 1. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

> **Note on 60 Hz rigid-body physics:** Zero-shot PyBullet transfer (Tiers 6 and 7c) uses `pybullet==3.2.7`. Core kinematic evaluation, wireless protocols, risk gating, SymPy verification, and figure/table regeneration require only `numpy`, `scipy`, `pandas`, `matplotlib`, `pulp`, and `sympy==1.14.0`.

### 2. Verify All Six Theoretical Results (160,565 Assertions)

```bash
python3 theory/verify_theorems_ras.py
```

Expected output: `160565 passed, 0 failed.` along with a freshly written `theory/theory_verification_receipt.json` and `theory/SHA256SUMS`.

### 3. Run Core Unit Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s src/sr_dcf_ras/tests -t src -v
```

### 4. Reproduce Manuscript Tables and Data Figures

```bash
# Regenerate all 6 main LaTeX tables directly from data/ (ROUND_HALF_UP)
python3 scripts/build_all_tables.py

# Regenerate data figures (Figs. 3–10 and Supplementary Figs. S1–S4) into outputs/figures/
for s in plot_fig3.py plot_fig4.py plot_fig5.py plot_fig6.py plot_fig7.py plot_fig8.py plot_fig9.py plot_fig10.py plot_supp_figs.py; do
  python3 "scripts/$s"
done
```

### 5. Load a Trained Fused-NumPy Actor

```python
from sr_dcf_ras.models.numpy_actor import NumpyActor

actor = NumpyActor("models/sr_dcf/730101/best_actor.npz")
# Runs pure NumPy forward inference without PyTorch (4.36–33.15 ms median across 8×12 to 64×96 graphs)
```

## Key Verified Results

| Evaluation Tier | Headline Outcome |
|---|---|
| **Tier 1 (Kinematic & 3-Seed Ablations)** | 95.1% Suite A macro completion (93.9% micro; 95.01% zero-shot on held-out `warehouse` & `multi_room`); 99.43% on Suite C1-Oracle; removing soft staging drops completion by 3.68–10.14 tasks ($p \le 1.32 \times 10^{-4}$). |
| **Tier 2 (Decentralized Wireless & Wall-NLOS)** | 1:1 matched-retry `QF-CAS` cuts zombie site lockouts by 94.9% ($224.8 \to 11.4\ \text{site}\cdot\text{s/mission}$) and gains $+8.01$ tasks at 40% loss; **0 double-bookings / 0 split-brains** across 1,440 MAC + Wall-NLOS runs; 240,000 handshakes pass 216/216 simultaneous Hoeffding checks. |
| **Tier 3 (Online Conformal Risk & Separation)** | **28/28** kinematic fault-risk cells strictly below target $\alpha_*$; Phase 1 travel achieves 97.2% overall fault recall (41.7% strictly pre-contract, 0/540 FP); `Decoupled-TeamCens` beats closed-loop fault conditioning on **7/7** regimes (including fault-retrained `FaultAware-CL`). |
| **Tier 4–5 (OOD DAGs & 128-Robot Scaling)** | Drops only 0.7–2.7 pp from soft to strict single-attempt DAGs across seen and unseen `Chain-4`/`Chain-5`/`Diamond` (0.2–1.5% locked descendants); sustains 99.83% completion at 128 robots / 200 tasks ($+64.72$ tasks over time-budgeted `RollingMILP`). |
| **Tier 6–7 (60 Hz PyBullet & Coupled Stress)** | Zero-shot 60 Hz transfer (11.88/12 in 196.7 m on Tier 6a; clearance–slowdown $\rho_s = -0.543$ across 11,342 contracts); **0 double-bookings / 0 split-brains / 0 duplicate services** across 70,690 coupled `QF-CAS` proposals; lowest timeout risk (4.51%, 10.88/12) among all seven Tier 7c arms. |

## Citation

```bibtex
@article{WangWu2026SRDCF,
  author  = {Wang, Zixi and Wu, Weimin},
  title   = {{SR-DCF}: Spatiotemporal Staging as a Preconditioner for Decentralized, Risk-Gated, and Workflow-Safe Multi-Robot Coalition Formation},
  journal = {Robotics and Autonomous Systems},
  year    = {2026},
  note    = {Submitted manuscript}
}
```

## License

This project is released under the [MIT License](LICENSE).
