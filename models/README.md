# Trained Fused-NumPy Actor Checkpoints (27 Models)

This directory contains all **27 independently trained policy models** evaluated across Tiers 1–7:
- **9 model families**: `sr_dcf`, `hetero_mrta`, `no_staging`, `no_gate`, `no_revision`, `no_intention`, `no_edge`, `no_dag_feat`, and `fault_aware`.
- **3 disjoint training seeds per family**: `730101`, `730202`, and `730303` (180 CTDE MAPPO updates / 4,320 episodes per model = 116,640 total training episodes).

Each `<family>/<seed>/` subdirectory provides:
- `best_actor.npz` and `final_actor.npz`: fused pure-NumPy actor weights matching PyTorch logits within $2.54 \times 10^{-6}$ across all 27 models and 972 independent validation replays.
- `config.json`: exact training configuration and curriculum hyperparameters.
- `curve.jsonl` & `validation.jsonl`: training and validation progress curves.
- `finished.json`: completion receipt with best/final validation rates and export parity metrics.
