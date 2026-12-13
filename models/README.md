# Trained actors

Nine policy families share the same three training seed identifiers, `730101`, `730202` and `730303`. The three seeds index disjoint training streams. Using the same identifiers across families matches the curriculum. The validation set is common to all 27 fits. It consists of 36 missions, with seeds 1820000–1820035.

Each fit has 180 updates with six new scenarios and four sampled rollouts per scenario. This gives 1,080 scenarios and 4,320 training episodes per fit, or 116,640 episodes overall. Sampling draws fleets of 6–14 robots from the three training layouts. See [curriculum.py](../src/sr_dcf_ras/train/curriculum.py).

| File in each family and seed directory | Contents |
|---|---|
| `best_actor.npz`, `final_actor.npz` | NumPy arrays for inference at the selected and last updates |
| `config.json` | Seeds, architecture, optimizer, software and hardware recorded at training |
| `curve.jsonl`, `validation.jsonl` | Training history and validation observations |
| `finished.json` | Selection and original PyTorch-to-NumPy export checks |

The family names are `sr_dcf`, `hetero_mrta`, `no_staging`, `no_gate`, `no_edge`, `no_intention`, `no_revision`, `no_dag_feat` and `fault_aware`. The selected actor has the highest validation completion rate, using unshaped return and then earlier update to break ties. The original export checks bound the largest absolute logit difference by 2.54 × 10⁻⁶. These checks and the validation replays measure different quantities.

From the repository root, `python scripts/verify_models.py` validates hashes, histories, layer sizes and finite parameters. Add `--replay --workers 4` for the 972 selected-policy validation executions. Add `--parity` to load all 54 sets of arrays into both inference implementations and compare their outputs. This last check requires PyTorch. The release contains inference weights and training logs. Optimizer checkpoints and value networks are omitted. See the [training instructions](../src/sr_dcf_ras/README.md) for training from scratch.
