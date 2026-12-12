"""Reconcile Tier 7c FullStack contracts, proposals, risk events and mission counts."""

import argparse
import csv
import gzip
import hashlib
import io
import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE.parent / "data/tiers_6_7"
TIMEOUT = {"assembly_timeout", "presence_interruption_timeout", "fence_timeout"}
HORIZON = "mission_horizon"
INTERRUPT = "presence_interruption_timeout"
EPS = 1e-9  # seconds, as in audit_seven and settle_epochs


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_index(items, key):
    result = {}
    for i, item in enumerate(items):
        k = key(item)
        require(k not in result, f"duplicate key {k}")
        result[k] = (i, item)
    return result


def run_key(cell):
    return cell["layout"], int(cell["seed"]), int(cell["actor_seed"])


def epoch(item):
    return item["coordinator"], item["epoch"]


def binding(item):
    # The risk log omits coordinator and epoch. Require a bijection within each run.
    return item["task"], item["start"]


def verify_event(c, event, window):
    reason = c["reason"]
    timeout = reason in TIMEOUT
    require(reason in TIMEOUT | {"completed", HORIZON}, f"unknown reason {reason}")
    require((event["reason"], event["end"]) == (reason, c["end"]), "event outcome")
    team = {str(i) for i in c["team"]}
    members = {str(v["robot"]): v for v in event["members"]}
    arrivals = c["arrivals"]
    require(team == members.keys() == c["predictions"].keys() ==
            c["nominal_or_health_base"].keys(), "predicted team")
    require(len(team) == len(c["team"]) == event["team"] == len(event["members"]),
            "team size")
    require(arrivals.keys() <= c["join_ms"].keys() <= team and
            len(arrivals) == event["arrived"], "arrived team")
    elapsed = c["end"] - c["start"]
    require(elapsed >= 0, "negative interval")
    observed = []
    for robot, member in members.items():
        base = c["nominal_or_health_base"][robot]
        prediction = c["predictions"][robot]
        require(base == member["base"] and prediction == member["prediction"] and
                0 <= base <= prediction < math.inf, f"prediction for robot {robot}")
        if robot in arrivals:
            at = arrivals[robot]
            require(c["join_ms"][robot] / 1000 <= at <= c["end"] and
                    member["arrival"] == at - c["start"] and member["lower"] is None,
                    f"arrival for robot {robot}")
            observed.append((member["arrival"] - base) / max(0.5, base))
        else:
            require(member["arrival"] is None and member["lower"] == elapsed,
                    f"unobserved arrival for robot {robot}")

    joint = c["joint_start"]
    if joint is not None:
        require(len(arrivals) == len(team) and max(arrivals.values()) <= joint <= c["end"],
                "joint presence")
    if reason == "completed":
        require(joint is not None, "completion without joint presence")
    elif reason in {"assembly_timeout", INTERRUPT}:
        require(joint is None and elapsed >= window - EPS, "timeout timing")
        if reason == INTERRUPT:
            require(len(arrivals) == len(team), "interruption without full arrival")

    # Mult calibration at closing time. Even a presence interruption receives
    # a timeout term in this implementation, despite all first arrivals being known.
    largest = max(c["nominal_or_health_base"].values())
    lower = window - largest if timeout else None
    require(event.get("lower_bound_s") == lower, "timeout residual")
    scores = observed + ([lower / max(0.5, largest)] if timeout else [])
    if reason == HORIZON:
        require("score" not in event, "horizon update")
    else:
        require(scores and math.isclose(max(scores), event["score"], rel_tol=0, abs_tol=1e-10),
                "Mult score")
    maximum = max(c["predictions"].values())
    return dict(window_s=window, max_prediction_s=maximum, over_window=int(maximum > window + EPS),
                reason=reason, end_s=c["end"], timeout=int(timeout),
                interruption=int(reason == INTERRUPT), truncated=int(reason == HORIZON),
                team_size=len(team), joined=len(c["join_ms"]), arrived=len(arrivals),
                last_arrival_s=max(arrivals.values()) if len(arrivals) == len(team) else None,
                joint_start_s=joint, max_base_s=largest, lower_bound_s=lower,
                observed_score_max=max(observed, default=None), score=event.get("score"),
                alpha_before=event["alpha_before"], alpha_after=event["alpha_after"])


def verify_totals(raw, mission, rows):
    counts = Counter(r["reason"] for r in rows)
    states = Counter(p["state"] for p in raw["proposals"])
    tasks = Counter(r["task"] for r in rows if r["timeout"])
    completed = [r["task"] for r in rows if r["reason"] == "completed"]
    require(sorted(completed) == [t for t, done in enumerate(raw["task_done"]) if done],
            "task completions")
    require([tasks[t] for t in range(raw["cfg"]["m"])] == raw["task_timeouts"],
            "task timeouts")
    n = len(rows)
    totals = dict(C=len(completed), TO=sum(tasks.values()), contracts=n,
                  resolved=n - counts[HORIZON], truncated=counts[HORIZON],
                  attempts=len(raw["proposals"]), full=states["full"], partial=states["partial"],
                  pending_commit=states["pending_commit"],
                  repeated_task_timeouts=sum(tasks.values()) - len(tasks))
    sim = raw["simulator"]
    require(sim["completed"] == totals["C"] and sim["assembly_timeouts"] == totals["TO"]
            and sim["protocol"]["local_commits"] == n, "simulator totals")
    for field, expected in totals.items():
        require(raw["metrics"][field] == expected, f"metrics.{field} != {expected}")
    totals.update(decided=n, resolved_commits=states["full"] + states["partial"],
                  binding_predictions_over_window=sum(r["over_window"] for r in rows),
                  regrants_with_old_bound_team=sim["protocol"].get("regrants_with_old_bound_team", 0))
    for field, expected in totals.items():
        require(int(mission[field]) == expected, f"missions.csv {field} != {expected}")
    # These two columns are blank for Tier 7c. Check breakdowns if supplied.
    for field, reason in (("assembly", "assembly_timeout"), ("interruptions", INTERRUPT)):
        if mission[field]:
            require(int(mission[field]) == counts[reason], f"missions.csv {field}")


def extract_run(raw, mission, filename):
    cell, cfg = raw["cell"], raw["cfg"]
    require(all(str(v) == mission[k] for k, v in cell.items()), "mission cell")
    require(all(raw[k] == mission[k] for k in ("actor_sha256", "scenario_sha256")), "input hashes")
    require(raw["protocol"] == "qf" and raw["ACI"] == "Mult" and cell["target"] == 0.1
            and cell["mode"] == "reset" and cfg["window"] == cell["W"] == 8
            and cfg["horizon"] == 120 and cfg["m"] == 12, "unexpected FullStack configuration")
    contracts = raw["contracts"]
    proposals = unique_index(raw["proposals"], epoch)
    events = raw["simulator"]["risk_events"]
    risks = unique_index(events, binding)
    require(risks.keys() == unique_index(contracts, binding).keys(), "unpaired risk event")
    require(unique_index(contracts, epoch).keys() ==
            {k for k, (_, p) in proposals.items() if p["decision_ms"] is not None},
            "unpaired decision")
    alpha = cell["target"]
    for e in events:  # original closing order, including ties
        require(e["alpha_before"] == alpha, "alpha before")
        if e["reason"] != HORIZON:
            alpha = min(0.30, max(0.005, alpha + 0.05 * (cell["target"] - int(e["reason"] in TIMEOUT))))
        require(e["alpha_after"] == alpha, "alpha after")

    first = {}
    grants = defaultdict(list)
    for p in raw["proposals"]:
        task = p["task"]
        first[task] = min(first.get(task, math.inf), p["start_ms"] / 1000)
        if p["site_grant_ms"] is not None:
            grants[task].append((p["site_grant_ms"] / 1000, p["state"]))
    by_task = defaultdict(list)
    for i, c in enumerate(contracts):
        pi, p = proposals[epoch(c)]
        ri, e = risks[binding(c)]
        task = c["task"]
        require(p["task"] == task and p["team"] == c["team"] and p["received_ms"] == c["join_ms"],
                f"contract {i} proposal identity")
        require(p["start_ms"] <= p["site_grant_ms"] <= p["decision_ms"] < p["expiry_ms"]
                and p["decision_ms"] == min(c["join_ms"].values())
                and c["start"] == p["decision_ms"] / 1000, f"contract {i} first binding")
        require((p["state"] == "full") == (len(c["join_ms"]) == len(c["team"])),
                f"contract {i} commit")
        require(c["end"] <= raw["end_s"] and (c["reason"] != HORIZON or
                c["end"] == raw["end_s"] == cfg["horizon"]), f"contract {i} end")
        try:
            result = verify_event(c, e, cell["W"])
        except ValueError as exc:
            raise ValueError(f"contract {i}, event {ri}: {exc}") from exc
        by_task[task].append(dict(
            layout=cell["layout"], seed=cell["seed"], actor_seed=cell["actor_seed"], task=task,
            coordinator=c["coordinator"], epoch=c["epoch"], first_proposal_s=first[task],
            proposal_s=p["start_ms"] / 1000, grant_s=p["site_grant_ms"] / 1000,
            bind_s=c["start"], commit_state=p["state"], **result,
            raw_file=filename, contract_idx=i, proposal_idx=pi, risk_idx=ri))

    rows = []
    for task, chain in by_task.items():
        chain.sort(key=lambda r: r["bind_s"])
        for i, row in enumerate(chain):
            nxt = chain[i + 1] if i + 1 < len(chain) else {}
            if nxt:
                require(row["timeout"] and row["end_s"] <= nxt["grant_s"], f"task {task} overlap")
            # A site grant can be followed by an abort and never create a contract.
            later = min((g for g in grants[task] if g[0] >= row["end_s"]), default=(None, None))
            row.update(award_index=i + 1, is_reaward=int(i > 0), reawarded=int(bool(nxt)),
                       first_later_grant_s=later[0], first_later_grant_state=later[1],
                       next_grant_s=nxt.get("grant_s"), next_bind_s=nxt.get("bind_s"),
                       next_reason=nxt.get("reason"), next_end_s=nxt.get("end_s"),
                       final_reason=chain[-1]["reason"], final_end_s=chain[-1]["end_s"],
                       task_done=int(raw["task_done"][task]))
            rows.append(row)
    verify_totals(raw, mission, rows)
    return sorted(rows, key=lambda r: (r["bind_s"], r["contract_idx"]))


def extract(root):
    manifest = root / "SHA256SUMS"
    hashes = {}
    if manifest.is_file():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            digest, name = line.split(maxsplit=1)
            hashes[name] = digest
    else:
        print("SHA256SUMS unavailable; source checksums not verified.")

    def read(path):
        data = path.read_bytes()
        if manifest.is_file():
            name = path.relative_to(root).as_posix()
            require(hashes.get(name) == hashlib.sha256(data).hexdigest(), f"checksum: {name}")
        return data

    table = csv.DictReader(io.StringIO(read(root / "missions.csv").decode("utf-8-sig")))
    missions = unique_index((m for m in table if m["tier"] == "7c" and m["arm"] == "FullStack"),
                            run_key)
    design = set(itertools.product(("aisles", "rooms"), range(211, 231), (730101, 730202, 730303)))
    require(missions.keys() == design, "missions.csv design coverage")
    rows = []
    for path in sorted((root / "raw/7c").glob("*_FullStack_*.json.gz")):
        raw = json.loads(gzip.decompress(read(path)))
        key = run_key(raw["cell"])
        require(key in missions, f"unexpected or duplicate run {key}")
        _, mission = missions.pop(key)
        try:
            rows.extend(extract_run(raw, mission, path.name))
        except ValueError as exc:
            raise ValueError(f"{path.name}: {exc}") from exc
    require(not missions, f"missing raw runs {sorted(missions)}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="tiers_6_7 directory")
    parser.add_argument("--output", type=Path, help="CSV path, defaults to the released table with --check or binding.csv in the working directory")
    parser.add_argument("--check", action="store_true", help="verify existing CSV without writing")
    args = parser.parse_args()
    root = args.root.resolve()
    output = (args.output or ((root if args.check else Path.cwd()) / "binding.csv")).resolve()
    require((args.check or root not in output.parents) and output.suffix == ".csv", "use a CSV outside the archive")
    rows = extract(root)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    data = buffer.getvalue().encode("utf-8")
    if args.check:
        require(output.read_bytes() == data, "existing CSV differs")
    else:
        output.write_bytes(data)
    print("runs", len({run_key(r) for r in rows}), "contracts", len(rows),
          "outcomes", dict(Counter(r["reason"] for r in rows)))
    for field in ("over_window", "timeout", "interruption", "truncated", "reawarded"):
        print(field, sum(r[field] for r in rows))
    print("CSV SHA256", hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()
