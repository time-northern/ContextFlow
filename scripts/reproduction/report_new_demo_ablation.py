
"""Audit paired ContextFlow rollout records and write machine-readable and Markdown summaries."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from prepare_new_demo_ablation import GROUPS, MODES, TASK_ORDER, jsonl, read_json, write_json
from run_new_demo_ablation import tasks_in_suite, validate_demos, validate_records

MODE_NAMES = {
    "full_uniform": "全段均匀",
    "half_uniform": "前半段均匀",
    "full_random": "全段随机",
    "second_half_uniform": "后半段均匀",
}


def expected_model_keys(coordinates, max_replans):
    task_ids, initial_states = zip(*coordinates, strict=True)
    with jax.default_device(jax.devices("cpu")[0]):
        def derive(task, initial_state):
            task_key = jax.random.fold_in(jax.random.key(0, impl="threefry2x32"), task)
            return jax.random.fold_in(task_key, initial_state)

        keys = jax.vmap(derive)(
            jnp.array(task_ids, dtype=jnp.uint32), jnp.array(initial_states, dtype=jnp.uint32)
        )
        replans = jnp.arange(max_replans, dtype=jnp.uint32)
        per_replan = jax.vmap(jax.vmap(jax.random.fold_in, in_axes=(None, 0)), in_axes=(0, None))(keys, replans)
        return {
            coordinate: (rollout.tolist(), samples.tolist())
            for coordinate, rollout, samples in zip(
                coordinates, np.asarray(jax.random.key_data(keys)),
                np.asarray(jax.random.key_data(per_replan)), strict=True,
            )
        }


def load_conditions(run_dir, manifest, preflight):
    state_manifest = read_json(run_dir / "initial-states.json")
    initial_hashes = {
        (int(task_id), index): digest
        for task_id, task in state_manifest.items()
        for index, digest in enumerate(task["initial_state_indices_0_to_49_sha256"])
    }
    if set(initial_hashes) != {(task_id, index) for task_id in TASK_ORDER for index in range(50)}:
        raise ValueError("Initial-state asset manifest is incomplete")
    conditions = {}
    manifest_hash = hashlib.sha256((run_dir / "demonstrations.json").read_bytes()).hexdigest()
    verification = {}
    for group in GROUPS:
        for mode in MODES:
            directory = run_dir / group / mode
            protocol = read_json(directory / "protocol.json")
            if (
                protocol["demonstration_manifest_sha256"] != manifest_hash
                or protocol["demonstration_group"] != group
                or protocol["frame_sampling_mode"] != mode
                or protocol["initial_state_indices"] != list(range(50))
                or protocol["model_rng_seed"] != 0
                or protocol["expected_valid_rollouts"] != 200
            ):
                raise ValueError(f"Invalid protocol: {directory}")
            for task in map(str, TASK_ORDER):
                demo = manifest["groups"][group][task]
                locked = protocol["demonstrations"][task]
                if (
                    any(locked[key] != demo[key] for key in ("episode_id", "total_frames", "source_sha256"))
                    or any(locked[key] != value for key, value in demo["sampling"][mode].items())
                ):
                    raise ValueError(f"Protocol demonstration differs from manifest: {directory}, task {task}")

            records = jsonl(directory / "rollouts.jsonl")
            validate_records(records, protocol, list(TASK_ORDER))
            individual = []
            servers = {}
            for suite in protocol["suite_order"]:
                accepted = read_json(directory / f"{suite}-accepted.json")
                attempt = directory / accepted["attempt"]
                server_log = attempt / "server.log"
                validate_demos(server_log, protocol, preflight[f"{group}/{mode}"], tasks_in_suite(protocol, suite))
                individual.extend(jsonl(attempt / accepted["journal"]))
                client_log = attempt / f"{suite}.log"
                if not client_log.is_file() or "Caught exception:" in client_log.read_text():
                    raise ValueError(f"Missing or invalid accepted client log: {client_log}")
                servers[suite] = {
                    "pid": int((attempt / "server.pid").read_text()),
                    "server_log": str(server_log.relative_to(run_dir)),
                    "client_log": str(client_log.relative_to(run_dir)),
                }
            if records != individual:
                raise ValueError(f"Consolidated and accepted records differ: {directory}")

            conditions[group, mode] = {}
            for row in records:
                coordinate = row["task_id"], row["initial_state_index"]
                state_hash = row["initial_state_sha256"]
                if len(state_hash) != 64 or initial_hashes[coordinate] != state_hash:
                    raise ValueError(f"Initial state mismatch for {group}/{mode} at {coordinate}")
                conditions[group, mode][coordinate] = row
            errors = []
            for status_path in sorted(directory.glob("attempt-*/status.json")):
                status = read_json(status_path)
                if status["status"] != "finished":
                    errors.append({"path": str(status_path.relative_to(run_dir)), **status})
            verification[f"{group}/{mode}"] = {
                "valid_rollouts": len(records),
                "replans": sum(row["replans"] for row in records),
                "accepted_logs_by_suite": servers,
                "infrastructure_errors": errors,
            }
    reference_keys = expected_model_keys(sorted(initial_hashes), max(
        row["replans"] for records in conditions.values() for row in records.values()
    ))
    for condition, records in conditions.items():
        for coordinate, row in records.items():
            rollout_key, sample_keys = reference_keys[coordinate]
            if row["rollout_model_key"] != rollout_key or row["replan_model_keys"] != sample_keys[:row["replans"]]:
                raise ValueError(f"Model RNG mismatch for {condition} at {coordinate}")
    return conditions, verification


def summarize(conditions):
    out = {}
    for group in GROUPS:
        baseline = conditions[group, "full_uniform"]
        out[group] = {}
        for mode in MODES:
            records = conditions[group, mode]
            successes = Counter()
            added = Counter()
            lost = Counter()
            for coordinate, row in records.items():
                task, _ = coordinate
                success = row["success"]
                baseline_success = baseline[coordinate]["success"]
                successes[task] += success
                added[task] += success and not baseline_success
                lost[task] += baseline_success and not success
            task_results = {
                task: {
                    "successes": successes[task], "trials": 50,
                    "new_successes": added[task], "lost_successes": lost[task],
                    "net_successes": added[task] - lost[task],
                    "delta_percentage_points": 2 * (added[task] - lost[task]),
                } for task in TASK_ORDER
            }
            out[group][mode] = {
                "by_task": task_results, "successes": successes.total(), "trials": len(records),
                "success_rate": successes.total() / len(records),
                "delta_percentage_points": (added.total() - lost.total()) * 100 / len(records),
                "new_successes": added.total(), "lost_successes": lost.total(),
            }
    return out


def task_ranking(modes, task):
    order = {}
    for mode, result in sorted(modes.items(), key=lambda item: -item[1]["by_task"][task]["successes"]):
        count = result["by_task"][task]["successes"]
        order.setdefault(count, []).append(mode)
    return list(order.items())


def render_report(summary, manifest, verification):
    n_attempt_errors = sum(len(condition["infrastructure_errors"]) for condition in verification.values())
    lines = [
        "# ContextFlow 新示范图像采样消融", "",
        "8 个正式条件各 200 条有效 rollout，合计 1,600 条。任务顺序为 35 → 36 → 28 → 25。"
        "每个任务的初始状态索引为 0–49，初始状态哈希和逐轮重规划的 JAX key 已跨条件核验。"
        f"记录到 {n_attempt_errors} 次基础设施异常。", "",
        "| 示范组 | task35 | task36 | task28 | task25 |", "| --- | ---: | ---: | ---: | ---: |",
    ]
    for group in GROUPS:
        episodes = " | ".join(str(manifest["groups"][group][str(task)]["episode_id"]) for task in TASK_ORDER)
        lines.append(f"| {group} | {episodes} |")
    lines.extend([
        "", "## 同组基线对比", "",
        "| 组 | 采样 | 35 / 50 | 36 / 50 | 28 / 50 | 25 / 50 | 总成功 / 200 | 总成功率 | Δ百分点 | 新增成功 | 失去成功 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for group, modes in summary.items():
        for mode, result in modes.items():
            counts = " | ".join(str(result["by_task"][task]["successes"]) for task in TASK_ORDER)
            lines.append(f"| {group} | {MODE_NAMES[mode]} | {counts} | {result['successes']} | "
                         f"{result['success_rate']:.1%} | {result['delta_percentage_points']:+.1f} | "
                         f"{result['new_successes']} | {result['lost_successes']} |")
    lines.extend([
        "", "## 按任务配对", "",
        "每格为相对同组全段均匀的新增成功／失去成功。", "",
        "| 组 | 采样 | task35 | task36 | task28 | task25 |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ])
    for group, modes in summary.items():
        for mode in MODES[1:]:
            tasks = modes[mode]["by_task"]
            cells = " | ".join(f"{tasks[task]['new_successes']}／{tasks[task]['lost_successes']}" for task in TASK_ORDER)
            lines.append(f"| {group} | {MODE_NAMES[mode]} | {cells} |")
    lines.extend(["", "## task36", ""])
    rankings = {}
    for group in GROUPS:
        ranking = task_ranking(summary[group], 36)
        rankings[group] = [set(modes) for _, modes in ranking]
        formatted = " ＞ ".join(
            " ＝ ".join(MODE_NAMES[mode] for mode in modes) + f"（{count}/50）" for count, modes in ranking
        )
        lines.append(f"- {group} 组 episode {manifest['groups'][group]['36']['episode_id']} 的排名为 {formatted}。")
    lines.append("- 两条示范的采样排名" + ("一致。" if rankings["A"] == rankings["B"] else "不同。"))

    lines.extend(["", "## 总体变化来自哪些任务", ""])
    for group in GROUPS:
        for mode in MODES[1:]:
            result = summary[group][mode]
            differences = result["by_task"]
            largest = max(abs(row["net_successes"]) for row in differences.values())
            contributions = "，".join(
                f"task{task} {differences[task]['net_successes']:+d}" for task in TASK_ORDER
            )
            leaders = "、".join(f"task{task}" for task in TASK_ORDER if abs(differences[task]["net_successes"]) == largest)
            delta = result["delta_percentage_points"]
            change = f"{delta:+.1f} 个百分点"
            lead = f"绝对变化最大的是 {leaders}。" if largest else "四个任务的净成功数均持平。"
            lines.append(f"- {group} 组{MODE_NAMES[mode]}总体变化 {change}。各任务净成功数变化为 {contributions}。{lead}")
    lines.extend([""])
    for mode in MODES[1:]:
        directions = [summary[group][mode]["delta_percentage_points"] > 0 for group in GROUPS]
        winning_groups = "、".join(group for group, wins in zip(GROUPS, directions, strict=True) if wins)
        finding = f"在 {winning_groups} 组高于同时运行的全段均匀基线。" if winning_groups else "两组均未超过同时运行的全段均匀基线。"
        lines.append(f"- {MODE_NAMES[mode]}{finding}")
    lines.extend([
        "", "## 复核与适用范围", "",
        "- 正式对比使用各组本轮的全段均匀基线。此前消融模型随机流在整组中连续推进，本轮按任务、初始状态和重规划序号对齐。",
        "- 本轮覆盖这四个任务、每任务两条新示范和固定的 50 个初始状态。全段随机结果仅适用于本次锁定的帧索引。",
        "- [示范与帧索引清单](demonstrations.json) · [机器可读汇总与日志索引](results.json) · [初始状态](initial-states.json) · [独立冒烟验证](smoke/checks.json) · [全部示范的实际加载检查](smoke/all-demo-loads.json) · [运行日志](driver.log)",
        "",
    ])
    return "\n".join(lines)


def main(run_dir):
    manifest = read_json(run_dir / "demonstrations.json")
    preflight = read_json(run_dir / "smoke/all-demo-loads.json")
    conditions, verification = load_conditions(run_dir, manifest, preflight)
    summary = summarize(conditions)
    total = sum(len(rows) for rows in conditions.values())
    if total != 1600:
        raise ValueError(f"Expected 1,600 valid records, got {total}")
    result = {
        "formal_valid_rollouts": total, "all_initial_states_and_model_keys_verified": True,
        "results": summary, "verification": verification,
    }
    report = render_report(summary, manifest, verification)
    results_path = run_dir / "results.json"
    if results_path.exists():
        (run_dir / "results-rerun.json").unlink(missing_ok=True)
        write_json(run_dir / "results-rerun.json", result)
        (run_dir / "results-rerun.json").replace(results_path)
    else:
        write_json(results_path, result)
    (run_dir / "report.md").write_text(report)
    print(f"Verified {total} valid formal rollouts across eight conditions", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    main(parser.parse_args().run_dir)
