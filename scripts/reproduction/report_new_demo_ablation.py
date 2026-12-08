
"""Audit paired ContextFlow rollout records and write machine-readable and Markdown summaries."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from prepare_middle_60_ablation import ALL_GROUPS, MANIFEST, MODE, SMOKE_DIR, sha256, validate_historical_client
from prepare_new_demo_ablation import GROUPS, MODES, TASK_ORDER, jsonl, read_json
from run_middle_60_ablation import audit_rollouts, baseline_rows
from run_new_demo_ablation import tasks_in_suite, validate_demos, validate_records

MODE_NAMES = {
    "full_uniform": "全段均匀",
    "half_uniform": "前半段均匀",
    "full_random": "全段随机",
    "second_half_uniform": "后半段均匀",
    MODE: "中段均匀",
}
REPORT_MODES = (*MODES, MODE)


def expected_model_keys(coordinates, max_replans, *, base_seed=0):
    task_ids, initial_states = zip(*coordinates, strict=True)
    with jax.default_device(jax.devices("cpu")[0]):
        def derive(task, initial_state):
            task_key = jax.random.fold_in(jax.random.key(base_seed, impl="threefry2x32"), task)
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


def load_paired_history(run_dir, manifest, preflight):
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


def load_historical_c(run_dir):
    conditions, verification = {}, {}
    for mode in MODES:
        directory = run_dir / "C" / mode
        protocol = read_json(directory / "protocol.json")
        records = jsonl(directory / "rollouts.jsonl")
        validate_records(records, protocol, TASK_ORDER, historical=True)
        individual, logs = [], {}
        for suite in protocol["suite_order"]:
            accepted = read_json(directory / f"{suite}-accepted.json")
            attempt = directory / accepted["attempt"]
            suite_records = jsonl(attempt / accepted["journal"])
            validate_records(suite_records, protocol, tasks_in_suite(protocol, suite), historical=True)
            validate_historical_client(attempt, protocol, suite, suite_records)
            if sum(row["success"] for row in suite_records) != read_json(attempt / f"{suite}.json")["summary"]["total_successes"]:
                raise ValueError(f"Historical C summary mismatch: {attempt}, {suite}")
            individual.extend(suite_records)
            logs[suite] = {
                "pid": int((attempt / "server.pid").read_text()),
                "server_log": str((attempt / "server.log").relative_to(run_dir)),
                "client_log": str((attempt / f"{suite}.log").relative_to(run_dir)),
            }
        if individual != records or read_json(directory / "completed.json")["valid_rollouts"] != 200:
            raise ValueError(f"Incomplete historical C condition: {directory}")
        conditions["C", mode] = {(row["task_id"], row["initial_state_index"]): row for row in records}
        verification[f"C/{mode}"] = {
            "valid_rollouts": len(records),
            "replans": None,
            "accepted_logs_by_suite": logs,
            "infrastructure_errors": infrastructure_errors(run_dir, directory),
            "protocol": str((directory / "protocol.json").relative_to(run_dir)),
            "rollout_journal": str((directory / "rollouts.jsonl").relative_to(run_dir)),
            "outcome_source": "original_client_logs_and_video_filenames",
            "initial_states_and_model_keys_verified": False,
        }
    return conditions, verification


def infrastructure_errors(run_dir, directory):
    errors = []
    for status_path in sorted(directory.glob("attempt-*/status.json")):
        status = read_json(status_path)
        if status["status"] != "finished":
            errors.append({"path": str(status_path.relative_to(run_dir)), **status})
    return errors


def load_middle_conditions(run_dir, groups=ALL_GROUPS):
    conditions, verification = {}, {}
    state_hashes = read_json(run_dir / "initial-states.json")
    manifest_path = run_dir / MANIFEST
    manifest = read_json(manifest_path)
    for group in groups:
        directory = run_dir / group / MODE
        spec = directory / "protocol.json"
        protocol = read_json(spec)
        baseline_protocol = directory / protocol["baseline_protocol"]
        completed = read_json(directory / "completed.json")
        continuous = group == "C"
        if (
            protocol["demonstration_group"] != group or protocol["frame_sampling_mode"] != MODE
            or protocol["model_rng_mode"] != ("continuous" if continuous else "paired")
            or protocol["initial_state_indices"] != list(range(50))
            or protocol["task_evaluation_order"] != list(TASK_ORDER)
            or protocol["demonstration_manifest_sha256"] != sha256(manifest_path)
            or protocol["baseline_protocol_sha256"] != sha256(baseline_protocol)
            or protocol["baseline_rollouts_sha256"] != sha256(baseline_protocol.with_name("rollouts.jsonl"))
            or completed["valid_rollouts"] != 200
        ):
            raise ValueError(f"Middle protocol or completion mismatch: {directory}")
        for task in map(str, TASK_ORDER):
            demo = manifest["groups"][group][task]
            locked = protocol["demonstrations"][task]
            if (
                any(locked[key] != demo[key] for key in ("episode_id", "total_frames", "source_sha256"))
                or any(locked[key] != value for key, value in demo["sampling"][MODE].items())
            ):
                raise ValueError(f"Middle protocol demonstration mismatch: {directory}, task{task}")
        smoke_path = run_dir / SMOKE_DIR / group / "accepted.json"
        smoke = read_json(smoke_path)
        if smoke["protocol_sha256"] != sha256(spec):
            raise ValueError(f"Smoke result does not match {spec}")
        baseline = baseline_rows(run_dir, group)
        accepted_dir = directory / completed["attempt"] if continuous else directory
        records = jsonl(directory / "rollouts.jsonl")
        validate_records(records, protocol, TASK_ORDER)
        individual, logs, pairs = [], {}, Counter()
        for suite in protocol["suite_order"]:
            accepted = read_json(accepted_dir / f"{suite}-accepted.json")
            attempt = directory / accepted["attempt"]
            status = read_json(attempt / "status.json")
            if (
                (continuous and (attempt != accepted_dir or status["status"] != "finished"))
                or read_json(attempt / f"{suite}-exit-status.json")["returncode"] != 0
                or read_json(attempt / "protocol.json") != protocol
                or "Caught exception:" in (attempt / f"{suite}.log").read_text()
            ):
                raise ValueError(f"Invalid accepted run: {attempt}, {suite}")
            server_log = attempt / "server.log"
            task_ids = tasks_in_suite(protocol, suite)
            validate_demos(server_log, protocol, smoke["live_demos"], task_ids)
            suite_records = jsonl(attempt / accepted["journal"])
            validate_records(suite_records, protocol, task_ids)
            if sum(row["success"] for row in suite_records) != read_json(attempt / f"{suite}.json")["summary"]["total_successes"]:
                raise ValueError(f"Client summary mismatch: {attempt}, {suite}")
            video_dir = Path("output/reproduction") / run_dir.name / group / MODE / attempt.name / suite
            counts = audit_rollouts(suite_records, protocol, baseline, state_hashes, video_dir)
            if counts != read_json(attempt / f"{suite}-pairing-verification.json"):
                raise ValueError(f"Pairing audit mismatch: {attempt}, {suite}")
            pairs.update(counts)
            individual.extend(suite_records)
            logs[suite] = {
                "pid": int((attempt / "server.pid").read_text()),
                "server_log": str(server_log.relative_to(run_dir)),
                "client_log": str((attempt / f"{suite}.log").relative_to(run_dir)),
                "client_exit_status": str((attempt / f"{suite}-exit-status.json").relative_to(run_dir)),
                "attempt_status": str((attempt / "status.json").relative_to(run_dir)),
            }
        if records != individual:
            raise ValueError(f"Middle accepted and consolidated records differ: {directory}")
        coordinates = {(row["task_id"], row["initial_state_index"]): row for row in records}
        if not continuous:
            reference_keys = expected_model_keys(sorted(coordinates), max(row["replans"] for row in records))
            for coordinate, row in coordinates.items():
                rollout_key, sample_keys = reference_keys[coordinate]
                if row["rollout_model_key"] != rollout_key or row["replan_model_keys"] != sample_keys[:row["replans"]]:
                    raise ValueError(f"Middle model RNG mismatch: {group} at {coordinate}")
        conditions[group, MODE] = coordinates
        verification[f"{group}/{MODE}"] = {
            "valid_rollouts": len(records),
            "replans": sum(row["replans"] for row in records),
            "accepted_logs_by_suite": logs,
            "infrastructure_errors": infrastructure_errors(run_dir, directory),
            "protocol": str(spec.relative_to(run_dir)),
            "rollout_journal": str((directory / "rollouts.jsonl").relative_to(run_dir)),
            "baseline_protocol": str(baseline_protocol.resolve().relative_to(run_dir.resolve())),
            "baseline_rollout_journal": str(Path(group) / "full_uniform/rollouts.jsonl"),
            "smoke": str(smoke_path.relative_to(run_dir)),
            "model_rng_mode": protocol["model_rng_mode"],
            "initial_states_and_model_keys_verified": not continuous,
            "initial_state_hashes_matched_asset": len(records),
            "pairing": dict(pairs),
            "configuration_notes": protocol.get("configuration_notes", []),
        }
    return conditions, verification


def summarize(conditions):
    out = {}
    for group in (group for group in ALL_GROUPS if (group, "full_uniform") in conditions):
        baseline = conditions[group, "full_uniform"]
        out[group] = {}
        for mode in (mode for mode in REPORT_MODES if (group, mode) in conditions):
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


def render_report(summary, episodes, verification, startup_errors):
    n_attempt_errors = sum(len(condition["infrastructure_errors"]) for condition in verification.values())
    n_conditions = len(verification)
    total = sum(condition["valid_rollouts"] for condition in verification.values())
    n_new = sum(summary[group][MODE]["trials"] for group in summary if MODE in summary[group])
    total_line = f"{n_conditions} 个条件各 200 条有效 rollout，合计 {total:,} 条"
    total_line += f"，其中 {n_new} 条为本次新增。" if n_new else "。"
    lines = [
        "# ContextFlow 示范图像采样消融", "",
        total_line + "任务顺序为 35 → 36 → 28 → 25。每个任务的初始状态索引为 0–49。",
        f"记录到 {n_attempt_errors} 次正式评测尝试异常和 {len(startup_errors)} 次启动或冒烟异常。", "",
        "| 示范组 | task35 | task36 | task28 | task25 |", "| --- | ---: | ---: | ---: | ---: |",
    ]
    for group in summary:
        cells = " | ".join(str(episodes[group][str(task)]) for task in TASK_ORDER)
        lines.append(f"| {group} | {cells} |")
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
        for mode in (mode for mode in modes if mode != "full_uniform"):
            tasks = modes[mode]["by_task"]
            cells = " | ".join(f"{tasks[task]['new_successes']}／{tasks[task]['lost_successes']}" for task in TASK_ORDER)
            lines.append(f"| {group} | {MODE_NAMES[mode]} | {cells} |")
    lines.extend(["", "## task36", ""])
    rankings = {}
    for group in summary:
        ranking = task_ranking(summary[group], 36)
        rankings[group] = [set(modes) for _, modes in ranking]
        formatted = " ＞ ".join(
            " ＝ ".join(MODE_NAMES[mode] for mode in modes) + f"（{count}/50）" for count, modes in ranking
        )
        lines.append(f"- {group} 组 episode {episodes[group]['36']} 的排名为 {formatted}。")
    if any(rankings["A"] != ranking for ranking in rankings.values()):
        lines.append("- 各条示范的采样排名有差异。")

    lines.extend(["", "## 总体变化来自哪些任务", ""])
    for group, modes in summary.items():
        for mode in (mode for mode in modes if mode != "full_uniform"):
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
    for mode in (mode for mode in REPORT_MODES[1:] if mode in summary["A"]):
        winning_groups = "、".join(group for group, modes in summary.items() if modes[mode]["delta_percentage_points"] > 0)
        finding = f"在 {winning_groups} 组高于组内全段均匀基线。" if winning_groups else "在各组均未超过组内全段均匀基线。"
        lines.append(f"- {MODE_NAMES[mode]}{finding}")
    lines.extend([
        "", "## 复核与适用范围", "",
        "- A、B 组的初始状态哈希和逐轮重规划的 JAX key 已跨条件核验。全段随机结果对应各组锁定的帧索引。",
        "- [A、B 组原有示范与帧索引](demonstrations.json) · [机器可读汇总与日志索引](results.json) · [初始状态](initial-states.json) · [独立冒烟验证](smoke/checks.json) · [示范加载检查](smoke/all-demo-loads.json) · [历史运行日志](driver.log)",
    ])
    if "C" in summary:
        lines.extend([
            "- C 组按任务和初始状态索引配对，历史逐回合结果由原始日志和视频文件名交叉核对。"
            "历史基线缺少逐回合初始状态哈希和模型 key。连续模型随机流随推理次数推进，逐回合模型噪声无法与基线逐一对齐核验。",
            "- C 组历史协议和帧索引见 [全段均匀](C/full_uniform/protocol.json) · [前半段均匀](C/half_uniform/protocol.json) · [全段随机](C/full_random/protocol.json) · [后半段均匀](C/second_half_uniform/protocol.json)。",
        ])
    if n_new:
        lines.extend([
            "- 中段均匀复用各组已完成的全段均匀记录。首尾各去掉 `T // 5` 帧，双视角共用保留区间的 8 个均匀索引。正式服务器载入的示范、两路图像和 128 个状态及动作均通过独立冒烟验证。",
            "- A、B 组逐条与基线核对初始状态哈希、rollout key 和双方都执行到的重规划 key。"
            "仅一侧执行到的重规划 key 另按派生公式核验。"
            "现用配置文件的默认 task36 示范与历史源码归档有差异，锁定协议显式指定了各组的示范。",
            "- C 组沿用种子 0 的连续随机流，一个服务器依次运行两个 suite。"
            "重规划间隔 5 步、预等待 10 步、输入尺寸 224 和 suite 步数上限来自经哈希核对的历史客户端。"
            "本次 C 组初始状态哈希已与当前锁定的状态文件核对。历史 C 运行时未保存逐包版本清单。",
            f"- [中段帧索引清单]({MANIFEST}) · [A 组冒烟]({SMOKE_DIR}/A/accepted.json) · [B 组冒烟]({SMOKE_DIR}/B/accepted.json) · [C 组冒烟]({SMOKE_DIR}/C/accepted.json) · [中段运行日志]({MODE}-driver.log) · [运行源码哈希]({MODE}-source-files.sha256)",
        ])
    for error in startup_errors:
        lines.append(f"- 启动或冒烟异常已归档于 [运行记录]({error['path']})。")
    lines.append("")
    return "\n".join(lines)


def main(run_dir):
    manifest = read_json(run_dir / "demonstrations.json")
    preflight = read_json(run_dir / "smoke/all-demo-loads.json")
    conditions, verification = load_paired_history(run_dir, manifest, preflight)
    groups = GROUPS
    if (run_dir / "C/full_uniform/protocol.json").exists():
        historical_c, c_verification = load_historical_c(run_dir)
        conditions.update(historical_c)
        verification.update(c_verification)
        groups = ALL_GROUPS
    include_middle = (run_dir / MANIFEST).exists()
    if include_middle:
        if groups != ALL_GROUPS:
            raise ValueError("Middle-60% report requires all three groups' historical baselines")
        middle, middle_verification = load_middle_conditions(run_dir)
        conditions.update(middle)
        verification.update(middle_verification)
    startup_errors = []
    for path in sorted(run_dir.glob(f"{MODE}-driver-launch-*-exit-status.txt")):
        returncode = int(path.read_text().strip())
        if returncode:
            startup_errors.append({
                "path": str(path.relative_to(run_dir)), "driver_returncode": returncode,
                "driver_log": f"{MODE}-driver.log",
            })
    for path in sorted(run_dir.glob(f"{SMOKE_DIR}/*/attempt-*/status.json")):
        status = read_json(path)
        if status["status"] != "finished":
            startup_errors.append({"path": str(path.relative_to(run_dir)), **status})

    summary = summarize(conditions)
    total = sum(len(rows) for rows in conditions.values())
    expected = {(group, mode) for group in groups for mode in (REPORT_MODES if include_middle else MODES)}
    if conditions.keys() != expected or total != 200 * len(expected):
        raise ValueError(f"Expected {len(expected)} conditions with 200 records each, found {len(conditions)} and {total}")
    result = {
        "formal_conditions": len(conditions), "formal_valid_rollouts": total,
        "new_valid_rollouts": sum(len(rows) for (_, mode), rows in conditions.items() if mode == MODE),
        "all_initial_states_and_model_keys_verified": "C" not in summary,
        "initial_states_and_model_keys_verified_groups": list(GROUPS),
        "results": summary, "verification": verification,
        "startup_and_smoke_errors": startup_errors,
    }
    episodes = {
        group: {
            task: demo["episode_id"] for task, demo in read_json(
                run_dir / group / "full_uniform/protocol.json"
            )["demonstrations"].items()
        } for group in summary
    }
    report = render_report(summary, episodes, verification, startup_errors)
    outputs = {"report.md": report, "results.json": json.dumps(result, indent=2, ensure_ascii=False) + "\n"}
    for filename, content in outputs.items():
        (run_dir / f"{filename}.tmp").write_text(content)
    for filename in outputs:
        (run_dir / f"{filename}.tmp").replace(run_dir / filename)
    print(f"Verified {total} valid formal rollouts across {len(conditions)} conditions", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    main(parser.parse_args().run_dir)
