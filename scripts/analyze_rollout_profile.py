#!/usr/bin/env python3
import argparse
import json
import os
from collections import defaultdict

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    matplotlib = None
    plt = None


def discover_jsonl_paths(inputs):
    paths = []
    for item in inputs:
        if os.path.isdir(item):
            for name in sorted(os.listdir(item)):
                if name.endswith(".jsonl"):
                    paths.append(os.path.join(item, name))
        elif item.endswith(".jsonl") and os.path.exists(item):
            paths.append(item)
    return paths


def load_rows(paths):
    rows = []
    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                row["_source_path"] = path
                rows.append(row)
    return rows


def row_to_metrics(row):
    metrics = {}

    for key, value in row.get("durations_s", {}).items():
        metrics[f"durations/{key}"] = float(value)

    for key, value in row.get("manager_profile", {}).items():
        metrics[key] = float(value)

    for agg_name in ("sum", "mean", "max", "min"):
        for key, value in row.get("worker_profile_summary", {}).get(agg_name, {}).items():
            metrics[f"worker_{agg_name}/{key}"] = float(value)

    worker_profile_sums = defaultdict(float)
    for worker in row.get("workers", []):
        metrics["num_workers"] = float(len(row.get("workers", [])))
        metrics["num_workers_done_after_step"] = metrics.get("num_workers_done_after_step", 0.0) + float(bool(worker.get("done_after_step", False)))
        metrics["num_workers_invalid_action"] = metrics.get("num_workers_invalid_action", 0.0) + float(not bool(worker.get("is_action_valid", True)))
        for key, value in worker.get("profile", {}).items():
            worker_profile_sums[f"workers_sum/{key}"] += float(value)
    metrics.update(worker_profile_sums)

    for key in (
        "batch_size",
        "num_active_before_step",
        "num_inactive_before_step",
        "num_online",
        "num_offline",
        "trainer_global_step",
        "validation_batch_step",
        "rollout_step",
    ):
        if key in row and row[key] is not None:
            metrics[key] = float(row[key])

    return metrics


def mean_by_key(metric_rows):
    accumulator = defaultdict(list)
    for metrics in metric_rows:
        for key, value in metrics.items():
            accumulator[key].append(float(value))
    return {key: sum(values) / len(values) for key, values in accumulator.items() if values}


def sum_by_key(metric_rows):
    accumulator = defaultdict(float)
    for metrics in metric_rows:
        for key, value in metrics.items():
            accumulator[key] += float(value)
    return dict(accumulator)


def plot_single_bar(values, title, ylabel, output_path):
    if plt is None or not values:
        return
    labels = list(values.keys())
    heights = [values[label] for label in labels]
    plt.figure(figsize=(max(8, len(labels) * 0.5), 5))
    plt.bar(labels, heights)
    plt.title(title)
    plt.ylabel(ylabel)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_sync_series(metric_rows, output_path):
    if plt is None:
        return
    x = list(range(len(metric_rows)))
    sync_idle = [row.get("env_batch/sync_idle_sum_s", 0.0) for row in metric_rows]
    driver_overhead = [row.get("env_batch/driver_overhead_s", 0.0) for row in metric_rows]
    env_wall = [row.get("durations/env_manager_step_wall_s", 0.0) for row in metric_rows]
    if not any(sync_idle) and not any(driver_overhead) and not any(env_wall):
        return
    plt.figure(figsize=(10, 5))
    plt.plot(x, sync_idle, label="sync_idle_sum_s")
    plt.plot(x, driver_overhead, label="driver_overhead_s")
    plt.plot(x, env_wall, label="env_manager_step_wall_s")
    plt.xlabel("Profile Row")
    plt.ylabel("Seconds")
    plt.title("Sync and Env Timing Over Time")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_phase(rows, phase, output_dir):
    metric_rows = [row_to_metrics(row) for row in rows]
    if not metric_rows:
        return {}

    mean_metrics = mean_by_key(metric_rows)
    sum_metrics = sum_by_key(metric_rows)

    duration_keys = [
        "durations/online_generate_s",
        "durations/offline_sample_s",
        "durations/env_manager_step_wall_s",
    ]
    duration_values = {key: mean_metrics[key] for key in duration_keys if key in mean_metrics}
    plot_single_bar(
        duration_values,
        title=f"{phase} Mean Rollout Stage Durations",
        ylabel="Seconds",
        output_path=os.path.join(output_dir, f"{phase}_durations.png"),
    )

    env_keys = [
        "env_manager/projection_s",
        "env_manager/build_text_obs_s",
        "env_manager/save_history_s",
        "env_manager/build_anchor_s",
        "env_batch/submit_s",
        "env_batch/wait_all_s",
        "env_batch/get_ready_s",
        "env_batch/reconstruct_s",
        "worker_mean/model_server/http_s",
        "worker_mean/inventory/http_s",
        "worker_mean/expand/tree_add_predictions_s",
        "worker_mean/env/build_observation_s",
    ]
    env_values = {key: mean_metrics[key] for key in env_keys if key in mean_metrics}
    plot_single_bar(
        env_values,
        title=f"{phase} Mean Env Breakdown",
        ylabel="Seconds",
        output_path=os.path.join(output_dir, f"{phase}_env_breakdown.png"),
    )

    model_http_values = {}
    for key, value in mean_metrics.items():
        if key.startswith("workers_sum/model_server/") and key.endswith("/http_s"):
            model_http_values[key.replace("workers_sum/model_server/", "").replace("/http_s", "")] = value
    plot_single_bar(
        model_http_values,
        title=f"{phase} Mean Model Server HTTP Time Per Rollout Step",
        ylabel="Seconds",
        output_path=os.path.join(output_dir, f"{phase}_model_http.png"),
    )

    plot_sync_series(
        metric_rows,
        output_path=os.path.join(output_dir, f"{phase}_sync_series.png"),
    )

    time_metric_means = {
        key: value
        for key, value in mean_metrics.items()
        if key.endswith("_s") and not key.startswith("workers_sum/")
    }
    top_time_metrics = dict(sorted(time_metric_means.items(), key=lambda item: item[1], reverse=True)[:20])
    plot_single_bar(
        top_time_metrics,
        title=f"{phase} Top Mean Time Metrics",
        ylabel="Seconds",
        output_path=os.path.join(output_dir, f"{phase}_top_time_metrics.png"),
    )

    return {
        "num_rows": len(rows),
        "mean_metrics": mean_metrics,
        "sum_metrics": sum_metrics,
    }


def main():
    parser = argparse.ArgumentParser(description="Analyze rollout profiling JSONL logs and visualize timing breakdowns.")
    parser.add_argument("inputs", nargs="+", help="JSONL file(s) or directories containing rollout profile JSONL files.")
    parser.add_argument("--output-dir", default="rollout_profile_analysis", help="Directory for summary JSON and plots.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    paths = discover_jsonl_paths(args.inputs)
    if not paths:
        raise FileNotFoundError("No JSONL inputs found.")

    rows = load_rows(paths)
    if not rows:
        raise ValueError("No profile rows found in the provided inputs.")

    phase_to_rows = defaultdict(list)
    for row in rows:
        phase_to_rows[row.get("phase", "unknown")].append(row)

    summary = {
        "input_paths": paths,
        "num_rows": len(rows),
        "phases": {},
    }
    for phase, phase_rows in phase_to_rows.items():
        phase_dir = os.path.join(args.output_dir, phase)
        os.makedirs(phase_dir, exist_ok=True)
        summary["phases"][phase] = plot_phase(phase_rows, phase, phase_dir)

    summary_path = os.path.join(args.output_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Loaded {len(rows)} rows from {len(paths)} file(s).")
    print(f"Wrote summary to {summary_path}")
    if plt is None:
        print("matplotlib is not installed, so PNG plots were skipped. Install matplotlib to enable visualization output.")
    for phase, phase_summary in summary["phases"].items():
        print(f"{phase}: {phase_summary['num_rows']} rows")


if __name__ == "__main__":
    main()
