import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

METRICS = {
    "throughput_per_hour": "Throughput (tasks/hour)",
    "on_time_rate": "On-time fraction",
    "latency_p90_min": "P90 latency (minutes)",
    "stockout_sku_hours": "Stockouts (SKU hours)",
    "total_unfinished": "Unfinished tasks",
}
CONDITIONS = (
    "config_sha256",
    "initial_state_sha256",
    "num_robots",
    "sim_hours",
    "feature_mode",
    "max_episode_time",
    "stochastic_tasks_per_hour",
    "domain_randomization",
    "telemetry_noise",
    "movement_failures",
    "eval_steps",
)


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_rows(root):
    recorded = {}
    for manifest_path in root.rglob("manifest.json"):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        for command in manifest.get("commands", []):
            arguments = command.get("arguments", [])
            options = {
                arg[2:].replace("-", "_"): arguments[index + 1]
                for index, arg in enumerate(arguments[:-1])
                if arg.startswith("--") and not arguments[index + 1].startswith("--")
            }
            if "output_dir" in options:
                recorded[Path(options["output_dir"]).resolve()] = options
    rows = []
    for path in sorted(root.rglob("metrics.json")):
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict) or data.get("mode") not in ("baseline", "policy"):
            print(f"Skipping non-evaluation metrics: {path}")
            continue
        required = ("schema_version", "config", "seed", "num_robots", "sim_hours", "feature_mode")
        if any(data.get(key) is None for key in required):
            raise ValueError(f"Missing comparison metadata: {path}")
        for key in METRICS:
            value = data.get(key)
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"Invalid {key}: {path}")
        options = recorded.get(path.parent.resolve(), {})
        for key in CONDITIONS:
            if key not in data and key in options:
                data[key] = options[key]
        data["source"] = str(path.relative_to(root))
        rows.append(data)
    if not rows:
        raise ValueError("No flat baseline/policy evaluation metrics found.")
    return rows


def validate_pairs(rows):
    pairs: defaultdict[tuple, dict] = defaultdict(dict)
    config_conditions: dict[str, tuple] = {}
    for row in rows:
        config = str(row["config"])
        conditions = tuple(row.get(key) for key in CONDITIONS if key != "initial_state_sha256")
        if config in config_conditions and config_conditions[config] != conditions:
            raise ValueError(f"Comparison conditions differ for {config}")
        config_conditions[config] = conditions
        pair = pairs[(config, row["seed"])]
        if row["mode"] in pair:
            raise ValueError(f"Duplicate config/seed/mode: {config}, {row['seed']}, {row['mode']}")
        pair[row["mode"]] = row
    deltas = []
    for (config, seed), pair in sorted(pairs.items()):
        if set(pair) != {"baseline", "policy"}:
            raise ValueError(f"Unmatched baseline/policy seed: {config}, {seed}")
        if pair["baseline"].get("initial_state_sha256") != pair["policy"].get(
            "initial_state_sha256"
        ):
            raise ValueError(f"Initial scenario differs for {config}, seed {seed}")
        delta = {"config": config, "seed": seed, "direction": "policy_minus_baseline"}
        for metric in METRICS:
            baseline, policy = pair["baseline"].get(metric), pair["policy"].get(metric)
            delta[metric] = None if baseline is None or policy is None else policy - baseline
        deltas.append(delta)
    return deltas


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(str(row["config"]), row["mode"])].append(row)
    result = []
    for (config, mode), group in sorted(groups.items()):
        summary = {"config": config, "mode": mode, "seeds": len(group)}
        for metric in METRICS:
            values = [row[metric] for row in group if row.get(metric) is not None]
            summary[f"{metric}_mean"] = mean(values) if values else None
            summary[f"{metric}_n"] = len(values)
        result.append(summary)
    return result


def plot(rows, destination):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    configs = sorted({str(row["config"]) for row in rows})
    for metric, label in METRICS.items():
        fig, ax = plt.subplots(figsize=(max(7, len(configs) * 3), 5))
        for mode_index, (mode, color) in enumerate(
            (("baseline", "#788797"), ("policy", "#168377"))
        ):
            for index, config in enumerate(configs):
                group = sorted(
                    (row for row in rows if str(row["config"]) == config and row["mode"] == mode),
                    key=lambda row: row["seed"],
                )
                values = [row[metric] for row in group if row.get(metric) is not None]
                x = index + (mode_index - 0.5) * 0.36
                legend = mode if index == 0 else None
                if values:
                    ax.bar(x, mean(values), width=0.34, color=color, alpha=0.7, label=legend)
                    offsets = (
                        [0.0]
                        if len(values) == 1
                        else [(i / (len(values) - 1) - 0.5) * 0.22 for i in range(len(values))]
                    )
                    ax.scatter(
                        [x + offset for offset in offsets], values, s=24, color="black", zorder=3
                    )
                else:
                    ax.text(x, 0, "N/A", ha="center", va="bottom", fontsize=8)
                    ax.bar(x, float("nan"), width=0.34, color=color, label=legend)
        labels = {
            "royal_london_inspired_large": "Large hospital",
            "small_demo_hospital": "Small hospital",
        }
        ax.set_xticks(
            range(len(configs)),
            [labels.get(Path(config).stem, Path(config).stem) for config in configs],
            rotation=15,
        )
        ax.set_ylabel(label)
        ax.set_title("Seed means and individual observations")
        ax.legend()
        fig.tight_layout()
        for extension in ("png", "svg"):
            fig.savefig(destination / f"{metric}.{extension}", dpi=160)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Summarize flat experiment metrics; plots show observed seeds, without inferred CIs."
    )
    parser.add_argument("root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    rows = load_rows(root)
    deltas = validate_pairs(rows)
    summaries = aggregate(rows)
    destination = args.output_dir or root / "summary"
    destination.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    write_csv(destination / "combined.csv", rows, fields)
    write_csv(destination / "aggregate.csv", summaries, list(summaries[0]))
    write_csv(destination / "paired_deltas.csv", deltas, list(deltas[0]))
    plot(rows, destination)
    plot_training(root, destination)
    print(f"Summarized {len(rows)} evaluations into {destination}")


def plot_training(root, destination):
    """Plot training diagnostics separately from held-out evaluation outcomes."""
    import matplotlib.pyplot as plt

    histories = []
    for path in sorted(root.rglob("training_iterations.csv")):
        with path.open(newline="", encoding="utf-8-sig") as stream:
            histories.append((path.parent.parent.parent.name, list(csv.DictReader(stream))))
    for metric, label in (
        ("reward", "Training reward"),
        ("total_loss", "PPO loss"),
        ("edge_nll", "Edge-cost NLL"),
    ):
        fig, ax = plt.subplots(figsize=(8, 5))
        for name, history in histories:
            points = [
                (float(row["sim_hours"]), float(row[metric]))
                for row in history
                if row.get(metric) not in (None, "")
            ]
            if points:
                x, y = zip(*points)
                ax.plot(x, y, marker="o", label=name)
        if not ax.lines:
            plt.close(fig)
            continue
        ax.set(
            xlabel="Simulated training hours",
            ylabel=label,
            title="Training diagnostic — not held-out policy performance",
        )
        ax.legend()
        fig.tight_layout()
        for extension in ("png", "svg"):
            fig.savefig(destination / f"training_{metric}.{extension}", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    main()
