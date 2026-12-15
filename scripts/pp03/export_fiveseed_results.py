from __future__ import annotations

import csv
import argparse
import hashlib
import json
import math
import statistics
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "pp03"
ARCHIVES = RESULTS / "archives"
TABLES = RESULTS / "tables" / "five_seed"
FIGURES = RESULTS / "figures" / "five_seed"

FEATURE_SETS = {
    "FS01_CU": {"id": "FS01", "pattern": "iTransformer_FS01_5Seeds_*.zip"},
    "FS02_PAPER_CU": {"id": "FS02", "pattern": "iTransformer_FS02_5Seeds_*.zip"},
    "FS03_PAPER_EXO": {"id": "FS03", "pattern": "iTransformer_FS03_5Seeds_*.zip"},
    "FS04_METALS_CU": {"id": "FS04", "pattern": "iTransformer_FS04_5Seeds_*.zip"},
    "FS05_METALS_EXO": {"id": "FS05", "pattern": "iTransformer_FS05_5Seeds_*.zip"},
    "FS06_WTI_CU": {
        "id": "FS06",
        "pattern": "iTransformer_FS06_5Seeds_0bdcbf893b7a.zip",
    },
}
SEEDS = {"41", "42", "43", "44", "45"}
EXPECTED_NEURAL = 120
EXPECTED_NAIVE = 12
METRIC_COLUMNS = {
    "mae",
    "rmse",
    "mse",
    "mape_pct",
    "r2",
    "directional_accuracy_pct",
}
ARCHIVE_TABLES = (
    "metrics_by_seed.csv",
    "metrics_mean_std.csv",
    "naive_baseline_metrics.csv",
    "dm_vs_naive_by_seed.csv",
    "dm_seed_summary_descriptive.csv",
    "data_quality.csv",
    "config.json",
    "run_status.json",
)


def read_csv(zf: zipfile.ZipFile, name: str) -> list[dict[str, str]]:
    with zf.open(name) as stream:
        return list(csv.DictReader(line.decode("utf-8-sig") for line in stream))


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def mean(values: list[float]) -> float:
    return statistics.fmean(values)


def number(row: dict[str, str], column: str) -> float:
    value = float(row[column])
    if not math.isfinite(value):
        raise ValueError(f"Non-finite value in {column}: {value}")
    return value


def archive_for(fs: str) -> Path:
    matches = sorted(ARCHIVES.glob(FEATURE_SETS[fs]["pattern"]))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one {FEATURE_SETS[fs]['pattern']} under {ARCHIVES}; found {len(matches)}"
        )
    return matches[0]


def load_and_validate(fs: str, path: Path) -> dict[str, Any]:
    archive_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    with zipfile.ZipFile(path) as zf:
        corrupt_member = zf.testzip()
        if corrupt_member:
            raise ValueError(f"Corrupt ZIP member in {path.name}: {corrupt_member}")

        names = set(zf.namelist())
        required = {
            "config.json",
            "run_status.json",
            "metrics_by_seed.csv",
            "metrics_mean_std.csv",
            "naive_baseline_metrics.csv",
            "seed42_metrics.csv",
            "seed42_predictions.csv",
            "dm_vs_naive_by_seed.csv",
            "dm_seed_summary_descriptive.csv",
            "data_quality.csv",
            "raw_predictions.csv",
            "figures/itransformer_90_expanding_5seed_overview.png",
        }
        missing = sorted(required - names)
        if missing:
            raise ValueError(f"{path.name} is missing required outputs: {missing}")

        config = json.loads(zf.read("config.json"))
        status = json.loads(zf.read("run_status.json"))
        metrics = read_csv(zf, "metrics_by_seed.csv")
        means = read_csv(zf, "metrics_mean_std.csv")
        naive_metrics = read_csv(zf, "naive_baseline_metrics.csv")
        dm = read_csv(zf, "dm_vs_naive_by_seed.csv")
        dm_summary = read_csv(zf, "dm_seed_summary_descriptive.csv")
        data_quality = read_csv(zf, "data_quality.csv")

        if status.get("state") != "complete":
            raise ValueError(f"{path.name} run is not complete: {status.get('state')}")
        if status.get("completed_neural_fits") != EXPECTED_NEURAL or status.get(
            "expected_neural_fits"
        ) != EXPECTED_NEURAL:
            raise ValueError(f"{path.name} does not contain all 120 neural fits")
        if status.get("completed_naive_baselines") != EXPECTED_NAIVE or status.get(
            "expected_naive_baselines"
        ) != EXPECTED_NAIVE:
            raise ValueError(f"{path.name} does not contain all 12 Naive baselines")
        if config.get("active_feature_sets") != [fs]:
            raise ValueError(f"{path.name} is configured for {config.get('active_feature_sets')}, expected {fs}")

        expected_sha = config.get("sha256")
        hashes = {row.get("data_sha256") for row in metrics}
        if len(hashes) != 1 or expected_sha not in hashes:
            raise ValueError(f"Data fingerprint mismatch in {path.name}: config={expected_sha}, rows={hashes}")
        if {row.get("feature_set") for row in metrics} != {fs}:
            raise ValueError(f"Unexpected feature set in {path.name}")

        counts: dict[str, int] = defaultdict(int)
        keys: set[tuple[str, str, str, str]] = set()
        for row in metrics:
            model, seed = row["model"], row["seed"]
            if model not in {"itransformer_direct", "itransformer_residual", "naive"}:
                raise ValueError(f"Unknown model in {path.name}: {model}")
            if model == "naive":
                if seed != "shared":
                    raise ValueError(f"Naive rows should use the shared seed in {path.name}")
            elif seed not in SEEDS:
                raise ValueError(f"Unexpected seed {seed} in {path.name}")
            key = (row["ratio"], row["scheme"], model, seed)
            if key in keys:
                raise ValueError(f"Duplicate metric job in {path.name}: {key}")
            keys.add(key)
            counts[model] += 1
            if not METRIC_COLUMNS.issubset(row) or any(not row.get(c) for c in METRIC_COLUMNS):
                raise ValueError(f"Missing one or more requested metrics in {path.name}: {key}")
            for column in METRIC_COLUMNS:
                number(row, column)

        expected_counts = {"itransformer_direct": 60, "itransformer_residual": 60, "naive": 12}
        if dict(counts) != expected_counts or len(metrics) != 132:
            raise ValueError(f"Unexpected metrics row counts in {path.name}: {dict(counts)}")
        if len(means) != 24 or len(naive_metrics) != 12 or len(data_quality) != 6:
            raise ValueError(f"Unexpected aggregate table row counts in {path.name}")
        if len(dm) != 120 or len(dm_summary) != 24:
            raise ValueError(f"Unexpected DM output row counts in {path.name}")
        history_files = sum(name.endswith("/history.csv") for name in names)
        if history_files != EXPECTED_NEURAL:
            raise ValueError(f"Expected 120 saved training histories in {path.name}; found {history_files}")
        if any(not row.get("p_L1") or not row.get("p_L2") for row in dm):
            raise ValueError(f"Missing DM-HAC p-values in {path.name}")

        # Verify every saved prediction group has the expected test length and reproduces MAE.
        pred_count: dict[tuple[str, str, str, str], int] = defaultdict(int)
        abs_error_sum: dict[tuple[str, str, str, str], float] = defaultdict(float)
        with zf.open("raw_predictions.csv") as stream:
            for row in csv.DictReader(line.decode("utf-8-sig") for line in stream):
                key = (f"{float(row['ratio']):.3f}", row["scheme"], row["model"], row["seed"])
                pred_count[key] += 1
                abs_error_sum[key] += float(row["absolute_error"])
        if len(pred_count) != 132:
            raise ValueError(f"Expected 132 raw prediction groups in {path.name}; found {len(pred_count)}")
        for row in metrics:
            key = (f"{float(row['ratio']):.3f}", row["scheme"], row["model"], row["seed"])
            count = pred_count.get(key, 0)
            if count != int(row["n_test"]):
                raise ValueError(f"Prediction length mismatch in {path.name} for {key}: {count} != {row['n_test']}")
            recomputed_mae = abs_error_sum[key] / count
            if abs(recomputed_mae - number(row, "mae")) > 1e-6:
                raise ValueError(f"Raw-prediction MAE mismatch in {path.name} for {key}")

        archive_members = {
            name: zf.read(name)
            for name in ARCHIVE_TABLES + ("figures/itransformer_90_expanding_5seed_overview.png",)
        }

    return {
        "fs": fs,
        "path": path,
        "archive_sha256": archive_hash,
        "config": config,
        "status": status,
        "metrics": metrics,
        "means": means,
        "naive_metrics": naive_metrics,
        "dm": dm,
        "dm_summary": dm_summary,
        "data_quality": data_quality,
        "prediction_rows": sum(pred_count.values()),
        "history_files": history_files,
        "members": archive_members,
    }


def feature_summary(item: dict[str, Any]) -> dict[str, Any]:
    fs, metrics = item["fs"], item["metrics"]
    direct = [number(row, "mae") for row in metrics if row["model"] == "itransformer_direct"]
    residual_rows = [row for row in metrics if row["model"] == "itransformer_residual"]
    residual = [number(row, "mae") for row in residual_rows]
    naive = [number(row, "mae") for row in metrics if row["model"] == "naive"]
    direct_groups: dict[tuple[str, str], list[float]] = defaultdict(list)
    residual_groups: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in metrics:
        if row["model"] == "itransformer_direct":
            direct_groups[(row["ratio"], row["scheme"])].append(number(row, "mae"))
        elif row["model"] == "itransformer_residual":
            residual_groups[(row["ratio"], row["scheme"])].append(number(row, "mae"))
    direct_seed_sd = [statistics.stdev(v) for v in direct_groups.values()]
    residual_seed_sd = [statistics.stdev(v) for v in residual_groups.values()]
    wins = sum(number(row, "mae") < number(row, "mae_naive") for row in residual_rows)
    skill = [number(row, "skill_vs_naive_pct") for row in residual_rows]
    return {
        "feature_set": fs,
        "data_group": "FS01-FS05 matched fingerprint" if fs != "FS06_WTI_CU" else "FS06 separate fingerprint",
        "data_sha256": item["config"]["sha256"],
        "run_state": item["status"]["state"],
        "neural_fits": item["status"]["completed_neural_fits"],
        "naive_baselines": item["status"]["completed_naive_baselines"],
        "direct_runs": len(direct),
        "mean_direct_mae": f"{mean(direct):.9f}",
        "mean_within_config_seed_std_direct": f"{mean(direct_seed_sd):.9f}",
        "residual_runs": len(residual),
        "mean_residual_mae": f"{mean(residual):.9f}",
        "mean_within_config_seed_std_residual": f"{mean(residual_seed_sd):.9f}",
        "naive_configs": len(naive),
        "mean_naive_mae": f"{mean(naive):.9f}",
        "residual_wins_vs_naive": f"{wins}/{len(residual)}",
        "residual_win_rate_pct": f"{100 * wins / len(residual):.3f}",
        "mean_residual_skill_vs_naive_pct": f"{mean(skill):.6f}",
    }


def benchmark_summary(items: list[dict[str, Any]], label: str) -> dict[str, Any]:
    rows = [row for item in items for row in item["metrics"]]
    direct = [number(row, "mae") for row in rows if row["model"] == "itransformer_direct"]
    residual_rows = [row for row in rows if row["model"] == "itransformer_residual"]
    residual = [number(row, "mae") for row in residual_rows]
    naive = [number(row, "mae") for row in rows if row["model"] == "naive"]
    wins = sum(number(row, "mae") < number(row, "mae_naive") for row in residual_rows)
    return {
        "benchmark": label,
        "feature_sets": len(items),
        "direct_runs": len(direct),
        "mean_direct_mae": f"{mean(direct):.9f}",
        "residual_runs": len(residual),
        "mean_residual_mae": f"{mean(residual):.9f}",
        "naive_configs": len(naive),
        "mean_naive_mae": f"{mean(naive):.9f}",
        "residual_wins_vs_naive": f"{wins}/{len(residual)}",
        "residual_win_rate_pct": f"{100 * wins / len(residual):.3f}",
        "mean_residual_skill_vs_naive_pct": f"{mean([number(r, 'skill_vs_naive_pct') for r in residual_rows]):.6f}",
        "data_sha256": ";".join(sorted({item["config"]["sha256"] for item in items})),
    }


def export_tables(items: list[dict[str, Any]]) -> None:
    metrics_all: list[dict[str, Any]] = []
    means_all: list[dict[str, Any]] = []
    naive_all: list[dict[str, Any]] = []
    dm_all: list[dict[str, Any]] = []
    dm_summary_all: list[dict[str, Any]] = []
    data_quality_all: list[dict[str, Any]] = []
    status_rows: list[dict[str, Any]] = []
    job_mae: list[dict[str, Any]] = []
    condition: dict[tuple[str, str, str, str], list[float]] = defaultdict(list)

    for item in items:
        fs = item["fs"]
        archive_name = item["path"].name
        for out_rows, key in (
            (metrics_all, "metrics"),
            (means_all, "means"),
            (naive_all, "naive_metrics"),
            (dm_all, "dm"),
            (dm_summary_all, "dm_summary"),
            (data_quality_all, "data_quality"),
        ):
            out_rows.extend({**row, "source_archive": archive_name} for row in item[key])

        metrics = item["metrics"]
        for row in metrics:
            job_mae.append(
                {
                    "feature_set": fs,
                    "ratio": f"{float(row['ratio']):.3f}",
                    "scheme": row["scheme"],
                    "model": row["model"],
                    "objective": row["model"].rsplit("_", 1)[-1] if row["model"].startswith("itransformer_") else "baseline",
                    "seed": row["seed"],
                    "mae": row["mae"],
                    "data_sha256": row["data_sha256"],
                    "source_archive": archive_name,
                }
            )
            condition[(fs, f"{float(row['ratio']):.3f}", row["scheme"], row["model"])].append(number(row, "mae"))

        status_rows.append(
            {
                "feature_set": fs,
                "archive": archive_name,
                "archive_size_bytes": item["path"].stat().st_size,
                "archive_sha256": item["archive_sha256"],
                "run_key": item["status"].get("run_key", ""),
                "run_state": item["status"]["state"],
                "completed_neural_fits": item["status"]["completed_neural_fits"],
                "expected_neural_fits": item["status"]["expected_neural_fits"],
                "completed_naive_baselines": item["status"]["completed_naive_baselines"],
                "expected_naive_baselines": item["status"]["expected_naive_baselines"],
                "metrics_rows": len(metrics),
                "raw_prediction_rows": item["prediction_rows"],
                "history_files": item["history_files"],
                "dm_rows": len(item["dm"]),
                "data_sha256": item["config"]["sha256"],
            }
        )

        detail_dir = TABLES / f"fs{FEATURE_SETS[fs]['id'][-2:]}_full_run"
        detail_dir.mkdir(parents=True, exist_ok=True)
        for member in ARCHIVE_TABLES:
            (detail_dir / member).write_bytes(item["members"][member])
        image_name = f"{fs}_5seed_r0900_expanding.png"
        (FIGURES / image_name).write_bytes(item["members"]["figures/itransformer_90_expanding_5seed_overview.png"])

    # All six ZIPs must have intact and complete job-level results.
    common_hashes = {item["config"]["sha256"] for item in items[:5]}
    fs06_hash = items[5]["config"]["sha256"]
    if len(common_hashes) != 1 or fs06_hash in common_hashes:
        raise ValueError("Expected FS01-FS05 to share a fingerprint and FS06 to use its separate fingerprint")

    metric_fields = list(metrics_all[0])
    write_csv(TABLES / "metrics_by_seed_all_fs.csv", metrics_all, metric_fields)
    write_csv(TABLES / "metrics_mean_std_all_fs.csv", means_all, list(means_all[0]))
    write_csv(TABLES / "naive_baseline_metrics_all_fs.csv", naive_all, list(naive_all[0]))
    write_csv(TABLES / "dm_vs_naive_by_seed_all_fs.csv", dm_all, list(dm_all[0]))
    write_csv(TABLES / "dm_seed_summary_descriptive_all_fs.csv", dm_summary_all, list(dm_summary_all[0]))
    write_csv(TABLES / "data_quality_all_fs.csv", data_quality_all, list(data_quality_all[0]))
    write_csv(TABLES / "job_mae_seed41_45.csv", job_mae, list(job_mae[0]))
    write_csv(TABLES / "run_status.csv", status_rows, list(status_rows[0]))

    summaries = [feature_summary(item) for item in items]
    summary_fields = list(summaries[0])
    write_csv(TABLES / "feature_set_summary_all_fs.csv", summaries, summary_fields)
    write_csv(TABLES / "feature_set_summary_fs01_fs05.csv", summaries[:5], summary_fields)
    write_csv(TABLES / "feature_set_summary_fs06_full_run.csv", summaries[5:], summary_fields)
    benchmarks = [
        benchmark_summary(items[:5], "FS01-FS05 matched fingerprint"),
        benchmark_summary(items[5:], "FS06 separate fingerprint"),
    ]
    write_csv(TABLES / "benchmark_summary.csv", benchmarks, list(benchmarks[0]))

    condition_rows = []
    for (fs, ratio, scheme, model), values in sorted(condition.items()):
        if fs == "FS06_WTI_CU":
            continue
        condition_rows.append(
            {
                "feature_set": fs,
                "ratio": ratio,
                "scheme": scheme,
                "model": model,
                "n_seed_or_configs": len(values),
                "mean_mae": f"{mean(values):.9f}",
                "std_mae": f"{statistics.stdev(values):.9f}" if len(values) > 1 else "",
            }
        )
    write_csv(
        TABLES / "condition_summary_fs01_fs05.csv",
        condition_rows,
        ["feature_set", "ratio", "scheme", "model", "n_seed_or_configs", "mean_mae", "std_mae"],
    )

    figure_rows = [
        {
            "feature_set": item["fs"],
            "figure": f"outputs/figures/five_seed/{item['fs']}_5seed_r0900_expanding.png",
            "source_archive": item["path"].name,
            "description": "ZIP figure: actual Copper and five-seed mean prediction for 90/10 expanding",
        }
        for item in items
    ]
    figure_rows.append(
        {
            "feature_set": "FS01-FS05",
            "figure": "outputs/figures/five_seed/mean_mae_by_feature_set_fs01_fs05.png",
            "source_archive": "metrics_by_seed_all_fs.csv",
            "description": "MAE mean across paired seeds/configurations on the common FS01-FS05 fingerprint",
        }
    )
    write_csv(TABLES / "figure_manifest.csv", figure_rows, list(figure_rows[0]))
    write_json(
        TABLES / "extraction_manifest.json",
        {
            "purpose": "Rebuild consolidated tables and figures from the six committed five-seed ZIPs; no model fitting is performed.",
            "feature_sets": status_rows,
            "totals": {
                "neural_fits": sum(row["completed_neural_fits"] for row in status_rows),
                "naive_baselines": sum(row["completed_naive_baselines"] for row in status_rows),
                "metrics_rows": len(metrics_all),
                "prediction_rows_inside_archives": sum(row["raw_prediction_rows"] for row in status_rows),
                "dm_rows": len(dm_all),
            },
            "generated_tables": [
                "metrics_by_seed_all_fs.csv",
                "metrics_mean_std_all_fs.csv",
                "naive_baseline_metrics_all_fs.csv",
                "dm_vs_naive_by_seed_all_fs.csv",
                "dm_seed_summary_descriptive_all_fs.csv",
                "data_quality_all_fs.csv",
                "feature_set_summary_all_fs.csv",
                "benchmark_summary.csv",
                "run_status.csv",
            ],
        },
    )

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        rows = summaries[:5]
        labels = [row["feature_set"].replace("_", "\n", 1) for row in rows]
        x = list(range(len(labels)))
        width = 0.34
        direct = [float(row["mean_direct_mae"]) for row in rows]
        residual = [float(row["mean_residual_mae"]) for row in rows]
        naive = [float(row["mean_naive_mae"]) for row in rows]
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.3), constrained_layout=True)
        axes[0].bar([v - width / 2 for v in x], direct, width, label="iTransformer Direct", color="#3b5ccc")
        axes[0].bar([v + width / 2 for v in x], naive, width, label="Naive", color="#8996a8")
        axes[0].set_title("Direct và Naive")
        axes[1].bar([v - width / 2 for v in x], residual, width, label="iTransformer Residual", color="#22845d")
        axes[1].bar([v + width / 2 for v in x], naive, width, label="Naive", color="#8996a8")
        axes[1].set_title("Residual và Naive")
        for axis in axes:
            axis.set_xticks(x, labels)
            axis.set_ylabel("MAE (giá Copper, thang gốc)")
            axis.grid(axis="y", alpha=0.25)
            axis.set_axisbelow(True)
            axis.legend(frameon=False)
        fig.suptitle("iTransformer trên FS01-FS05 · seed 41–45 · cùng fingerprint dữ liệu")
        FIGURES.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIGURES / "mean_mae_by_feature_set_fs01_fs05.png", dpi=180)
        plt.close(fig)
    except ImportError:
        pass

    print(f"Validated {len(items)} complete archives.")
    print(f"Combined metrics: {len(metrics_all)} rows; DM-HAC: {len(dm_all)} rows.")
    print("Feature-set MAE means:")
    for row in summaries:
        print(
            f"  {row['feature_set']}: Direct {row['mean_direct_mae']}; "
            f"Residual {row['mean_residual_mae']}; Naive {row['mean_naive_mae']}; "
            f"Residual wins {row['residual_wins_vs_naive']}"
        )


def main() -> None:
    global TABLES, FIGURES
    parser = argparse.ArgumentParser(description="Validate six PP3 ZIPs and regenerate summary tables.")
    parser.add_argument("--output-root", type=Path, default=RESULTS,
                        help="Output directory containing tables/ and figures/; archives remain read-only.")
    args = parser.parse_args()
    TABLES = args.output_root / "tables" / "five_seed"
    FIGURES = args.output_root / "figures" / "five_seed"
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    items = [load_and_validate(fs, archive_for(fs)) for fs in FEATURE_SETS]
    export_tables(items)


if __name__ == "__main__":
    main()
