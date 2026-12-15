from __future__ import annotations

import csv
import argparse
import math
import statistics
from collections import defaultdict
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
HERE = REPO / "results" / "pp01"
OUT = HERE / "fs01_fs06_model_metrics"

FS_MAP = {
    "FS01": "FS01",
    "FS01_CU": "FS01",
    "FS02": "FS02",
    "FS02_PAPER_CU": "FS02",
    "FEATURES_4": "FS02",
    "FS03": "FS03",
    "FS03_PAPER_EXO": "FS03",
    "FEATURES_3": "FS03",
    "FS04": "FS04",
    "FS04_METALS_CU": "FS04",
    "FS05": "FS05",
    "FS05_METALS_EXO": "FS05",
    "FS06": "FS06",
    "FS06_WTI_CU": "FS06",
}

SCHEME_MAP = {
    "expanding_window": "expanding",
    "rolling_window": "rolling_756",
    "static_train_only": "static_train_only",
    "static_train_val": "static_train_val",
    "naive_persistence": "naive_persistence",
    "walk_forward_63": "walk_forward_63",
    "—": "shared",
    "": "shared",
}

FIELDS = [
    "method_group",
    "model",
    "objective",
    "protocol",
    "feature_set",
    "ratio",
    "scheme",
    "seed",
    "n_test",
    "mae",
    "rmse",
    "mse",
    "mape_pct",
    "r2",
    "directional_accuracy_pct",
    "mase",
    "source_file",
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def number(value):
    if value in (None, "", "—", "nan", "NaN"):
        return ""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return ""
    return value if math.isfinite(value) else ""


def seed_value(value):
    if value in (None, "", "shared", "—"):
        return "shared"
    return int(float(value))


def ratio_value(value):
    if value in (None, "", "—"):
        return ""
    return float(str(value).split("/")[0])


def fs_value(value, *, shared_baseline=False):
    if value in (None, "", "—") and shared_baseline:
        return "FS01"
    return FS_MAP.get(str(value), str(value))


def source(path: Path) -> str:
    return path.resolve().relative_to(REPO.resolve()).as_posix()


def row(**values):
    return {field: values.get(field, "") for field in FIELDS}


def load_pp1() -> list[dict]:
    rows = []
    path = HERE / "03_nonsa_artifacts" / "nonsa_holdout_results.csv"
    labels = {
        "lstm_direct": ("PP1 LSTM Direct", "direct"),
        "gru_direct": ("PP1 GRU Direct", "direct"),
        "lstm_residual": ("PP1 LSTM Residual", "residual"),
        "gru_residual": ("PP1 GRU Residual", "residual"),
        "ridge_residual": ("PP1 Ridge Residual", "residual"),
    }
    for item in read_csv(path):
        model, objective = labels[item["model"]]
        rows.append(row(
            method_group="PP1 Non-SA", model=model, objective=objective,
            protocol="holdout", feature_set=fs_value(item["feature_set"]),
            ratio=ratio_value(item["ratio"]), scheme=SCHEME_MAP.get(item["scheme"], item["scheme"]),
            seed=seed_value(item["seed"]), n_test=number(item["n_test"]),
            mae=number(item["mae"]), rmse=number(item["rmse"]),
            mape_pct=number(item["mape_pct"]), r2=number(item["r2"]),
            source_file=source(path),
        ))

    wf_path = HERE / "03_nonsa_artifacts" / "nonsa_wf_seed_summary.csv"
    for item in read_csv(wf_path):
        model, objective = labels[item["model"]]
        rows.append(row(
            method_group="PP1 Non-SA", model=model, objective=objective,
            protocol="walk_forward", feature_set=fs_value(item["feature_set"]),
            ratio=0.8, scheme="expanding", seed=seed_value(item["seed"]),
            n_test=number(item["n"]), mae=number(item["mae"]), rmse=number(item["rmse"]),
            mape_pct=number(item["mape_pct"]), r2=number(item["r2"]), source_file=source(wf_path),
        ))
    return rows


def load_pp2() -> list[dict]:
    rows = []
    labels = {
        "sa_lstm_v22_direct": ("PP2 SA-LSTM Direct", "direct"),
        "sa_lstm_v22_residual": ("PP2 SA-LSTM Residual", "residual"),
        "tpe_lstm_direct": ("PP2 TPE-LSTM Direct", "direct"),
        "tpe_lstm_residual": ("PP2 TPE-LSTM Residual", "residual"),
    }
    latest = {}
    for path in (REPO / "results" / "pp02").glob("fs*/*/*/metrics_by_run.csv"):
        fs = path.relative_to(REPO / "results" / "pp02").parts[0].lower()
        if path.as_posix() > latest.get(fs, Path("")).as_posix():
            latest[fs] = path
    if set(latest) != {f"fs{i:02d}" for i in range(1, 7)}:
        raise RuntimeError("Không tìm đủ 6 file metrics_by_run.csv mới nhất của PP2.")
    for path in latest.values():
        for item in read_csv(path):
            model, objective = labels[item["model_key"]]
            rows.append(row(
                method_group="PP2 HPO", model=model, objective=objective,
                protocol="holdout", feature_set=fs_value(item["feature_set"]),
                ratio=ratio_value(item["ratio"]), scheme=SCHEME_MAP.get(item["scheme"], item["scheme"]),
                seed=seed_value(item["seed"]), n_test=number(item["n_test"]),
                mae=number(item["mae"]), rmse=number(item["rmse"]), mse=number(item["mse"]),
                r2=number(item["r2"]), directional_accuracy_pct=number(item["directional_accuracy_pct"]),
                mase=number(item["mase"]), source_file=source(path),
            ))
    return rows


def load_pp3() -> list[dict]:
    path = REPO / "results" / "pp03" / "tables" / "five_seed" / "job_mae_seed41_45.csv"
    full_path = REPO / "results" / "pp03" / "tables" / "five_seed" / "fs06_full_run" / "metrics_by_seed.csv"
    full = {
        (item["feature_set"], f"{float(item['ratio']):.3f}", item["scheme"], item["model"], str(item["seed"])): item
        for item in read_csv(full_path)
    }
    labels = {
        "itransformer_direct": ("PP3 iTransformer Direct", "direct"),
        "itransformer_residual": ("PP3 iTransformer Residual", "residual"),
        "naive": ("PP3 Naive Persistence", "baseline"),
    }
    rows = []
    for item in read_csv(path):
        model, objective = labels[item["model"]]
        enriched = full.get((item["feature_set"], item["ratio"], item["scheme"], item["model"], item["seed"]), {})
        rows.append(row(
            method_group="PP3 iTransformer", model=model, objective=objective,
            protocol="holdout", feature_set=fs_value(item["feature_set"]),
            ratio=ratio_value(item["ratio"]), scheme=SCHEME_MAP.get(item["scheme"], item["scheme"]),
            seed=seed_value(item["seed"]), n_test=number(enriched.get("n_test")),
            mae=number(item["mae"]), rmse=number(enriched.get("rmse")), mse=number(enriched.get("mse")),
            mape_pct=number(enriched.get("mape_pct")), r2=number(enriched.get("r2")),
            directional_accuracy_pct=number(enriched.get("directional_accuracy_pct")),
            source_file=source(full_path if enriched else path),
        ))
    return rows


def pp4_model(objective: str, scheme: str) -> str:
    if scheme == "naive_persistence":
        return "PP4 Naive Persistence"
    family = "Walk-Forward" if scheme in {"expanding", "rolling_756"} else "Static"
    return f"PP4 {family} LSTM {objective.title()}"


def load_pp4() -> list[dict]:
    rows = []
    multi_path = REPO / "results" / "pp04" / "metrics" / "phase2d_full_6fs_multiseed_metrics.csv"
    multi_keys = set()
    for item in read_csv(multi_path):
        fs = fs_value(item["feature_set"])
        scheme = SCHEME_MAP[item["strategy"]]
        key = (fs, ratio_value(item["ratio"]), scheme, item["target_mode"], seed_value(item["seed"]))
        multi_keys.add(key)
        rows.append(row(
            method_group="PP4 Walk-Forward LSTM", model=pp4_model(item["target_mode"], scheme),
            objective=item["target_mode"], protocol="walk_forward", feature_set=fs,
            ratio=ratio_value(item["ratio"]), scheme=scheme, seed=seed_value(item["seed"]),
            n_test=number(item["n_test"]), mae=number(item["MAE"]), rmse=number(item["RMSE"]),
            mse=number(item["MSE_price2"]), mape_pct=number(item["MAPE_pct"]), r2=number(item["R2"]),
            directional_accuracy_pct=number(item["DA_pct"]), mase=number(item["MASE"]),
            source_file=source(multi_path),
        ))

    single_path = REPO / "results" / "pp04" / "metrics" / "benchmark_complete_metrics.csv"
    for item in read_csv(single_path):
        scheme = SCHEME_MAP[item["strategy"]]
        objective = "baseline" if scheme == "naive_persistence" else item["target_mode"]
        fs = fs_value(item["feature_set"], shared_baseline=True)
        key = (fs, 0.9, scheme, item["target_mode"], 42)
        if key in multi_keys:
            continue
        rows.append(row(
            method_group="PP4 Walk-Forward LSTM", model=pp4_model(objective, scheme),
            objective=objective, protocol="walk_forward" if scheme in {"expanding", "rolling_756"} else "holdout",
            feature_set=fs, ratio=0.9, scheme=scheme, seed="shared" if objective == "baseline" else 42,
            n_test=271, mae=number(item["MAE"]), rmse=number(item["RMSE"]),
            mse=number(item["MSE_price2"]), mape_pct=number(item["MAPE_pct"]), r2=number(item["R2"]),
            directional_accuracy_pct=number(item["DA_pct"]), mase=number(item["MASE"]),
            source_file=source(single_path),
        ))
    return rows


def load_pp5() -> list[dict]:
    path = REPO / "results" / "pp05" / "results_by_seed.csv"
    labels = {
        "Hybrid ARIMA-GRU": ("PP5 Hybrid ARIMA-GRU", "residual"),
        "GRU Direct": ("PP5 GRU Direct", "direct"),
        "ARIMA": ("PP5 ARIMA", "baseline"),
        "Naive": ("PP5 Naive Persistence", "baseline"),
    }
    rows = []
    for item in read_csv(path):
        model, objective = labels[item["Mô hình"]]
        scheme = SCHEME_MAP.get(item["Scheme"], item["Scheme"])
        rows.append(row(
            method_group="PP5 Hybrid ARIMA-GRU", model=model, objective=objective,
            protocol="walk_forward" if scheme == "walk_forward_63" else "holdout",
            feature_set=fs_value(item["FS"], shared_baseline=True), ratio=ratio_value(item["Split"]),
            scheme=scheme, seed=seed_value(item["Seed"]), n_test=number(item["Test"]),
            mae=number(item["MAE"]), rmse=number(item["RMSE"]), mape_pct=number(item["MAPE (%)"]),
            r2=number(item["R2"]), directional_accuracy_pct=number(item["DA (%)"]), source_file=source(path),
        ))
    return rows


def load_diff_lstm() -> list[dict]:
    base = HERE / "copper_diff_lstm_6fs_20261128_081650"
    metrics_path = base / "metrics_by_seed.csv"
    predictions_path = base / "test_predictions.csv"
    labels = {
        "direct": ("PP1 Fixed-HP LSTM Direct", "direct"),
        "residual": ("PP1 Fixed-HP LSTM Residual", "residual"),
        "diff_lstm": ("PP1 Diff-LSTM", "residual"),
    }
    predictions = defaultdict(list)
    for item in read_csv(predictions_path):
        key = (item["feature_set"], item["model"], seed_value(item["seed"]))
        predictions[key].append((
            float(item["actual"]), float(item["pred"]), float(item["previous_copper"]),
        ))

    calculated = {}
    for key, values in predictions.items():
        actual = [value[0] for value in values]
        predicted = [value[1] for value in values]
        previous = [value[2] for value in values]
        errors = [truth - forecast for truth, forecast in zip(actual, predicted)]
        mse = statistics.mean(error * error for error in errors)
        actual_mean = statistics.mean(actual)
        denominator = sum((truth - actual_mean) ** 2 for truth in actual)
        direction_hits = sum(
            (((truth - prev) > 0) - ((truth - prev) < 0))
            == (((forecast - prev) > 0) - ((forecast - prev) < 0))
            for truth, forecast, prev in zip(actual, predicted, previous)
        )
        calculated[key] = {
            "mse": mse,
            "mape_pct": statistics.mean(abs(error / truth) for error, truth in zip(errors, actual)) * 100.0,
            "r2": 1.0 - sum(error * error for error in errors) / denominator,
            "directional_accuracy_pct": direction_hits / len(values) * 100.0,
        }

    rows = []
    for item in read_csv(metrics_path):
        model, objective = labels[item["model"]]
        key = (item["feature_set"], item["model"], seed_value(item["seed"]))
        extra = calculated[key]
        rows.append(row(
            method_group="PP1 Diff-LSTM Study", model=model, objective=objective,
            protocol="holdout", feature_set=fs_value(item["feature_set"]),
            ratio=ratio_value(item["ratio"]), scheme=SCHEME_MAP.get(item["scheme"], item["scheme"]),
            seed=seed_value(item["seed"]), n_test=number(item["n_test"]),
            mae=number(item["mae"]), rmse=number(item["rmse"]), mse=extra["mse"],
            mape_pct=extra["mape_pct"], r2=extra["r2"],
            directional_accuracy_pct=extra["directional_accuracy_pct"],
            source_file=source(predictions_path),
        ))
    return rows


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def mean(items, key):
    values = [float(item[key]) for item in items if item[key] != ""]
    return statistics.mean(values) if values else ""


def build_rankings(rows: list[dict]):
    main = [
        item for item in rows
        if item["ratio"] == 0.9 and item["scheme"] == "expanding" and item["objective"] in {"direct", "residual"}
    ]
    groups = defaultdict(list)
    for item in main:
        groups[(item["objective"], item["method_group"], item["model"], item["protocol"], item["feature_set"])].append(item)

    config_rows = []
    for (objective, method_group, model, protocol, feature_set), items in groups.items():
        mae_values = [float(item["mae"]) for item in items]
        config_rows.append({
            "objective": objective,
            "method_group": method_group,
            "model": model,
            "protocol": protocol,
            "feature_set": feature_set,
            "n_seeds": len({str(item["seed"]) for item in items}),
            "mae_mean": statistics.mean(mae_values),
            "mae_std": statistics.stdev(mae_values) if len(mae_values) > 1 else "",
            "rmse_mean": mean(items, "rmse"),
            "mape_pct_mean": mean(items, "mape_pct"),
            "r2_mean": mean(items, "r2"),
            "directional_accuracy_pct_mean": mean(items, "directional_accuracy_pct"),
        })
    config_rows.sort(key=lambda item: (item["objective"], item["feature_set"], item["mae_mean"]))
    ranks = defaultdict(int)
    for item in config_rows:
        key = (item["objective"], item["feature_set"])
        ranks[key] += 1
        item["rank_in_feature_set"] = ranks[key]

    model_groups = defaultdict(list)
    for item in config_rows:
        model_groups[(item["objective"], item["method_group"], item["model"], item["protocol"])].append(item)
    model_rows = []
    for (objective, method_group, model, protocol), items in model_groups.items():
        best = min(items, key=lambda item: item["mae_mean"])
        model_rows.append({
            "objective": objective,
            "method_group": method_group,
            "model": model,
            "protocol": protocol,
            "feature_sets": len(items),
            "mean_mae_across_fs": statistics.mean(item["mae_mean"] for item in items),
            "std_mae_across_fs": statistics.stdev(item["mae_mean"] for item in items) if len(items) > 1 else "",
            "best_feature_set": best["feature_set"],
            "best_mae": best["mae_mean"],
            "min_seeds_per_fs": min(item["n_seeds"] for item in items),
            "max_seeds_per_fs": max(item["n_seeds"] for item in items),
        })
    model_rows.sort(key=lambda item: (item["objective"], -item["feature_sets"], item["mean_mae_across_fs"]))
    rank = defaultdict(int)
    for item in model_rows:
        rank[item["objective"]] += 1
        item["rank"] = rank[item["objective"]]
    return config_rows, model_rows


def build_coverage(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for item in rows:
        groups[(item["method_group"], item["model"], item["feature_set"])].append(item)
    output = []
    for (method_group, model, feature_set), items in sorted(groups.items()):
        output.append({
            "method_group": method_group,
            "model": model,
            "feature_set": feature_set,
            "rows": len(items),
            "seeds": len({str(item["seed"]) for item in items}),
            "mae_rows": sum(item["mae"] != "" for item in items),
            "rmse_rows": sum(item["rmse"] != "" for item in items),
            "mape_rows": sum(item["mape_pct"] != "" for item in items),
            "r2_rows": sum(item["r2"] != "" for item in items),
            "da_rows": sum(item["directional_accuracy_pct"] != "" for item in items),
        })
    return output


def sign_test_pvalue(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def build_diff_comparison(rows: list[dict]) -> list[dict]:
    diff = {
        (item["feature_set"], item["seed"]): item
        for item in rows if item["model"] == "PP1 Diff-LSTM"
    }
    residual = {
        (item["feature_set"], item["seed"]): item
        for item in rows if item["model"] == "PP1 Fixed-HP LSTM Residual"
    }
    if diff.keys() != residual.keys() or len(diff) != 30:
        raise RuntimeError("Diff-LSTM and fixed-HP residual results are not paired across 6 FS × 5 seeds.")

    output = []
    for feature_set in [f"FS{i:02d}" for i in range(1, 7)] + ["ALL_FS"]:
        keys = sorted(diff) if feature_set == "ALL_FS" else sorted(key for key in diff if key[0] == feature_set)
        diff_mae = [float(diff[key]["mae"]) for key in keys]
        residual_mae = [float(residual[key]["mae"]) for key in keys]
        diff_rmse = [float(diff[key]["rmse"]) for key in keys]
        residual_rmse = [float(residual[key]["rmse"]) for key in keys]
        deltas = [base - candidate for base, candidate in zip(residual_mae, diff_mae)]
        wins = sum(delta > 0 for delta in deltas)
        losses = sum(delta < 0 for delta in deltas)
        base_mae = statistics.mean(residual_mae)
        candidate_mae = statistics.mean(diff_mae)
        base_rmse = statistics.mean(residual_rmse)
        candidate_rmse = statistics.mean(diff_rmse)
        output.append({
            "feature_set": feature_set,
            "n_pairs": len(keys),
            "diff_lstm_mae": candidate_mae,
            "fixed_residual_mae": base_mae,
            "mae_improvement_pct": (base_mae - candidate_mae) / base_mae * 100.0,
            "diff_lstm_rmse": candidate_rmse,
            "fixed_residual_rmse": base_rmse,
            "rmse_improvement_pct": (base_rmse - candidate_rmse) / base_rmse * 100.0,
            "seed_wins": wins,
            "seed_losses": losses,
            "two_sided_sign_p": sign_test_pvalue(wins, losses),
            "conclusion": "improved" if candidate_mae < base_mae else "worse",
        })
    return output


def main() -> None:
    global OUT
    parser = argparse.ArgumentParser(description="Export metrics from the five methods and DiffLSTM.")
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.output_dir
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load_pp1() + load_pp2() + load_pp3() + load_pp4() + load_pp5() + load_diff_lstm()
    rows = [item for item in rows if item["protocol"] != "walk_forward"]
    assert all(item["protocol"] != "walk_forward" for item in rows)
    rows.sort(key=lambda item: (
        item["method_group"], item["model"], item["feature_set"],
        item["ratio"] if item["ratio"] != "" else 9, item["scheme"], str(item["seed"]),
    ))
    config_rows, model_rows = build_rankings(rows)
    coverage = build_coverage(rows)
    diff_comparison = build_diff_comparison(rows)

    write_csv(OUT / "all_metrics_by_seed.csv", rows, FIELDS)
    write_csv(OUT / "ranking_90_expanding_by_fs.csv", config_rows, [
        "rank_in_feature_set", "objective", "method_group", "model", "protocol", "feature_set",
        "n_seeds", "mae_mean", "mae_std", "rmse_mean", "mape_pct_mean", "r2_mean",
        "directional_accuracy_pct_mean",
    ])
    write_csv(OUT / "model_ranking_90_expanding.csv", model_rows, [
        "rank", "objective", "method_group", "model", "protocol", "feature_sets",
        "mean_mae_across_fs", "std_mae_across_fs", "best_feature_set", "best_mae",
        "min_seeds_per_fs", "max_seeds_per_fs",
    ])
    write_csv(OUT / "metric_coverage.csv", coverage, [
        "method_group", "model", "feature_set", "rows", "seeds", "mae_rows", "rmse_rows",
        "mape_rows", "r2_rows", "da_rows",
    ])
    write_csv(OUT / "diff_lstm_comparison.csv", diff_comparison, [
        "feature_set", "n_pairs", "diff_lstm_mae", "fixed_residual_mae", "mae_improvement_pct",
        "diff_lstm_rmse", "fixed_residual_rmse", "rmse_improvement_pct", "seed_wins", "seed_losses",
        "two_sided_sign_p", "conclusion",
    ])

    best_config = min((item for item in config_rows if item["objective"] == "residual"), key=lambda item: item["mae_mean"])
    best_model = min(
        (item for item in model_rows if item["objective"] == "residual" and item["feature_sets"] == 6),
        key=lambda item: item["mean_mae_across_fs"],
    )
    diff_overall = next(item for item in diff_comparison if item["feature_set"] == "ALL_FS")
    diff_fs_wins = sum(item["conclusion"] == "improved" for item in diff_comparison if item["feature_set"] != "ALL_FS")
    summary = f"""# Tổng hợp metrics FS01–FS06

- Phạm vi: {len(rows):,} dòng kết quả chuẩn hóa từ PP1–PP5; giữ từng seed và từng cấu hình ratio/scheme.
- Đã loại toàn bộ kết quả có `protocol = walk_forward`. Các đối chứng Static Holdout của PP4 vẫn được giữ.
- Cấu hình Residual tốt nhất tại 90/10 Expanding: **{best_config['model']} — {best_config['feature_set']}**, MAE trung bình **{best_config['mae_mean']:.5f}** ({best_config['n_seeds']} seed).
- Model Residual phủ đủ 6 FS tốt nhất theo MAE trung bình qua FS: **{best_model['model']}**, MAE **{best_model['mean_mae_across_fs']:.5f}**, best FS **{best_model['best_feature_set']}**.
- `Diff-LSTM` so với LSTM Residual cùng fixed HP: cải thiện **{diff_fs_wins}/6 FS**, thắng **{diff_overall['seed_wins']}/{diff_overall['n_pairs']}** cặp seed×FS; MAE tổng thể thay đổi **{diff_overall['mae_improvement_pct']:+.2f}%** (dương là tốt hơn).
- Xếp hạng chính tách `direct` và `residual`, chỉ dùng các kết quả không thuộc Walk-Forward.
- `iTransformer` FS01–FS05 chỉ có MAE trong log notebook; RMSE/MAPE/R²/DA để trống. FS06 có đủ metrics từ archive hoàn chỉnh.
- Baseline deterministic dùng seed `shared`. ARIMA/Naive không gắn feature set trong nguồn được quy về FS01 vì chỉ dùng chuỗi Copper.

## Tệp xuất

- `all_metrics_by_seed.csv`: toàn bộ metrics chi tiết theo seed.
- `ranking_90_expanding_by_fs.csv`: xếp hạng model trong từng FS.
- `model_ranking_90_expanding.csv`: xếp hạng model theo MAE trung bình qua các FS.
- `metric_coverage.csv`: kiểm tra độ phủ metric theo model và FS.
- `diff_lstm_comparison.csv`: đối chiếu paired Diff-LSTM với LSTM Residual cùng fixed HP.
"""
    (OUT / "README.md").write_text(summary, encoding="utf-8")
    print(f"Exported {len(rows)} rows to {OUT}")
    print(f"Best residual config: {best_config['model']} {best_config['feature_set']} MAE={best_config['mae_mean']:.8f}")
    print(f"Best full-coverage residual model: {best_model['model']} MAE={best_model['mean_mae_across_fs']:.8f}")


if __name__ == "__main__":
    main()
