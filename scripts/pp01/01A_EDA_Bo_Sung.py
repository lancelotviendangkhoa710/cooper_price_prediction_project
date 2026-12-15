from __future__ import annotations

import hashlib
import itertools
import json
import platform
import sys
import warnings
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import statsmodels
import statsmodels.api as sm
from scipy import stats
from sklearn.preprocessing import MinMaxScaler
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import coint
from statsmodels.tsa.vector_ar.vecm import coint_johansen


SCRIPT_NAME = Path(__file__).name if "__file__" in globals() else "01A_EDA_Bo_Sung_Kaggle.ipynb"
LOCAL_ROOT = Path(__file__).resolve().parents[2] if "__file__" in globals() else Path.cwd()
IS_KAGGLE = Path("/kaggle/working").is_dir() and Path("/kaggle/input").is_dir()
LOCAL_RAW_DIR = LOCAL_ROOT / "data" / "raw"

CUTOFF = pd.Timestamp("2023-12-06")
EXPECTED_SHA = "9580ede12d474c8f990556842d551dac176b3c16b2d6a4bffb7dc41dd54bf600"
FEATURES = ["Copper", "Aluminium", "Tin", "WTI", "Gold", "Silver"]
RAW_FILES = {
    "Copper": "01_copper.csv",
    "Aluminium": "02_aluminium.csv",
    "Nickel": "03_nickel.csv",
    "Tin": "04_tin.csv",
    "Iron_Ore_62": "05_iron_ore_62.csv",
    "Silver": "06_silver.csv",
    "Gold": "07_gold.csv",
    "WTI": "08_wti.csv",
    "Brent": "09_brent.csv",
}


def find_input_file(filename: str) -> Path:
    if not IS_KAGGLE:
        path = LOCAL_RAW_DIR / filename
        if not path.exists():
            raise FileNotFoundError(path)
        return path
    matches = sorted(Path("/kaggle/input").rglob(filename))
    if not matches:
        raise FileNotFoundError(
            f"Không tìm thấy {filename} trong /kaggle/input. Hãy Add Data chứa đủ 9 CSV raw."
        )
    return matches[0]


DATA_PATH = find_input_file("dataset_9_commodities_daily.csv")
RAW_PATHS = {name: find_input_file(filename) for name, filename in RAW_FILES.items()}
OUT = (
    Path("/kaggle/working/01a_eda_supplement_results")
    if IS_KAGGLE
    else LOCAL_ROOT / "results" / "pp01" / "runs" / "01a_eda_supplement_results"
)
OUT.mkdir(parents=True, exist_ok=True)
FEATURE_SETS = {
    "FS01_CU": ["Copper"],
    "FS02_PAPER_CU": ["Copper", "WTI", "Gold", "Silver"],
    "FS03_PAPER_EXO": ["WTI", "Gold", "Silver"],
    "FS04_METALS_CU": ["Copper", "Aluminium", "Tin", "Silver", "Gold"],
    "FS05_METALS_EXO": ["Aluminium", "Tin", "Silver", "Gold"],
    "FS06_WTI_CU": ["Copper", "Aluminium", "Tin", "WTI"],
}
COLORS = {
    "Copper": "#A53D23",
    "Aluminium": "#2563A6",
    "Tin": "#16806A",
    "WTI": "#773AA6",
    "Gold": "#A87800",
    "Silver": "#526073",
}
MAX_LAG = 22
ROLLING_WINDOW = 252


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_csv(frame: pd.DataFrame, name: str) -> Path:
    path = OUT / name
    frame.to_csv(path, index=False)
    return path


def read_raw_series(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    parsed_date = pd.to_datetime(frame["Date"], format="%m/%d/%Y", errors="coerce")
    price = pd.to_numeric(
        frame["Price"].astype(str).str.replace(",", "", regex=False), errors="coerce"
    )
    result = pd.DataFrame({"Date": parsed_date, "Price": price}).dropna()
    result = result.sort_values("Date").drop_duplicates("Date", keep="last").reset_index(drop=True)
    assert result["Date"].is_monotonic_increasing and result["Date"].is_unique
    assert result["Price"].gt(0).all()
    return result


def weekdays_strictly_between(left: pd.Timestamp, right: pd.Timestamp) -> pd.DatetimeIndex:
    if right <= left + pd.Timedelta(days=1):
        return pd.DatetimeIndex([])
    dates = pd.date_range(left + pd.Timedelta(days=1), right - pd.Timedelta(days=1), freq="D")
    return dates[dates.dayofweek < 5]


def classify_missing_day(series: str, date: pd.Timestamp, available: dict[str, set[pd.Timestamp]]) -> str:
    available_names = {name for name, dates in available.items() if date in dates}
    if not available_names:
        return "common_nontrading_day_or_common_source_closure"
    cme_group = {"Copper", "WTI", "Gold", "Silver"}
    lme_group = {"Aluminium", "Tin"}
    if series in cme_group and not (available_names & cme_group) and lme_group <= available_names:
        return "cme_group_schedule_or_source_gap"
    if series in lme_group and not (available_names & lme_group) and cme_group <= available_names:
        return "lme_group_schedule_or_source_gap"
    if len(RAW_FILES) - len(available_names) == 1:
        return "series_specific_missing_or_exchange_holiday"
    return "mixed_exchange_schedule_or_source_gap"


def bh_adjust(frame: pd.DataFrame, p_col: str, group_col: str = "variant") -> pd.DataFrame:
    result = frame.copy()
    result["p_fdr_bh"] = np.nan
    for _, idx in result.groupby(group_col).groups.items():
        result.loc[idx, "p_fdr_bh"] = multipletests(result.loc[idx, p_col], method="fdr_bh")[1]
    result["significant_fdr_05"] = result["p_fdr_bh"] < 0.05
    return result


actual_sha = sha256(DATA_PATH)
assert actual_sha == EXPECTED_SHA, f"Dataset SHA mismatch: {actual_sha}"

official = pd.read_csv(DATA_PATH)
official["Date"] = pd.to_datetime(official["Date"], errors="raise")
official = official.sort_values("Date").reset_index(drop=True)
assert len(official) == 2710
assert official["Date"].is_unique and official["Date"].is_monotonic_increasing
assert not (set(FEATURES) - set(official.columns))

train = official.loc[official["Date"] <= CUTOFF, ["Date", *FEATURES]].copy().reset_index(drop=True)
assert len(train) == 1951 and train["Date"].max() == CUTOFF
assert not train[FEATURES].isna().any().any()


# 1. Khoảng trống trên từng chuỗi gốc trước khi ghép.
raw_all = {name: read_raw_series(RAW_PATHS[name]) for name in RAW_FILES}
scope_start = train["Date"].min()
raw_scope = {
    name: frame.loc[frame["Date"].between(scope_start, CUTOFF)].copy().reset_index(drop=True)
    for name, frame in raw_all.items()
}
availability = {name: set(frame["Date"].tolist()) for name, frame in raw_scope.items()}

quality_rows = []
gap_rows = []
missing_rows = []
for name, frame_all in raw_all.items():
    frame = raw_scope[name]
    quality_rows.append(
        {
            "series": name,
            "source_file": RAW_FILES[name],
            "sha256": sha256(RAW_PATHS[name]),
            "raw_first_date": frame_all["Date"].min().date(),
            "raw_last_date": frame_all["Date"].max().date(),
            "scope_first_date": frame["Date"].min().date(),
            "scope_last_date": frame["Date"].max().date(),
            "scope_observations": len(frame),
            "duplicate_dates_after_cleaning": 0,
        }
    )
    dates = frame["Date"].tolist()
    for previous, current in zip(dates[:-1], dates[1:]):
        gap_days = int((current - previous).days)
        if gap_days <= 1:
            continue
        missing_calendar = pd.date_range(previous + pd.Timedelta(days=1), current - pd.Timedelta(days=1), freq="D")
        missing_weekdays = missing_calendar[missing_calendar.dayofweek < 5]
        causes = sorted({classify_missing_day(name, date, availability) for date in missing_weekdays})
        gap_rows.append(
            {
                "series": name,
                "previous_observation": previous.date(),
                "next_observation": current.date(),
                "gap_days_between_observations": gap_days,
                "missing_calendar_days": len(missing_calendar),
                "missing_weekdays": len(missing_weekdays),
                "weekend_only": len(missing_weekdays) == 0,
                "empirical_cause_categories": "|".join(causes) if causes else "weekend_only",
            }
        )
        for date in missing_weekdays:
            missing_rows.append(
                {
                    "series": name,
                    "missing_date": date.date(),
                    "weekday": date.day_name(),
                    "available_core_count": sum(date in availability[item] for item in FEATURES),
                    "available_all9_count": sum(date in availability[item] for item in RAW_FILES),
                    "empirical_cause": classify_missing_day(name, date, availability),
                    "cause_scope_note": "Empirical availability classification; exact exchange holiday not asserted.",
                }
            )

quality_df = pd.DataFrame(quality_rows)
gaps_df = pd.DataFrame(gap_rows)
missing_df = pd.DataFrame(missing_rows)
save_csv(quality_df, "01_raw_series_quality.csv")
save_csv(gaps_df, "02_raw_gap_intervals.csv")
save_csv(missing_df, "03_raw_missing_weekday_attribution.csv")

weekday_grid = pd.date_range(scope_start, CUTOFF, freq="B")
official_dates = set(train["Date"])
merged_missing_rows = []
for date in weekday_grid:
    if date in official_dates:
        continue
    available_names = [name for name in RAW_FILES if date in availability[name]]
    core_available = [name for name in FEATURES if date in availability[name]]
    if not available_names:
        cause = "common_nontrading_day_or_common_source_closure"
    elif len(core_available) == len(FEATURES) and len(available_names) < len(RAW_FILES):
        cause = "merge_loss_from_non_core_series"
    elif len(available_names) == len(RAW_FILES):
        cause = "processed_panel_pipeline_omission"
    else:
        cause = "one_or_more_core_series_unavailable"
    merged_missing_rows.append(
        {
            "missing_date": date.date(),
            "weekday": date.day_name(),
            "available_core_count": len(core_available),
            "available_all9_count": len(available_names),
            "available_core_series": "|".join(core_available),
            "missing_core_series": "|".join(sorted(set(FEATURES) - set(core_available))),
            "missing_non_core_series": "|".join(
                sorted(set(RAW_FILES) - set(FEATURES) - set(available_names))
            ),
            "empirical_cause": cause,
        }
    )
merged_missing_df = pd.DataFrame(merged_missing_rows)
save_csv(merged_missing_df, "04_merged_panel_missing_dates.csv")


# 2. Gắn cờ lợi suất qua khoảng trống và tạo ba biến thể sensitivity.
returns = train.set_index("Date")[FEATURES].pct_change(fill_method=None)
date_diff = train["Date"].diff().dt.days
weekday_gap_count = pd.Series(0, index=train.index, dtype=int)
for idx in range(1, len(train)):
    weekday_gap_count.iloc[idx] = len(
        weekdays_strictly_between(train.loc[idx - 1, "Date"], train.loc[idx, "Date"])
    )

gap_flags = train[["Date"]].copy()
gap_flags["previous_date"] = train["Date"].shift(1)
gap_flags["date_diff_days"] = date_diff
gap_flags["return_crosses_any_calendar_gap"] = date_diff.gt(1)
gap_flags["return_crosses_weekday_gap"] = weekday_gap_count.gt(0)
gap_flags["missing_weekdays_between"] = weekday_gap_count
raw_gap_by_feature = pd.DataFrame(False, index=train.index, columns=FEATURES)
for feature in FEATURES:
    raw_dates = availability[feature]
    current_available = train["Date"].isin(raw_dates)
    previous_available = train["Date"].shift(1).isin(raw_dates)
    raw_gap = ~(current_available & previous_available)
    for idx in range(1, len(train)):
        between = weekdays_strictly_between(
            train.loc[idx - 1, "Date"], train.loc[idx, "Date"]
        )
        if any(date not in raw_dates for date in between):
            raw_gap.iloc[idx] = True
    raw_gap.iloc[0] = True
    raw_gap_by_feature[feature] = raw_gap
    gap_flags[f"raw_current_available_{feature}"] = current_available
    gap_flags[f"raw_previous_available_{feature}"] = previous_available
    gap_flags[f"return_crosses_raw_gap_{feature}"] = raw_gap
    gap_flags[f"return_{feature}"] = returns[feature].to_numpy()
gap_flags["return_crosses_any_raw_series_gap"] = raw_gap_by_feature.any(axis=1)
save_csv(gap_flags, "05_return_gap_flags.csv")

base_returns = returns.reset_index().iloc[1:].reset_index(drop=True)
raw_safe_returns = returns.mask(raw_gap_by_feature.set_axis(train["Date"]))
raw_safe_returns.index.name = "Date"
strict_safe_returns = raw_safe_returns.mask(
    pd.Series(date_diff.gt(1).to_numpy(), index=train["Date"]), axis=0
)
strict_safe_returns.index.name = "Date"
return_variants = {
    "all_observed": base_returns.copy(),
    "exclude_raw_series_gap": raw_safe_returns.reset_index().iloc[1:].reset_index(drop=True),
    "exclude_any_calendar_gap": strict_safe_returns.reset_index().iloc[1:].reset_index(drop=True),
}
variant_count_rows = []
for name, frame in return_variants.items():
    for feature in FEATURES:
        valid = frame.loc[frame[feature].notna(), ["Date", feature]]
        variant_count_rows.append(
            {
                "variant": name,
                "feature": feature,
                "valid_returns": len(valid),
                "complete_all6_rows": int(frame[FEATURES].notna().all(axis=1).sum()),
                "first_valid_date": valid["Date"].min().date(),
                "last_valid_date": valid["Date"].max().date(),
                "removed_vs_all": int(
                    return_variants["all_observed"][feature].notna().sum() - len(valid)
                ),
            }
        )
variant_counts = pd.DataFrame(variant_count_rows)
save_csv(variant_counts, "06_return_variant_counts.csv")


# 3. Spearman cùng ngày và rolling 252.
same_day_rows = []
rolling_rows = []
for variant, frame in return_variants.items():
    indexed = frame.set_index("Date")
    for left, right in itertools.combinations(FEATURES, 2):
        pair = indexed[[left, right]].dropna()
        test_result = stats.spearmanr(pair[left], pair[right])
        same_day_rows.append(
            {
                "variant": variant,
                "left": left,
                "right": right,
                "n": len(pair),
                "spearman_rho": float(test_result.statistic),
                "p_raw": float(test_result.pvalue),
            }
        )
        rolling = pair[left].rolling(ROLLING_WINDOW, min_periods=ROLLING_WINDOW).corr(pair[right]).dropna()
        rolling_rows.extend(
            {
                "variant": variant,
                "date": date.date(),
                "left": left,
                "right": right,
                "window": ROLLING_WINDOW,
                "spearman_rho": float(value),
            }
            for date, value in rolling.items()
        )

same_day_df = bh_adjust(pd.DataFrame(same_day_rows), "p_raw")
rolling_df = pd.DataFrame(rolling_rows)
save_csv(same_day_df, "07_spearman_same_day.csv")
save_csv(rolling_df, "08_spearman_rolling_252.csv")


# 4. Granger hai chiều, AIC chọn trễ, HC3 và BH-FDR.
def robust_granger(pair: pd.DataFrame, driver: str, target: str, lag: int) -> dict[str, float | int]:
    design = pd.DataFrame({"target": pair[target]})
    for step in range(1, lag + 1):
        design[f"target_lag_{step}"] = pair[target].shift(step)
        design[f"driver_lag_{step}"] = pair[driver].shift(step)
    design = design.dropna()
    x = sm.add_constant(design.drop(columns="target"), has_constant="add")
    fit = sm.OLS(design["target"], x).fit(cov_type="HC3")
    restriction = np.zeros((lag, len(fit.params)))
    for row, step in enumerate(range(1, lag + 1)):
        restriction[row, fit.params.index.get_loc(f"driver_lag_{step}")] = 1.0
    test_result = fit.wald_test(restriction, use_f=True, scalar=True)
    return {
        "n": int(fit.nobs),
        "wald_f": float(test_result.statistic),
        "p_raw": float(test_result.pvalue),
        "driver_lag_coef_sum": float(
            sum(fit.params[f"driver_lag_{step}"] for step in range(1, lag + 1))
        ),
        "hc3": True,
    }


granger_rows = []
for variant, frame in return_variants.items():
    for left, right in itertools.combinations(FEATURES, 2):
        pair = frame[[left, right]].dropna().reset_index(drop=True)
        selected = VAR(pair).select_order(maxlags=MAX_LAG).selected_orders.get("aic")
        selected_lag = max(1, int(selected or 1))
        for driver, target in ((left, right), (right, left)):
            result = robust_granger(pair, driver, target, selected_lag)
            granger_rows.append(
                {
                    "variant": variant,
                    "driver": driver,
                    "target": target,
                    "aic_selected_lag": selected_lag,
                    "max_candidate_lag": MAX_LAG,
                    **result,
                }
            )

granger_df = bh_adjust(pd.DataFrame(granger_rows), "p_raw")
granger_df["interpretation_limit"] = "Predictive Granger association; not real-world causality."
save_csv(granger_df, "09_granger_bidirectional_aic_hc3_bh.csv")


# 5. Engle-Granger và Johansen trên log mức giá.
log_levels = np.log(train[["Copper", "Aluminium", "Tin"]].reset_index(drop=True))
eg_rows = []
for other in ("Aluminium", "Tin"):
    score, p_value, critical = coint(
        log_levels["Copper"], log_levels[other], trend="c", maxlag=MAX_LAG, autolag="aic"
    )
    regression = sm.OLS(
        log_levels["Copper"], sm.add_constant(log_levels[[other]], has_constant="add")
    ).fit()
    eg_rows.append(
        {
            "dependent": "log_Copper",
            "regressor": f"log_{other}",
            "n": len(log_levels),
            "deterministic": "constant",
            "test_stat": float(score),
            "p_raw": float(p_value),
            "critical_1pct": float(critical[0]),
            "critical_5pct": float(critical[1]),
            "critical_10pct": float(critical[2]),
            "cointegrated_at_5pct": bool(score < critical[1]),
            "intercept": float(regression.params["const"]),
            "slope": float(regression.params[other]),
        }
    )
engle_granger_df = pd.DataFrame(eg_rows)
save_csv(engle_granger_df, "10_engle_granger.csv")

lag_selection = VAR(log_levels).select_order(maxlags=MAX_LAG)
var_lag = max(1, int(lag_selection.selected_orders.get("aic") or 1))
with warnings.catch_warnings():
    warnings.simplefilter("ignore", category=np.exceptions.ComplexWarning)
    johansen_result = coint_johansen(log_levels, det_order=0, k_ar_diff=var_lag - 1)
johansen_rows = []
for rank in range(log_levels.shape[1]):
    johansen_rows.append(
        {
            "system": "log_Copper|log_Aluminium|log_Tin",
            "rank_null": rank,
            "var_lag_aic": var_lag,
            "k_ar_diff": var_lag - 1,
            "det_order": 0,
            "trace_stat": float(johansen_result.lr1[rank]),
            "trace_crit_90": float(johansen_result.cvt[rank, 0]),
            "trace_crit_95": float(johansen_result.cvt[rank, 1]),
            "trace_crit_99": float(johansen_result.cvt[rank, 2]),
            "trace_reject_5pct": bool(johansen_result.lr1[rank] > johansen_result.cvt[rank, 1]),
            "max_eigen_stat": float(johansen_result.lr2[rank]),
            "max_eigen_crit_90": float(johansen_result.cvm[rank, 0]),
            "max_eigen_crit_95": float(johansen_result.cvm[rank, 1]),
            "max_eigen_crit_99": float(johansen_result.cvm[rank, 2]),
            "max_eigen_reject_5pct": bool(
                johansen_result.lr2[rank] > johansen_result.cvm[rank, 1]
            ),
        }
    )
johansen_df = pd.DataFrame(johansen_rows)
save_csv(johansen_df, "11_johansen.csv")


# 6. VIF trên lợi suất trễ 1..22 của từng feature set.
def build_lag_matrix(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    # Sensitivity variants are evaluated on their retained session sequence.
    indexed = frame.set_index("Date")[columns].dropna()
    lagged = {
        f"{column}_lag_{lag}": indexed[column].shift(lag)
        for column in columns
        for lag in range(1, MAX_LAG + 1)
    }
    return pd.DataFrame(lagged).dropna()


vif_rows = []
for variant, frame in return_variants.items():
    for feature_set, columns in FEATURE_SETS.items():
        matrix = build_lag_matrix(frame, columns)
        standardized = (matrix - matrix.mean()) / matrix.std(ddof=0)
        correlation = np.corrcoef(standardized.to_numpy(), rowvar=False)
        rank = int(np.linalg.matrix_rank(correlation))
        condition_number = float(np.linalg.cond(correlation))
        inverse = np.linalg.pinv(correlation, hermitian=True)
        values = np.maximum(np.diag(inverse), 1.0)
        for predictor, vif in zip(matrix.columns, values):
            source, lag_text = predictor.rsplit("_lag_", 1)
            vif_rows.append(
                {
                    "variant": variant,
                    "feature_set": feature_set,
                    "predictor": predictor,
                    "source_feature": source,
                    "lag": int(lag_text),
                    "n": len(matrix),
                    "predictor_count": matrix.shape[1],
                    "correlation_rank": rank,
                    "correlation_condition_number": condition_number,
                    "vif": float(vif),
                    "vif_gt_5": bool(vif > 5),
                    "vif_gt_10": bool(vif > 10),
                }
            )

vif_df = pd.DataFrame(vif_rows)
vif_summary = (
    vif_df.groupby(["variant", "feature_set", "source_feature"], as_index=False)
    .agg(
        n=("n", "first"),
        lag_count=("lag", "nunique"),
        vif_median=("vif", "median"),
        vif_max=("vif", "max"),
        lags_vif_gt_5=("vif_gt_5", "sum"),
        lags_vif_gt_10=("vif_gt_10", "sum"),
        condition_number=("correlation_condition_number", "first"),
    )
)
save_csv(vif_df, "12_vif_lagged_returns.csv")
save_csv(vif_summary, "13_vif_summary.csv")


# 7. Split summary và ảnh toàn bộ train/validation/test cho sáu feature set.
n_all = len(official)
test_start = int(n_all * 0.90)
val_start = int(test_start * 0.90)
split_summary = pd.DataFrame(
    [
        {
            "part": "train",
            "start_index": 0,
            "end_index_exclusive": val_start,
            "n": val_start,
            "first_date": official["Date"].iloc[0].date(),
            "last_date": official["Date"].iloc[val_start - 1].date(),
        },
        {
            "part": "validation",
            "start_index": val_start,
            "end_index_exclusive": test_start,
            "n": test_start - val_start,
            "first_date": official["Date"].iloc[val_start].date(),
            "last_date": official["Date"].iloc[test_start - 1].date(),
        },
        {
            "part": "test",
            "start_index": test_start,
            "end_index_exclusive": n_all,
            "n": n_all - test_start,
            "first_date": official["Date"].iloc[test_start].date(),
            "last_date": official["Date"].iloc[-1].date(),
        },
    ]
)
save_csv(split_summary, "14_split_summary.csv")

sensitivity_rows = []
for (left, right), part in same_day_df.groupby(["left", "right"]):
    lookup = part.set_index("variant")["spearman_rho"]
    for variant in ("exclude_raw_series_gap", "exclude_any_calendar_gap"):
        sensitivity_rows.append(
            {
                "analysis": "same_day_spearman",
                "comparison_key": f"{left}|{right}",
                "metric": "spearman_rho",
                "sensitivity_variant": variant,
                "all_observed_value": float(lookup["all_observed"]),
                "sensitivity_value": float(lookup[variant]),
                "delta_sensitivity_minus_all": float(lookup[variant] - lookup["all_observed"]),
            }
        )
for (driver, target), part in granger_df.groupby(["driver", "target"]):
    lookup = part.set_index("variant")["p_fdr_bh"]
    for variant in ("exclude_raw_series_gap", "exclude_any_calendar_gap"):
        sensitivity_rows.append(
            {
                "analysis": "granger_hc3_bh",
                "comparison_key": f"{driver}->{target}",
                "metric": "p_fdr_bh",
                "sensitivity_variant": variant,
                "all_observed_value": float(lookup["all_observed"]),
                "sensitivity_value": float(lookup[variant]),
                "delta_sensitivity_minus_all": float(lookup[variant] - lookup["all_observed"]),
            }
        )
for (feature_set, source), part in vif_summary.groupby(["feature_set", "source_feature"]):
    lookup = part.set_index("variant")["vif_max"]
    for variant in ("exclude_raw_series_gap", "exclude_any_calendar_gap"):
        sensitivity_rows.append(
            {
                "analysis": "lagged_return_vif",
                "comparison_key": f"{feature_set}|{source}",
                "metric": "vif_max",
                "sensitivity_variant": variant,
                "all_observed_value": float(lookup["all_observed"]),
                "sensitivity_value": float(lookup[variant]),
                "delta_sensitivity_minus_all": float(lookup[variant] - lookup["all_observed"]),
            }
        )
save_csv(pd.DataFrame(sensitivity_rows), "15_gap_sensitivity_summary.csv")

scaled_by_fs: dict[str, pd.DataFrame] = {}
for feature_set, columns in FEATURE_SETS.items():
    scaler = MinMaxScaler().fit(official.loc[: val_start - 1, columns])
    scaled_by_fs[feature_set] = pd.DataFrame(
        scaler.transform(official[columns]), columns=columns, index=official["Date"]
    )
    assert scaler.n_samples_seen_ == val_start


def decorate_split_plot(ax: plt.Axes, feature_set: str) -> None:
    ax.axvline(official["Date"].iloc[val_start], color="#D97706", ls="--", lw=1.1, label="Validation start")
    ax.axvline(official["Date"].iloc[test_start], color="#B91C1C", ls="--", lw=1.1, label="Test start")
    ax.axvspan(official["Date"].iloc[test_start], official["Date"].iloc[-1], color="#FEE2E2", alpha=0.45)
    ax.set_title(feature_set, loc="left", fontweight="bold")
    ax.set_ylabel("Train-fitted MinMax")
    ax.grid(alpha=0.22)


for image_number, (feature_set, columns) in enumerate(FEATURE_SETS.items(), start=7):
    fig, ax = plt.subplots(figsize=(13, 5), layout="constrained")
    scaled = scaled_by_fs[feature_set]
    for column in columns:
        ax.plot(scaled.index, scaled[column], color=COLORS[column], lw=0.9, label=column)
    decorate_split_plot(ax, feature_set)
    ax.legend(ncol=min(4, len(columns) + 2), fontsize=8)
    ax.set_xlabel("Date")
    fig.savefig(OUT / f"P{image_number:02d}_{feature_set}_train_validation_test.png", dpi=180)
    plt.close(fig)


# Hình tổng hợp và các hình kiểm định.
fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
if not missing_df.empty:
    missing_plot = missing_df.copy()
    missing_plot["year"] = pd.to_datetime(missing_plot["missing_date"]).dt.year
    counts = missing_plot.groupby(["year", "series"]).size().unstack(fill_value=0)
    counts[[column for column in FEATURES if column in counts]].plot(kind="bar", ax=ax)
ax.set_title("Missing weekdays before merge (empirical audit)", fontweight="bold")
ax.set_xlabel("Year")
ax.set_ylabel("Missing weekday count")
ax.grid(axis="y", alpha=0.22)
fig.savefig(OUT / "P01_raw_gap_timeline.png", dpi=180)
plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout="constrained")
for ax, variant in zip(axes, return_variants):
    subset = same_day_df.loc[same_day_df["variant"] == variant]
    matrix = pd.DataFrame(np.eye(len(FEATURES)), index=FEATURES, columns=FEATURES)
    for row in subset.itertuples():
        matrix.loc[row.left, row.right] = matrix.loc[row.right, row.left] = row.spearman_rho
    image = ax.imshow(matrix, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(FEATURES)), FEATURES, rotation=45, ha="right")
    ax.set_yticks(range(len(FEATURES)), FEATURES)
    ax.set_title(variant)
    for i in range(len(FEATURES)):
        for j in range(len(FEATURES)):
            ax.text(j, i, f"{matrix.iloc[i, j]:+.2f}", ha="center", va="center", fontsize=7)
fig.colorbar(image, ax=axes, shrink=0.75, label="Spearman rho")
fig.suptitle("Same-day return Spearman correlation", fontweight="bold")
fig.savefig(OUT / "P02_spearman_same_day.png", dpi=180)
plt.close(fig)

fig, ax = plt.subplots(figsize=(13, 6), layout="constrained")
rolling_primary = rolling_df.loc[
    (rolling_df["variant"] == "all_observed")
    & ((rolling_df["left"] == "Copper") | (rolling_df["right"] == "Copper"))
].copy()
for (left, right), part in rolling_primary.groupby(["left", "right"]):
    other = right if left == "Copper" else left
    ax.plot(pd.to_datetime(part["date"]), part["spearman_rho"], label=other, lw=1)
ax.axhline(0, color="black", lw=0.8)
ax.set(title="Rolling 252-session Spearman with Copper", xlabel="Date", ylabel="Spearman rho")
ax.legend(ncol=5)
ax.grid(alpha=0.22)
fig.savefig(OUT / "P03_rolling_252_copper.png", dpi=180)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
primary_granger = granger_df.loc[granger_df["variant"] == "all_observed"]
granger_matrix = pd.DataFrame(np.nan, index=FEATURES, columns=FEATURES)
for row in primary_granger.itertuples():
    granger_matrix.loc[row.driver, row.target] = -np.log10(max(row.p_fdr_bh, 1e-300))
image = ax.imshow(granger_matrix, vmin=0, cmap="viridis")
ax.set_xticks(range(len(FEATURES)), FEATURES, rotation=45, ha="right")
ax.set_yticks(range(len(FEATURES)), FEATURES)
ax.set_xlabel("Target")
ax.set_ylabel("Driver")
ax.set_title("Bidirectional Granger: -log10(BH-FDR p)", fontweight="bold")
fig.colorbar(image, ax=ax, label="-log10(q)")
fig.savefig(OUT / "P04_granger_fdr.png", dpi=180)
plt.close(fig)

fig, ax = plt.subplots(figsize=(12, 6), layout="constrained")
vif_primary = vif_summary.loc[vif_summary["variant"] == "all_observed"].copy()
pivot = vif_primary.pivot(index="feature_set", columns="source_feature", values="vif_max")
image = ax.imshow(np.log10(pivot.fillna(1.0)), aspect="auto", cmap="magma")
ax.set_xticks(range(len(pivot.columns)), pivot.columns, rotation=45, ha="right")
ax.set_yticks(range(len(pivot.index)), pivot.index)
for i in range(len(pivot.index)):
    for j in range(len(pivot.columns)):
        value = pivot.iloc[i, j]
        if pd.notna(value):
            ax.text(j, i, f"{value:.1f}", ha="center", va="center", color="white", fontsize=8)
ax.set_title("Maximum VIF across lags 1..22", fontweight="bold")
fig.colorbar(image, ax=ax, label="log10(max VIF)")
fig.savefig(OUT / "P05_vif_summary.png", dpi=180)
plt.close(fig)

fig, axes = plt.subplots(3, 2, figsize=(15, 11), sharex=True, layout="constrained")
for ax, (feature_set, columns) in zip(axes.flat, FEATURE_SETS.items()):
    scaled = scaled_by_fs[feature_set]
    for column in columns:
        ax.plot(scaled.index, scaled[column], color=COLORS[column], lw=0.75, label=column)
    decorate_split_plot(ax, feature_set)
    ax.legend(fontsize=7, ncol=min(3, len(columns)))
fig.suptitle("Six feature sets — full train/validation/test", fontsize=15, fontweight="bold")
fig.supxlabel("Date")
fig.savefig(OUT / "P06_feature_sets_train_validation_test_overview.png", dpi=180)
plt.close(fig)


# Manifest sau cùng, bao gồm hash của mọi artefact.
artifact_paths = sorted(
    path for path in OUT.iterdir() if path.is_file() and path.name != "manifest.json"
)
manifest = {
    "script": SCRIPT_NAME,
    "scope": "Part A only",
    "part_b": {
        "retrained": False,
        "existing_metrics_directory": str(
            LOCAL_ROOT / "results" / "pp01" / "fs01_fs06_model_metrics"
        ),
        "limitation_note": "Missing ablation combinations are reported as a time constraint; no new training.",
    },
    "dataset": str(DATA_PATH),
    "dataset_sha256": actual_sha,
    "raw_file_sha256": {
        name: sha256(RAW_PATHS[name]) for name in RAW_FILES
    },
    "all_rows": len(official),
    "eda_rows": len(train),
    "eda_first_date": str(train["Date"].min().date()),
    "eda_last_date": str(train["Date"].max().date()),
    "eda_cutoff_asserted": bool(train["Date"].max() == CUTOFF),
    "return_variants": {
        name: {
            feature: int(frame[feature].notna().sum()) for feature in FEATURES
        }
        for name, frame in return_variants.items()
    },
    "rolling_window": ROLLING_WINDOW,
    "max_granger_and_vif_lag": MAX_LAG,
    "granger": "AIC lag selection; HC3 Wald; BH-FDR; predictive association only",
    "market_close_audit": "omitted_by_user",
    "split_plot_note": "Full data shown descriptively; post-cutoff data are not used in EDA tests.",
    "versions": {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "statsmodels": statsmodels.__version__,
        "matplotlib": matplotlib.__version__,
    },
    "artifacts": {
        path.name: {"sha256": sha256(path), "bytes": path.stat().st_size}
        for path in artifact_paths
    },
}
(OUT / "manifest.json").write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
)

assert all(pd.to_datetime(frame["Date"]).max() <= CUTOFF for frame in return_variants.values())
assert len(list(OUT.glob("*.csv"))) == 15
assert len(list(OUT.glob("*.png"))) == 12
assert (OUT / "manifest.json").exists()

zip_path = OUT.parent / "01a_eda_supplement_results.zip"
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(OUT.iterdir()):
        if path.is_file():
            archive.write(path, arcname=f"{OUT.name}/{path.name}")
with zipfile.ZipFile(zip_path) as archive:
    assert len(archive.namelist()) == 28

print(f"DONE: {OUT}")
print(f"CSV={len(list(OUT.glob('*.csv')))} PNG={len(list(OUT.glob('*.png')))}")
print(f"ZIP={zip_path}")
print(variant_counts.to_string(index=False))
