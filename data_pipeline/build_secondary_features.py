"""
BGP flap prediction -- data pipeline, stage 6 (final): secondary features.

Takes dynatrace_snow_splunk_combined.parquet (the fully merged Dynatrace +
SNOW + Splunk table) and adds every derived/lag feature this project has
established, applied over the WHOLE combined table in one place -- so
Dynatrace, SNOW, and Splunk-derived columns all go through the same
rolling-window machinery, rather than each source computing its own lag
logic in its own stage. This is the generic, model-agnostic output table:
no target columns, no row filtering, no train/test split. That's all
deferred to a separate, model-specific step -- which model (XGBoost,
survival, LSTM, ...) decides what the target even looks like, and this
pipeline's job ends at "every raw and derived feature a model could want."

2026-12-01 rewrite for the re-pulled 16-query Dynatrace schema (see
build_and_clean_dynatrace_device_data.py's docstring for what changed
upstream, docs/raw_schema_mapping.md for the full column-by-column mapping
and MASTER CHECKLIST this rewrite implements -- every addition below was
checked against real Oct-pull data (zero-inflation %, mean/median ratio,
and/or per-device skew), not inferred from a column's name or from the old
schema's classification of a similarly-named field). In short:

  - query_2a (old combined in+out interface errors/discards) is retired,
    replaced by direction-split query_2a_ii_in/out -- in and out errors/
    discards are never summed (same reasoning already applied to
    interface_churn_imbalance/_total: in vs. out can mean different
    problems). Every GROUP_B_COUNT_METRICS/GROUP_B_WORST_METRICS entry
    that used to be a single undifferentiated name is now an _in/_out
    pair, checked SEPARATELY (not assumed symmetric) -- this caught a
    real case where the two directions do NOT behave the same way:
    worst_interface_util_in_avg/peak_pct is clean (Group C) but the OUT
    equivalent has severe per-device skew (Group A), the opposite of what
    assuming direction-symmetry would have produced.
  - New query_1b (CPU/memory within-bin duration) and several new per-
    query fields (within-bin burst shape, per-GB rates, counter-garbage
    guards, dark-port counts) are classified into the same Group A/B/C
    framework established in the 2026-11-13 rework (see below).
  - power_volatility_std/range are RECLASSIFIED from Group C to Group A --
    checked per-device skew on the new pull and found meaningfully
    skewed (worst ratio 34.6x), unlike every other rescaled hardware
    metric in the same check, which all came back clean.
  - Several coverage-count fields (interfaces_with_data, interfaces_with_
    {errors,discards,traffic}_{in,out}_data, optics_sensors_with_data,
    optic_sensors_with_data) now get FULL Group C treatment in addition
    to feeding their has_X_data boolean in Stage 1 -- both uses are
    correct simultaneously, following the precedent already set by
    cpu_samples/memory_samples/peer_count/peers_with_data.
  - error_rate/discard_rate (previously a single combined-direction
    ratio) are now split into _in/_out pairs too, for the same reason as
    everything else in this list -- the old formula referenced
    total_interface_errors/total_interface_discards, columns that no
    longer exist under those names.

Original (2026-11-13) design, unchanged in spirit -- LEVEL_METRICS/
SPREAD_STAT_METRICS (every Dynatrace raw metric considered for trend/
z-score/volatility treatment) are not one shape of data, so they don't
get one uniform treatment:

  Group A (continuous but severely outlier-contaminated by a rare
  within-device glitch reading): trend via closed-form OLS slope
  (_slope_prior_48h), self-baseline MODIFIED z-score
  (_mad_zscore_vs_own_history -- median/MAD, not mean/std, computed
  separately for weekday vs. weekend buckets over a rolling 14-day
  window), and MAD-based volatility (_mad_prior_24h/_7d).

  Group B (zero-inflated counts/snapshots): NO trend/z-score/volatility
  at all. Split by shape -- genuine counts get SUM lag, per-bucket
  worst/min/max/spread snapshots get rolling-MAX lag (_max_prior_24h/
  _7d), and anything exactly redundant with two already-covered columns
  (discards_in/out_range = max_in_bin - min_in_bin) gets neither.

  Group C (everything else): no evidence of Group A's outlier problem,
  kept on the original mean/std z-score (_zscore_vs_own_history) and
  plain std volatility (_std_prior_24h/_7d) -- only the baseline window
  changed, from expanding to a rolling 14-day window.

Plus several previously-missing or misnamed features closed out in the
same 2026-11-13 audit: valid_flap_count, peer_down_sample_count (renamed
from any_peer_down_samples), recently_rebooted_24h/_48h, restart_flag,
and the 4 _stuck_reading diagnostic flags all got the SUM lag their
siblings already had; interface_churn_total (down + up) was added
alongside interface_churn_imbalance (down - up), which alone can't
distinguish "nothing happened" from "a lot of symmetric churn".

The 59 Splunk log-derived base columns, the hardware-abnormal flags (+
any_hardware_abnormal rollup), and the has_X_data coverage features are
unaffected by the re-pull and unchanged here.

2026-12-02: added the ratio/share features the DQL queries deliberately
leave out (DQL-lite rule -- see add_derived_ratio_features()). Each was
classified against real Oct-pull distributions, not assumed from its
source metric's classification or from surface resemblance to Group A's
%>2x/%>10x pattern -- four of these (the bps/util peak-to-average ratios)
show that same surface signature but are mathematically bounded near 16x
by the bin's own 16-slot structure, not unbounded glitch contamination,
so they're Group C, not Group A. Two candidates (errors_in_burst_ratio,
discards_in_burst_ratio) are computed but get no rolling-window treatment
at all -- 83%/91% of devices never see a single defined value across
their whole history, so slope/z-score/volatility would just add NaN
columns. A third (errors_out_burst_ratio) isn't built at all: its
denominator (total_interface_errors_out) is nonzero on 1 row fleet-wide,
so it would be defined 0.00% of the time.

Input: data/processed/dynatrace_snow_splunk_combined.parquet,
       docs/log_message_text_to_feature_reference.csv (for the list of 59
       Splunk-derived base column names)
Output: data/processed/bgp_combined_data_table.parquet
"""
import os

import numpy as np
import pandas as pd

# 2026-11-11: raw/processed/docs all live inside data_pipeline/ -- fully
# self-contained, no path here reaches outside this folder.
PIPELINE_DIR = os.path.dirname(__file__)
os.makedirs(os.path.join(PIPELINE_DIR, "processed"), exist_ok=True)
IN_PATH = os.path.join(PIPELINE_DIR, "processed", "dynatrace_snow_splunk_combined.parquet")
LOG_REF_PATH = os.path.join(PIPELINE_DIR, "docs", "log_message_text_to_feature_reference.csv")
OUT_PATH = os.path.join(PIPELINE_DIR, "processed", "bgp_combined_data_table.parquet")

ENTITY_COL = "dt.entity.network:device"

BUCKET_HOURS = 4
PRIOR_24H_PERIODS = 24 // BUCKET_HOURS   # 6 buckets
PRIOR_48H_PERIODS = 48 // BUCKET_HOURS   # 12 buckets -- slope window only
PRIOR_7D_PERIODS = (7 * 24) // BUCKET_HOURS  # 42 buckets
ROLLING_14D_PERIODS = (14 * 24) // BUCKET_HOURS  # 84 buckets -- z-score baseline window only

# Same gap-tolerance reasoning as the old pipeline: a single short reporting
# blip (1-2 buckets) shouldn't poison a full window.
GAP_TOLERANCE_BUCKETS = 2
PRIOR_24H_MIN_PERIODS = PRIOR_24H_PERIODS - GAP_TOLERANCE_BUCKETS  # 4
PRIOR_48H_MIN_PERIODS = PRIOR_48H_PERIODS - GAP_TOLERANCE_BUCKETS  # 10
PRIOR_7D_MIN_PERIODS = PRIOR_7D_PERIODS - GAP_TOLERANCE_BUCKETS    # 40
# z-score baseline floor: same minimum (1 day's worth) the old expanding
# baseline required before producing a value at all -- preserved here even
# though the window itself is now capped at 14 days instead of growing
# forever.
ROLLING_14D_MIN_PERIODS = PRIOR_24H_PERIODS  # 6

ZSCORE_EPSILON = 1e-9
# Standard constant so a MAD-based statistic lands on the same scale a std
# would for ordinary (non-glitchy) data -- same constant implicit in the
# "modified z-score" formula (0.6745 = 1/1.4826).
MAD_SCALE = 1.4826

# Every Dynatrace raw metric considered for trend/z-score/volatility
# treatment. Split into Group A/B/C below; this pair of lists is kept as
# the full reference set, not a treatment group on its own. Organized by
# originating query, matching docs/raw_schema_mapping.md, for traceability
# back to the evidence that classified each one.
LEVEL_METRICS = [
    # query_1_device_health (unchanged)
    "max_cpu_usage", "avg_cpu_usage", "memory_utilization_avg",
    # query_1b_cpu_memory_duration (new, 2026-12-01)
    "cpu_samples", "memory_samples", "cpu_high_samples", "cpu_very_high_samples",
    "memory_util_max_in_bin",
    # query_2a_ii_in/out_errors_discards_traffic (replaces the old combined
    # query_2a; every one of these used to be a single undifferentiated
    # name -- see docs/raw_schema_mapping.md for the old->new mapping)
    "interfaces_with_errors_in_data", "interfaces_with_discards_in_data", "interfaces_with_traffic_in_data",
    "interfaces_with_errors_out_data", "interfaces_with_discards_out_data", "interfaces_with_traffic_out_data",
    "interfaces_with_invalid_slots_in", "interfaces_with_invalid_slots_out",
    "worst_interface_errors_in", "worst_interface_errors_out",
    "num_interfaces_with_errors_in", "num_interfaces_with_errors_out",
    "total_interface_errors_in", "total_interface_errors_out",
    "worst_interface_errors_in_max_15m", "worst_interface_errors_out_max_15m",
    "max_interface_errors_in_nonzero_samples", "max_interface_errors_out_nonzero_samples",
    "worst_interface_errors_in_per_gb", "worst_interface_errors_out_per_gb",
    "worst_interface_discards_in", "worst_interface_discards_out",
    "num_interfaces_with_discards_in", "num_interfaces_with_discards_out",
    "total_interface_discards_in", "total_interface_discards_out",
    "worst_interface_discards_in_max_15m", "worst_interface_discards_out_max_15m",
    "max_interface_discards_in_nonzero_samples", "max_interface_discards_out_nonzero_samples",
    "worst_interface_discards_in_per_gb", "worst_interface_discards_out_per_gb",
    "worst_interface_bps_in_avg", "worst_interface_bps_in_max",
    "worst_interface_bps_out_avg", "worst_interface_bps_out_max",
    "worst_interface_util_in_avg_pct", "worst_interface_util_in_peak_pct",
    "worst_interface_util_out_avg_pct", "worst_interface_util_out_peak_pct",
    # query_2b_interface_oper_status
    "interfaces_with_data", "abnormal_interface_count",
    "worst_interface_down_samples", "interfaces_changed_state",
    # query_2c_traffic_discards_volatility (traffic_* unchanged; discards_*
    # split in/out, replacing the old undifferentiated discards_min_in_bin/
    # max_in_bin/samples)
    "ifcsTrafficIn_bps", "ifcsTrafficOut_bps",
    "traffic_in_min_in_bin", "traffic_in_max_in_bin", "traffic_in_samples",
    "traffic_out_min_in_bin", "traffic_out_max_in_bin", "traffic_out_samples",
    "discards_in_min_in_bin", "discards_in_max_in_bin", "discards_in_samples",
    "discards_out_min_in_bin", "discards_out_max_in_bin", "discards_out_samples",
    "traffic_in_invalid_slots", "traffic_out_invalid_slots",
    # query_3_bgp_flap_target (unchanged except worst_peer_flap_count, new)
    "peer_count", "peers_with_data", "worst_established_time", "worst_peer_flap_count",
    # query_4a_i_optical_power (power_* unchanged; sensor/dark-port counts new)
    "power_worst_dBm", "power_best_dBm", "power_avg_dBm", "tx_power_worst_dBm", "rx_power_worst_dBm",
    "optics_sensors_with_data", "optics_abnormal_sensors", "rx_dark_sensors", "tx_dark_sensors",
    # query_4a_ii_vol_optical_power_volatility (coverage count new)
    "optic_sensors_with_data",
    # query_4b_optical_bias_current (unchanged names, rescaled values)
    "bias_current_worst_mA", "bias_current_min_mA", "bias_current_avg_mA",
    # query_4c_optical_module_temp (unchanged names, rescaled values)
    "module_temp_worst_C", "module_temp_min_C", "module_temp_avg_C",
    "chassis_temp_worst_C", "chassis_temp_min_C", "chassis_temp_avg_C",
    # query_5a_ii_temperature (unchanged)
    "temp_value",
    # SNOW (unchanged)
    "snow_ticket_count",
    # Derived ratio/share features (2026-12-02) -- DQL-lite rule, computed
    # in add_derived_ratio_features() from the raw fields above. NOT
    # listed here: errors_out_burst_ratio (not built -- defined 0.00% of
    # the time), errors_in_burst_ratio/discards_in_burst_ratio (built but
    # deliberately excluded from this reference set -- no rolling-window
    # treatment, see that function's docstring).
    "errors_in_nonzero_share", "errors_out_nonzero_share",
    "discards_in_nonzero_share", "discards_out_nonzero_share",
    "interface_down_share",
    "discards_out_burst_ratio",
    "bps_in_peak_to_avg", "bps_out_peak_to_avg",
    "util_in_peak_to_avg", "util_out_peak_to_avg",
    "cpu_high_share", "cpu_very_high_share",
    "flaps_per_peer",
    "abnormal_interface_count_increase", "abnormal_interface_count_decrease",
    "fleet_restart_share",
]
SPREAD_STAT_METRICS = [
    # query_2c_traffic_discards_volatility (traffic_* unchanged; discards_*
    # split in/out, replacing the old undifferentiated discards_std/range)
    "traffic_in_std", "traffic_out_std",
    "discards_in_std", "discards_out_std",
    "traffic_in_range", "traffic_out_range",
    "discards_in_range", "discards_out_range",
    # query_4a_i/4a_ii optical power (unchanged names)
    "power_range_dBm", "power_volatility_std", "power_volatility_range",
    # query_4b/4c (unchanged names, rescaled values)
    "bias_current_range_mA", "module_temp_range_C", "chassis_temp_range_C",
]

# Group A: severely outlier-contaminated (see module docstring) -- gets
# _slope_prior_48h, _mad_zscore_vs_own_history, _mad_prior_24h/_7d.
GROUP_A_METRICS = [
    "ifcsTrafficIn_bps", "ifcsTrafficOut_bps",
    "traffic_in_min_in_bin", "traffic_in_max_in_bin",
    "traffic_out_min_in_bin", "traffic_out_max_in_bin",
    "traffic_in_std", "traffic_out_std",
    "traffic_in_range", "traffic_out_range",
    # 2026-12-01 additions -- all checked via per-device skew on the Oct
    # pull, not inferred from a sibling field. See docs/raw_schema_
    # mapping.md's MASTER CHECKLIST for the numbers.
    "worst_interface_bps_in_avg", "worst_interface_bps_in_max",
    "worst_interface_bps_out_avg", "worst_interface_bps_out_max",
    "worst_interface_util_out_avg_pct", "worst_interface_util_out_peak_pct",
    "power_volatility_std", "power_volatility_range",
]
# Group B: zero-inflated -- no trend/z-score/volatility at all. Split by
# shape: genuine counts get SUM lag, per-bucket worst/spread snapshots get
# rolling-MAX lag, discards_in/out_range get neither (see add_group_b_lags()).
GROUP_B_COUNT_METRICS = [
    "total_interface_errors_in", "total_interface_errors_out",
    "total_interface_discards_in", "total_interface_discards_out",
    "num_interfaces_with_errors_in", "num_interfaces_with_errors_out",
    "num_interfaces_with_discards_in", "num_interfaces_with_discards_out",
    "abnormal_interface_count", "snow_ticket_count",
    # 2026-12-01 additions
    "cpu_high_samples", "cpu_very_high_samples",
    "interfaces_with_invalid_slots_in", "interfaces_with_invalid_slots_out",
    "interfaces_changed_state",
    "optics_abnormal_sensors", "rx_dark_sensors", "tx_dark_sensors",
    "traffic_in_invalid_slots", "traffic_out_invalid_slots",
]
GROUP_B_WORST_METRICS = [
    "worst_interface_errors_in", "worst_interface_errors_out",
    "worst_interface_discards_in", "worst_interface_discards_out",
    "discards_in_min_in_bin", "discards_in_max_in_bin",
    "discards_out_min_in_bin", "discards_out_max_in_bin",
    "discards_in_std", "discards_out_std",
    # 2026-12-01 additions
    "worst_interface_errors_in_max_15m", "worst_interface_errors_out_max_15m",
    "worst_interface_discards_in_max_15m", "worst_interface_discards_out_max_15m",
    "worst_interface_errors_in_per_gb", "worst_interface_errors_out_per_gb",
    "worst_interface_discards_in_per_gb", "worst_interface_discards_out_per_gb",
    "max_interface_errors_in_nonzero_samples", "max_interface_errors_out_nonzero_samples",
    "max_interface_discards_in_nonzero_samples", "max_interface_discards_out_nonzero_samples",
    "worst_interface_down_samples", "worst_peer_flap_count",
    # 2026-12-02 additions -- derived ratio/share features (see
    # add_derived_ratio_features() and module docstring). All zero-
    # inflated proportions/rates/deltas on real data, not additive counts
    # -- rolling-MAX lag ("worst recently"), not SUM.
    "errors_in_nonzero_share", "errors_out_nonzero_share",
    "discards_in_nonzero_share", "discards_out_nonzero_share",
    "interface_down_share",
    "cpu_high_share", "cpu_very_high_share",
    "flaps_per_peer",
    "abnormal_interface_count_increase", "abnormal_interface_count_decrease",
    "fleet_restart_share",
]
# Exactly redundant with two already-covered GROUP_B_WORST_METRICS columns
# (discards_in/out_range = discards_in/out_max_in_bin - discards_in/out_
# min_in_bin, 0.0 diff verified) -- no lag treatment of their own.
GROUP_B_NO_LAG_METRICS = ["discards_in_range", "discards_out_range"]
GROUP_B_METRICS = GROUP_B_COUNT_METRICS + GROUP_B_WORST_METRICS + GROUP_B_NO_LAG_METRICS

# Group C: everything else -- no evidence of Group A's problem, kept on the
# original mean/std treatment (only the baseline window changes).
GROUP_C_METRICS = [
    m for m in (LEVEL_METRICS + SPREAD_STAT_METRICS)
    if m not in GROUP_A_METRICS and m not in GROUP_B_METRICS
]

# Validation: catch a column landing in two treatment groups (or being
# silently dropped from LEVEL_METRICS/SPREAD_STAT_METRICS without a group)
# at import time, not after a silent miscalculation. Caught a real instance
# of exactly this during the 2026-12-01 migration (traffic_in/out_invalid_
# slots was briefly classified two different ways in two different places)
# -- this assertion is the safeguard that should have caught it immediately
# instead of needing a manual re-read.
_all_classified = set(GROUP_A_METRICS) | set(GROUP_B_METRICS) | set(GROUP_C_METRICS)
_all_reference = set(LEVEL_METRICS + SPREAD_STAT_METRICS)
assert len(GROUP_A_METRICS) + len(GROUP_B_METRICS) + len(set(GROUP_C_METRICS)) == len(_all_classified), (
    "A column appears in more than one of GROUP_A_METRICS/GROUP_B_METRICS/GROUP_C_METRICS -- "
    "every metric must have exactly one treatment."
)
assert _all_classified == _all_reference, (
    f"LEVEL_METRICS + SPREAD_STAT_METRICS must equal the union of GROUP_A/B/C_METRICS exactly. "
    f"In reference but not classified: {_all_reference - _all_classified}. "
    f"Classified but not in reference: {_all_classified - _all_reference}."
)

# TREND_METRICS: everyone except Group B (a slope on mostly-zero data with
# an explosive rare tail is as degenerate as mean/std z-scoring it).
TREND_METRICS = GROUP_A_METRICS + GROUP_C_METRICS

# Binary flags + persistence-adjacent counts: prior_24h/_7d SUM lag only.
ABNORMAL_FLAG_COLS = [
    "any_interface_abnormal", "bias_abnormal_any", "temp_abnormal_any",
    "chassis_temp_abnormal_any", "fan_notPresent_any", "fan_abnormal_any",
    "fan_tray_abnormal", "fru_power_abnormal_any", "ps_notPresent_any", "ps_abnormal_any",
    # 2026-12-01 addition (query_4a_i) -- same role as the other *_abnormal_
    # any flags: max() of a 0/1 sensor-status flag, device-level.
    "optics_abnormal_any",
]
HARDWARE_FAULT_FLAG_COLS = [c for c in ABNORMAL_FLAG_COLS if c != "any_interface_abnormal"]

# The 4 metric-level stuck-sensor diagnostic flags (see
# build_and_clean_dynatrace_device_data.py's stuck-reading detection). The 4
# _out_of_range flags are deliberately NOT here -- checked and found too
# rare (<=4 devices each) to generalize as a trend feature; left
# diagnostic-only.
STUCK_READING_FLAG_COLS = [
    "bias_current_avg_mA_stuck_reading", "power_avg_dBm_stuck_reading",
    "module_temp_avg_C_stuck_reading", "temp_value_stuck_reading",
]


def load_log_cols() -> list:
    ref = pd.read_csv(LOG_REF_PATH).fillna({"feature_col_name": ""})
    return sorted(set(ref.loc[ref["category"] != "dropped", "feature_col_name"].unique()))


def add_coverage_features(df: pd.DataFrame) -> pd.DataFrame:
    """Per has_X_data source: missing-bins count in the trailing 24h/7d
    window, running lifetime-observed-bins count, and hours-since-last-
    real-reading staleness. All strictly backward-looking (shift(1) before
    any accumulation). Auto-discovers every has_*_data column by name
    pattern -- unaffected by the 2026-12-01 schema migration, since Stage 1
    still produces columns matching that exact pattern (13 simple +
    9 guard-field-derived = 22 total now, up from 14)."""
    has_cols = [c for c in df.columns if c.startswith("has_") and c.endswith("_data")]
    g_cov = df.groupby(ENTITY_COL)
    coverage_cols = {}
    for has_col in has_cols:
        stem = has_col[len("has_"):-len("_data")]

        coverage_cols[f"{stem}_missing_bins_prior_24h"] = g_cov[has_col].transform(
            lambda s: (1 - s.astype(int)).shift(1).rolling(PRIOR_24H_PERIODS, min_periods=1).sum()
        )
        coverage_cols[f"{stem}_missing_bins_prior_7d"] = g_cov[has_col].transform(
            lambda s: (1 - s.astype(int)).shift(1).rolling(PRIOR_7D_PERIODS, min_periods=1).sum()
        )
        coverage_cols[f"{stem}_bins_observed_lifetime"] = g_cov[has_col].transform(
            lambda s: s.astype(int).shift(1).fillna(0).cumsum()
        )

        last_real_time = df["time_utc"].where(df[has_col])
        last_real_time_ffilled = last_real_time.groupby(df[ENTITY_COL]).ffill()
        prior_last_real_time = last_real_time_ffilled.groupby(df[ENTITY_COL]).shift(1)
        coverage_cols[f"{stem}_hours_since_last_real_reading"] = (
            (df["time_utc"] - prior_last_real_time).dt.total_seconds() / 3600
        )
    return pd.concat([df, pd.DataFrame(coverage_cols, index=df.index)], axis=1)


def add_persistence_lags(df: pd.DataFrame) -> pd.DataFrame:
    """device_flap_count, valid_flap_count, num_peers_flapped,
    peer_down_sample_count (counts -> SUM lag) and flap_concentration (a
    ratio -> AVG lag). See module docstring for why these stay ordinary
    features here with no target-based exclusion.

    device_flap_count's flap-counting SEMANTICS changed upstream (90s
    threshold, was 300s; an established-check bug fixed) -- same column
    name, different definition, but the same SUM-lag treatment still
    applies (it's still a count)."""
    g = df.groupby(ENTITY_COL)
    for metric, out_stem in [
        ("device_flap_count", "flap_count"),
        ("valid_flap_count", "valid_flap_count"),
        ("num_peers_flapped", "num_peers_flapped"),
        ("peer_down_sample_count", "peer_down_sample_count"),
    ]:
        df[f"{out_stem}_prior_24h"] = g[metric].transform(
            lambda s: s.shift(1).rolling(PRIOR_24H_PERIODS, min_periods=PRIOR_24H_MIN_PERIODS).sum()
        )
        df[f"{out_stem}_prior_7d"] = g[metric].transform(
            lambda s: s.shift(1).rolling(PRIOR_7D_PERIODS, min_periods=PRIOR_7D_MIN_PERIODS).sum()
        )
    df["flap_concentration_prior_7d_avg"] = g["flap_concentration"].transform(
        lambda s: s.shift(1).rolling(PRIOR_7D_PERIODS, min_periods=PRIOR_7D_MIN_PERIODS).mean()
    )
    return df


def add_log_lags(df: pd.DataFrame, log_cols: list) -> pd.DataFrame:
    g = df.groupby(ENTITY_COL)
    lag_cols = {}
    for c in log_cols:
        lag_cols[f"{c}_prior_24h"] = g[c].transform(
            lambda s: s.shift(1).rolling(PRIOR_24H_PERIODS, min_periods=PRIOR_24H_MIN_PERIODS).sum()
        )
        lag_cols[f"{c}_prior_7d"] = g[c].transform(
            lambda s: s.shift(1).rolling(PRIOR_7D_PERIODS, min_periods=PRIOR_7D_MIN_PERIODS).sum()
        )
    return pd.concat([df, pd.DataFrame(lag_cols, index=df.index)], axis=1)


def add_hardware_abnormal_lags(df: pd.DataFrame) -> pd.DataFrame:
    """any_hardware_abnormal rollup (max(skipna=True) across the real
    fault categories, excluding any_interface_abnormal -- see
    HARDWARE_FAULT_FLAG_COLS), plus prior_24h/_7d SUM lag for it and every
    individual abnormal flag (11 now, including optics_abnormal_any)."""
    df["any_hardware_abnormal"] = df[HARDWARE_FAULT_FLAG_COLS].max(axis=1, skipna=True)
    g = df.groupby(ENTITY_COL)
    hw_lag_cols = {}
    for c in ABNORMAL_FLAG_COLS + ["any_hardware_abnormal"]:
        hw_lag_cols[f"{c}_prior_24h"] = g[c].transform(
            lambda s: s.shift(1).rolling(PRIOR_24H_PERIODS, min_periods=PRIOR_24H_MIN_PERIODS).sum()
        )
        hw_lag_cols[f"{c}_prior_7d"] = g[c].transform(
            lambda s: s.shift(1).rolling(PRIOR_7D_PERIODS, min_periods=PRIOR_7D_MIN_PERIODS).sum()
        )
    return pd.concat([df, pd.DataFrame(hw_lag_cols, index=df.index)], axis=1)


def add_stuck_reading_lags(df: pd.DataFrame) -> pd.DataFrame:
    """SUM lag (prior_24h/_7d) for the 4 metric-level _stuck_reading
    diagnostic flags -- "how often has this sensor been stuck recently".
    astype(int) first (plain bool dtype, never null) so shift(1)'s
    introduced NaN upcasts cleanly to float, matching add_coverage_
    features()'s existing pattern."""
    g = df.groupby(ENTITY_COL)
    lag_cols = {}
    for c in STUCK_READING_FLAG_COLS:
        lag_cols[f"{c}_prior_24h"] = g[c].transform(
            lambda s: s.astype(int).shift(1).rolling(PRIOR_24H_PERIODS, min_periods=PRIOR_24H_MIN_PERIODS).sum()
        )
        lag_cols[f"{c}_prior_7d"] = g[c].transform(
            lambda s: s.astype(int).shift(1).rolling(PRIOR_7D_PERIODS, min_periods=PRIOR_7D_MIN_PERIODS).sum()
        )
    return pd.concat([df, pd.DataFrame(lag_cols, index=df.index)], axis=1)


def add_derived_ratio_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ratio/share features the DQL queries deliberately leave out
    (DQL-lite rule: queries only compute what needs per-interface,
    per-peer, or within-bin detail; shares/ratios of the device-level
    outputs are built here instead). Must run BEFORE add_slope/
    add_zscore_group_c/add_mad_zscore_group_a/add_std_group_c/
    add_mad_volatility_group_a/add_group_b_lags, since every new column
    classified below is now in LEVEL_METRICS + one of GROUP_A/B/C_METRICS
    and those functions read the column values, not just the names.

    Zero-denominator convention: NaN, not 0 -- a 0/0 ratio is undefined,
    not a confirmed zero (same "NaN means unknown" discipline as
    everywhere else in this pipeline).

    errors_out_burst_ratio is deliberately NOT built: its denominator
    (total_interface_errors_out) is nonzero on only 1 of 255,220 rows
    fleet-wide (see docs/raw_schema_mapping.md), so the ratio would be
    defined 0.00% of the time -- a column of NaN, not a feature.

    errors_in_burst_ratio and discards_in_burst_ratio ARE built but
    deliberately carry NO further treatment (absent from every
    GROUP_*_METRICS list): 83%/91% of devices never see a single defined
    value across their whole history, so a 24h/7d rolling window would
    almost never meet min_periods -- the slope/z-score/volatility
    machinery would just add more NaN columns, not signal. The raw ratio
    itself is kept; it's real information on the rows where it IS defined.

    The bps/utilization peak-to-average ratios (and discards_out_burst_
    ratio) show the same %>2x/%>10x surface signature Group A's traffic
    metrics do, but are classified Group C anyway: Group A's thresholds
    catch UNBOUNDED glitch contamination (worst ratios in the thousands);
    these ratios are mathematically bounded near 16x by the bin's own
    16-slot structure (an interface's own 15m max/peak can never be less
    than its own bin total/average, and that domination survives the
    cross-interface max() both terms go through at the query's device-
    rollup stage -- verified 0% violation of the expected bound on real
    data, confirmed 15m peaks per the 16 15-minute slots per 4h bin), so
    the skew here is expected bounded burstiness, not a rare catastrophic
    reading that would distort a mean/std the way Group A's glitches do.

    2026-12-02: also computes fleet_restart_share, grouped by time_utc
    instead of ENTITY_COL -- the one exception to "every metric here is
    per-device." Classified Group B-worst for the same reason cpu_high_
    share/flaps_per_peer are: a zero-inflated proportion, not an additive
    count.

    Also computes error_share_of_discards_in (errors / (errors +
    discards), IN direction only -- OUT is ~100% zero, no discriminating
    power). Raw-only like the burst ratios above -- too sparse per-device
    for a rolling window, kept for the real information it carries on the
    rows where it IS defined.
    """
    def safe_div(num_col: str, den_col: str) -> pd.Series:
        return df[num_col] / df[den_col].replace(0, np.nan)

    # Nonzero-sample share and link-down share: fixed /16 denominator (no
    # query exposes a true "expected samples this bin" field for 2a-ii or
    # 2b). A rescale by a constant has IDENTICAL zero-inflation/skew shape
    # to its source -- these inherit max_interface_*_nonzero_samples'/
    # worst_interface_down_samples' existing Group B-worst classification,
    # not independently re-derived.
    df["errors_in_nonzero_share"] = df["max_interface_errors_in_nonzero_samples"] / 16
    df["errors_out_nonzero_share"] = df["max_interface_errors_out_nonzero_samples"] / 16
    df["discards_in_nonzero_share"] = df["max_interface_discards_in_nonzero_samples"] / 16
    df["discards_out_nonzero_share"] = df["max_interface_discards_out_nonzero_samples"] / 16
    df["interface_down_share"] = df["worst_interface_down_samples"] / 16

    # Burst ratio per direction: max_15m / bin total. Bounded [0, 1].
    df["errors_in_burst_ratio"] = safe_div("worst_interface_errors_in_max_15m", "worst_interface_errors_in")
    df["discards_in_burst_ratio"] = safe_div("worst_interface_discards_in_max_15m", "worst_interface_discards_in")
    df["discards_out_burst_ratio"] = safe_div("worst_interface_discards_out_max_15m", "worst_interface_discards_out")
    # errors_out_burst_ratio deliberately NOT built -- see docstring.

    # Peak-to-average, bps-based and utilization-%-based. Bounded >= 1.
    df["bps_in_peak_to_avg"] = safe_div("worst_interface_bps_in_max", "worst_interface_bps_in_avg")
    df["bps_out_peak_to_avg"] = safe_div("worst_interface_bps_out_max", "worst_interface_bps_out_avg")
    df["util_in_peak_to_avg"] = safe_div("worst_interface_util_in_peak_pct", "worst_interface_util_in_avg_pct")
    df["util_out_peak_to_avg"] = safe_div("worst_interface_util_out_peak_pct", "worst_interface_util_out_avg_pct")

    # CPU high/very-high share: variable denominator (cpu_samples), so NOT
    # a pure rescale -- classified independently (Group B-worst: 99.1%/
    # 99.8% zero on real data, modest skew when nonzero).
    df["cpu_high_share"] = safe_div("cpu_high_samples", "cpu_samples")
    df["cpu_very_high_share"] = safe_div("cpu_very_high_samples", "cpu_samples")

    # Flaps per peer (distinct from flap_concentration = num_peers_flapped
    # / peer_count, already a raw query_3 field).
    df["flaps_per_peer"] = safe_div("device_flap_count", "peer_count")

    # abnormal_interface_count bin-to-bin change at the BIN BOUNDARY
    # (interfaces_changed_state only catches transitions INSIDE a bin).
    # Split into one-directional increase/decrease rather than kept as one
    # signed delta -- same reasoning as interface_churn_imbalance/_total:
    # a signed value alone can't distinguish "nothing happened" from "a
    # jump that nets out," and "got worse" vs. "got better" are different
    # signals (the latter plausibly a post-maintenance recovery).
    delta = df.groupby(ENTITY_COL)["abnormal_interface_count"].diff()
    df["abnormal_interface_count_increase"] = delta.clip(lower=0)
    df["abnormal_interface_count_decrease"] = (-delta).clip(lower=0)

    # fleet_restart_share: what fraction of devices reporting health data
    # THIS BIN show restart_flag == 1 -- a bin-level signal (grouped by
    # time_utc, not ENTITY_COL), broadcast to every device's row for that
    # bin. Confirmed real on the full 6-month pull: 51.6% of all restarts
    # land in the 04:00 UTC hour alone -- a recurring maintenance-window
    # signature, not noise (see docs/derived_feature_metrics.md).
    g_time = df.groupby("time_utc")["restart_flag"]
    n_valid = g_time.transform("count")
    n_restart = (df["restart_flag"] == 1).groupby(df["time_utc"]).transform("sum")
    df["fleet_restart_share"] = n_restart / n_valid.replace(0, np.nan)

    # error_share_of_discards_in: what fraction of this bin's worst-
    # interface drop activity (errors + discards, in direction only) is
    # actual errors rather than benign policy drops. Bounded [0, 1]: 0 =
    # pure discards ("clean"), 1 = pure errors, NaN when neither occurred.
    # Verified on real data: 55.5% clean, 4.1% pure-errors, the rest a
    # real mixed population -- not redundant with the raw discard count
    # the way a fixed-utilization-threshold version would have been (see
    # module docstring). OUT direction deliberately NOT built:
    # worst_interface_errors_out is nonzero on effectively 0 rows fleet-
    # wide, so the OUT share would be ~100% zero -- no discriminating
    # information. Raw-only -- NOT in LEVEL_METRICS/any GROUP_*_METRICS
    # list, same reasoning as errors_in_burst_ratio/discards_in_burst_
    # ratio: 41.9% of devices never see a defined value and the median
    # device sees it once in its whole history, so a rolling window would
    # almost never meet min_periods.
    _err_in, _disc_in = df["worst_interface_errors_in"], df["worst_interface_discards_in"]
    df["error_share_of_discards_in"] = _err_in / (_err_in + _disc_in).replace(0, np.nan)

    return df


def add_group_b_lags(df: pd.DataFrame) -> pd.DataFrame:
    """Group B's two lag treatments:
      - genuine counts -> SUM lag, _prior_24h/_7d, same convention as every
        other count-shaped column in this pipeline.
      - per-bucket worst/min/max/spread snapshots -> rolling MAX lag,
        _max_prior_24h/_7d. Deliberately NOT the plain _prior_24h/_7d name
        -- that suffix already means "SUM" everywhere else in this
        pipeline (device_flap_count, the hardware flags, the 59 log
        columns, ...), and reusing it here for a MAX would silently make
        the same suffix mean two different things depending on which
        column it's attached to. _max_ makes the statistic explicit, same
        reasoning as the _mad_ prefix elsewhere.
    GROUP_B_NO_LAG_METRICS (discards_in/out_range) get neither -- see their
    definition above."""
    g = df.groupby(ENTITY_COL)
    lag_cols = {}
    for m in GROUP_B_COUNT_METRICS:
        lag_cols[f"{m}_prior_24h"] = g[m].transform(
            lambda s: s.shift(1).rolling(PRIOR_24H_PERIODS, min_periods=PRIOR_24H_MIN_PERIODS).sum()
        )
        lag_cols[f"{m}_prior_7d"] = g[m].transform(
            lambda s: s.shift(1).rolling(PRIOR_7D_PERIODS, min_periods=PRIOR_7D_MIN_PERIODS).sum()
        )
    for m in GROUP_B_WORST_METRICS:
        lag_cols[f"{m}_max_prior_24h"] = g[m].transform(
            lambda s: s.shift(1).rolling(PRIOR_24H_PERIODS, min_periods=PRIOR_24H_MIN_PERIODS).max()
        )
        lag_cols[f"{m}_max_prior_7d"] = g[m].transform(
            lambda s: s.shift(1).rolling(PRIOR_7D_PERIODS, min_periods=PRIOR_7D_MIN_PERIODS).max()
        )
    return pd.concat([df, pd.DataFrame(lag_cols, index=df.index)], axis=1)


def add_slope(df: pd.DataFrame) -> pd.DataFrame:
    """_slope_prior_48h -- replaces _delta_24h (a noisy two-point
    difference) with a linear regression slope (direction + magnitude)
    over the prior 48h. Closed-form OLS slope formula --
    (n*Sxy - Sx*Sy) / (n*Sxx - Sx^2) -- with every sum a plain rolling sum
    of a row-position index masked to align with valid values, NOT a
    per-window regression call, so this stays fully vectorized. Verified
    against np.polyfit on real data (max diff 3.3e-14).

    Applies to TREND_METRICS = Group A + Group C only. Group B gets no
    slope -- checked empirically that it's exactly as degenerate as
    mean/std z-scoring mostly-zero data would be."""
    idx = df.groupby(ENTITY_COL).cumcount().astype(float)
    g = df.groupby(ENTITY_COL)
    slope_cols = {}
    for m in TREND_METRICS:
        y = g[m].transform(lambda s: s.shift(1))
        idx_masked = idx.where(y.notna())

        def roll(s):
            return s.groupby(df[ENTITY_COL]).transform(
                lambda v: v.rolling(PRIOR_48H_PERIODS, min_periods=PRIOR_48H_MIN_PERIODS).sum()
            )

        n = y.groupby(df[ENTITY_COL]).transform(
            lambda v: v.rolling(PRIOR_48H_PERIODS, min_periods=PRIOR_48H_MIN_PERIODS).count()
        )
        Sx, Sxx, Sxy, Sy = roll(idx_masked), roll(idx_masked ** 2), roll(idx_masked * y), roll(y)
        denom = n * Sxx - Sx * Sx
        slope_cols[f"{m}_slope_prior_48h"] = (n * Sxy - Sx * Sy) / denom.where(denom != 0)
    return pd.concat([df, pd.DataFrame(slope_cols, index=df.index)], axis=1)


def _single_metric_slope(df: pd.DataFrame, col: str, window: int, min_periods: int) -> pd.Series:
    """OLS slope of df[col] over `window` prior buckets, per device --
    identical closed-form formula to add_slope() above, extracted for
    metrics that sit outside the Group A/B/C system entirely: already-
    normalized ratios (error_rate_in/out, discard_rate_in/out) that get
    a slope but deliberately not the full zscore/std treatment (see
    add_misc_derived_features()), and error_share_of_discards_in_slope_
    prior_48h, a diagnostic-only column not meant to carry the same
    fleet-wide statistical expectations as a primary feature -- built for
    root-cause/exploratory analysis of a specific device around a
    specific incident, where this metric is far more likely to actually
    be defined than across the fleet at large, not for a model trained
    indiscriminately across every row.

    2026-12-02: verified on real data that this formula stays well-
    behaved on a metric that's mostly (not entirely) zero -- max |slope|
    0.022 on error_rate_in, no degenerate blow-ups -- the earlier 2026-
    11-13 decision to withhold the richer slope/z-score treatment from
    these ratios didn't anticipate that this specific piece (slope, not
    the full treatment) would hold up fine."""
    idx = df.groupby(ENTITY_COL).cumcount().astype(float)
    g = df.groupby(ENTITY_COL)
    y = g[col].transform(lambda s: s.shift(1))
    idx_masked = idx.where(y.notna())

    def roll(s):
        return s.groupby(df[ENTITY_COL]).transform(
            lambda v: v.rolling(window, min_periods=min_periods).sum()
        )

    n = y.groupby(df[ENTITY_COL]).transform(
        lambda v: v.rolling(window, min_periods=min_periods).count()
    )
    Sx, Sxx, Sxy, Sy = roll(idx_masked), roll(idx_masked ** 2), roll(idx_masked * y), roll(y)
    denom = n * Sxx - Sx * Sx
    return (n * Sxy - Sx * Sy) / denom.where(denom != 0)


def _windowed_burstiness(df: pd.DataFrame, col: str, window: int, min_periods: int) -> pd.Series:
    """Scale-free burstiness, B = (std - mean) / (std + mean), over the
    prior `window` buckets -- bounded [-1, 1] whenever mean >= 0 (std is
    always >= 0 by definition). Unlike the coefficient of variation
    (std/mean) it's an alternative to: CV happens to stay bounded on this
    project's real data too (verified: exactly sqrt(window_size) for the
    single-spike-in-an-otherwise-zero-window case that dominates these
    zero-inflated metrics), but only because of that specific sparsity
    pattern, not as a general guarantee -- B needs no such luck, AS LONG
    AS the underlying metric can't go negative. B=1 means maximally
    bursty (variance >> level), B=-1 means perfectly regular (zero
    variance), B=0 means variance == level (Poisson-like).

    Of the 7 metrics this is applied to, 6 are non-negative BY
    CONSTRUCTION (counts, or a count-like numerator over a non-negative
    denominator): device_flap_count, error_rate_in/out, discard_rate_
    in/out. module_temp_worst_C is non-negative only EMPIRICALLY for this
    fleet (indoor equipment, observed min 12.3 degC) -- not a guaranteed
    invariant the way the others are; a future pull with an outdoor/sub-
    freezing device could in principle push its mean negative and widen
    this metric's bound beyond [-1, 1]. Not re-derived as a MAD-based
    statistic to guard against that -- would reintroduce Group A's own
    reason for existing (outlier robustness) onto a metric that isn't
    Group A and doesn't need it on today's real data.

    Not the same B as Group A's MAD-based robustness story -- this uses
    plain mean/std, which is fine for metrics that aren't outlier-
    contaminated the way Group A's traffic/bps fields are (verified: none
    of the 7 metrics this is applied to are Group A members)."""
    g = df.groupby(ENTITY_COL)[col]
    shifted = g.transform(lambda s: s.shift(1))
    mean = shifted.groupby(df[ENTITY_COL]).transform(
        lambda v: v.rolling(window, min_periods=min_periods).mean()
    )
    std = shifted.groupby(df[ENTITY_COL]).transform(
        lambda v: v.rolling(window, min_periods=min_periods).std()
    )
    denom = std + mean
    return (std - mean) / denom.where(denom != 0)


def add_zscore_group_c(df: pd.DataFrame) -> pd.DataFrame:
    """Group C's _zscore_vs_own_history -- unchanged mean/std statistic,
    unchanged (not stratified by weekday/weekend), but the baseline window
    changes from expanding to a rolling 14-day window -- an expanding
    baseline never forgets and can't adapt to a legitimate regime change
    (traffic growth, a capacity upgrade). Same minimum (6 prior values,
    1 day's worth) the old expanding baseline required before producing a
    value at all."""
    g = df.groupby(ENTITY_COL)
    zscore_cols = {}
    for m in GROUP_C_METRICS:
        shifted = g[m].transform(lambda s: s.shift(1))
        gg = shifted.groupby(df[ENTITY_COL])
        baseline_mean = gg.transform(
            lambda s: s.rolling(ROLLING_14D_PERIODS, min_periods=ROLLING_14D_MIN_PERIODS).mean()
        )
        baseline_std = gg.transform(
            lambda s: s.rolling(ROLLING_14D_PERIODS, min_periods=ROLLING_14D_MIN_PERIODS).std()
        )
        zscore_cols[f"{m}_zscore_vs_own_history"] = (df[m] - baseline_mean) / (baseline_std + ZSCORE_EPSILON)
    return pd.concat([df, pd.DataFrame(zscore_cols, index=df.index)], axis=1)


def add_std_group_c(df: pd.DataFrame) -> pd.DataFrame:
    """Group C's _std_prior_24h/_7d -- unchanged plain rolling std, same
    windows as always."""
    g = df.groupby(ENTITY_COL)
    vol_cols = {}
    for m in GROUP_C_METRICS:
        vol_cols[f"{m}_std_prior_24h"] = g[m].transform(
            lambda s: s.shift(1).rolling(PRIOR_24H_PERIODS, min_periods=PRIOR_24H_MIN_PERIODS).std()
        )
        vol_cols[f"{m}_std_prior_7d"] = g[m].transform(
            lambda s: s.shift(1).rolling(PRIOR_7D_PERIODS, min_periods=PRIOR_7D_MIN_PERIODS).std()
        )
    return pd.concat([df, pd.DataFrame(vol_cols, index=df.index)], axis=1)


def _stride_rolling_median_mad(values: np.ndarray, window: int, min_periods: int):
    """Rolling median and MAD (median absolute deviation, unscaled) over
    `values`, via numpy.lib.stride_tricks rather than a per-window Python
    callback -- median needs an actual sort, so there's no closed-form
    rolling-sum shortcut the way there is for the OLS slope. Builds every
    device's full set of overlapping windows at once and runs vectorized
    numpy calls across all of them, instead of one Python-level call per
    row -- ~16x faster than .rolling().apply(raw=True) in testing, and
    verified to match a corrected .rolling().apply(np.nanmedian) reference
    exactly (0.0 max diff).

    Correctness note: must use np.nanmedian, not np.median -- np.median on
    any array containing even one NaN returns NaN regardless of how many
    real values are present, which would silently produce NaN wherever
    min_periods should still allow a result (this was an actual bug caught
    during verification). Fixed by using np.nanmedian throughout."""
    n = len(values)
    padded = np.concatenate([np.full(window - 1, np.nan), values])
    windows = np.lib.stride_tricks.sliding_window_view(padded, window)
    valid_counts = np.sum(~np.isnan(windows), axis=1)
    with np.errstate(invalid="ignore"):
        med = np.nanmedian(windows, axis=1)
        mad = np.nanmedian(np.abs(windows - med[:, None]), axis=1)
    enough = valid_counts >= min_periods
    return np.where(enough, med, np.nan), np.where(enough, mad, np.nan)


def _per_device_median_mad(df: pd.DataFrame, shifted_series: pd.Series, window: int, min_periods: int):
    """Applies _stride_rolling_median_mad() once per device (the Python-
    level loop this buys back is over ~1,400-1,510 devices, not 1.3M+
    rows) on an already shift(1)'d series. Returns (median_series,
    mad_series) aligned to df.index."""
    med_parts, mad_parts = [], []
    for _, sub in df.groupby(ENTITY_COL, sort=False):
        vals = shifted_series.loc[sub.index].to_numpy()
        med, mad = _stride_rolling_median_mad(vals, window, min_periods)
        med_parts.append(pd.Series(med, index=sub.index))
        mad_parts.append(pd.Series(mad, index=sub.index))
    return pd.concat(med_parts).sort_index(), pd.concat(mad_parts).sort_index()


def add_mad_zscore_group_a(df: pd.DataFrame) -> pd.DataFrame:
    """Group A's _mad_zscore_vs_own_history -- median/MAD baseline (not
    mean/std: Group A's mean/std is dominated by a small minority of
    devices with a few extreme within-device glitch readings), computed
    SEPARATELY for weekday vs. weekend buckets (Group A also has the
    strongest weekday/weekend gap of any metric checked), over a rolling
    14-day window (same window as Group C's z-score).

    Named differently from Group C's _zscore_vs_own_history on purpose -- a
    median/MAD statistic (the standard term is "modified z-score") is a
    genuinely different formula, not just a more-robust version of the same
    number, so it gets a different name rather than silently meaning two
    different things under one column-name pattern."""
    is_weekend = df["day_of_week"] >= 5
    # Which day-type each SHIFTED (prior) value itself belongs to -- must
    # be shifted the same way `shifted` is, since shifted[p] holds the
    # value from row p-1, not row p. Masking with the unshifted is_weekend
    # would tag each retained value by the CURRENT row's day-type instead
    # of the day-type of the row the value actually came from -- caught
    # via an independent from-scratch spot-check (max diff 0.74 before
    # this fix, 0.0 after).
    # astype("boolean") (pandas nullable dtype) before shifting so the
    # introduced NA at each device's first row doesn't upcast to a plain
    # float Series that `~` can't operate on; fillna(False) afterward is
    # safe because `shifted` is already NaN at those same positions
    # regardless of which mask is applied.
    is_weekend_of_shifted = (
        is_weekend.astype("boolean").groupby(df[ENTITY_COL]).shift(1).fillna(False).astype(bool)
    )
    g = df.groupby(ENTITY_COL)
    zscore_cols = {}
    for m in GROUP_A_METRICS:
        shifted = g[m].transform(lambda s: s.shift(1))
        weekday_only = shifted.where(~is_weekend_of_shifted)
        weekend_only = shifted.where(is_weekend_of_shifted)
        wd_med, wd_mad = _per_device_median_mad(df, weekday_only, ROLLING_14D_PERIODS, ROLLING_14D_MIN_PERIODS)
        we_med, we_mad = _per_device_median_mad(df, weekend_only, ROLLING_14D_PERIODS, ROLLING_14D_MIN_PERIODS)
        baseline_median = we_med.where(is_weekend, wd_med)
        baseline_mad = we_mad.where(is_weekend, wd_mad)
        zscore_cols[f"{m}_mad_zscore_vs_own_history"] = (
            (df[m] - baseline_median) / (MAD_SCALE * baseline_mad + ZSCORE_EPSILON)
        )
    return pd.concat([df, pd.DataFrame(zscore_cols, index=df.index)], axis=1)


def add_mad_volatility_group_a(df: pd.DataFrame) -> pd.DataFrame:
    """Group A's _mad_prior_24h/_7d -- replaces plain rolling std with
    1.4826*MAD, same windows/min_periods as the std version it replaces
    (not weekday-stratified -- that split applies only to the 14-day
    z-score baseline above, not this shorter window). Same 1.4826 scaling
    constant as the z-score's internal MAD, so this feature and that
    denominator are the same quantity, not two things that happen to share
    a name."""
    g = df.groupby(ENTITY_COL)
    mad_cols = {}
    for m in GROUP_A_METRICS:
        shifted = g[m].transform(lambda s: s.shift(1))
        _, mad_24h = _per_device_median_mad(df, shifted, PRIOR_24H_PERIODS, PRIOR_24H_MIN_PERIODS)
        _, mad_7d = _per_device_median_mad(df, shifted, PRIOR_7D_PERIODS, PRIOR_7D_MIN_PERIODS)
        mad_cols[f"{m}_mad_prior_24h"] = mad_24h * MAD_SCALE
        mad_cols[f"{m}_mad_prior_7d"] = mad_7d * MAD_SCALE
    return pd.concat([df, pd.DataFrame(mad_cols, index=df.index)], axis=1)


def add_misc_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Post-reboot risk window (+ SUM lag) and restart_flag's own SUM lag,
    interface churn imbalance AND total (+ lags; needs the log lag columns
    already added by add_log_lags, must run after it), and traffic-
    normalized error/discard rate (+ prior_7d avg lag) -- split in/out,
    2026-12-01: the old single combined error_rate/discard_rate referenced
    total_interface_errors/total_interface_discards, which no longer exist
    under those names now that errors/discards are never summed across
    direction (same reasoning as interface_churn_imbalance/_total).
    2026-12-02: also flap_during_fleet_restart_cluster -- no lag of its
    own, see below -- a _slope_prior_48h on each of the four rate
    columns plus error_share_of_discards_in (see _single_metric_slope()
    and add_derived_ratio_features()), and _burstiness_prior_24h/_7d on
    the four rate columns, bias_current_worst_mA, module_temp_worst_C,
    and device_flap_count (see _windowed_burstiness())."""
    df["recently_rebooted_24h"] = (df["uptime_hrs"] < 24).astype("Int64")
    df["recently_rebooted_48h"] = (df["uptime_hrs"] < 48).astype("Int64")
    df.loc[df["uptime_hrs"].isna(), ["recently_rebooted_24h", "recently_rebooted_48h"]] = pd.NA

    g = df.groupby(ENTITY_COL)
    reboot_lag_cols = {}
    for c in ["recently_rebooted_24h", "recently_rebooted_48h", "restart_flag"]:
        reboot_lag_cols[f"{c}_prior_24h"] = g[c].transform(
            lambda s: s.shift(1).rolling(PRIOR_24H_PERIODS, min_periods=PRIOR_24H_MIN_PERIODS).sum()
        )
        reboot_lag_cols[f"{c}_prior_7d"] = g[c].transform(
            lambda s: s.shift(1).rolling(PRIOR_7D_PERIODS, min_periods=PRIOR_7D_MIN_PERIODS).sum()
        )
    df = pd.concat([df, pd.DataFrame(reboot_lag_cols, index=df.index)], axis=1)

    churn_cols = {}
    for suffix in ["", "_prior_24h", "_prior_7d"]:
        down_col, up_col = f"interface_link_down_count{suffix}", f"interface_link_up_count{suffix}"
        if down_col in df.columns and up_col in df.columns:
            churn_cols[f"interface_churn_imbalance{suffix}"] = df[down_col] - df[up_col]
            churn_cols[f"interface_churn_total{suffix}"] = df[down_col] + df[up_col]
    df = pd.concat([df, pd.DataFrame(churn_cols, index=df.index)], axis=1)

    df["error_rate_in"] = df["total_interface_errors_in"] / (df["ifcsTrafficIn_bps"] + 1)
    df["error_rate_out"] = df["total_interface_errors_out"] / (df["ifcsTrafficOut_bps"] + 1)
    df["discard_rate_in"] = df["total_interface_discards_in"] / (df["ifcsTrafficIn_bps"] + 1)
    df["discard_rate_out"] = df["total_interface_discards_out"] / (df["ifcsTrafficOut_bps"] + 1)
    g = df.groupby(ENTITY_COL)  # fresh -- df was just reassigned by the concats above
    rate_cols = {}
    for rate_col in ["error_rate_in", "error_rate_out", "discard_rate_in", "discard_rate_out"]:
        rate_cols[f"{rate_col}_prior_7d_avg"] = g[rate_col].transform(
            lambda s: s.shift(1).rolling(PRIOR_7D_PERIODS, min_periods=PRIOR_7D_MIN_PERIODS).mean()
        )
    df = pd.concat([df, pd.DataFrame(rate_cols, index=df.index)], axis=1)

    # 2026-12-02: slope on each traffic-normalized rate (see _single_
    # metric_slope() docstring for why this is safe despite each rate
    # being mostly zero) -- "is the error/discard rate climbing", paired
    # with ifcsTrafficIn/Out_bps's OWN slope (already a Group A feature)
    # so a model can learn "errors rising while traffic isn't" from the
    # two existing/new features directly, with no hand-crafted AND flag.
    slope_cols = {}
    for rate_col in ["error_rate_in", "error_rate_out", "discard_rate_in", "discard_rate_out"]:
        slope_cols[f"{rate_col}_slope_prior_48h"] = _single_metric_slope(
            df, rate_col, PRIOR_48H_PERIODS, PRIOR_48H_MIN_PERIODS
        )
    # error_share_of_discards_in_slope_prior_48h: diagnostic-only, see
    # add_derived_ratio_features()'s docstring -- NOT a claim this is
    # dense enough for fleet-wide model training, kept for root-cause
    # analysis of a specific device/incident where it's more likely to
    # actually be defined.
    slope_cols["error_share_of_discards_in_slope_prior_48h"] = _single_metric_slope(
        df, "error_share_of_discards_in", PRIOR_48H_PERIODS, PRIOR_48H_MIN_PERIODS
    )
    df = pd.concat([df, pd.DataFrame(slope_cols, index=df.index)], axis=1)

    # 2026-12-02: scale-free burstiness (see _windowed_burstiness()) on
    # exactly the metrics named in the original to-do -- in/out errors,
    # in/out discards (the device-level rate ratios, not the per-interface
    # Group B versions already handled above), bias current, module
    # temperature, and device_flap_count. None of these are Group A
    # members, so plain mean/std is fine -- no MAD variant needed.
    burst_cols = {}
    for m in ["error_rate_in", "error_rate_out", "discard_rate_in", "discard_rate_out",
              "bias_current_worst_mA", "module_temp_worst_C", "device_flap_count"]:
        burst_cols[f"{m}_burstiness_prior_24h"] = _windowed_burstiness(
            df, m, PRIOR_24H_PERIODS, PRIOR_24H_MIN_PERIODS
        )
        burst_cols[f"{m}_burstiness_prior_7d"] = _windowed_burstiness(
            df, m, PRIOR_7D_PERIODS, PRIOR_7D_MIN_PERIODS
        )
    df = pd.concat([df, pd.DataFrame(burst_cols, index=df.index)], axis=1)

    # flap_during_fleet_restart_cluster: device_flap_count > 0 in a bin
    # where fleet_restart_share is elevated (mean + 2*std across DISTINCT
    # bins -- not per-row, which would double-count a bin once per device
    # reporting in it). Same precedent as restart_co_occurring_flap (a
    # device's own flap vs. its own restart), now at the fleet level --
    # and, like that flag, gets no lag of its own. NA (not False) when
    # device_flap_count is unknown (no bgp data this bin, 29% of rows) --
    # same "NA means unknown, not confirmed" discipline restart_co_
    # occurring_flap already follows; a plain bool comparison against NaN
    # silently reads as False, which would wrongly claim "confirmed no
    # cluster-flap" instead of "don't know."
    per_bin_share = df.drop_duplicates("time_utc")["fleet_restart_share"]
    cluster_threshold = per_bin_share.mean() + 2 * per_bin_share.std()
    df["flap_during_fleet_restart_cluster"] = pd.array(
        (df["device_flap_count"] > 0) & (df["fleet_restart_share"] > cluster_threshold), dtype="boolean"
    )
    df.loc[df["device_flap_count"].isna(), "flap_during_fleet_restart_cluster"] = pd.NA
    return df


def main():
    df = pd.read_parquet(IN_PATH)
    df = df.sort_values([ENTITY_COL, "time_utc"]).reset_index(drop=True)
    # any_peer_down_samples reads like a boolean ("was any peer down") but
    # is actually sum(peer_down_samples) across all of a device's peers --
    # a device-level COUNT. Renamed so the column states what it is.
    df = df.rename(columns={"any_peer_down_samples": "peer_down_sample_count"})
    n_cols_start = len(df.columns)

    log_cols = load_log_cols()

    df = add_derived_ratio_features(df)
    df = add_coverage_features(df)
    df = add_persistence_lags(df)
    df = add_log_lags(df, log_cols)
    df = add_hardware_abnormal_lags(df)
    df = add_group_b_lags(df)
    df = add_stuck_reading_lags(df)
    df["hour_of_day"] = df["time_utc"].dt.hour
    df["day_of_week"] = df["time_utc"].dt.day_of_week
    df = add_slope(df)
    df = add_zscore_group_c(df)
    df = add_mad_zscore_group_a(df)
    df = add_std_group_c(df)
    df = add_mad_volatility_group_a(df)
    df = add_misc_derived_features(df)

    print(f"Rows: {len(df)}  Devices: {df[ENTITY_COL].nunique()}")
    print(f"Columns: {n_cols_start} -> {len(df.columns)} ({len(df.columns) - n_cols_start} secondary features added)")

    df.to_parquet(OUT_PATH, index=False)
    print(f"\nWrote {OUT_PATH} ({len(df)} rows, {len(df.columns)} cols)")


if __name__ == "__main__":
    main()
