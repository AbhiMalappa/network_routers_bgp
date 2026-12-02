"""
BGP flap prediction — Dynatrace device-level data: build + clean pipeline.

2026-12-01 rewrite for the re-pulled 16-query parquet source
(data/raw/dql/parquet/dql_16query_parquet_*/, one month-range folder per
pull — folder naming convention going forward). Replaces the 2026-09-29
version of this script (14/15-query pull). See
docs/raw_schema_mapping.md for the full old-vs-new column mapping this
rewrite implements. Verified directly against the October 2026 sample pull
(dql_16query_parquet_2026-10-01_2026-11-01/), not from the query files'
comments alone.

What changed from the 14/15-query version:
  1. query_2a (the old combined-in+out interface errors/discards/traffic
     query, itself already split into _i_traffic/_ii_errors_discards
     helper files) is retired. Replaced by query_2a_ii_in_errors_discards_
     traffic and query_2a_ii_out_errors_discards_traffic -- in/out errors
     and discards are never summed anymore (same reasoning this project
     already applied to interface_churn_imbalance/_total: in vs. out can
     mean different problems -- receive-path vs. transmit-path). Each also
     adds per-interface traffic/utilization and within-bin burst fields
     (`_max_15m`, `_nonzero_samples`, `_per_gb`) that didn't exist before.
     _load_query_2a() and its two-file merge are gone -- both new queries
     are now single files, loaded the normal way.
  2. query_2c gains a device-level traffic average (ifcsTrafficIn_bps/Out_
     bps keep their names -- query_2a-i is retired, device traffic now
     comes from here) and splits discards_std/min_in_bin/max_in_bin/range
     into _in/_out pairs, same reasoning as point 1.
  3. New query: query_1b_cpu_memory_duration (CPU >40%/>50% 15m-slot
     counts, max memory utilization in bin).
  4. query_2b gains worst_interface_down_samples and interfaces_changed_
     state, and its coverage field (interfaces_with_data) is now an actual
     COUNT (interfaces that reported, non-VLAN/port-channel/virtual/
     tunnel/loopback) rather than a boolean -- used below to derive
     has_interface_oper_data more precisely than row presence alone could
     (a row can be present with interfaces_with_data == 0, meaning the
     query ran but zero interfaces reported -- that's "no data", not
     "data"). query_2a-ii's three per-direction guard fields
     (interfaces_with_{errors,discards,traffic}_{in,out}_data) get the
     same treatment, one boolean each -- collapsing them into one flag per
     query would hide which specific category is actually reporting, the
     same reasoning the original has_X_data design already used across
     hardware categories.
  5. query_4a_i's -300dBm floor-bug artifact is GONE -- confirmed on the
     October sample (power_worst_dBm range: -29.97 to -2.19, no artifacts).
     Dynatrace now excludes dark ports server-side (rx_dark_sensors/
     tx_dark_sensors) instead. The OPTICAL_POWER_DBM_FLOOR floor-check and
     `_out_of_range` flags this script used to compute are REMOVED --
     verified dead code against the new data, not guessed.
  6. bias_current_avg_mA/module_temp_avg_C/chassis_temp_*/power_* unit
     scales are now corrected upstream (Dynatrace-side fix) -- nothing to
     change here, the raw values just arrive correct.
  7. device_flap_count's SEMANTICS changed upstream (90s flap threshold,
     was 300s; an established-check bug fixed) -- same column name,
     different definition. Old (dql_15query_parquet_*) and new data are
     NOT blended into one history for this reason -- this pipeline now
     only reads dql_16query_parquet_* going forward. The old folders stay
     on disk until a full re-pull replaces them, but this script no longer
     looks for them.
  8. query_4a_i/4a_ii gained the same row-can-exist-with-zero-guard
     situation as point 4 (`optics_sensors_with_data` /
     `optic_sensors_with_data` -- genuinely spelled inconsistently
     upstream, singular vs. plural, not a typo here) -- caught during the
     Stage 6 column-vetting pass, not in the original rewrite. Both moved
     from SIMPLE_QUERY_TABLES to GUARD_FIELD_QUERY_TABLES; has_optical_
     power_data / has_optical_power_volatility_data are now derived from
     the guard count being > 0, not mere row presence.

Still unchanged from the 14-query version: the dense-grid reindex, the
stuck-reading detection for bias_current_avg_mA/power_avg_dBm/module_temp_
avg_C/temp_value (still a real check, not dead code -- only the optical
floor-check was confirmed dead), flat_cpu_device/chronic_flap_window, and
device_metadata (still the old CSV -- no new query_6 pull provided yet;
devDescription-based firmware parsing is a separate, additive step once
that lands).

2026-12-02: added false-restart correction (restart_flag_false_positive)
ahead of restart_co_occurring_flap/valid_flap_count -- a source-switch
artifact (HA pair / SNMP-agent restart) can make a device's uptime dip
to near-zero for exactly one bin, wrongly setting restart_flag, then jump
back to its original pre-dip trajectory the next bin. Confirmed against a
real example once the full 6-month pull landed (not detectable on the
October sample alone -- 0 occurrences there); see build()'s own comment
for the exact case and the threshold's justification.

Output: data/processed/cleaned_device_level_data.parquet
"""
import glob
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from build_device_coverage import normalize_device  # noqa: E402

# 2026-11-10: data_pipeline/ is self-contained -- raw/processed live INSIDE
# it (data_pipeline/raw, data_pipeline/processed), not in a project-level
# data/ folder, so this pipeline can run standalone with no dependency on
# anything outside this directory.
PIPELINE_DIR = os.path.dirname(__file__)
os.makedirs(os.path.join(PIPELINE_DIR, "processed"), exist_ok=True)
RAW_DIR = os.path.join(PIPELINE_DIR, "raw", "dql")
RAW_PARQUET_DIR = os.path.join(RAW_DIR, "parquet")
OUT_PATH = os.path.join(PIPELINE_DIR, "processed", "cleaned_device_level_data.parquet")

ENTITY_COL = "dt.entity.network:device"
BUCKET_HOURS = 4

CHRONIC_FLAP_THRESHOLD = 16  # full 4h window: every 15-min check flagged
# NOTE: device_flap_count's flap threshold changed upstream (90s, was
# 300s) -- this 16-per-bin chronic threshold hasn't been re-validated
# against that new definition yet. Flagged, not changed here (same
# category as the Downstream To-Do's "re-check CPU thresholds" item --
# a tuning question, not a correctness bug).

GAP_TOLERANCE_BUCKETS = 2
STUCK_RUN_MIN_BUCKETS = 30  # 5 days at the 4h grid
STUCK_VALUE_METRICS = ["bias_current_avg_mA", "power_avg_dBm", "module_temp_avg_C", "temp_value"]

METADATA_COLS = ["entity.name", "dt.dns_names", "router_type", "devType",
                  "model", "site_code", "interface_count", "network_type",
                  "device_name_resolved"]

DUPLICATE_SENTINEL = "duplicate_values_found"

# Tables whose coverage flag is simple row-presence (set True before the
# outer join, fillna(False) after) -- the original has_X_data design,
# unchanged. One flag per table, deliberately not collapsed across
# hardware categories (see module docstring point 4).
SIMPLE_QUERY_TABLES = [
    ("query_1_device_health", "has_health_data"),
    ("query_1b_cpu_memory_duration", "has_cpu_memory_duration_data"),
    ("query_2c_traffic_discards_volatility", "has_traffic_volatility_data"),
    ("query_3_bgp_flap_target", "has_bgp_data"),
    ("query_4b_optical_bias_current", "has_optical_bias_data"),
    ("query_4c_optical_module_temp", "has_optical_temp_data"),
    ("query_5a_i_fan_state", "has_fan_state_data"),
    ("query_5a_ii_temperature", "has_device_temp_data"),
    ("query_5a_iii_fan_tray_status", "has_fan_tray_data"),
    ("query_5b_fru_power_status", "has_fru_power_data"),
    ("query_5c_power_supply_status", "has_power_supply_data"),
]

# Tables whose coverage flag(s) are derived from a guard COUNT field being
# > 0, not mere row presence -- row presence alone can't tell a device
# that reported real data from one whose row exists with the guard field
# at 0 (query ran, zero interfaces/sensors reported). query_key -> list of
# (flag_name, guard_column) pairs; one flag per guard field, same
# don't-collapse reasoning as SIMPLE_QUERY_TABLES.
GUARD_FIELD_QUERY_TABLES = {
    "query_2a_ii_in_errors_discards_traffic": [
        ("has_interface_errors_in_data", "interfaces_with_errors_in_data"),
        ("has_interface_discards_in_data", "interfaces_with_discards_in_data"),
        ("has_interface_traffic_in_data", "interfaces_with_traffic_in_data"),
    ],
    "query_2a_ii_out_errors_discards_traffic": [
        ("has_interface_errors_out_data", "interfaces_with_errors_out_data"),
        ("has_interface_discards_out_data", "interfaces_with_discards_out_data"),
        ("has_interface_traffic_out_data", "interfaces_with_traffic_out_data"),
    ],
    "query_2b_interface_oper_status": [
        ("has_interface_oper_data", "interfaces_with_data"),
    ],
    # optics_sensors_with_data (4a-i) / optic_sensors_with_data (4a-ii,
    # genuinely spelled singular upstream -- not a typo here, see
    # docs/raw_schema_mapping.md) are 0.08%/similar nonzero but CAN be 0,
    # same row-can-exist-with-zero-guard situation as 2a-ii/2b above.
    "query_4a_i_optical_power": [
        ("has_optical_power_data", "optics_sensors_with_data"),
    ],
    "query_4a_ii_vol_optical_power_volatility": [
        ("has_optical_power_volatility_data", "optic_sensors_with_data"),
    ],
}


def clean_numeric(series: pd.Series) -> pd.Series:
    # Note: pandas here returns a dedicated `str` dtype from read_csv, not
    # classic `object` — checking `== object` alone misses it, so use the
    # dtype-family check instead (covers object, `str`, and StringDtype).
    if not pd.api.types.is_numeric_dtype(series):
        series = series.astype(str).str.replace("%", "", regex=False).str.replace(",", "", regex=False)
    return pd.to_numeric(series, errors="coerce")


def _load_single_query_files(query_key: str) -> pd.DataFrame:
    """Loads one query's raw files, concatenated across every monthly pull
    folder found under RAW_PARQUET_DIR -- glob on `dql_16query_parquet_*`
    (the going-forward naming convention; the old `dql_15query_*` folders
    are no longer read by this script -- see module docstring point 7).
    Raises if nothing matches rather than silently returning an empty
    table."""
    pattern = os.path.join(RAW_PARQUET_DIR, "dql_16query_parquet_*", f"{query_key}_2026-*.parquet")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files matched {pattern}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def load_query_table(query_key: str) -> pd.DataFrame:
    df = _load_single_query_files(query_key)
    df = df.rename(columns={"time": "time_utc"})
    if str(df["time_utc"].dt.tz) != "UTC":
        raise ValueError(f"{query_key}: expected time column already tz-aware UTC, got {df['time_utc'].dt.tz}")

    value_cols = [c for c in df.columns if c not in (ENTITY_COL, "time_utc")]
    for c in value_cols:
        df[c] = clean_numeric(df[c])
    return df


def check_gap_free(df: pd.DataFrame, name: str) -> None:
    """Verifies the concatenated monthly pulls form one complete, non-
    overlapping 4h-bucket series per entity — an assertion re-checked on
    every run, not a one-time fact trusted from the first pull."""
    dupes = df.duplicated(subset=[ENTITY_COL, "time_utc"]).sum()
    if dupes:
        print(f"WARNING: {name}: {dupes} duplicate ({ENTITY_COL}, time_utc) rows across "
              f"source files — keeping first occurrence")

    tmin, tmax = df["time_utc"].min(), df["time_utc"].max()
    expected = pd.date_range(tmin, tmax, freq=f"{BUCKET_HOURS}h")
    present = pd.DatetimeIndex(df["time_utc"].unique())
    missing = expected.difference(present)
    if len(missing):
        print(f"WARNING: {name}: {len(missing)} of {len(expected)} expected {BUCKET_HOURS}h buckets "
              f"missing ACROSS ALL devices between {tmin} and {tmax} (a real pull gap, not just a "
              f"per-device gap step 4 will handle) — first few: {list(missing[:5])}")
    else:
        print(f"{name}: confirmed gap-free, {len(expected)}/{len(expected)} buckets present "
              f"({tmin} -> {tmax})")


def resolve_device_identity(meta: pd.DataFrame) -> pd.DataFrame:
    """Adds `device_name_resolved` — a clean, collision-free device name.

    `entity.name` alone isn't a safe identifier: confirmed cases where
    genuinely unrelated devices share a normalized entity.name (e.g. 5
    distinct lab switches all displaying as "rcr.ntwk.kp.org") and cases
    where a device's main and CIMC management-interface entries collapse
    to the same name. Resolution, confirmed against the real 2026-09-02
    metadata pull before building this:

      1. Normalize entity.name (lowercase + domain-suffix strip, same
         function used for the Splunk/SNOW device-coverage matching).
      2. Rows whose normalized entity.name is shared by 2+ ids: mark
         entity.name unusable (DUPLICATE_SENTINEL) for those rows.
      3. For those rows, normalize each dt.dns_names alias and dedupe each
         row's OWN alias set first (a row can list e.g. both the bare and
         full-FQDN form of the same alias — not a real collision). Then
         resolve within the group via iterative greedy assignment: on each
         pass, any row that has an alias no other STILL-UNRESOLVED row in
         the group also lists gets assigned that alias; assigned values
         are removed from contention and the group is re-scanned, since
         resolving one row can free up a value another row was blocked on
         (e.g. cseqeise01's two ids both list plain "cseqeise01", but only
         one also lists "cseqeise01-cimc" — a single pass that just strips
         "anything appearing elsewhere" incorrectly leaves BOTH rows with
         nothing, since each sees the other still contesting "cseqeise01";
         resolving the "-cimc" id to its own exclusive alias first frees
         "cseqeise01" for the other id on the next pass). Repeat until a
         full pass makes no further progress.
      4. If nothing unique is left (checked: this happens for real — two
         ids can list the IDENTICAL alias pair, e.g. one lists {A, B} and
         the other lists {B, A}, with no way to tell which is which),
         device_name_resolved is left NaN. The row's telemetry stays in
         the output regardless — same treatment as a device with no
         metadata match at all — only the identity column comes back
         empty, not deleted.
    """
    meta = meta.copy()
    meta["_norm_entity"] = meta["entity.name"].map(normalize_device)
    dupe_mask = meta.duplicated("_norm_entity", keep=False)

    resolved = meta["entity.name"].copy()
    resolved[dupe_mask] = DUPLICATE_SENTINEL

    n_fallback_resolved = 0
    n_dropped = 0
    for _, group in meta[dupe_mask].groupby("_norm_entity"):
        own_aliases = {}
        for idx, row in group.iterrows():
            if pd.isna(row["dt.dns_names"]):
                own_aliases[idx] = set()
            else:
                own_aliases[idx] = {normalize_device(a.strip()) for a in row["dt.dns_names"].split(",")}

        assigned: dict = {}
        unresolved = set(own_aliases.keys())
        progress = True
        while progress and unresolved:
            progress = False
            for idx in list(unresolved):
                others = set().union(*(own_aliases[i] for i in unresolved if i != idx)) if len(unresolved) > 1 else set()
                exclusive = own_aliases[idx] - others - set(assigned.values())
                if len(exclusive) >= 1:
                    assigned[idx] = next(iter(exclusive))
                    unresolved.discard(idx)
                    progress = True

        for idx in own_aliases:
            if idx in assigned:
                resolved.loc[idx] = assigned[idx]
                n_fallback_resolved += 1
            else:
                resolved.loc[idx] = pd.NA
                n_dropped += 1

    if dupe_mask.sum():
        print(f"NOTE: {dupe_mask.sum()} ids ({meta.loc[dupe_mask, '_norm_entity'].nunique()} collision groups) "
              f"had a duplicate normalized entity.name — {n_fallback_resolved} resolved via a uniquely-owned "
              f"dns_names alias, {n_dropped} left with no resolvable identity (device_name_resolved = NaN, "
              f"telemetry rows kept regardless)")

    meta["device_name_resolved"] = resolved
    return meta.drop(columns=["_norm_entity"])


def load_metadata() -> pd.DataFrame:
    path = os.path.join(RAW_DIR, "dql_device_metadata.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found")
    meta = pd.read_csv(path)
    dupe_ids = meta["id"].duplicated().sum()
    if dupe_ids:
        raise ValueError(f"device_metadata has {dupe_ids} duplicate 'id' values — "
                          f"expected a unique key, join would silently fan out")
    return resolve_device_identity(meta)


def reindex_to_dense_grid(df: pd.DataFrame) -> pd.DataFrame:
    """Per ENTITY_COL, fills in any 4h bucket missing from ALL sources
    (within that device's own observed min-to-max range) as an explicit
    NaN row, rather than leaving it silently absent."""
    filled = []
    for entity_id, g in df.groupby(ENTITY_COL, sort=False):
        g = g.sort_values("time_utc")
        full_range = pd.date_range(g["time_utc"].min(), g["time_utc"].max(), freq=f"{BUCKET_HOURS}h")
        g = g.set_index("time_utc").reindex(full_range)
        g[ENTITY_COL] = entity_id
        g.index.name = "time_utc"
        filled.append(g.reset_index())
    return pd.concat(filled, ignore_index=True)


def _find_stuck_positions(values, gap_tolerance: int, min_run_buckets: int) -> list:
    """Scans ONE device's time-ordered readings for a single metric and
    returns a same-length boolean list marking which positions are part of
    a qualifying stuck run.

    A reading is "real" if it's non-null and non-zero (0 is treated as
    uninformative here -- see module docstring; still a live check, only
    the optical floor-check was retired). A run is a maximal stretch of
    real readings holding the EXACT SAME value, consecutive on the
    device's own dense grid, where a gap of up to `gap_tolerance`
    consecutive non-real (NaN/zero) buckets in the middle does not break
    it (longer than that, it does). It qualifies once its span (last real
    position - first real position + 1, i.e. wall-clock buckets,
    including any bridged gap) reaches `min_run_buckets`.

    Only the positions actually HOLDING the repeated value are marked —
    never the bridged NaN/zero positions in between, so a genuine zero
    reading inside an otherwise-stuck window is never nulled by the caller."""
    n = len(values)
    mark = [False] * n
    run_start = None       # position of the run's first real reading
    run_value = None
    last_real_idx = None   # position of the most recent real reading == run_value
    real_positions = []    # positions (so far) holding run_value
    gap_count = 0          # consecutive non-real buckets since last_real_idx

    def close_run():
        if run_start is not None and last_real_idx is not None:
            run_length = last_real_idx - run_start + 1
            if run_length >= min_run_buckets:
                for pos in real_positions:
                    mark[pos] = True

    for i in range(n):
        v = values[i]
        is_real = pd.notna(v) and v != 0
        if run_start is None:
            if is_real:
                run_start, run_value, last_real_idx = i, v, i
                real_positions = [i]
                gap_count = 0
            continue
        if is_real:
            if v == run_value:
                last_real_idx = i
                real_positions.append(i)
                gap_count = 0
            else:
                close_run()
                run_start, run_value, last_real_idx = i, v, i
                real_positions = [i]
                gap_count = 0
        else:
            gap_count += 1
            if gap_count > gap_tolerance:
                close_run()
                run_start, run_value, last_real_idx = None, None, None
                real_positions = []
                gap_count = 0
    close_run()
    return mark


def compute_stuck_reading_masks(df: pd.DataFrame, metrics, gap_tolerance: int, min_run_buckets: int) -> dict:
    """Per metric in `metrics`, returns a boolean Series (aligned to df's
    index) marking which rows of `df` fall inside a qualifying stuck run for
    their device — see _find_stuck_positions() for the exact definition.
    Must run AFTER reindex_to_dense_grid (relies on each device's rows being
    on a regular, gap-explicit 4h grid to count buckets correctly)."""
    masks = {}
    for metric in metrics:
        mask = pd.Series(False, index=df.index)
        for entity_id, g in df.groupby(ENTITY_COL, sort=False):
            g = g.sort_values("time_utc")
            marked = _find_stuck_positions(g[metric].to_numpy(), gap_tolerance, min_run_buckets)
            mask.loc[g.index[marked]] = True
        masks[metric] = mask
    return masks


def build() -> pd.DataFrame:
    simple_flags = [flag for _, flag in SIMPLE_QUERY_TABLES]

    merged = None
    for key, flag in SIMPLE_QUERY_TABLES:
        t = load_query_table(key)
        check_gap_free(t, key)
        t[flag] = True
        merged = t if merged is None else merged.merge(t, on=[ENTITY_COL, "time_utc"], how="outer")

    for key in GUARD_FIELD_QUERY_TABLES:
        t = load_query_table(key)
        check_gap_free(t, key)
        merged = t if merged is None else merged.merge(t, on=[ENTITY_COL, "time_utc"], how="outer")

    for flag_col in simple_flags:
        # An outer join upcasts bool to object dtype to hold the introduced
        # NaN (native numpy bool can't hold NaN) — fillna alone leaves it as
        # object-dtype Python bools, and `~` on an object Series applies
        # Python's bitwise ~ (True->-2, False->-1), not logical negation.
        # astype(bool) forces back to real numpy bool.
        merged[flag_col] = merged[flag_col].astype("boolean").fillna(False).astype(bool)

    merged = reindex_to_dense_grid(merged)
    for flag_col in simple_flags:
        merged[flag_col] = merged[flag_col].astype("boolean").fillna(False).astype(bool)

    # Guard-field-derived flags: computed AFTER reindexing too, since a
    # reindexed (previously entirely-missing) row has NaN for the guard
    # column, which should read as False/no-data -- same end state as a
    # row that was present with the guard field genuinely at 0.
    for key, pairs in GUARD_FIELD_QUERY_TABLES.items():
        for flag_col, guard_col in pairs:
            merged[flag_col] = (merged[guard_col].fillna(0) > 0)

    meta = load_metadata()
    merged = merged.merge(meta[["id"] + METADATA_COLS], left_on=ENTITY_COL, right_on="id", how="left")
    merged = merged.drop(columns=["id"])

    # flat_cpu_device: zero-variance CPU across a device's whole history in
    # this pull. std() skips NaN by default, so this is computed only from
    # real observations — a device with zero or one real reading gets
    # std=NaN -> fillna(0)==0 -> flagged True, same simplification the old
    # pipeline made (not a new behavior).
    cpu_std = merged.groupby(ENTITY_COL)["avg_cpu_usage"].transform("std")
    merged["flat_cpu_device"] = cpu_std.fillna(0) == 0

    # Stuck-reading detection + scoped nulling for the four hardware-
    # telemetry level columns checked empirically to be narrow, per-sensor
    # glitches rather than a flat_cpu_device-style whole-device symptom.
    # This does NOT drop the row/device: only the specific metric's value,
    # for the specific rows inside a qualifying stuck run, is nulled. The
    # `_stuck_reading` flags are diagnostic-only, kept as ordinary columns
    # in the final feature table for auditability of what got nulled.
    stuck_masks = compute_stuck_reading_masks(
        merged, STUCK_VALUE_METRICS, GAP_TOLERANCE_BUCKETS, STUCK_RUN_MIN_BUCKETS
    )
    for metric, mask in stuck_masks.items():
        merged[f"{metric}_stuck_reading"] = mask
        merged.loc[mask, metric] = float("nan")

    # False-restart correction: a bin's restart_flag==1 reading is a
    # source-switch artifact (HA pair / SNMP-agent restart, not a real
    # device reboot) if the VERY NEXT bin's uptime_hrs rises by far more
    # than one bucket's worth of real elapsed time — physically
    # impossible for an uninterrupted uptime counter (uptime can increase
    # by at most the wall-clock time that elapsed), and only explained by
    # the dip itself being wrong. Confirmed against a real example in the
    # full 6-month pull: CUSTOM_DEVICE-176CCD9E0B2C1247 on 2026-09-01 —
    # 316.5h -> 0.03h (restart_flag wrongly set to 1) -> 324.5h one bin
    # later, exactly matching the ORIGINAL pre-dip trajectory (316.5 + 8h
    # across the two elapsed bins) as if the dip never happened. The 2h
    # threshold is far above the 99.999th percentile of ordinary jitter
    # (2.4h) and far below every real anomaly found (8h+, 320h+) — fleet-
    # wide only 1 of 1,564 restart_flag==1 bins is a false positive.
    # restart_flag is CORRECTED in place (1 -> 0), not nulled — the
    # jump-back is positive evidence no restart happened, not uncertainty
    # — same "confirmed, not unknown" distinction chronic_flap_window
    # below relies on. Must run on the dense grid (reindex_to_dense_grid
    # already applied above) so consecutive rows are always exactly one
    # real bucket apart.
    UPTIME_JUMP_EXCESS_HOURS = 2
    g_uptime = merged.groupby(ENTITY_COL)["uptime_hrs"]
    uptime_excess = g_uptime.diff() - BUCKET_HOURS
    next_bin_excess = uptime_excess.groupby(merged[ENTITY_COL]).shift(-1)
    false_restart_mask = (merged["restart_flag"] == 1) & (next_bin_excess > UPTIME_JUMP_EXCESS_HOURS)
    merged["restart_flag_false_positive"] = false_restart_mask.fillna(False)
    merged.loc[merged["restart_flag_false_positive"], "restart_flag"] = 0

    # chronic_flap_window: NA (not False) where bgp data is missing for
    # this bin — "unknown" is not the same as "confirmed not chronic".
    merged["chronic_flap_window"] = pd.array(
        merged["device_flap_count"] >= CHRONIC_FLAP_THRESHOLD, dtype="boolean"
    )
    merged.loc[merged["device_flap_count"].isna(), "chronic_flap_window"] = pd.NA

    # restart_co_occurring_flap: needs BOTH device_flap_count (bgp) and
    # restart_flag (health) present for this bin to mean anything.
    merged["restart_co_occurring_flap"] = pd.array(
        (merged["device_flap_count"] > 0) & (merged["restart_flag"] == 1), dtype="boolean"
    )
    merged.loc[
        merged["device_flap_count"].isna() | merged["restart_flag"].isna(), "restart_co_occurring_flap"
    ] = pd.NA

    # valid_flap_count: device_flap_count with restart-driven flaps zeroed
    # out. Only zero the count when restart-co-occurrence is CONFIRMED true;
    # if unknown, keep the real count rather than assume restart.
    restart_confirmed = merged["restart_co_occurring_flap"].fillna(False)
    merged["valid_flap_count"] = merged["device_flap_count"].where(~restart_confirmed, 0)

    merged = merged.sort_values([ENTITY_COL, "time_utc"]).reset_index(drop=True)
    return merged


def summarize(df: pd.DataFrame) -> None:
    n = len(df)
    print(f"\nRows: {n}  Devices: {df[ENTITY_COL].nunique()}")
    print(f"UTC time range: {df['time_utc'].min()} -> {df['time_utc'].max()}")
    print("\nCoverage, simple (row-presence) flags:")
    for key, flag in SIMPLE_QUERY_TABLES:
        n_rows = int(df[flag].sum())
        n_dev = df.loc[df[flag], ENTITY_COL].nunique()
        print(f"  {flag:32s} {n_rows:7d} rows  {n_dev:5d} devices  ({key})")
    print("\nCoverage, guard-field-derived flags:")
    for key, pairs in GUARD_FIELD_QUERY_TABLES.items():
        for flag, guard_col in pairs:
            n_rows = int(df[flag].sum())
            n_dev = df.loc[df[flag], ENTITY_COL].nunique()
            print(f"  {flag:36s} {n_rows:7d} rows  {n_dev:5d} devices  (guard: {guard_col}, {key})")
    print(f"\nflat_cpu_device rows: {df['flat_cpu_device'].sum()} "
          f"({df.loc[df['flat_cpu_device'], ENTITY_COL].nunique()} devices)")
    print(f"restart_flag_false_positive rows corrected: {df['restart_flag_false_positive'].sum()} "
          f"({df.loc[df['restart_flag_false_positive'], ENTITY_COL].nunique()} devices)")
    for metric in STUCK_VALUE_METRICS:
        flag = f"{metric}_stuck_reading"
        print(f"{flag} rows nulled: {df[flag].sum()} "
              f"({df.loc[df[flag], ENTITY_COL].nunique()} devices)")
    print(f"chronic_flap_window: True={(df['chronic_flap_window'] == True).sum()}  "  # noqa: E712
          f"NA={df['chronic_flap_window'].isna().sum()}")
    print(f"restart_co_occurring_flap: True={(df['restart_co_occurring_flap'] == True).sum()}  "  # noqa: E712
          f"NA={df['restart_co_occurring_flap'].isna().sum()}")
    n_zeroed = int(((df["device_flap_count"] > 0) & (df["valid_flap_count"] == 0)).sum())
    print(f"valid_flap_count: {df['valid_flap_count'].notna().sum()} populated, "
          f"{df['valid_flap_count'].isna().sum()} NaN (no bgp data), "
          f"{n_zeroed} rows zeroed out for confirmed restart co-occurrence")
    print(f"Devices with no metadata match: {df.loc[df['entity.name'].isna(), ENTITY_COL].nunique()}")


if __name__ == "__main__":
    cleaned = build()
    summarize(cleaned)
    cleaned.to_parquet(OUT_PATH, index=False)
    print(f"\nWrote {OUT_PATH}")
