# Derived Feature Metrics — Reference

Scope: `build_secondary_features.py` (pipeline stage 6). Describes every
derived feature in the final table, what it's computed from, and the exact
formula.

All lag/window features are per-device (grouped by `dt.entity.network:device`)
and strictly backward-looking (the current bucket's own value is excluded via
`shift(1)` before any window/expanding calculation is applied), except
`recently_rebooted_24h/_48h` and the `_stuck_reading`/`_out_of_range`
diagnostic flags (point-in-time on the current row).

## Shared constants

- Bucket size: 4h
- "24h" window = 6 buckets; minimum 4 valid buckets required (tolerates up to
  2 missing/gap buckets)
- "48h" window (slope only) = 12 buckets; minimum 10 valid buckets required
- "7d" window = 42 buckets; minimum 40 valid buckets required (same 2-bucket
  gap tolerance)
- "14-day" window (z-score baseline only) = 84 buckets
- Z-score epsilon: 1e-9 (added to a std/MAD denominator to avoid
  divide-by-zero)
- MAD scaling constant: 1.4826 (standard constant so a MAD-based statistic
  lands on the same scale a std would for ordinary, non-glitchy data)

## Metric groups

Every Dynatrace raw metric considered for trend/z-score/volatility
treatment splits into three groups by data shape, each with its own
treatment:

- **Group A** (18 columns, continuous but severely outlier-contaminated by
  a rare within-device glitch reading): `ifcsTrafficIn_bps`,
  `ifcsTrafficOut_bps`, `traffic_in_min_in_bin`, `traffic_in_max_in_bin`,
  `traffic_out_min_in_bin`, `traffic_out_max_in_bin`, `traffic_in_std`,
  `traffic_out_std`, `traffic_in_range`, `traffic_out_range`,
  `worst_interface_bps_in_avg`, `worst_interface_bps_in_max`,
  `worst_interface_bps_out_avg`, `worst_interface_bps_out_max`,
  `worst_interface_util_out_avg_pct`, `worst_interface_util_out_peak_pct`,
  `power_volatility_std`, `power_volatility_range`.
- **Group B** (57 columns, zero-inflated counts and per-bucket worst/
  spread snapshots): no trend/z-score/volatility at all. Splits further
  into three treatments, see below.
- **Group C** (48 columns, everything else — no evidence of Group A's
  problem, kept on the original mean/std treatment): `max_cpu_usage`,
  `avg_cpu_usage`, `memory_utilization_avg`, `cpu_samples`,
  `memory_samples`, `memory_util_max_in_bin`, `interfaces_with_errors_in_
  data`, `interfaces_with_discards_in_data`, `interfaces_with_traffic_in_
  data`, `interfaces_with_errors_out_data`, `interfaces_with_discards_out_
  data`, `interfaces_with_traffic_out_data`, `worst_interface_util_in_avg_
  pct`, `worst_interface_util_in_peak_pct`, `interfaces_with_data`,
  `traffic_in_samples`, `traffic_out_samples`, `discards_in_samples`,
  `discards_out_samples`, `peer_count`, `peers_with_data`, `worst_
  established_time`, `power_worst_dBm`, `power_best_dBm`, `power_avg_dBm`,
  `tx_power_worst_dBm`, `rx_power_worst_dBm`, `optics_sensors_with_data`,
  `optic_sensors_with_data`, `bias_current_worst_mA`, `bias_current_min_
  mA`, `bias_current_avg_mA`, `module_temp_worst_C`, `module_temp_min_C`,
  `module_temp_avg_C`, `chassis_temp_worst_C`, `chassis_temp_min_C`,
  `chassis_temp_avg_C`, `temp_value`, `power_range_dBm`, `bias_current_
  range_mA`, `module_temp_range_C`, `chassis_temp_range_C`,
  `discards_out_burst_ratio`, `bps_in_peak_to_avg`, `bps_out_peak_to_avg`,
  `util_in_peak_to_avg`, `util_out_peak_to_avg`.

Group B's three sub-treatments (57 columns total):
- **Counts** (20): `total_interface_errors_in`, `total_interface_errors_
  out`, `total_interface_discards_in`, `total_interface_discards_out`,
  `num_interfaces_with_errors_in`, `num_interfaces_with_errors_out`,
  `num_interfaces_with_discards_in`, `num_interfaces_with_discards_out`,
  `abnormal_interface_count`, `snow_ticket_count`, `cpu_high_samples`,
  `cpu_very_high_samples`, `interfaces_with_invalid_slots_in`,
  `interfaces_with_invalid_slots_out`, `interfaces_changed_state`,
  `optics_abnormal_sensors`, `rx_dark_sensors`, `tx_dark_sensors`,
  `traffic_in_invalid_slots`, `traffic_out_invalid_slots`.
- **Worst/spread-of-a-bucket snapshots** (35): `worst_interface_errors_
  in`, `worst_interface_errors_out`, `worst_interface_discards_in`,
  `worst_interface_discards_out`, `discards_in_min_in_bin`, `discards_in_
  max_in_bin`, `discards_out_min_in_bin`, `discards_out_max_in_bin`,
  `discards_in_std`, `discards_out_std`, `worst_interface_errors_in_max_
  15m`, `worst_interface_errors_out_max_15m`, `worst_interface_discards_
  in_max_15m`, `worst_interface_discards_out_max_15m`, `worst_interface_
  errors_in_per_gb`, `worst_interface_errors_out_per_gb`, `worst_
  interface_discards_in_per_gb`, `worst_interface_discards_out_per_gb`,
  `max_interface_errors_in_nonzero_samples`, `max_interface_errors_out_
  nonzero_samples`, `max_interface_discards_in_nonzero_samples`, `max_
  interface_discards_out_nonzero_samples`, `worst_interface_down_
  samples`, `worst_peer_flap_count`, `errors_in_nonzero_share`, `errors_
  out_nonzero_share`, `discards_in_nonzero_share`, `discards_out_nonzero_
  share`, `interface_down_share`, `cpu_high_share`, `cpu_very_high_share`,
  `flaps_per_peer`, `abnormal_interface_count_increase`, `abnormal_
  interface_count_decrease`, `fleet_restart_share`.
- **Redundant, no lag** (2): `discards_in_range`, `discards_out_range`
  (each exactly `..._max_in_bin − ..._min_in_bin` for its own direction,
  carries no information beyond those two columns).

## Definitions

### `_slope_prior_48h`
Linear regression slope (direction + magnitude) over the prior 48h (12
buckets, min 10 valid). Computed via the closed-form OLS slope formula —
`(n·Σxy − Σx·Σy) / (n·Σx² − (Σx)²)`, with every sum a plain rolling sum of a
row-position index masked to align with valid values — not a per-window
regression call, so it stays fully vectorized.
Applies to: Group A and Group C (66 columns total).

### `_zscore_vs_own_history` (Group C)
`(current value − baseline_mean) / (baseline_std + 1e-9)`, where
`baseline_mean`/`baseline_std` are the mean/std of the prior 14-day rolling
window (not stratified by weekday/weekend).

### `_mad_zscore_vs_own_history` (Group A)
`(current value − baseline_median) / (1.4826 × baseline_MAD + 1e-9)`, where
`baseline_median`/`baseline_MAD` are computed over the prior 14-day rolling
window, **separately for weekday and weekend buckets** (not blended). A
median/MAD statistic (the standard term is "modified z-score") is a
genuinely different formula from a mean/std z-score, not just a more-robust
version of the same number — hence the distinct name.

### `_std_prior_24h` / `_std_prior_7d` (Group C)
Plain rolling **std** of prior values over the trailing 24h (6-bucket, min
4) or 7d (42-bucket, min 40) window.

### `_mad_prior_24h` / `_mad_prior_7d` (Group A)
`1.4826 × median(|window values − median(window values)|)` over the same
24h/7d windows `_std_prior_24h/_7d` uses (not weekday-stratified — that
split applies only to the 14-day z-score baseline, not this shorter
window).

### `_prior_24h` / `_prior_7d` (SUM lag)
Rolling **sum** of prior values over the trailing 24h (6-bucket, min 4) or
7d (42-bucket, min 40) window.
Applies to: Group B's 20 count columns, the 59 Splunk log-derived base
columns, `device_flap_count`, `valid_flap_count`, `num_peers_flapped`,
`peer_down_sample_count`, the 11 hardware abnormal flags +
`any_hardware_abnormal` rollup, `recently_rebooted_24h`/`_48h`,
`restart_flag`, and the 4 `_stuck_reading` flags.

### `_max_prior_24h` / `_max_prior_7d` (rolling MAX lag)
Rolling **max** of prior values, same windows/min_periods as the SUM-lag
version above. Chosen over SUM or mean/median because these columns are
already a max/min/spread snapshot *within* one bucket — summing or
averaging per-bucket extremes across time doesn't have a clean "total" or
"typical" interpretation, while a rolling max preserves the intended
"worst reading seen recently" meaning.
Applies to: Group B's 24 worst/spread-snapshot columns.

### `_prior_7d_avg` (AVG lag)
Rolling **mean** of prior values over the trailing 7d (42-bucket, min 40)
window only — no 24h AVG variant exists anywhere in the pipeline.
Applies to: `flap_concentration`, `error_rate_in`, `error_rate_out`,
`discard_rate_in`, `discard_rate_out` — all are already-normalized ratios,
where SUM/max wouldn't make sense and the richer zscore/slope treatment
doesn't apply either.

### Coverage features (one set per `has_X_data` flag, 20 flags)
- `_missing_bins_prior_24h` / `_prior_7d`: count of prior bins in that window
  where `has_X_data` was False. Looser than the SUM lag above — only 1 valid
  bucket required (`min_periods=1`), by design, so a device's very first
  readings still produce a value rather than `NaN`.
- `_bins_observed_lifetime`: cumulative count of ALL prior bins (not
  windowed) where `has_X_data` was True — a running lifetime total.
- `_hours_since_last_real_reading`: hours between the current bucket's
  `time_utc` and the most recent PRIOR bucket where `has_X_data` was True
  (forward-filled per device, then shifted by 1).

11 flags are simple row-presence (did this device have a row at all for
that query): `has_health_data`, `has_cpu_memory_duration_data`, `has_
traffic_volatility_data`, `has_bgp_data`, `has_optical_bias_data`, `has_
optical_temp_data`, `has_fan_state_data`, `has_device_temp_data`, `has_
fan_tray_data`, `has_fru_power_data`, `has_power_supply_data`.

9 flags are derived from a guard COUNT field being `> 0` (row presence
alone can't tell a device that reported real data from one whose row
exists with the guard field at 0): `has_interface_errors_in_data` (from
`interfaces_with_errors_in_data`), `has_interface_discards_in_data` (from
`interfaces_with_discards_in_data`), `has_interface_traffic_in_data` (from
`interfaces_with_traffic_in_data`), `has_interface_errors_out_data` (from
`interfaces_with_errors_out_data`), `has_interface_discards_out_data`
(from `interfaces_with_discards_out_data`), `has_interface_traffic_out_
data` (from `interfaces_with_traffic_out_data`), `has_interface_oper_
data` (from `interfaces_with_data`), `has_optical_power_data` (from
`optics_sensors_with_data`), `has_optical_power_volatility_data` (from
`optic_sensors_with_data`).

### `recently_rebooted_24h` / `_48h`
`uptime_hrs < 24` / `< 48`, evaluated on the **current** row — a
point-in-time flag, not lagged/shifted like everything else. `NA` wherever
`uptime_hrs` is `NA`. Also gets the SUM lag above (how much of the recent
window was spent in a post-reboot state).

### `interface_churn_imbalance` / `interface_churn_total` (+ `_prior_24h` / `_prior_7d`)
`interface_link_down_count{suffix} − interface_link_up_count{suffix}`
(imbalance) and `interface_link_down_count{suffix} + interface_link_up_count{suffix}`
(total), for suffix `""`, `"_prior_24h"`, `"_prior_7d"`. The suffixed
versions combine the already-lagged SUM-lag columns (computed earlier as
part of the 59 Splunk-log-derived columns), not raw values. Kept as a pair
deliberately: imbalance alone can't distinguish "nothing happened" from
"a lot of symmetric churn" (equal up/down counts both give imbalance = 0) —
`interface_churn_total` carries the magnitude that `interface_churn_imbalance`
can't.

### `error_rate_in` / `error_rate_out` / `discard_rate_in` / `discard_rate_out`
`total_interface_errors_in / (ifcsTrafficIn_bps + 1)`, `total_interface_
errors_out / (ifcsTrafficOut_bps + 1)`, and the same pattern with
`total_interface_discards_in/out`. Point-in-time ratio on the current row
(the `+1` avoids divide-by-zero), kept direction-matched (in-errors over
in-traffic, out-errors over out-traffic) rather than combined — in vs. out
can mean different problems (receive-path vs. transmit-path), so mixing
directions in one ratio would blur that distinction. Each gets the
`_prior_7d_avg` lag above.

### Derived ratio/share features (DQL-lite rule)
Ratios the DQL queries deliberately leave out — computed here from
already-existing LEVEL_METRICS, each then classified into Group B-worst,
Group C, or no further treatment on its own merits (not inherited from
the columns it's built from, except where noted). Zero-denominator
convention throughout: `NaN`, not 0 — a 0/0 ratio is undefined, not a
confirmed zero.

- `errors_in_nonzero_share` = `max_interface_errors_in_nonzero_samples / 16`
- `errors_out_nonzero_share` = `max_interface_errors_out_nonzero_samples / 16`
- `discards_in_nonzero_share` = `max_interface_discards_in_nonzero_samples / 16`
- `discards_out_nonzero_share` = `max_interface_discards_out_nonzero_samples / 16`
- `interface_down_share` = `worst_interface_down_samples / 16`

  These five all divide by a fixed 16 (no query exposes a true "expected
  samples this bin" field for 2a-ii or 2b) — a rescale by a constant has
  identical zero-inflation/skew shape to its source, so each inherits its
  source column's existing Group B-worst classification rather than being
  independently reclassified.

- `errors_in_burst_ratio` = `worst_interface_errors_in_max_15m / worst_interface_errors_in`
- `discards_in_burst_ratio` = `worst_interface_discards_in_max_15m / worst_interface_discards_in`
- `discards_out_burst_ratio` = `worst_interface_discards_out_max_15m / worst_interface_discards_out`

  Bounded [0, 1] — an interface's own 15m max can never exceed its own
  bin total, and that domination survives the cross-interface `max()`
  both terms independently go through at the query's device-rollup stage
  (verified 0% violation on real data). `errors_out_burst_ratio` is NOT
  built: its denominator (`total_interface_errors_out`) is nonzero on
  only 1 of 255,220 rows fleet-wide, so the ratio would be defined 0.00%
  of the time. `errors_in_burst_ratio`/`discards_in_burst_ratio` ARE
  built but get NO rolling-window treatment (absent from every
  GROUP_\*_METRICS list) — 83%/91% of devices never see a single defined
  value across their whole history, so a 24h/7d window would almost
  never meet `min_periods`. `discards_out_burst_ratio` is populated
  enough (38.7% defined, median 32 readings/device) for full Group C
  treatment.

- `bps_in_peak_to_avg` = `worst_interface_bps_in_max / worst_interface_bps_in_avg`
- `bps_out_peak_to_avg` = `worst_interface_bps_out_max / worst_interface_bps_out_avg`
- `util_in_peak_to_avg` = `worst_interface_util_in_peak_pct / worst_interface_util_in_avg_pct`
- `util_out_peak_to_avg` = `worst_interface_util_out_peak_pct / worst_interface_util_out_avg_pct`

  Bounded ≥ 1 by the same cross-interface-domination argument, mirrored:
  an interface's own peak can't be less than its own average. These show
  the same %>2x/%>10x surface signature Group A's traffic metrics do
  (~90% of devices >2x their own median, worst ratio ~15.6-15.76x), but
  are classified **Group C, not Group A** — the skew here is a
  mathematical ceiling from the bin's own 16 fifteen-minute slots (worst
  ratios land right at ~16x), not unbounded glitch contamination the way
  Group A's thousands-x outliers are, so it won't distort a mean/std the
  way Group A's median/MAD treatment exists to guard against.

- `cpu_high_share` = `cpu_high_samples / cpu_samples`
- `cpu_very_high_share` = `cpu_very_high_samples / cpu_samples`

  Group B-worst: 99.1%/99.8% zero on real data, modest skew when nonzero
  (worst ratio 6.5x/2.7x) — a zero-inflated proportion, not an additive
  count, so rolling-MAX lag, not SUM.

- `flaps_per_peer` = `device_flap_count / peer_count`

  Distinct from `flap_concentration` (`num_peers_flapped / peer_count`,
  already a raw query_3 field). Group B-worst: 99.5% zero, worst ratio
  6.5x when nonzero.

- `abnormal_interface_count_increase` = `max(Δabnormal_interface_count, 0)`
- `abnormal_interface_count_decrease` = `max(-Δabnormal_interface_count, 0)`

  Bin-to-bin change in `abnormal_interface_count` at the BIN BOUNDARY
  (`interfaces_changed_state` only catches transitions inside a bin).
  98.2% zero, real ±26/-13 excursions on the rest. Split into two
  one-directional Group B-worst columns rather than kept as one signed
  delta — same reasoning as `interface_churn_imbalance`/`_total`: a
  signed value alone can't distinguish "nothing happened" from "a jump
  that nets out," and "got worse" vs. "got better" (plausibly a
  post-maintenance recovery) are different signals.

- `fleet_restart_share` = (devices with `restart_flag == 1` this bin) /
  (devices reporting health data this bin), grouped by `time_utc` instead
  of per-device — the one exception to "every metric here is per-device."
  51.6% of all restarts fleet-wide land in the 04:00 UTC hour alone, a
  recurring maintenance-window signature. Group B-worst, same rolling-MAX
  lag as any other zero-inflated proportion.

- `error_share_of_discards_in` = `worst_interface_errors_in /
  (worst_interface_errors_in + worst_interface_discards_in)`. Bounded
  [0, 1]: 0 = pure discards ("clean" policy drop), 1 = pure errors, NaN
  when neither occurred this bin. 55.5% clean, 4.1% pure-errors, the rest
  a real mixed population — not redundant with the raw discard count.
  OUT direction NOT built: `worst_interface_errors_out` is nonzero on
  effectively 0 rows fleet-wide, so the OUT share would be ~100% zero.
  Raw-only — same reasoning as the burst ratios above: 41.9% of devices
  never see a defined value, median device sees it once ever.

### `restart_flag_false_positive` (Stage 1, not Stage 6)
Point-in-time diagnostic flag, computed in
`build_and_clean_dynatrace_device_data.py` — marks a bin whose
`restart_flag == 1` reading was a source-switch artifact (HA pair /
SNMP-agent restart), not a real reboot: the device's `uptime_hrs` rose by
more than 2h beyond what elapsed time alone explains in the VERY NEXT
bin, which is only possible if the dip itself was wrong. `restart_flag`
is corrected to 0 at that row (not nulled — the jump-back is positive
evidence no restart happened). Confirmed against one real case fleet-
wide once the full 6-month pull landed (0 occurrences in the October
sample alone): `CUSTOM_DEVICE-176CCD9E0B2C1247`, 2026-09-01 — uptime
316.5h → 0.03h (false restart_flag) → 324.5h one bin later, exactly
matching the original pre-dip trajectory. No lag of its own.

### `flap_during_fleet_restart_cluster`
`device_flap_count > 0` AND this bin's `fleet_restart_share` exceeds
mean + 2×std (computed across distinct bins, not per-row). Same
precedent as `restart_co_occurring_flap` (a device's own flap vs. its
own restart), now at the fleet level — closes the "no-ticket maintenance
proxy" gap `haiku_predictability` can't cover when no SNOW ticket
matched. `NA` (not `False`) when `device_flap_count` is unknown — no
bgp data this bin, 29% of rows — same "NA means unknown" discipline
`restart_co_occurring_flap` already follows. No lag of its own, same as
`restart_co_occurring_flap`.

### `_slope_prior_48h` on `error_rate_in/out`, `discard_rate_in/out`,
and `error_share_of_discards_in`
Same closed-form OLS slope formula as the primary `_slope_prior_48h`
definition above, applied to five already-normalized ratios that sit
outside the Group A/B/C system entirely (see `_single_metric_slope()`).
Verified well-behaved despite each base ratio being mostly zero — e.g.
`error_rate_in_slope_prior_48h` stays bounded (max |slope| 0.022 on real
data), not the degenerate blow-up a slope on a genuinely-zero-inflated-
with-explosive-tail metric would produce. `error_rate_out_slope_
prior_48h` is correctly always exactly 0 in the October sample —
`error_rate_out` itself is a perfectly constant 0 there (out-errors are
effectively nonexistent fleet-wide), so a flat input correctly slopes to
flat, not a bug. `error_share_of_discards_in_slope_prior_48h` is kept
diagnostic-only (same status as `error_share_of_discards_in` itself) —
not a claim it's dense enough for fleet-wide model training, kept for
root-cause analysis of a specific device/incident where activity (and
so this metric) is more likely to actually be defined than across the
fleet at large.

### `_burstiness_prior_24h` / `_burstiness_prior_7d` on `error_rate_in/out`,
`discard_rate_in/out`, `bias_current_worst_mA`, `module_temp_worst_C`,
and `device_flap_count`
Scale-free burstiness, `B = (std - mean) / (std + mean)`, over the same
24h/7d windows `_std_prior_24h/_7d` uses (see `_windowed_burstiness()`).
Chosen over the coefficient of variation (`std/mean`) it's an
alternative to: CV happens to stay bounded on this project's real data
too (exactly `sqrt(window_size)` for the single-spike-in-an-otherwise-
zero-window case that dominates these zero-inflated metrics — verified
2.449 = √6 for the 24h/6-bucket window), but only because of that
specific sparsity pattern, not as a general guarantee. `B` is bounded
[-1, 1] for 6 of the 7 metrics by construction (counts, or a count-like
numerator over a non-negative denominator); `module_temp_worst_C` is
non-negative only empirically for this fleet (indoor equipment, observed
min 12.3°C), not a guaranteed invariant. Applied to exactly the 7
metrics named in the original backlog item — not the full Group A/C
treatment list, and not re-derived as a MAD-based statistic (these 7
aren't Group A members and don't need that robustness). `error_rate_
out_burstiness_prior_24h/_7d` is correctly undefined (NaN) on every row
in the October sample — `error_rate_out` is a perfect constant 0 there,
so `std + mean == 0` everywhere, not a bug.

### `any_hardware_abnormal`
`max(skipna=True)` across the 10 real hardware fault flags (excludes
`any_interface_abnormal`) — equivalent to a logical OR across 0/1 flags.
Gets the SUM lag above, alongside the 11 individual flags: `any_interface_
abnormal`, `bias_abnormal_any`, `temp_abnormal_any`, `chassis_temp_
abnormal_any`, `fan_notPresent_any`, `fan_abnormal_any`, `fan_tray_
abnormal`, `fru_power_abnormal_any`, `ps_notPresent_any`, `ps_abnormal_
any`, `optics_abnormal_any`.

### `_stuck_reading` flags (4: `bias_current_avg_mA`, `power_avg_dBm`,
`module_temp_avg_C`, `temp_value`)
Point-in-time diagnostic flag marking which rows had that metric's raw value
nulled by Stage 1's stuck-sensor detection (≥30 consecutive identical,
non-zero readings — 5 days — on the device's own dense grid). Also gets the
SUM lag above (how often this sensor has been stuck recently).

### `_out_of_range` flags (4: `power_worst_dBm`, `tx_power_worst_dBm`,
`rx_power_worst_dBm`, `power_range_dBm`)
Point-in-time diagnostic flag marking an optical-power floor violation
(< -40 dBm, a "no light" artifact). Diagnostic-only — no lag feature.

## Cross-table: every Dynatrace metric × derived feature

| Metric | `_slope_prior_48h` | z-score variant | std/MAD variant | SUM lag | MAX lag | `_prior_7d_avg` | other |
|---|---|---|---|---|---|---|---|
| **Group A** |
| `ifcsTrafficIn_bps` | yes | `_mad_zscore_vs_own_history` | `_mad_prior_24h/_7d` | no | no | no | — |
| `ifcsTrafficOut_bps` | yes | `_mad_zscore_vs_own_history` | `_mad_prior_24h/_7d` | no | no | no | — |
| `traffic_in_min_in_bin` | yes | `_mad_zscore_vs_own_history` | `_mad_prior_24h/_7d` | no | no | no | — |
| `traffic_in_max_in_bin` | yes | `_mad_zscore_vs_own_history` | `_mad_prior_24h/_7d` | no | no | no | — |
| `traffic_out_min_in_bin` | yes | `_mad_zscore_vs_own_history` | `_mad_prior_24h/_7d` | no | no | no | — |
| `traffic_out_max_in_bin` | yes | `_mad_zscore_vs_own_history` | `_mad_prior_24h/_7d` | no | no | no | — |
| `traffic_in_std` | yes | `_mad_zscore_vs_own_history` | `_mad_prior_24h/_7d` | no | no | no | — |
| `traffic_out_std` | yes | `_mad_zscore_vs_own_history` | `_mad_prior_24h/_7d` | no | no | no | — |
| `traffic_in_range` | yes | `_mad_zscore_vs_own_history` | `_mad_prior_24h/_7d` | no | no | no | — |
| `traffic_out_range` | yes | `_mad_zscore_vs_own_history` | `_mad_prior_24h/_7d` | no | no | no | — |
| `worst_interface_bps_in_avg` | yes | `_mad_zscore_vs_own_history` | `_mad_prior_24h/_7d` | no | no | no | — |
| `worst_interface_bps_in_max` | yes | `_mad_zscore_vs_own_history` | `_mad_prior_24h/_7d` | no | no | no | — |
| `worst_interface_bps_out_avg` | yes | `_mad_zscore_vs_own_history` | `_mad_prior_24h/_7d` | no | no | no | — |
| `worst_interface_bps_out_max` | yes | `_mad_zscore_vs_own_history` | `_mad_prior_24h/_7d` | no | no | no | — |
| `worst_interface_util_out_avg_pct` | yes | `_mad_zscore_vs_own_history` | `_mad_prior_24h/_7d` | no | no | no | — |
| `worst_interface_util_out_peak_pct` | yes | `_mad_zscore_vs_own_history` | `_mad_prior_24h/_7d` | no | no | no | — |
| `power_volatility_std` | yes | `_mad_zscore_vs_own_history` | `_mad_prior_24h/_7d` | no | no | no | — |
| `power_volatility_range` | yes | `_mad_zscore_vs_own_history` | `_mad_prior_24h/_7d` | no | no | no | — |
| **Group B — counts** |
| `total_interface_errors_in` | no | no | no | yes | no | no | — |
| `total_interface_errors_out` | no | no | no | yes | no | no | — |
| `total_interface_discards_in` | no | no | no | yes | no | no | — |
| `total_interface_discards_out` | no | no | no | yes | no | no | — |
| `num_interfaces_with_errors_in` | no | no | no | yes | no | no | — |
| `num_interfaces_with_errors_out` | no | no | no | yes | no | no | — |
| `num_interfaces_with_discards_in` | no | no | no | yes | no | no | — |
| `num_interfaces_with_discards_out` | no | no | no | yes | no | no | — |
| `abnormal_interface_count` | no | no | no | yes | no | no | — |
| `snow_ticket_count` | no | no | no | yes | no | no | — |
| `cpu_high_samples` | no | no | no | yes | no | no | — |
| `cpu_very_high_samples` | no | no | no | yes | no | no | — |
| `interfaces_with_invalid_slots_in` | no | no | no | yes | no | no | — |
| `interfaces_with_invalid_slots_out` | no | no | no | yes | no | no | — |
| `interfaces_changed_state` | no | no | no | yes | no | no | — |
| `optics_abnormal_sensors` | no | no | no | yes | no | no | — |
| `rx_dark_sensors` | no | no | no | yes | no | no | — |
| `tx_dark_sensors` | no | no | no | yes | no | no | — |
| `traffic_in_invalid_slots` | no | no | no | yes | no | no | — |
| `traffic_out_invalid_slots` | no | no | no | yes | no | no | — |
| **Group B — worst/spread-of-a-bucket snapshots** |
| `worst_interface_errors_in` | no | no | no | no | yes | no | — |
| `worst_interface_errors_out` | no | no | no | no | yes | no | — |
| `worst_interface_discards_in` | no | no | no | no | yes | no | — |
| `worst_interface_discards_out` | no | no | no | no | yes | no | — |
| `discards_in_min_in_bin` | no | no | no | no | yes | no | — |
| `discards_in_max_in_bin` | no | no | no | no | yes | no | — |
| `discards_out_min_in_bin` | no | no | no | no | yes | no | — |
| `discards_out_max_in_bin` | no | no | no | no | yes | no | — |
| `discards_in_std` | no | no | no | no | yes | no | — |
| `discards_out_std` | no | no | no | no | yes | no | — |
| `worst_interface_errors_in_max_15m` | no | no | no | no | yes | no | — |
| `worst_interface_errors_out_max_15m` | no | no | no | no | yes | no | — |
| `worst_interface_discards_in_max_15m` | no | no | no | no | yes | no | — |
| `worst_interface_discards_out_max_15m` | no | no | no | no | yes | no | — |
| `worst_interface_errors_in_per_gb` | no | no | no | no | yes | no | — |
| `worst_interface_errors_out_per_gb` | no | no | no | no | yes | no | — |
| `worst_interface_discards_in_per_gb` | no | no | no | no | yes | no | — |
| `worst_interface_discards_out_per_gb` | no | no | no | no | yes | no | — |
| `max_interface_errors_in_nonzero_samples` | no | no | no | no | yes | no | — |
| `max_interface_errors_out_nonzero_samples` | no | no | no | no | yes | no | — |
| `max_interface_discards_in_nonzero_samples` | no | no | no | no | yes | no | — |
| `max_interface_discards_out_nonzero_samples` | no | no | no | no | yes | no | — |
| `worst_interface_down_samples` | no | no | no | no | yes | no | — |
| `worst_peer_flap_count` | no | no | no | no | yes | no | — |
| `errors_in_nonzero_share` | no | no | no | no | yes | no | `max_interface_errors_in_nonzero_samples / 16` |
| `errors_out_nonzero_share` | no | no | no | no | yes | no | `max_interface_errors_out_nonzero_samples / 16` |
| `discards_in_nonzero_share` | no | no | no | no | yes | no | `max_interface_discards_in_nonzero_samples / 16` |
| `discards_out_nonzero_share` | no | no | no | no | yes | no | `max_interface_discards_out_nonzero_samples / 16` |
| `interface_down_share` | no | no | no | no | yes | no | `worst_interface_down_samples / 16` |
| `cpu_high_share` | no | no | no | no | yes | no | `cpu_high_samples / cpu_samples` |
| `cpu_very_high_share` | no | no | no | no | yes | no | `cpu_very_high_samples / cpu_samples` |
| `flaps_per_peer` | no | no | no | no | yes | no | `device_flap_count / peer_count` |
| `abnormal_interface_count_increase` | no | no | no | no | yes | no | `max(Δabnormal_interface_count, 0)` |
| `abnormal_interface_count_decrease` | no | no | no | no | yes | no | `max(-Δabnormal_interface_count, 0)` |
| `fleet_restart_share` | no | no | no | no | yes | no | grouped by `time_utc`, not per-device -- see definition above |
| **Group B — redundant** |
| `discards_in_range` | no | no | no | no | no | no | no lag at all -- exactly `discards_in_max_in_bin - discards_in_min_in_bin` |
| `discards_out_range` | no | no | no | no | no | no | no lag at all -- exactly `discards_out_max_in_bin - discards_out_min_in_bin` |
| **Group C** |
| `max_cpu_usage` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | — |
| `avg_cpu_usage` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | — |
| `memory_utilization_avg` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | — |
| `cpu_samples` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | — |
| `memory_samples` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | — |
| `memory_util_max_in_bin` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | — |
| `interfaces_with_errors_in_data` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | also feeds `has_interface_errors_in_data` |
| `interfaces_with_discards_in_data` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | also feeds `has_interface_discards_in_data` |
| `interfaces_with_traffic_in_data` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | also feeds `has_interface_traffic_in_data` |
| `interfaces_with_errors_out_data` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | also feeds `has_interface_errors_out_data` |
| `interfaces_with_discards_out_data` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | also feeds `has_interface_discards_out_data` |
| `interfaces_with_traffic_out_data` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | also feeds `has_interface_traffic_out_data` |
| `worst_interface_util_in_avg_pct` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | — |
| `worst_interface_util_in_peak_pct` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | — |
| `interfaces_with_data` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | also feeds `has_interface_oper_data` |
| `traffic_in_samples` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | — |
| `traffic_out_samples` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | — |
| `discards_in_samples` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | — |
| `discards_out_samples` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | — |
| `peer_count` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | — |
| `peers_with_data` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | — |
| `worst_established_time` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | known accepted imperfection -- unbounded duration, same shape of per-device skew as Group A on a small minority of devices; left unchanged (low feature importance) |
| `power_worst_dBm` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | also has `_out_of_range` flag, see below |
| `power_best_dBm` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | — |
| `power_avg_dBm` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | also has `_stuck_reading` flag, see below |
| `tx_power_worst_dBm` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | also has `_out_of_range` flag, see below |
| `rx_power_worst_dBm` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | also has `_out_of_range` flag, see below |
| `optics_sensors_with_data` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | also feeds `has_optical_power_data` |
| `optic_sensors_with_data` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | also feeds `has_optical_power_volatility_data` |
| `bias_current_worst_mA` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | — |
| `bias_current_min_mA` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | — |
| `bias_current_avg_mA` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | also has `_stuck_reading` flag, see below |
| `module_temp_worst_C` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | — |
| `module_temp_min_C` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | — |
| `module_temp_avg_C` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | also has `_stuck_reading` flag, see below |
| `chassis_temp_worst_C` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | — |
| `chassis_temp_min_C` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | — |
| `chassis_temp_avg_C` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | — |
| `temp_value` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | also has `_stuck_reading` flag, see below |
| `power_range_dBm` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | also has `_out_of_range` flag, see below |
| `bias_current_range_mA` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | — |
| `module_temp_range_C` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | — |
| `chassis_temp_range_C` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | — |
| `discards_out_burst_ratio` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | `worst_interface_discards_out_max_15m / worst_interface_discards_out` |
| `bps_in_peak_to_avg` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | `worst_interface_bps_in_max / worst_interface_bps_in_avg` |
| `bps_out_peak_to_avg` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | `worst_interface_bps_out_max / worst_interface_bps_out_avg` |
| `util_in_peak_to_avg` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | `worst_interface_util_in_peak_pct / worst_interface_util_in_avg_pct` |
| `util_out_peak_to_avg` | yes | `_zscore_vs_own_history` | `_std_prior_24h/_7d` | no | no | no | `worst_interface_util_out_peak_pct / worst_interface_util_out_avg_pct` |
| **Derived ratio features, no rolling-window treatment (too sparse)** |
| `errors_in_burst_ratio` | no | no | no | no | no | no | `worst_interface_errors_in_max_15m / worst_interface_errors_in`; 83% of devices never see a defined value |
| `discards_in_burst_ratio` | no | no | no | no | no | no | `worst_interface_discards_in_max_15m / worst_interface_discards_in`; 91% of devices never see a defined value |
| `error_share_of_discards_in` | no | no | no | no | no | no | `worst_interface_errors_in / (worst_interface_errors_in + worst_interface_discards_in)`; 41.9% of devices never see a defined value |
| **Diagnostic-only (not a claim of fleet-wide density; see definitions above)** |
| `restart_flag_false_positive` | no | no | no | no | no | no | Stage 1 -- point-in-time flag, corrects `restart_flag` in place |
| `flap_during_fleet_restart_cluster` | no | no | no | no | no | no | `device_flap_count > 0` AND `fleet_restart_share` elevated -- no lag |
| `error_rate_in_slope_prior_48h` | n/a | n/a | n/a | no | no | no | bespoke `_single_metric_slope()`, outside the Group A/B/C system |
| `error_rate_out_slope_prior_48h` | n/a | n/a | n/a | no | no | no | always exactly 0 in the October sample -- `error_rate_out` itself is constant there |
| `discard_rate_in_slope_prior_48h` | n/a | n/a | n/a | no | no | no | bespoke `_single_metric_slope()` |
| `discard_rate_out_slope_prior_48h` | n/a | n/a | n/a | no | no | no | bespoke `_single_metric_slope()` |
| `error_share_of_discards_in_slope_prior_48h` | n/a | n/a | n/a | no | no | no | diagnostic-only, same status as `error_share_of_discards_in` |
| `error_rate_in_burstiness_prior_24h/_7d` | n/a | n/a | n/a | no | no | no | bespoke `_windowed_burstiness()`, `B = (std-mean)/(std+mean)` |
| `error_rate_out_burstiness_prior_24h/_7d` | n/a | n/a | n/a | no | no | no | undefined (NaN) on every row in the October sample -- `error_rate_out` is constant 0 |
| `discard_rate_in_burstiness_prior_24h/_7d` | n/a | n/a | n/a | no | no | no | bespoke `_windowed_burstiness()` |
| `discard_rate_out_burstiness_prior_24h/_7d` | n/a | n/a | n/a | no | no | no | bespoke `_windowed_burstiness()` |
| `bias_current_worst_mA_burstiness_prior_24h/_7d` | n/a | n/a | n/a | no | no | no | bespoke `_windowed_burstiness()`; observed range -1.0 to -0.39 (stable, low-volatility reading) |
| `module_temp_worst_C_burstiness_prior_24h/_7d` | n/a | n/a | n/a | no | no | no | bespoke `_windowed_burstiness()`; non-negative only empirically for this fleet, see definition above |
| `device_flap_count_burstiness_prior_24h/_7d` | n/a | n/a | n/a | no | no | no | bespoke `_windowed_burstiness()` |
| **BGP flap-related (own query, not in LEVEL_METRICS/SPREAD_STAT_METRICS)** |
| `device_flap_count` | no | no | no | yes | no | no | — |
| `valid_flap_count` | no | no | no | yes | no | no | restart-confirmed flaps zeroed out of `device_flap_count` |
| `num_peers_flapped` | no | no | no | yes | no | no | — |
| `peer_down_sample_count` | no | no | no | yes | no | no | renamed from `any_peer_down_samples` |
| `flap_concentration` | no | no | no | no | no | yes | — |
| **Hardware abnormal flags (own query)** |
| `any_interface_abnormal` | no | no | no | yes | no | no | — |
| `bias_abnormal_any` | no | no | no | yes | no | no | — |
| `temp_abnormal_any` | no | no | no | yes | no | no | — |
| `chassis_temp_abnormal_any` | no | no | no | yes | no | no | — |
| `fan_notPresent_any` | no | no | no | yes | no | no | — |
| `fan_abnormal_any` | no | no | no | yes | no | no | — |
| `fan_tray_abnormal` | no | no | no | yes | no | no | — |
| `fru_power_abnormal_any` | no | no | no | yes | no | no | — |
| `ps_notPresent_any` | no | no | no | yes | no | no | — |
| `ps_abnormal_any` | no | no | no | yes | no | no | — |
| `optics_abnormal_any` | no | no | no | yes | no | no | — |
| `any_hardware_abnormal` | no | no | no | yes | no | no | OR-rollup of the 10 fault flags (excludes `any_interface_abnormal`) |
| **Coverage flags (20, own treatment)** |
| `has_health_data` | no | no | no | no | no | no | `_missing_bins_prior_24h/_7d`, `_bins_observed_lifetime`, `_hours_since_last_real_reading` |
| `has_cpu_memory_duration_data` | no | no | no | no | no | no | same as above |
| `has_traffic_volatility_data` | no | no | no | no | no | no | same as above |
| `has_bgp_data` | no | no | no | no | no | no | same as above |
| `has_optical_bias_data` | no | no | no | no | no | no | same as above |
| `has_optical_temp_data` | no | no | no | no | no | no | same as above |
| `has_fan_state_data` | no | no | no | no | no | no | same as above |
| `has_device_temp_data` | no | no | no | no | no | no | same as above |
| `has_fan_tray_data` | no | no | no | no | no | no | same as above |
| `has_fru_power_data` | no | no | no | no | no | no | same as above |
| `has_power_supply_data` | no | no | no | no | no | no | same as above |
| `has_interface_errors_in_data` | no | no | no | no | no | no | same as above; guard-derived from `interfaces_with_errors_in_data > 0` |
| `has_interface_discards_in_data` | no | no | no | no | no | no | same as above; guard-derived from `interfaces_with_discards_in_data > 0` |
| `has_interface_traffic_in_data` | no | no | no | no | no | no | same as above; guard-derived from `interfaces_with_traffic_in_data > 0` |
| `has_interface_errors_out_data` | no | no | no | no | no | no | same as above; guard-derived from `interfaces_with_errors_out_data > 0` |
| `has_interface_discards_out_data` | no | no | no | no | no | no | same as above; guard-derived from `interfaces_with_discards_out_data > 0` |
| `has_interface_traffic_out_data` | no | no | no | no | no | no | same as above; guard-derived from `interfaces_with_traffic_out_data > 0` |
| `has_interface_oper_data` | no | no | no | no | no | no | same as above; guard-derived from `interfaces_with_data > 0` |
| `has_optical_power_data` | no | no | no | no | no | no | same as above; guard-derived from `optics_sensors_with_data > 0` |
| `has_optical_power_volatility_data` | no | no | no | no | no | no | same as above; guard-derived from `optic_sensors_with_data > 0` |
| **Reboot / restart** |
| `uptime_hrs` -> `recently_rebooted_24h` | no | no | no | yes | no | no | point-in-time flag + SUM lag |
| `uptime_hrs` -> `recently_rebooted_48h` | no | no | no | yes | no | no | point-in-time flag + SUM lag |
| `restart_flag` | no | no | no | yes | no | no | — |
| **Interface churn (built from the 59 Splunk log columns' down/up counts)** |
| `interface_churn_imbalance` | no | no | no | n/a (derived at `""`/`_prior_24h`/`_prior_7d` from already-lagged down/up) | no | no | down - up |
| `interface_churn_total` | no | no | no | n/a (derived at `""`/`_prior_24h`/`_prior_7d` from already-lagged down/up) | no | no | down + up |
| **Error/discard rate (derived ratios, direction-matched)** |
| `error_rate_in` | no | no | no | no | no | yes | `total_interface_errors_in / (ifcsTrafficIn_bps + 1)` |
| `error_rate_out` | no | no | no | no | no | yes | `total_interface_errors_out / (ifcsTrafficOut_bps + 1)` |
| `discard_rate_in` | no | no | no | no | no | yes | `total_interface_discards_in / (ifcsTrafficIn_bps + 1)` |
| `discard_rate_out` | no | no | no | no | no | yes | `total_interface_discards_out / (ifcsTrafficOut_bps + 1)` |
| **Data-quality diagnostic flags** |
| `bias_current_avg_mA_stuck_reading` | no | no | no | yes | no | no | point-in-time flag + SUM lag |
| `power_avg_dBm_stuck_reading` | no | no | no | yes | no | no | point-in-time flag + SUM lag |
| `module_temp_avg_C_stuck_reading` | no | no | no | yes | no | no | point-in-time flag + SUM lag |
| `temp_value_stuck_reading` | no | no | no | yes | no | no | point-in-time flag + SUM lag |
| `power_worst_dBm_out_of_range` | no | no | no | no | no | no | point-in-time flag, diagnostic-only |
| `tx_power_worst_dBm_out_of_range` | no | no | no | no | no | no | point-in-time flag, diagnostic-only |
| `rx_power_worst_dBm_out_of_range` | no | no | no | no | no | no | point-in-time flag, diagnostic-only |
| `power_range_dBm_out_of_range` | no | no | no | no | no | no | point-in-time flag, diagnostic-only |
| **Static metadata (no derived feature)** |
| `interface_count` | no | no | no | no | no | no | constant per device -- no derived feature needed |
| **Non-Dynatrace (Splunk-derived, for completeness)** |
| 59 Splunk log-derived base columns | no | no | no | yes | no | no | — |
