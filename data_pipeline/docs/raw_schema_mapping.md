# Raw schema mapping: old (dql_15query_parquet_*) vs new (dql_16query_parquet_*)

Reference for migrating the pipeline to the 2026-11-24 Dynatrace re-pull
(verified directly against `dql_16query_parquet_2026-10-01_2026-11-01/`,
not from the query files' comments alone). Status legend: **unchanged**
(same name, same meaning), **rescaled** (same name, corrected unit —
Dynatrace-side fix, nothing for us to change), **renamed/split** (same
idea, different column(s)), **new** (no old equivalent), **gone** (old
column no longer exists), **dead code** (old Python logic now a no-op
against the new data).

## Decisions needed before Stage 1 can be written -- ALL RESOLVED, Stage 1
already rewritten and verified against the Oct sample (see `build_and_
clean_dynatrace_device_data.py`'s module docstring for the implemented
version of each). Kept below as the historical record of what was decided
and why.

1. **Can old (June-Sept, `dql_15query_parquet_*`) and new (Oct+,
   `dql_16query_parquet_*`) data be concatenated into one history, or does
   the new pull start a fresh table?** Several columns keep the same name
   but change MEANING, not just scale — most importantly `device_flap_count`
   (flap threshold 300s -> 90s, and the established-check bug fix, per the
   Pre-Pull To-Do). Blending old and new under one column name would mix
   two different definitions of "a flap" in the same training column.
2. **`interfaces_with_data` (query_2b) is a count (mean 4.8, max 62 in Oct
   data), not a boolean**, unlike every other coverage signal we currently
   derive. Decide: derive a boolean `has_interface_oper_data` (count > 0)
   for the existing per-table coverage machinery, AND keep the raw count as
   its own feature (needs its own Group A/B/C-style classification) -- or
   something else.
3. **`OPTICAL_POWER_DBM_FLOOR` floor-check logic in Stage 1 is now dead
   code against the new data** -- verified `power_worst_dBm` ranges -29.97
   to -2.19 in the Oct pull, no more -300 dBm artifacts (Dynatrace now
   excludes dark ports server-side via `rx_dark_sensors`/`tx_dark_sensors`
   instead). Decide: remove the floor-check, or keep it as a defensive
   check that should just never fire.
4. **query_1b is an entirely new query**, not in `QUERY_TABLES` at all --
   needs its own entry/has_X_data flag.
5. Folder glob in `_load_single_query_files()` is hardcoded to
   `dql_15query_*` -- needs to become `dql_16query_parquet_*` (or match
   both, depending on decision #1).

## query_1_device_health -- unchanged

| Old | New | Status |
|---|---|---|
| `max_cpu_usage` | same | unchanged |
| `avg_cpu_usage` | same | unchanged |
| `memory_utilization_avg` | same | unchanged |
| `uptime_hrs` | same | unchanged |
| `restart_flag` | same | unchanged |

**RE-VERIFIED** on the new Oct pull specifically, not just assumed from
"unchanged" (a column name staying the same doesn't guarantee the DATA
behind it still fits its old classification -- see `power_volatility_*`
above for a case where it didn't). `max_cpu_usage`/`avg_cpu_usage`/
`memory_utilization_avg` per-device skew: 0.0-0.2% of devices >2x, 0%
>10x, worst ratio 2.7. **Confirms Group C holds**, no change.

## query_1b_cpu_memory_duration -- entirely new query

| New column | Notes |
|---|---|
| `cpu_samples` | count, 0-16 per bin (15m slots) |
| `memory_samples` | count, 0-16 per bin |
| `cpu_high_samples` | count of 15m slots with CPU > 40% (threshold per Pre-Pull To-Do, flagged there for re-check against the 4-month distribution) |
| `cpu_very_high_samples` | count of 15m slots with CPU > 50% |
| `memory_util_max_in_bin` | level, min 11.78 / max 83.91 / median 24.87 in Oct data |

**DECIDED** (checked distribution shape, source query comments, and
per-device skew before classifying):

- `cpu_samples`, `memory_samples`, `memory_util_max_in_bin` -> **Group C**.
  All three clean per-device (0% of devices >2x mean/median ratio, worst
  1.00-1.04) -- no evidence of Group A's outlier problem. Same shape as
  `traffic_in_samples`/`discards_samples` (already Group C) and `max_cpu_
  usage`/`memory_utilization_avg` (already Group C) respectively.
- `cpu_high_samples`, `cpu_very_high_samples` -> **Group B counts** (SUM
  lag). 99.1%/99.8% zero. Confirmed mechanically, not just statistically --
  the query's own comment says the 40%/50% thresholds were calibrated so
  only "the top few %"/"the 3 hottest" devices would ever fire; verified
  on real data: cpu_high_samples fires on 42 of 1,400 devices ever (3.0%),
  cpu_very_high_samples on exactly 3 (0.2%) -- matches the comment's claim
  precisely.

## query_2a_ii_in / query_2a_ii_out -- replaces query_2a (combined in+out, now retired)

The old pipeline's `_load_query_2a()` already merged two files
(`query_2a_i_traffic` + `query_2a_ii_errors_discards`) into one logical
table; both of those are now gone, replaced by two NEW direction-split
files with a different field set (adds per-interface traffic/utilization,
which the old 2a-i/2a-ii split didn't have at all).

| Old (combined in+out) | New IN | New OUT | Status |
|---|---|---|---|
| (derived from has_interface_data presence) | `interfaces_with_errors_in_data` | `interfaces_with_errors_out_data` | new (per-direction coverage count, not boolean) |
| — | `interfaces_with_discards_in_data` | `interfaces_with_discards_out_data` | new |
| — | `interfaces_with_traffic_in_data` | `interfaces_with_traffic_out_data` | new |
| — | `interfaces_with_invalid_slots_in` | `interfaces_with_invalid_slots_out` | new -- counter-garbage guard, don't zero-fill |
| `worst_interface_errors` | `worst_interface_errors_in` | `worst_interface_errors_out` | renamed/split (was Group B worst) |
| `num_interfaces_with_errors` | `num_interfaces_with_errors_in` | `num_interfaces_with_errors_out` | renamed/split (was Group B count) |
| `total_interface_errors` | `total_interface_errors_in` | `total_interface_errors_out` | renamed/split (was Group B count) |
| — | `worst_interface_errors_in_max_15m` | `worst_interface_errors_out_max_15m` | new -- within-bin burst peak |
| — | `max_interface_errors_in_nonzero_samples` | `max_interface_errors_out_nonzero_samples` | new -- 0-16 count |
| — | `worst_interface_errors_in_per_gb` | `worst_interface_errors_out_per_gb` | new -- rate, null below 0.1GB floor |
| `worst_interface_discards` | `worst_interface_discards_in` | `worst_interface_discards_out` | renamed/split (was Group B worst) |
| `num_interfaces_with_discards` | `num_interfaces_with_discards_in` | `num_interfaces_with_discards_out` | renamed/split (was Group B count) |
| `total_interface_discards` | `total_interface_discards_in` | `total_interface_discards_out` | renamed/split (was Group B count) |
| — | `worst_interface_discards_in_max_15m` | `worst_interface_discards_out_max_15m` | new |
| — | `max_interface_discards_in_nonzero_samples` | `max_interface_discards_out_nonzero_samples` | new |
| — | `worst_interface_discards_in_per_gb` | `worst_interface_discards_out_per_gb` | new |
| — | `worst_interface_bps_in_avg` | `worst_interface_bps_out_avg` | new -- per-interface (not device-level) traffic |
| — | `worst_interface_bps_in_max` | `worst_interface_bps_out_max` | new |
| — | `worst_interface_util_in_avg_pct` | `worst_interface_util_out_avg_pct` | new |
| — | `worst_interface_util_in_peak_pct` | `worst_interface_util_out_peak_pct` | new |

**DECIDED** (checked distribution shape AND per-device skew on the Oct
sample before classifying every field, per direction -- 20 fields x2
directions = 40 total, all accounted for):

- **Group B counts (SUM lag):** `total_interface_errors_*`, `num_
  interfaces_with_errors_*`, `total_interface_discards_*`, `num_
  interfaces_with_discards_*`, `interfaces_with_invalid_slots_*` (99.92%/
  99.95% zero -- same shape as the other counts, gets the same SUM lag,
  no separate boolean+lag split needed since it's already a count, unlike
  the old `_stuck_reading` boolean). `total_interface_errors_out`/`num_
  interfaces_with_errors_out` are nonzero on only 1 of 255,220 rows
  (0.00039%, 1 device) -- checked this isn't a dead/broken metric before
  accepting it: `total_interface_discards_out` is nonzero 38.71% of the
  time for comparison, confirming "errors" and "discards" are genuinely
  different-frequency phenomena, not a shared bug. Still a real count,
  still fits SUM lag regardless of how extreme the rarity is.
- **Group B worst (rolling-MAX lag):** `worst_interface_errors_*`,
  `worst_interface_errors_*_max_15m`, `worst_interface_errors_*_per_gb`,
  `max_interface_errors_*_nonzero_samples`, and the same 4 for discards,
  plus `discards_in/out_min_in_bin`/`discards_in/out_max_in_bin` (checked
  directly, not inherited from the old `discards_min/max_in_bin`
  classification by name alone: 93.2-94.0% zero, confirms the same shape
  carries through the in/out split). All zero-inflated (93-100%), same
  "worst/peak snapshot within a bucket"
  shape as the old worst_interface_errors/discards.
- **Group A:** `worst_interface_bps_*_avg`, `worst_interface_bps_*_max`.
  Per-device skew is WORSE than the original Group A audit found, BOTH
  directions checked separately: IN 19.4%/9.6% of devices >2x, 1.1%/1.7%
  >10x (worst 2755x/3972x); OUT 18.3%/12.6% >2x, 1.2%/1.7% >10x (worst
  1090.7x/1388.5x). Same median/MAD + weekday-split treatment.
- **`worst_interface_util_in_avg_pct`/`worst_interface_util_in_peak_pct`
  only -> Group C.** Bounded percentage, well-behaved on real data (0%
  zero-inflation, 0% of devices >2x per-device skew). KNOWN IMPERFECTION,
  documented not silently dropped: exceeds 100% on 75 of 248,860 rows
  (0.03%, 14 devices), mostly modest overshoot (75th percentile 122%)
  with one 307.6% outlier.
- **`worst_interface_util_OUT_avg_pct`/`worst_interface_util_OUT_peak_pct`
  -> Group A, NOT Group C.** Caught by checking the OUT direction
  separately instead of assuming it mirrors IN -- the two directions do
  NOT behave the same way for utilization, unlike bps above. OUT shows
  severe per-device skew: 12.7%/11.4% of devices >2x, 1.5%/1.9% >10x,
  worst ratios 6351x/8694x -- an order of magnitude worse than even
  Group A's bps fields. The >100% overshoot is also worse on this side:
  15 of 248,710 rows (still rare, 0.006%), but with thousands-x per-device
  ratios rather than bps's hundreds-x. Same likely cause (a stale/wrong
  `if.speed` on a handful of interfaces), but severe enough on OUT
  specifically to need the median/MAD + weekday-split treatment, not
  mean/std. This was checked explicitly because assuming IN/OUT symmetry
  from the query's structural symmetry (confirmed via diff earlier) is
  NOT the same as the two fields having the same DATA shape -- they don't.
- **has_X_data booleans** (already decided): `interfaces_with_{errors,
  discards,traffic}_*_data` -> one boolean each, derived the same way as
  query_2b's `has_interface_oper_data`.
- **ALSO Group C in their own right** (gap closed during the "more checks"
  pass -- these were only being used to derive their boolean, but the
  precedent set by `cpu_samples`/`memory_samples`/`peer_count`/`peers_
  with_data` (all coverage-count-shaped, all already Group C) says a
  coverage count should ALSO get the full Group C treatment, not just
  feed a boolean and stop. Verified per-device skew on all 6:
  `interfaces_with_errors_in_data`, `interfaces_with_discards_in_data`,
  `interfaces_with_traffic_in_data`, and the 3 `_out` equivalents -- all
  perfectly clean (0% at every threshold, worst ratio 1.5). **Add to
  Group C** alongside their boolean derivation, not instead of it.

## query_2b_interface_oper_status

| Old | New | Status |
|---|---|---|
| (has_interface_oper_data, device-level boolean) | `interfaces_with_data` | changed shape: now a per-device COUNT (mean 4.8, max 62), not boolean |
| `any_interface_abnormal` | same | unchanged |
| `abnormal_interface_count` | same | unchanged |
| — | `worst_interface_down_samples` | new -- 0-16, worst single interface's down-duration in the bin |
| — | `interfaces_changed_state` | new -- count of state transitions inside the bin (link down/up mid-bin only; bin-to-bin change is a Python §2 item, not in this query) |

**DECIDED** (confirmed mechanically against the query source, not just
distribution shape): `worst_interface_down_samples_raw = max(interface_
down_samples)` -> MAX across interfaces -> **Group B worst** (rolling-MAX
lag), same shape as `worst_interface_errors_*`. `interfaces_changed_
state_raw = sum(interface_changed_state)` -> SUM across interfaces ->
**Group B counts** (SUM lag). Both heavily zero-inflated on real data
(89.5%/99.5%), consistent with the mechanics.

**ALSO Group C**: `interfaces_with_data` itself, same gap/fix as the
2a-ii guard fields above -- verified clean per-device (0% at every
threshold, worst ratio 1.5). Add to Group C alongside deriving `has_
interface_oper_data` from it.

## query_2c_traffic_discards_volatility

| Old | New | Status |
|---|---|---|
| `ifcsTrafficIn_bps` / `traffic_in_std` / `traffic_in_min_in_bin` / `traffic_in_max_in_bin` / `traffic_in_range` | same | unchanged (Group A, carries over as-is) |
| `ifcsTrafficOut_bps` / `traffic_out_std` / `traffic_out_min_in_bin` / `traffic_out_max_in_bin` / `traffic_out_range` | same | unchanged (Group A, carries over as-is) |
| `traffic_in_samples` / `traffic_out_samples` | same | unchanged |
| `discards_samples` | `discards_in_samples`, `discards_out_samples` | renamed/split |
| `discards_std` | `discards_in_std`, `discards_out_std` | renamed/split (was Group B worst/spread) |
| `discards_min_in_bin` | `discards_in_min_in_bin`, `discards_out_min_in_bin` | renamed/split (was Group B worst) |
| `discards_max_in_bin` | `discards_in_max_in_bin`, `discards_out_max_in_bin` | renamed/split (was Group B worst) |
| `discards_range` | `discards_in_range`, `discards_out_range` | renamed/split (was Group B redundant/no-lag -- still exactly max-min per direction, check again once pulled) |
| — | `traffic_in_invalid_slots`, `traffic_out_invalid_slots` | new -- counter-garbage guard, don't zero-fill |

**DECIDED**: verified the split fields inherit the old classification
exactly, not just by assumption. `discards_in_std`/`discards_out_std`:
still zero-inflated (94.3%/61.0% zero, both median 0) -> **Group B worst**
(MAX lag), same as `discards_in/out_min_in_bin`/`discards_in/out_max_in_
bin`. `discards_in_samples`/`discards_out_samples`: still coverage-shaped
(median 16, ~0% zero) -> **Group C**, same as before. `discards_in_range`/
`discards_out_range`: still EXACTLY redundant with their min/max pair
(0.0 max diff, both directions) -> **no lag needed**, same as before.
`traffic_in/out_invalid_slots`: CORRECTED -- this doc originally said
"pass-through, no lag", contradicting the query_2a_ii decision above
(`interfaces_with_invalid_slots_*` -> Group B counts, SUM lag). There's no
principled reason to treat this guard-count differently; verified same
shape on real data (99.92%/99.95% zero, matching `interfaces_with_invalid_
slots_*` exactly) -> **Group B counts** (SUM lag), consistent with the
2a-ii decision, not the other way around.

## query_3_bgp_flap_target

| Old | New | Status |
|---|---|---|
| `peer_count` | same | unchanged |
| `peers_with_data` | same | unchanged |
| `device_flap_count` | same name | **semantics changed** -- 90s threshold (was 300s), established-check bug fixed. Same column name, different definition. See Decision #1. |
| `worst_established_time` | same | unchanged |
| `any_peer_down_samples` (renamed to `peer_down_sample_count` in our Stage 6) | same name upstream | semantics note: Downstream To-Do #68 says a quick down/up inside one 15m slot counts 1, an outage spanning slots counts 2 -- re-verify our SUM-lag treatment still makes sense under this definition |
| `num_peers_flapped` | same | unchanged |
| `flap_concentration` | same | unchanged |
| — | `worst_peer_flap_count` | new -- the single worst peer's flap count in the bin (same "worst snapshot" shape as Group B's worst_interface_* columns) |

**DECIDED**: `worst_peer_flap_count_raw = max(peer_flap_count)` across
peers -- confirmed mechanically. 99.5% zero on real data -> **Group B
worst** (rolling-MAX lag), same family as `worst_interface_errors_*`.

**Re-checked** `any_peer_down_samples`/`peer_down_sample_count`: the
counting semantics changed upstream (a quick down/up in one 15m slot now
counts 1, an outage spanning slots counts 2 -- was a plain sum of down
samples before), but the SHAPE is unchanged -- still 99.89% zero on real
Oct data. SUM lag (already applied in Stage 6's `add_persistence_lags()`)
still fits; no treatment change needed, just confirming the counting
change doesn't break the classification.

Note: `valid_flap_count` is NOT a raw query column -- it's computed in our
own Stage 1 from `device_flap_count` + `restart_flag`/`restart_co_occurring_
flap`. Still buildable the same way once the 90s-threshold `device_flap_
count` lands, but its MEANING inherits whatever `device_flap_count`'s new
definition is.

## query_4a_i_optical_power

| Old | New | Status |
|---|---|---|
| `power_worst_dBm` | same | **unit was already correct here** (10x fix was for a different pull version); but the -300dBm floor-bug ARTIFACT is gone -- Stage 1's `OPTICAL_POWER_DBM_FLOOR` check is now dead code, see Decision #3 |
| `power_best_dBm` / `power_avg_dBm` / `tx_power_worst_dBm` / `rx_power_worst_dBm` / `power_range_dBm` | same | unchanged names; same floor-artifact resolution as above |
| — | `optics_abnormal_any` | new -- rare (102 of ~208k rows in Oct), sensor-status flag ("sensor working", not a power alarm) |
| — | `optics_abnormal_sensors` | new -- count |
| — | `optics_sensors_with_data` | new -- coverage count (per-device, not boolean) |
| — | `rx_dark_sensors`, `tx_dark_sensors` | new -- count of dark (<=-30dBm) ports, excluded from worst/best/avg upstream |

**DECIDED** (confirmed mechanically against the query source):
- `optics_abnormal_any = max(optics_abnormal)` across sensors -- a
  device-level 0/1 flag, the SAME role as `any_interface_abnormal`/`bias_
  abnormal_any`/`temp_abnormal_any`, already in `ABNORMAL_FLAG_COLS` (SUM
  lag via `add_hardware_abnormal_lags()`). Not a Group A/B/C metric --
  **joins `ABNORMAL_FLAG_COLS`**.
- `optics_abnormal_sensors = sum(optics_abnormal)`, `rx_dark_sensors =
  sum(rx_dark)`, `tx_dark_sensors = sum(tx_dark)` -- all SUMs across
  sensors, all zero-inflated (99.95%/93.0%/93.5% zero) -> **Group B
  counts** (SUM lag).
- `optics_sensors_with_data` -- same row-can-exist-with-zero-guard
  situation as `interfaces_with_data` (query_2b): 0.08% zero, so rare but
  real. FIXED IN STAGE 1 (not just a Stage 6 classification item): moved
  `query_4a_i_optical_power` from `SIMPLE_QUERY_TABLES` to
  `GUARD_FIELD_QUERY_TABLES`, deriving `has_optical_power_data` from
  `optics_sensors_with_data > 0`. Verified: 0 rows violate the new guard
  logic; Stages 1/4/5 all rerun clean, same row counts throughout
  (256,830 at every stage). ALSO Group C in its own right (same gap/fix
  as query_2b/2a-ii's guard fields) -- verified clean per-device (0% at
  every threshold, worst ratio 1.1).

## query_4a_ii_vol_optical_power_volatility

| Old | New | Status |
|---|---|---|
| `power_volatility_std` / `power_volatility_range` | same name | **RECLASSIFIED to Group A** (see below) -- was Group C before this re-pull review |
| — | `optic_sensors_with_data` | new -- coverage count. NOTE: spelled "optic" (singular) here vs. "optics_sensors_with_data" (plural) in 4a-i -- inconsistent upstream naming, not ours to fix, just don't typo it when referencing both. |

**DECIDED**: same situation and same fix as 4a-i -- moved to
`GUARD_FIELD_QUERY_TABLES`, `has_optical_power_volatility_data` now
derived from `optic_sensors_with_data > 0`. ALSO Group C in its own
right, same as 4a-i's `optics_sensors_with_data` -- verified clean
per-device (0% at every threshold, worst ratio 1.1).

**RECLASSIFIED**: `power_volatility_std`/`power_volatility_range` ->
**Group A** (not Group C where they sat before this review). Per-device
skew on real Oct data: 12.3%/13.7% of devices >2x mean/median ratio,
0.4%/0.3% >10x, worst ratios 25.6x/34.6x. Not as severe as the bps fields
(thousands-x), but clearly not clean like every other rescaled hardware
metric checked in the same pass (bias current, module/chassis temp,
power_dBm all came back 0% at every threshold). User's explicit call,
given the borderline severity: treat the same as the bps fields rather
than accept as a Group C imperfection.

## query_4b_optical_bias_current -- unchanged names, rescaled values

| Old | New | Status |
|---|---|---|
| `bias_current_worst_mA` / `bias_current_min_mA` / `bias_current_avg_mA` | same | **rescaled**: now correct mA (was up to 1000x too small on ~25% of devices per Pre-Pull To-Do). Verified Oct data: median 5.48 mA, max 66 mA -- matches the Pre-Pull To-Do's claimed verification exactly. |
| `bias_abnormal_any` / `bias_current_range_mA` | same | unchanged |

**RE-VERIFIED per-device** (not assumed clean just because the OLD
per-device check predates the rescale, and a scale bug could have been
MASKING a skew problem the correct scale reveals): `bias_current_worst_
mA`/`min_mA`/`avg_mA`/`range_mA` all 0% at >2x and >10x, worst ratio 5.8.
**Confirms Group C holds post-rescale.**

## query_4c_optical_module_temp -- unchanged names, rescaled values

| Old | New | Status |
|---|---|---|
| `module_temp_worst_C` / `module_temp_min_C` / `module_temp_avg_C` | same | **rescaled**: verified Oct data median 28.68°C, matches Pre-Pull To-Do's claimed 28.7°C |
| `chassis_temp_worst_C` / `chassis_temp_min_C` / `chassis_temp_avg_C` | same | **rescaled**: verified Oct data worst median 42.88°C, matches claimed ~42.5°C |
| `temp_abnormal_any` / `chassis_temp_abnormal_any` / `module_temp_range_C` / `chassis_temp_range_C` | same | unchanged |

**RE-VERIFIED per-device**, same reasoning as 4b: all of `module_temp_*`/
`chassis_temp_*` (worst/min/avg/range) 0% at >2x and >10x, worst ratio
2.2. **Confirms Group C holds post-rescale.** Also re-verified `power_
worst_dBm`/`power_best_dBm`/`power_avg_dBm`/`tx_power_worst_dBm`/`rx_
power_worst_dBm`/`power_range_dBm` (query_4a_i) the same way: all 0% at
>2x and >10x, worst ratio 1.4 -- the -300dBm artifact removal didn't
leave behind a hidden skew problem either.

## query_5a_i / 5a_ii / 5a_iii / 5b / 5c -- unchanged

| Query | Columns | Status |
|---|---|---|
| 5a_i fan state | `fan_notPresent_any`, `fan_abnormal_any` | unchanged |
| 5a_ii temperature | `temp_value` | unchanged |
| 5a_iii fan tray | `fan_tray_abnormal` | unchanged |
| 5b fru power | `fru_power_abnormal_any` | unchanged |
| 5c power supply | `ps_notPresent_any`, `ps_abnormal_any` | unchanged |

**RE-VERIFIED**: all 10 `ABNORMAL_FLAG_COLS` members (`any_interface_
abnormal`, `bias_abnormal_any`, `temp_abnormal_any`, `chassis_temp_
abnormal_any`, `fan_notPresent_any`, `fan_abnormal_any`, `fan_tray_
abnormal`, `fru_power_abnormal_any`, `ps_notPresent_any`, `ps_abnormal_
any`) still correctly 0/1-bounded on the new pull. 4 of them (`fan_
notPresent_any`, `fan_abnormal_any`, `fan_tray_abnormal`, `ps_abnormal_
any`) never fired at all in October (`max=0`) -- not treated as a dead-
metric concern: these already had very sparse device coverage in the
original pipeline (fan_state covered only 33 devices, fan_tray 314
fleet-wide), so one quiet month across a small covered population is
plausible. Worth re-checking once more months of data arrive, not a fix
needed now.

**OPEN, not re-tuned (per the Downstream To-Do's own "re-check
thresholds" item, not a correctness bug)**: `CHRONIC_FLAP_THRESHOLD = 16`
never fires on the Oct sample -- observed max `device_flap_count` is 13
for the whole month. Plausible consequence of the upstream flap-counting
methodology change (the established-check bug fix removes most of the
old over-counting that used to let one outage repeat across every slot
it spanned), not necessarily a problem -- flagged for re-tuning once more
months of new-format data exist to judge against, same as the Downstream
To-Do already anticipates.

## query_6_device_reference -- not in this pull (static, pulled separately)

Not present in `dql_16query_parquet_2026-10-01_2026-11-01/` -- confirmed,
it's a one-time static device-metadata pull, not part of the time-chunked
series. Per the Pre-Pull To-Do, the only change is `devDescription` (SNMP
sysDescr, for firmware/OS version parsing) -- need the actual file to
confirm column names before touching `METADATA_COLS`/`load_metadata()`.

## MASTER CHECKLIST -- every decision from this migration, by target
Python list in `build_secondary_features.py`. This section is the
implementation source of truth; everything above is the evidence trail
that produced it. Every column below was checked on real Oct data (zero-
inflation %, mean/median ratio, and/or per-device skew), not inferred
from its name or from the old schema's classification of a similarly-
named field -- see the relevant section above for the specific numbers.

### Add to `GROUP_A_METRICS`
`worst_interface_bps_in_avg`, `worst_interface_bps_in_max`,
`worst_interface_bps_out_avg`, `worst_interface_bps_out_max`,
`worst_interface_util_out_avg_pct`, `worst_interface_util_out_peak_pct`,
`power_volatility_std`, `power_volatility_range`.
(The last two are a **reclassification** -- they were Group C before this
review; see query_4a_ii section above for why.)

### Add to `GROUP_C_METRICS`
`cpu_samples`, `memory_samples`, `memory_util_max_in_bin`,
`worst_interface_util_in_avg_pct`, `worst_interface_util_in_peak_pct`,
`discards_in_samples`, `discards_out_samples`, `interfaces_with_data`,
`interfaces_with_errors_in_data`, `interfaces_with_discards_in_data`,
`interfaces_with_traffic_in_data`, `interfaces_with_errors_out_data`,
`interfaces_with_discards_out_data`, `interfaces_with_traffic_out_data`,
`optics_sensors_with_data`, `optic_sensors_with_data`.
(The last 9 serve double duty -- they ALSO feed a `has_X_data` boolean
via `GUARD_FIELD_QUERY_TABLES` in Stage 1. Both uses are correct
simultaneously; one doesn't replace the other.)

### Add to `GROUP_B_COUNT_METRICS` (SUM lag)
`cpu_high_samples`, `cpu_very_high_samples`, `total_interface_errors_in`,
`total_interface_errors_out`, `num_interfaces_with_errors_in`,
`num_interfaces_with_errors_out`, `total_interface_discards_in`,
`total_interface_discards_out`, `num_interfaces_with_discards_in`,
`num_interfaces_with_discards_out`, `interfaces_with_invalid_slots_in`,
`interfaces_with_invalid_slots_out`, `interfaces_changed_state`,
`optics_abnormal_sensors`, `rx_dark_sensors`, `tx_dark_sensors`,
`traffic_in_invalid_slots`, `traffic_out_invalid_slots`.

### Add to `GROUP_B_WORST_METRICS` (rolling-MAX lag, `_max_prior_24h/_7d`)
`worst_interface_errors_in`, `worst_interface_errors_out`,
`worst_interface_discards_in`, `worst_interface_discards_out`,
`worst_interface_errors_in_max_15m`, `worst_interface_errors_out_max_15m`,
`worst_interface_discards_in_max_15m`, `worst_interface_discards_out_
max_15m`, `worst_interface_errors_in_per_gb`, `worst_interface_errors_
out_per_gb`, `worst_interface_discards_in_per_gb`, `worst_interface_
discards_out_per_gb`, `max_interface_errors_in_nonzero_samples`, `max_
interface_errors_out_nonzero_samples`, `max_interface_discards_in_
nonzero_samples`, `max_interface_discards_out_nonzero_samples`,
`worst_interface_down_samples`, `worst_peer_flap_count`, `discards_in_
min_in_bin`, `discards_in_max_in_bin`, `discards_out_min_in_bin`,
`discards_out_max_in_bin`.

### Add to `ABNORMAL_FLAG_COLS` (SUM lag via `add_hardware_abnormal_lags()`)
`optics_abnormal_any`.

### No lag, no treatment at all (explicitly, not an oversight)
`discards_in_range`, `discards_out_range` -- exactly `max_in_bin -
min_in_bin`, both directions, 0.0 diff verified.

### Stage 1 (`build_and_clean_dynatrace_device_data.py`) -- already
implemented and verified against the Oct sample
- `SIMPLE_QUERY_TABLES` new entry: `query_1b_cpu_memory_duration` ->
  `has_cpu_memory_duration_data`.
- `GUARD_FIELD_QUERY_TABLES` new entries: `query_2a_ii_in_errors_discards_
  traffic` (3 flags), `query_2a_ii_out_errors_discards_traffic` (3 flags),
  `query_2b_interface_oper_status` (1 flag), `query_4a_i_optical_power`
  (1 flag), `query_4a_ii_vol_optical_power_volatility` (1 flag) -- 9 total,
  all verified with 0 mismatches against their guard column.
- Removed: `OPTICAL_POWER_DBM_FLOOR`/`OPTICAL_POWER_WORST_COLS` and the
  `_out_of_range` computation (confirmed dead code against the new data).
- Removed: `_load_query_2a()` (both 2a-ii queries are now single-file
  loads, no two-file merge needed).
- Folder glob now `dql_16query_parquet_*` only -- the old `dql_15query_
  parquet_*` folders are no longer read by this script.

### Unchanged from the pre-repull schema, RE-VERIFIED on the new Oct pull
specifically (not assumed from the old classification)
- Group C: `max_cpu_usage`, `avg_cpu_usage`, `memory_utilization_avg`,
  `bias_current_worst_mA`/`min_mA`/`avg_mA`/`range_mA`, `module_temp_
  worst_C`/`min_C`/`avg_C`/`range_C`, `chassis_temp_worst_C`/`min_C`/
  `avg_C`/`range_C`, `power_worst_dBm`/`best_dBm`/`avg_dBm`, `tx_power_
  worst_dBm`, `rx_power_worst_dBm`, `power_range_dBm`, `discards_in_
  samples`, `discards_out_samples`.
- Group A: `ifcsTrafficIn_bps`, `ifcsTrafficOut_bps`, `traffic_in_std`,
  `traffic_out_std`, `traffic_in/out_min_in_bin`, `traffic_in/out_max_in_
  bin`, `traffic_in/out_range`.
- Group B worst: `discards_in_std`, `discards_out_std` (the two split
  halves of the old undifferentiated `discards_std`).
- `ABNORMAL_FLAG_COLS` (the original 10) -- still correctly boolean-
  shaped; 4 never fired in October (sparse coverage, not a bug).

### Open / deferred, flagged but not resolved by this migration
- `CHRONIC_FLAP_THRESHOLD = 16` re-tuning against the new 90s flap
  threshold (observed max `device_flap_count` = 13 in October).
- `query_6_device_reference` not yet pulled in the new format --
  `METADATA_COLS`/`load_metadata()` still reads the old CSV; `devDescription`
  -based firmware/OS version parsing is a separate, additive step once
  that lands.
- Old `dql_15query_parquet_*` folders stay on disk until the user's
  planned June-Sept re-pull (in the new format) replaces them -- this
  pipeline no longer reads them, but nothing has deleted them.
