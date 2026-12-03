# Data Pipeline

A self-contained pipeline that turns raw Dynatrace, Splunk, and ServiceNow
(SNOW) exports into one wide tabular dataset: one row per network device
per 4-hour time bucket, covering device health, interface/traffic,
hardware sensor readings, BGP peer/session state, Splunk syslog event
counts, and SNOW ticket enrichment. No target column, no row filtering,
no train/test split.

Everything this pipeline needs to run, and everything it produces, lives
inside this folder (`data_pipeline/`). No path here reaches outside it.

---

## 1. What's in this folder

```
data_pipeline/
├── raw/                                  raw exports, dropped in as-is
│   ├── dql/                              Dynatrace Grail (DQL) pulls
│   │   ├── dql_device_metadata.csv
│   │   ├── queries/                      the DQL query text that produced
│   │   │                                 the parquet pulls, kept for reference
│   │   └── parquet/dql_16query_parquet_*/  one folder per monthly pull,
│   │                                     16 query result files each (a
│   │                                     17th, query_6_device_reference, is
│   │                                     a static one-time pull, not part
│   │                                     of the time-chunked series)
│   ├── logs/                             Splunk exports
│   │   ├── splunk_logs_utc_*.csv
│   │   ├── network_device_metadata.csv
│   │   └── all_splunk_logging_devices.csv
│   ├── snow/                             ServiceNow ticket exports
│   │   └── snow_bgp_pst_*.csv
│   ├── loging_devcies.csv                log coverage allow-list
│   ├── all_message_text.csv              full Splunk mnemonic/message inventory
│   └── all_message_text_old.csv
│
├── processed/                            every intermediate + the final table
│   ├── cleaned_device_level_data.parquet
│   ├── cleaned_log_data.parquet
│   ├── log_features_wide.parquet / log_device_coverage.csv / log_device_platform.csv
│   ├── snow_with_haiku.csv               stable incremental output (preferred)
│   ├── {stem}_with_haiku.csv / {stem}_haiku_batch_results.json / {stem}_last_batch_id.txt
│   ├── dynatrace_snow_combined.parquet
│   ├── dynatrace_snow_splunk_combined.parquet
│   ├── bgp_combined_data_table.parquet   <- the final deliverable
│   └── (QA script outputs — see Section 5)
│
├── docs/                                  documentation + curated reference
│   ├── README.md                         this file
│   ├── derived_feature_metrics.md         every Stage 6 derived feature: formula,
│   │                                     windows, and which raw metric gets which
│   │                                     treatment
│   ├── raw_schema_mapping.md              Dynatrace raw-column reference: every
│   │                                     column, what query it comes from, and
│   │                                     which Stage 6 treatment group it's in
│   ├── log_message_text_to_feature_reference.csv  Stage 2/6 dependency, see below
│   ├── spl_to_get_log_data.txt            SPL used to produce raw/logs/splunk_logs_utc_*.csv
│   ├── data_pipeline_overview.pptx
│   └── snow_bgp_breakdown.pptx            SNOW ticket classification breakdown
│
├── build_and_clean_dynatrace_device_data.py
├── clean_log_data.py
├── build_log_features.py
├── classify_snow_with_haiku_batch.py
├── classify_snow_with_haiku_incremental.py
├── combine_dynatrace_snow.py
├── combine_with_splunk.py
├── build_secondary_features.py
├── build_device_coverage.py              shared utility (normalize_device) + its own diagnostic
├── audit_dql_source_coverage.py          QA
├── audit_metric_value_sanity.py          QA
└── audit_log_message_text_coverage.py    QA
```

---

## 2. Pipeline stages

Six stages, run in order. Each reads the previous stage's output and writes
its own into `processed/`.

### Stage 1 — Dynatrace: `build_and_clean_dynatrace_device_data.py`
Loads all 16 logical DQL query tables across every monthly pull folder
under `raw/dql/parquet/dql_16query_parquet_*/`, resolves each device's
identity against `dql_device_metadata.csv`, and applies one data-quality
fix: nulls stuck/frozen sensor readings (CPU bias current, optical power,
module/chassis temp — the same value repeating for an implausibly long
run). Also computes three permanent per-row quality flags
(`flat_cpu_device`, `chronic_flap_window`, `restart_co_occurring_flap`) —
these stay in the output as ordinary feature columns; nothing in this
pipeline uses them to drop rows.

Interface errors, discards, and traffic are pulled and kept separate by
direction (in vs. out) — never summed — since the two directions can point
to different kinds of problems (receive-path vs. transmit-path). Most
`has_X_data` coverage flags are simple row-presence; 9 of them (for the
direction-split interface queries, interface operational status, and
optical power/volatility) are instead derived from a guard COUNT field
being `> 0`, since a row can exist with that query's guard field at 0
(ran, but nothing reported) — row presence alone can't tell that apart
from a genuine reading.

**Output:** `processed/cleaned_device_level_data.parquet` — one row per
device per 4h bucket, with 20 `has_X_data` coverage flags (one or more per
source query category).

### Stage 2 — Splunk: `clean_log_data.py` → `build_log_features.py`
`clean_log_data.py` parses raw Splunk exports (`raw/logs/splunk_logs_utc_*.csv`)
into a cleaned long-format table (`processed/cleaned_log_data.parquet`):
one row per device, time bucket, mnemonic, and message text.

`build_log_features.py` groups and pivots that into a wide table — 59
feature columns, one per category defined in
`docs/log_message_text_to_feature_reference.csv` (the single source of
truth for which raw `(mnemonic, message_text)` combinations are kept,
dropped, and which column each feeds). Also produces device coverage
(`log_device_coverage.csv` — does this device have ANY log visibility at
all) and device hardware platform/tier (`log_device_platform.csv`, sourced
from `network_device_metadata.csv`, independent of whether a device logged
anything).

**Output:** `processed/log_features_wide.parquet`,
`processed/log_device_coverage.csv`, `processed/log_device_platform.csv`.

### Stage 3 — SNOW: `classify_snow_with_haiku_batch.py` / `classify_snow_with_haiku_incremental.py`
Classifies every BGP ticket in the most recently modified
`raw/snow/snow_bgp_pst_*.csv` using one Claude Haiku call per ticket (via
the Message Batches API), returning four always-present fields —
`root_cause`, `predictability`, `mechanism`, `evidence` — plus a fifth,
`subcategory`, populated only when `root_cause` is Carrier/Circuit or
Hardware/Device (a finer sub-issue bucket, e.g. "fiber cut" vs "defective
equipment"). Also converts the raw `opened_at` timestamp (local
Pacific time, no embedded UTC offset) to `opened_at_utc`, so it can be
joined against Dynatrace/Splunk data by time.

Two scripts share this job. `classify_snow_with_haiku_batch.py` does a
from-scratch rebuild of every ticket in the input file — use it for the
first run, or after a prompt/schema change invalidates every prior
classification. `classify_snow_with_haiku_incremental.py` is the normal
ongoing workflow: it classifies only tickets that are new or whose
`sys_updated_on` has changed since the last run, then merges the results
into one stable, ever-growing `processed/snow_with_haiku.csv` — updating
reclassified rows, adding new ones, leaving everything else untouched.

Both expose the same three independent subcommands, so a long-running
batch survives the script exiting in between: `submit` (build + submit
the batch), `status` (poll, non-blocking), `collect` (once finished,
write the enriched CSV + a raw JSON dump). **Costs real API spend —
always ask before running `submit`.**

**Output:** `classify_snow_with_haiku_batch.py` writes
`processed/{input_stem}_with_haiku.csv` — the original ticket columns plus
`haiku_root_cause`, `haiku_predictability`, `haiku_mechanism`,
`haiku_evidence`, `haiku_subcategory`, `opened_at_utc`.
`classify_snow_with_haiku_incremental.py` writes the same columns to the
stable `processed/snow_with_haiku.csv`.

### Stage 4 — Combine Dynatrace + SNOW: `combine_dynatrace_snow.py`
Reads whichever Stage 3 script produced output: prefers the stable
`processed/snow_with_haiku.csv` (`classify_snow_with_haiku_incremental.py`),
falling back to the most recently modified
`processed/snow_bgp_pst_*_with_haiku.csv`
(`classify_snow_with_haiku_batch.py`) if the stable file doesn't exist yet.

Left-joins the SNOW ticket table onto the Dynatrace device-bucket grid by
device (`normalize_device(cmdb_ci)` matched against `device_name_resolved`)
and 4h bucket (`opened_at_utc` floored to the bucket grid). Adds four
columns per row:

| Column | Type | Notes |
|---|---|---|
| `haiku_root_cause` | string | `"No Ticket"` where nothing matched this bucket |
| `haiku_predictability` | string | Full category (`Predictable`/`Not Predictable`/`Known in Advance`/`Indeterminate`/`N/A (no real issue)`), **not** collapsed to binary — see Section 4 |
| `haiku_subcategory` | string | `""` if root_cause isn't Carrier/Hardware, `"No Ticket"` if nothing matched |
| `snow_ticket_count` | int | How many tickets matched this exact (device, bucket); 0 if none |

When more than one ticket lands in the same (device, bucket): prefer one
classified `Predictable` if any exists (earliest by `opened_at_utc` if
more than one is), otherwise take the single earliest ticket. The true
match count is always in `snow_ticket_count` regardless of which ticket's
classification was kept, so a collision is auditable, not silently hidden.

Most rows will have no match at all — only a minority of SNOW tickets
resolve to a known fleet device (`cmdb_ci` is often blank, a non-device
value, or a device outside the modeled fleet). This is expected: it's a
left join against the sparse subset of real-world incidents that got
escalated to a ticket, not a comprehensive SNOW enrichment of every bucket.

**Output:** `processed/dynatrace_snow_combined.parquet`.

### Stage 5 — Combine with Splunk: `combine_with_splunk.py`
Resolves each Dynatrace device to its Splunk-side key (try the resolved
device name first, fall back to a `dt.dns_names` alias only if exactly one
alias matches — never guess among multiple candidates), then left-joins:

- the 59-column Splunk log feature table (`log_features_wide.parquet`) — a
  device with log coverage but no activity in a given bucket gets `0`
  (confirmed no activity); a device with no log coverage at all, no
  resolvable Splunk key, or a bucket outside the Splunk pull's own time
  range, gets `NaN` (unknown) — these are not the same thing. The time-
  range check matters because Splunk SPL omits zero-count rows entirely,
  so a missing row for a period Splunk was never asked about carries no
  information — without it, a device-level-only coverage check would
  wrongly read "no data because nobody asked" as "confirmed zero" the
  first time Dynatrace's pulled range outran Splunk's.
- device platform/tier, one-hot encoded (top-10-by-device-count +
  "Others" binning, computed over devices actually present in this table).
- `router_type`/`network_type` (already on the Dynatrace side from Stage 1's
  metadata join), also one-hot encoded.

Platform/tier/router_type/network_type are deliberately one-hot here —
unlike the SNOW columns, which stay plain strings (see Section 4).

**Output:** `processed/dynatrace_snow_splunk_combined.parquet`.

### Stage 6 — Secondary features: `build_secondary_features.py`
The single place every lag/trend/z-score/volatility feature in this
project gets computed, applied uniformly over the fully combined table —
Dynatrace, SNOW, and Splunk-derived columns all go through the same
rolling-window machinery rather than each source computing its own.

Every Dynatrace raw level/spread metric is sorted into one of three
groups by data shape, each with its own treatment — see
`docs/derived_feature_metrics.md` for the full per-metric reference and
exact formulas:

1. **Group A** — continuous metrics that are severely outlier-contaminated
   by a rare within-device glitch reading (traffic bps, per-interface
   worst bps/utilization, optical power volatility): a closed-form OLS
   trend (`_slope_prior_48h`), a self-baseline MODIFIED z-score
   (`_mad_zscore_vs_own_history` — median/MAD, not mean/std, computed
   separately for weekday vs. weekend over a rolling 14-day window), and
   MAD-based volatility (`_mad_prior_24h`/`_7d`).
2. **Group B** — zero-inflated counts and per-bucket worst/spread
   snapshots (interface errors/discards, sensor-abnormal counts,
   counter-garbage guards, `snow_ticket_count`, etc.): no trend/z-score/
   volatility at all — split by shape instead into genuine counts
   (`_prior_24h`/`_7d` SUM lag) and per-bucket worst/min/max/spread
   snapshots (`_max_prior_24h`/`_7d` rolling-MAX lag); a couple of columns
   that are exactly redundant with two already-covered columns get
   neither.
3. **Group C** — everything else (CPU, memory, temperature, bias current,
   BGP peer counts, coverage counts, etc.): no evidence of Group A's
   outlier problem, kept on the original self-baseline z-score
   (`_zscore_vs_own_history`) and plain rolling volatility
   (`_std_prior_24h`/`_7d`), over the same rolling 14-day baseline window
   as Group A.

Plus, unaffected by the Group A/B/C split: **prior-lag only**
(`_prior_24h`/`_7d` SUM, or AVG for a ratio) for the 59 Splunk log-derived
base columns, `valid_flap_count`, `num_peers_flapped`, `peer_down_
sample_count`, `flap_concentration`, the 11 hardware abnormal flags and
their `any_hardware_abnormal` rollup, `restart_flag`, and the 4
`_stuck_reading` diagnostic flags; **per-source coverage features**
(missing-bins count, lifetime-observed-bins count, hours-since-last-
real-reading — one triplet per `has_X_data` source); **post-reboot risk
window** (`recently_rebooted_24h`/`_48h`); **interface churn imbalance
and total** (down − up, and down + up, at each lag horizon — kept as a
pair since imbalance alone can't tell "nothing happened" apart from "a
lot of symmetric churn"); and **traffic-normalized error/discard rate**,
kept direction-matched (`error_rate_in`/`_out`, `discard_rate_in`/`_out`)
for the same reason interface errors/discards are never summed across
direction.

A handful of metrics get bespoke treatment beyond the generic patterns
above, outside the Group A/B/C system entirely: `error_rate_in`/`_out`,
`discard_rate_in`/`_out`, and `device_flap_count` each get a
`_slope_prior_48h` and a `_burstiness_prior_24h`/`_7d` (`B = (std -
mean) / (std + mean)`, bounded [-1, 1] — a scale-free alternative to the
coefficient of variation, chosen for its bound holding by construction
rather than by this data's own sparsity happening to keep CV in check
too). `error_share_of_discards_in` (errors ÷ (errors + discards),
device-level drop-event character, IN direction only) is raw-only — too
sparse per-device for a rolling window — but still gets one diagnostic-
only `_slope_prior_48h`, kept for root-cause analysis of a single
device/incident rather than fleet-wide model training.
`fleet_restart_share` (the one metric here grouped by `time_utc` instead
of per-device) and `flap_during_fleet_restart_cluster` cover fleet-wide
restart clustering — a real recurring maintenance-window signature
(51.6% of all restarts land in the same UTC hour) — as a proxy for
planned work when no SNOW ticket matched. `restart_flag_false_positive`
(Stage 1, not Stage 6) corrects a rare source-switch artifact (an HA
pair or SNMP-agent restart masquerading as a device reboot) before it
can corrupt `restart_co_occurring_flap`/`valid_flap_count` downstream.

**Output:** `processed/bgp_combined_data_table.parquet` — the pipeline's
final deliverable.

---

## 3. Running the pipeline

```bash
python3 build_and_clean_dynatrace_device_data.py
python3 clean_log_data.py
python3 build_log_features.py
ANTHROPIC_API_KEY=sk-ant-... python3 classify_snow_with_haiku_incremental.py submit
ANTHROPIC_API_KEY=sk-ant-... python3 classify_snow_with_haiku_incremental.py status --batch-id msgbatch_...
ANTHROPIC_API_KEY=sk-ant-... python3 classify_snow_with_haiku_incremental.py collect --batch-id msgbatch_...
python3 combine_dynatrace_snow.py
python3 combine_with_splunk.py
python3 build_secondary_features.py
```

Use `classify_snow_with_haiku_incremental.py` for the normal ongoing
workflow (shown above) — it only (re)classifies tickets that are new or
changed. Use `classify_snow_with_haiku_batch.py` instead for a genuine
from-scratch rebuild (first run ever, or after a prompt/schema change
invalidates every prior classification); same three subcommands.

Stage 1 and Stage 2 (clean + features) are independent of each other and
of Stage 3 — all three can run in parallel. Stage 4 needs Stage 1 + Stage
3's output; Stage 5 needs Stage 4 + Stage 2; Stage 6 needs Stage 5. The
SNOW stage is the only one that costs real money (Claude API spend) and
needs `ANTHROPIC_API_KEY` set — never run `submit` without confirming
first. If neither SNOW script has been run at all, `combine_dynatrace_snow.py`
still works — it prints a note and every row gets `"No Ticket"` / `0`.

Run the relevant QA script after any new raw pull lands — see Section 5.

---

## 4. Design decisions worth knowing before extending this

- **No target, no row filtering, no train/test split.** Every row that
  exists at Stage 1 still exists at Stage 6.
- **`haiku_predictability`, `haiku_root_cause`, `haiku_subcategory` are
  plain strings, not one-hot or binary.**
- **Platform/tier/router_type/network_type, by contrast, ARE one-hot
  encoded**, with top-10-by-device-count + "Others" binning for platform.
- **`device_flap_count`, `valid_flap_count`, `num_peers_flapped`,
  `peer_down_sample_count`, `flap_concentration` are ordinary feature
  columns**, with `prior_24h`/`_7d` lag, no other exclusion applied.
- **Interface errors, discards, traffic, and their derived rates are
  never summed across direction.** In (receive-path) and out (transmit-
  path) can mean different problems, so every related column — raw
  counts, `error_rate`/`discard_rate`, interface churn — stays split
  in/out rather than combined. Checking both directions separately
  during Stage 6's classification caught a real case where they don't
  even belong in the same treatment group (`worst_interface_util_in_*`
  is clean; the out equivalent has severe per-device outlier skew).
- **A metric's treatment is decided by its data shape, not its name.**
  Stage 6's Group A/B/C split exists because "every Dynatrace metric"
  isn't one shape of data — see `docs/derived_feature_metrics.md` for
  which group each metric is in and why.
- **NaN means "unknown," not "confirmed zero."** A device with no Splunk
  log coverage at all gets `NaN` on every log-derived column, not `0` —
  `0` is reserved for confirmed-present-but-zero-activity. Same discipline
  for the per-source `has_X_data` coverage features and the
  platform/tier/router_type/network_type `*_known` flags. Every
  rolling/expanding window in Stage 6 uses a `min_periods` floor that
  propagates this correctly.

---

## 5. QA scripts

Not part of the required build chain — run them to validate a stage's own
output, typically right after that stage (or after a new raw pull lands).

| Script | Checks | Writes |
|---|---|---|
| `audit_dql_source_coverage.py` | Per (pull, query), flags any day whose device count falls below `--threshold` (default 0.5) of that same query's own median across the pull — catches a query silently losing fleet-wide coverage for a stretch of days without flagging queries that are just inherently low-coverage (e.g. fan/temperature sensors) | `processed/dql_coverage_gaps.csv` |
| `audit_metric_value_sanity.py` | Three checks on Stage 1's output: range sanity (physically-impossible values), cross-column consistency (e.g. min ≤ max, `peers_with_data` ≤ `peer_count`), and stuck-value detection (same non-null, non-zero value for an implausibly long run) | `processed/metric_value_sanity_{range,consistency,stuck}*.csv` |
| `audit_log_message_text_coverage.py` | For every Splunk mnemonic that's already partially kept (at least one non-dropped row in the reference file), what fraction of its real log volume the exact `(mnemonic, message_text)` join in Stage 2 is silently dropping — catches a message-text wording variant for an already-known mnemonic, not just a brand-new mnemonic | `processed/log_message_text_coverage_gaps.csv` |
| `build_device_coverage.py` (run directly) | Per-device coverage across Dynatrace, Splunk, and SNOW — which devices are known to which source at all | `processed/device_coverage_by_source.csv` |

`build_device_coverage.py` also exports `normalize_device()` — lowercase +
strip a list of recurring domain suffixes, IPs left untouched — the shared
hostname-matching utility every cross-source join in this pipeline uses.

---

## 6. Known limitations

- **SNOW coverage is inherently sparse.** Only a minority of tickets
  resolve to a fleet device at all (most either have a blank/non-device
  `cmdb_ci`, or name a device outside the modeled fleet). `snow_ticket_count`
  being 0 for the overwhelming majority of rows is expected, not a bug.
- **`clean_log_data.py` can fail on a raw pull whose `_time` column mixes
  UTC offsets** (e.g. some rows timestamped `+0000`, others `+0100`) —
  `pandas.to_datetime` returns an `object`-dtype result for mixed offsets
  rather than a uniform tz-aware series, which breaks the subsequent
  `.dt.tz_convert("UTC")` call. Check for this if a fresh Splunk pull adds
  rows spanning a DST transition or multiple source timezones.
- **A handful of SNOW tickets are known non-BGP noise** (printer tickets
  that leaked into the export) and are excluded from classification —
  marked `EXCLUDED_NON_BGP` rather than dropped, so row counts stay
  consistent with the raw export.

---

## 7. Dependencies

`pandas`, `numpy`, `anthropic` (Stage 3 only). Python 3.9+.
