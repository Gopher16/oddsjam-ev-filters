# Notebook 02 and dashboard chart contracts

[Notebook 02](../../notebooks/02_filter_evaluation_and_segment_decomposition.ipynb)
and **Investigate → Interactive diagnostics** in the task shell (or
**Explore history** in the original shell) ask related historical questions.
This catalogue identifies the data each view uses and the work still needed
for the R14 and R15 interfaces. Notebook cell references count all 56 saved
cells from one, including Markdown. The R13 audit reads the saved source
without rerunning the notebook.

## What can be compared

Notebook 02 cell 3 loads a selected legacy processed snapshot into
`df_filtered`. Cells 17, 26 and 30 use its filter-evaluation tables.
Most later plots use the legacy rows directly, optionally narrowed by the
literal saved filter label. Cell 5's opportunity-group construction does not
change the input of those plots. The historical March 2026 notebook sample
and October-generated dashboard publication cited in the baseline have no
demonstrated common snapshot, identity set, scope or denominator. An October
generation timestamp alone says nothing about source coverage or cutoff.
There is no numeric reconciliation of the private screenshots in this PR.

Before comparing totals, pin both paths to the same source observations and
as-of cutoff. Reconcile source records to canonical candidate IDs, split
funding and product, and apply the same resolved filter memberships,
economic exclusions, metric weights, time basis and exact buckets. Record
distinct candidate and eligible counts, stake, profit, missing-feature
counts, and whether overlaps or display cutoffs explain remaining
differences. Identify rows dropped from either side. A legacy result without
identity or eligibility evidence stays a separate historical reference.

## Shared publication contract

The authoritative visual data are immutable version-1 tables from
[publish_visual_diagnostics](../../src/oddsjam_ev/io/visual_diagnostics.py),
pinned to the selected report's matching canonical facts, atlas and sizing
diagnostics. `visual_candidates` is one row per canonical candidate
(`bet_id`). The rule is candidate-level even when a source receipt contains
multiple observations. Neither opportunity proxies nor individual legs supply
the wager count. `visual_memberships` maps candidates to a population or a
resolved saved-filter scope. For a filter, deduplicate the candidate/filter
pair. Filters can overlap and their totals cannot be added.

Every scope has one historical funding classification and one product.
Economic series use candidates marked `diagnostic_eligible` by sizing
diagnostics. This requires canonical economic eligibility, a compatible
fixed-odds or exchange product, positive finite stake, finite profit and
finite unit return. Volume and activity can include other logged candidates.
Reported dollars retain the source economics and unverified fee-net status.
A known zero is a measurement. Missing values, blocked evidence and low
display support are separately identified.

Chart selectors choose persisted rows. **All** means separate funding/product
populations; it does not create blended economics. An unfiltered view uses
population scope. A named filter uses its exact published scope. The
saved-filter scatter can show multiple published filter scopes as separate
points. Category selections match values present in a row's `category_json`
(OR within a field, AND across fields). For periods, a sportsbook selection
chooses existing platform rows. Other unpublished intersections return an
empty result. Evidence-tier/setup/lifecycle selectors apply to ranked ideas
and must be cleared to see historical diagnostics. Changing a threshold does
not rewrite the publication. The cohort display minimum filters on eligible
wagers and can leave a point with fewer matched wagers. Inspect both counts.

## Notebook-to-dashboard crosswalk

**Reuse** means the current publication and chart cover the question under the
canonical scope below. **Extend** means the current contract can supply part of
the requested view. **New** means there is no current equivalent for that
analytical view. Each row inherits the population, identity and eligibility
rules above.

| Notebook reference and legacy behavior | Dashboard endpoint and established contract | Status and remaining work |
| --- | --- | --- |
| **1. Filter EV versus ROI, cells 26 and 30.** Inline scatter from `filter_eval_exchange` or `filter_eval_all`. Cell 26 uses filter-name PROD classification for markers. Cell 30 keeps the 30 largest counts and adds a diagonal. Legacy `total_ev_roi` and `total_actual_roi` use their legacy stake/profit and modeled EV inputs. | **Saved-filter EV versus return**, `filter_ev_roi_scatter` → `visual_cohorts` / filter `overall`. One point per resolved filter, funding and product. X and Y use the same valid advertised-EV economic rows. Marker size is matched count. Lifecycle comes from matching reviewed evidence or is unknown. The diagonal is a comparison reference. No legacy top-30 truncation. | **Extend (R14).** Reuse the scatter and hover contract. Complete the linked handoff from a published point to its exact investigation. |
| **1, related platform scatter.** The two notebook plots are filter-grain references. | **Matched EV vs return**, `ev_roi_scatter` → `visual_cohorts` / `platform`. This route displays platform rows within the current published scope; the builder additionally supplies `overall`. Same matched weights and eligibility as the filter plot. | **Reuse (R14).** Keep the distinct platform and filter questions labeled. |
| **2. EV bands, cells 32–34.** `combined_ev_summary_plot` uses half-point legacy percentage bins with selected display ranges and minimums of 100, 50 or 25. Its positive-stake rows determine count and profit. Mean per-wager ROI and mean EV can have different availability; the legacy CLV mean uses its own covered subset. | **EV bands**, `ev_bucket_summary` → `visual_cohorts` / `ev_bucket`. Exact decimal bins and overflow. The linked lower panel uses all eligible rows in that displayed band; the top uses EV-matched or joint rows as defined below. Valid numeric advertised EV is required. | **Extend (R14).** Reuse both panels. Clarify when coverage switches to a joint subset, and report sparse or missing series in the rendered selection. |
| **3. Timing, cells 35–37.** `combined_ev_summary_plot` groups on the precomputed `time_to_event_bucket` and keeps non-null groups. The legacy label does not settle chronology. | **Time to event**, `time_to_event_summary` → `visual_cohorts` / `time_to_event_bucket`. Verified placement and event timestamps are required. Calculate event minus placement in aware time and retain negative deltas as `after_start`. Count and summaries use the published timing band with the same matched-series policy as EV bands. | **Extend (R14).** Reuse supported bands and explicit unavailable status. Show chronology coverage without promoting literal source clocks to verified placement time. |
| **3. Liquidity, cells 39–40.** The same notebook helper groups on precomputed, non-null `liquidity_bucket` tags. | **Liquidity**, `liquidity_summary` → `visual_cohorts` / `liquidity_bucket`. Requires documented, verified nonnegative USD quote size. Per-band counts and reported profit use eligible rows; the top comparison uses matched rows. Zero USD is a supported reading when verified. | **Extend (R14).** Clarify the quote type and the unsupported states. Raw tags cannot establish opposite-side depth, executable stake or capacity. |
| **3. Liquidity × EV, cell 41.** `combined_ev_summary_plot_faceted_by_group` applies the legacy EV window inside non-null liquidity facets. | **Liquidity × EV**, `liquidity_ev_summary` → `visual_cohorts` / `liquidity_ev`. Both features must be supported on eligible rows. The heatmap and selected-cell bar display EV-matched stake-weighted ROI and matched count, without a closing-price series. | **Extend (R14).** Reuse the exact two-field cell and add missing interaction/weighting support. Current equal-stake selection does not change this component; do not claim both weights are implemented here. |
| **4. Cumulative by venue, cells 44–46.** `plot_cum_profit_by_group` selects all legacy rows or one literal label, sums reported profit by sportsbook and weekly period using `created_at_est`, then accumulates per group. | **Cumulative profit by platform**, `cumulative_profit_by_platform` → `visual_periods`. One series for each funding × product × platform, or the prepublished all-platform series in that scope. Eligible profit needs a valid source-calendar date. Use reported dollars or published fixed-unit notional amounts. | **Delivered behind the R15 flag.** The legend isolates series. The period menu opens the exact published interval and the view labels the configured notional unit. |
| **4, related saved-filter curve, cell 43.** Inline plot ranks up to ten literal filter labels by profit and accumulates individual rows on `created_at_et`. Overlapping labels are explicitly nonadditive. | A single resolved filter's attributed calendar curve is available in **Cumulative profit by platform**. No same-screen ranking overlay of ten filter curves or execution-time replay exists. | **New (R15 for a published filter comparison if needed).** Any multi-filter chart must preserve overlap and population. A true execution/settlement-time curve requires separate chronology evidence. |
| **5. Profit by group, cells 47–49.** `plot_profit_by_group_for_filters` drops invalid reported profit, groups by sport, applies 50-bet minimum and retains 15 groups per view. | **Profit by group**, `profit_by_group` → `visual_cohorts` / `sport`, `platform`, `league`, `market` (market family). Uses eligible economics with reported dollars, weighted ROI or equal-stake return. Unknown categories remain labeled; no notebook top-k is imported. | **Reuse (R14).** Use existing diverging bars and group data. Any linked investigation uses the exact published row. |
| **6. Volume, cells 51–52.** `plot_bet_count_over_time` counts parsed `created_at_est` rows in weekly bins for one label; resampling can insert empty bins. | **Bet volume over time**, `volume_over_time` → `visual_periods`, `candidate_count`. Counts dated canonical candidates, including economically excluded candidates, with an optional resolved filter and platform series. Unknown gaps remain null. No eligible-performance cutoff. | **Delivered behind the R15 flag.** The chart and linked period details distinguish recorded and eligible counts and preserve the coverage state. |
| **6. Average activity, cells 53–55.** `plot_avg_bets_by_time_bucket` uses parsed `created_at_est` and averages daily counts on observed weekdays. The helper's optional hour view divides hourly counts by all observed dates, not by active dates in that hour. | **Average weekday / hour activity**, `average_activity` → `visual_activity` / `weekday`, `hour`, `weekday_hour`. Literal source weekday (Monday = 0) and hour. Count divided by distinct source dates **within that bucket**, with no performance minimum. Date-only values contribute to weekday but not hour. | **Delivered behind the R15 flag.** The exact activity bucket opens its recorded candidates and active-day denominator. A covered-day average requires verified coverage. |

## Endpoints, time and missing evidence

- Display intervals are left-closed, right-open, `[lower, upper)`.
  Visual defaults for advertised EV **percentage points** are
  `0, 2.5, 3, 3.5, 4, 5, 7.5, 10, 20`. For example, an exact 3 enters
  `[3, 3.5)`, and 20 enters `[20, inf)`. Negative EV enters the underflow
  band. Original decimal values remain available for provenance; displayed
  bands do not redefine an exact saved predicate.
- Default verified USD liquidity edges are `0, 500, 1000, 2000, 5000, 10000`.
  The endpoint 500 belongs in `[500, 1000)`. Unverified or nonfinite data
  stay unavailable. Default event-time hour edges are
  `0, 1, 2, 4, 12, 24, 48, 72, 168, 336`. Placement exactly at start is
  `[0, 1)`. Negative verified deltas stay in `after_start`; unresolved
  timezones, invalid values or ambiguous/nonexistent local DST times block
  the derivation. Changes to edges or evidence require a new publication.
- Calendar measures use the literal source wall date from `created_at`,
  with no timezone shifts or claim of placement/settlement order. Daily,
  Monday-through-Sunday weekly (`W-SUN`), and monthly boundaries are
  `[period_start, period_end_exclusive)`. First and last periods can be
  partial. Interior unobserved periods have null volumes and profit and
  break the line. Observed periods can have actual zero profit. The running
  sum resumes from known attributed amounts after a gap. Undated candidates
  remain in non-calendar counts and can contribute eligible economics there.
  A curve cannot establish cash balance, settlement-order drawdown or future
  exposure timing.
- The readiness table is published per scope and chart. Readiness counts use
  economically eligible rows for financial comparisons and all candidates
  for activity. It is a coarse source audit; a chosen group, bucket or
  resolution can have less usable support. For example, date-only records
  can support weekday activity while the hour view remains empty.

## Matched arithmetic and closing-reference policy

For a common eligible population, stake-weighted return is
`sum(profit) / sum(stake)`. Equal-stake return is `mean(profit / stake)`.
Equal-stake advertised EV is the mean fraction over matched rows; weighted EV
uses their stake weights. A bucket's top comparison uses the joint subset
when **that bucket** has at least one eligible row with both valid advertised
EV and a supported closing-reference estimate. Otherwise it uses the EV-only
matched row set, with no closing line. Compare hover denominators when
moving between buckets.

The closing feature requires explicit fair-reference American odds,
permitted source values, known price semantics and documented provenance
including observation timing. The current reader checks explicit configuration,
source allowlisting and numeric odds. It does not reconstruct observation timing
from a row. Under that policy, the transform is
`taken decimal odds × fair closing implied probability − 1`. The policy
does not infer a fair/no-vig quote from generic CLV fields. The legacy orange
**Realized EV% (CLV)** label matches neither reported realized profit nor
verified true edge. The new label is **Fair closing-reference EV estimate**.
Current scope-level closing readiness can be positive when the plotted
selection has no joint match. R14 should show the actual selected-series
coverage. This is a display follow-up, not permission to show an unsupported
series. R30 retains return-gap interpretation and evidence prerequisites.

### Synthetic tie-out

Use three funded exchange candidates in one verified USD quote band.

| Candidate | Eligible stake | Reported profit | Advertised EV | Closing estimate |
| --- | ---: | ---: | ---: | ---: |
| A | $10 | $10 | 3% | 33⅓% |
| B | $90 | −$45 | 4% | Unavailable |
| E | $20 | $0 | Unavailable | Unavailable |

All eligible totals are **3 wagers, $120 stake and −$35 profit**.
The EV-matched row set A+B has **2 wagers**, **3.9%** stake-weighted EV and
**−35%** ROI. Equal-stake values are **3.5%** EV and **25%** return. The
joint subset A has **1 wager**, **3%** advertised EV, **100%** return and
**33⅓%** fair closing-reference EV. With the verified closing policy enabled,
the bucket top uses A for all three series and the bottom still shows three
eligible wagers and −$35. Turning the policy off on the synthetic fixture
leaves the top at the two EV-matched rows. There is no closing line.

## Interaction boundary

The current bucket and heatmap controls highlight or filter displayed,
published rows, and the calendar legend isolates series. They do not build
a new cohort or link chart points/windows to a completed investigation flow.
For R14/R15 handoffs, reuse the [R07 context](../ANALYSIS_CONTEXT.md).
Carry report and publication fingerprints, verified funding/product, exact
cohort or candidate IDs, and the selected time basis and half-open interval
where relevant. A missing exact selection should remain unsupported. Preserve
the current verified view on reset or failed handoff. Concentration panels
and venue/filter time-window handoffs in R15 remain extensions.

[Decision dashboard guide](../DASHBOARD_DECISION_WORKSPACE.md) ·
[Task workspace](../DASHBOARD_WORKSPACE.md) · [R13 delivery plan](../roadmap/pr-plans/R13.md)
