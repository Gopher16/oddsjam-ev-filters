# R11 workspace design

[Open the offline wireframes](prototypes/r11-workspace.html). If GitHub displays
source, open the file from the checkout or save the raw file and open it locally.
All examples use fictional evidence. The runtime dashboard is separate.

## Find the next useful action

| Task | First screen and next step | Existing surface and preserved behavior |
| --- | --- | --- |
| Confirm the report is suitable | **Start → Source scope**. Read coverage, analysis cutoff, last receipt and export date before interpreting a result. Open lineage on demand. | Research report picker, Source snapshot & scope, Evidence & methodology. Preserve R10 preview, explicit activation and old selection on failure. |
| Choose a small set of hypotheses | **Start → Compare hypotheses**. Compare up to three verified candidates with rule, evidence state, support, overlap and next action. Open setup before drafting a test. | Overview, Opportunities, Within-filter evidence and configuration sheets. Keep publication ranking and family correction. Zero, one or two eligible ideas is valid. A blocked candidate can explain its blockers. |
| Monitor the studies already running | **Start → Active studies**. Inspect version, enrollment, available outcomes and next review. Use a separate production concerns view for funded signals or monitoring. | Paper-test definitions, prospective outcomes, Production health and Filter health. Active means explicitly launched in linked versioned evidence. A historical TEST name or downloaded draft cannot establish activity. |
| Investigate a pattern | **Start → Investigate**. Open an exact historical EV/return cohort with comparison, an accessible data view and reset. Explain the selection and denominator beside the chart. | Explore history, Explain returns, Within-filter evidence and legacy descriptive slices. Preserve matched rows, weighting, product, funding, published intervals and capability blockers. |
| Check a claim or report problem | Use **Evidence details** from the task in question. For a missing input show the consequence and next action up front. | Evidence & methodology, verified lineage, exact setup and source limitations, operational attempts and report integrity errors remain reachable. |

The landing order is source, hypotheses, studies and investigation. Keep the
highest-value action adjacent to the result. Dense tables and downloads live in
the task's evidence disclosure. R13 owns chart parity with notebook 02.
R16–R22 own guided briefs, registration, review, tracking and scientific
workflow changes. A future tracker workspace can hand off to the same research
context without creating a new accounting definition.

## Scope and evidence contract

- On every destination show report identity, analysis cutoff, funding, product,
  explicit time basis and weighting when relevant. Show the selection regime
  and any row restrictions when scoped. Export time, received time and report
  generation time remain separate. Preserve unknowns and expose the row
  denominator before users compare numbers.
- A cross-view investigation uses R07 `AnalysisContext` version 1 for one
  population with source/configuration and verified publication identities.
  Keep exact cohort, event and wager IDs and the half-open date window.
  A broad browsing page may show separately labeled panels. It cannot serialize
  those populations as one investigation. Scope changes are explicit and show
  which selectors changed.
- **Reset selection** clears row restrictions, date window and focus using
  the existing context reset semantics. Keep the source, population, weights
  and verified pins. A report change clears incompatible selections.
  An unsupported intersection or missing publication shows a blocker and a
  path back to the last verified scope, without broadening the query.
- State labels pair text with color. Use **Verified**, **Awaiting evidence**,
  **Unavailable** or **Verification failed** with a concrete reason. Distinguish
  no ideas in scope, publication not requested, and failed integrity.
  For studies distinguish no linked snapshot, zero active studies in a verified
  snapshot, and outcomes pending for an active version. Preserve recovery and
  no-substitution behavior for failed reads.

## Accessible visual tokens

| Role | Proposed value | Use |
| --- | --- | --- |
| Canvas / surface | `#f4f5f7` / `#ffffff` | Quiet background and clear grouping |
| Text / secondary | `#172231` / `#465568` | 16 px body at 1.5 line height; secondary text remains readable |
| Action / focus | `#154d82` / `#894500` | Underline links; 3 px offset outline on focus |
| Border | `#657488` | Panel and control boundaries |
| Verified / blocked | `#18583f` / `#7d360c` | Always carry status labels and reasons |
| Spacing / controls | 8, 16, 24, 32 px / 44 px target | Consistent grouping and keyboard-friendly controls |

Provide landmarks, semantic headings, a skip link and a stable tab order. On a
task transition, move focus to its heading and allow browser Back. Keep reset
and vertically stacked content reachable at 390 px. Chart series must
distinguish populations with labels and shapes or patterns as well as color.
Always offer the same evidence as accessible text or a table. Validate actual
R12 screens with keyboard, 200% zoom, 1280×800 and 390×844 viewports, text
contrast at least 4.5:1 and control/focus contrast at least 3:1. A static
prototype check does not establish accessibility of the subsequent app.

## Owner acceptance budgets

Use a local laptop with an already-published, synthetic report with 1,000
candidates as the repeatable baseline. For R12 release evidence add an explicitly
authorized or synthetic 100,000-row representative workload. Declare selected
rows and chart grain, and cap the initial visible list or result page at 50
records. Measure seven warm actions, report median and maximum plus three
fresh report opens, and record peak process RSS and environment. Time from
activation or selection to stable visible evidence or a clear blocker.

| Interaction | Proposed budget |
| --- | --- |
| Find scope, candidate comparison, active study and investigation | Each reachable within two intentional activations from the landing screen |
| Local open, verified publication to usable report | Median ≤ 5 s on the small fixture and ≤ 10 s on the larger workload |
| Warm navigation and scope change | Median ≤ 1 s, maximum ≤ 2 s on the small fixture; median ≤ 2 s, maximum ≤ 4 s on the larger workload |
| Peak viewer process RSS | ≤ 750 MiB on the small fixture and ≤ 1.5 GiB on the larger workload |

Report build time is a separate operation. Instrumentation should distinguish
artifact verification, query and browser paint. R11 measures a small synthetic
current-app baseline. These targets were carried forward at the R11 owner checkpoint for R12.
They do not establish production capacity. If a budget misses, profile current loading and
rendering before choosing which layer to change.

## Owner design walkthrough

1. Open the [offline prototype](prototypes/r11-workspace.html) in Chrome or
   Firefox. Use the sample labeled **Demo report A**.
2. Find **Source scope**. Verify that the sample has separate analysis cutoff,
   received time and an unknown export date. Use **Compare hypotheses** to
   find two candidates and their stated overlap and evidence status.
3. Return to Start and open **Active studies**. Find the ongoing version
   and its next review. Open **Investigate** from Start and verify that the
   paper/fixed-odds cohort, time basis and weighting stay explicit.
4. Open the **Blocked report example**. Check that the historical investigation
   remains reachable and the missing queue and study evidence have clear reasons.
   Try Tab and Enter on the task links and disclosures.
5. Confirm whether these routes, the budgets, and the incremental
   Streamlit choice support your workflow. Identify anything you had to look for.
   Owner agreement is required before merging R11.
