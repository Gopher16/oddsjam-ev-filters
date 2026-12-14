# Task-oriented research workspace

Set `workspace_shell: true` in a trusted local dashboard YAML. Use the same
Streamlit entry point and the same report root. Omit the flag or set it to
`false`, then restart Streamlit, to return to the existing layout. The change
does not require a new CSV upload, publication, or dashboard contract version.

## Navigate and verify

- **Start** shows report identity, analysis cutoff and evidence availability.
  **Source details** shows generation, receipt, export and declared coverage.
  The sidebar controls the report, funding and product. **Refine scope** holds
  combined fields and publication selectors.
- **Compare hypotheses** keeps the published ranking and shows up to three
  headline ideas when supported. When the scoped records are investigations,
  **Browse all ideas in scope** opens the same selection for inspection.
  A candidate link opens the record's verified view and must still match its
  selected report and filters.
- **Active studies** shows running versions only when supported by the linked
  prospective publication. A definition alone does not establish launch.
  All linked definitions remain inspectable through the evidence disclosure.
  Enable [study stages and decision coverage](reference/STUDY_STAGES.md) for
  version-specific paper and confirmed configuration cards.
- **Investigate** uses published diagnostics, the accessible evidence table,
  and existing chart controls. A chart may have different eligible populations
  or unavailable estimates. Refer to its denominator and the coverage details.
- **Reset selection** clears the candidate and refinement filters. The
  selected report, funding, product, and weighting stay in place.
  Switching reports clears incompatible refinement and candidate selections.
- **More research views** opens the retained production review, explanation,
  filter-health, within-filter and methodology views.

The viewer verifies all report files on rerun. The task shell shares one
read-only decoded report across local connections to the same publication,
with per-session selectors. After validating unused detail tables, it releases
their decoded copies; hashes for these files stay in the verification set.
A failed check clears the displayed report or attachment and shows its error.
There is no automatic evidence substitution.

## Optional research briefs

Set `research_briefs_root` in trusted dashboard YAML to a dedicated local
directory outside the report artifact root. Keep it out of commits and
shared files. From **Compare hypotheses**, choose **Refine my research**.
Name the brief, select its goal and products, and open **Advanced scope
and preferences** for narrower sporting, quote and workflow preferences.
Enter sportsbook or exchange names as listed in the report, separated by
commas. Leave **Venues of interest** blank to keep the scope broad.
**Access to named venues** records your access separately. Set
`research_briefs_demo: true` only in the synthetic preview to explain
its fictional venue names. Blank sporting fields keep their scope broad.
Use **Review brief** to see
the answers and source before **Save reviewed brief**. Notes stay as
written and any proposed interpretation remains separate from the rules.

A saved brief pins the verified report, source snapshot, canonical bundle
and filter registry. **Revision history** shows what changed and which
source each version used. An owner-reported venue access statement is
different from the recorded venue classification. A separately published
research build evaluates new constraints and candidate families.

Use `research_briefs_root: null` to hide the questionnaire. The local
history remains available when it is enabled again. See the
[R16 walkthrough](roadmap/pr-plans/R16.md#owner-visual-review).

## R12 owner walkthrough

Use the synthetic 1,000-row validation report prepared with the R10 refresh
flow and `workspace_shell: true`. The small sample intentionally has historical
charts, investigation records, and no linked prospective study snapshot.
On a local laptop, start Streamlit from the R12 checkout with the prepared YAML
and keep the listener on loopback:

```bash
ODDSJAM_DASHBOARD_CONFIG=/tmp/oddsjam-r12-owner-dashboard.yaml \
PYTHONPATH=src ../oddsjam-ev-filters/.venv/bin/python -m streamlit run dashboard/app.py \
  --server.address 127.0.0.1 --server.port 8523
```

1. Open **Research workspace** at `http://127.0.0.1:8523`. Keep the only report,
   all funding groups, and all products. Open **Source details** and check that
   cutoff, receipt and export dates have separate labels.
2. Open **Compare hypotheses**. For the validation report there is no headline
   hypothesis. Open **Browse all ideas in scope**, then **Inspect a published
   idea**. The exact idea and its evidence should be readable without changing
   the report. The candidate link identifies this published record.
3. Open **Active studies**. The missing linked study snapshot should be
   explained plainly. Open **Investigate** and inspect the default **Profit by
   group** chart and **Accessible chart data & coverage**.
4. Set funding to **Paper tracking**, then activate **Reset selection**. Check that
   the report and funding remain visible in **Source scope**. Use Tab and Enter
   to move between task buttons and open a disclosure.

If the tasks and evidence read clearly, approve the R12 visual walkthrough.
Owner acceptance blocks merge. See the [validation plan](roadmap/pr-plans/R12.md)
and [accepted R11 design](roadmap/workspace-design.md).
