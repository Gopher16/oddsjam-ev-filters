# Broad hypotheses

R17 evaluates a predeclared family of compound rules against one verified report.
It uses archived canonical facts, atlas dimensions, and sizing diagnostics.
Publish from an explicit local policy. The dashboard reads the publication
and displays its full family, including empty rules and unavailable tests.

## Declare a family

One version 1 policy declares 1–40 named rules, explicit scan and membership
budgets up to 2,000,000 each, and one to four branches per rule. The rule
matches when any branch matches. Each branch requires all of its one to three
terms. Supported category fields are `sportsbook`, `sport`, `league`, and
`market_family`, using exact equality. Advertised EV thresholds compare the
archived source percentage text to a quoted decimal in percentage points.
Use the exact names and values in the atlas. The following names are fictional.

```yaml
contract_version: 1
max_scan_rows: 10000
max_memberships: 10000
rules:
  - name: Book or totals at the declared EV levels
    parent:
      execution_status: paper
      product: fixed_odds
    branches:
      - - {dimension: sportsbook, operator: "==", value: Book}
        - {dimension: advertised_ev_percent, operator: ">", endpoint: "3", units: percentage_points}
      - - {dimension: market_family, operator: "==", value: total}
        - {dimension: advertised_ev_percent, operator: ">=", endpoint: "3", units: percentage_points}
```

Funding is `paper` or `real_money`. Products are `fixed_odds` or `exchange`.
To scope a parent to a saved filter, add its canonical `filter_id` inside
`parent`. The filter must be present in the pinned registry. Only resolved
attributions contribute to its parent. Wagers matching both branches appear
once in the rule and in both component descriptions. The complement is the
recorded parent minus the rule. Dates, unclear source classifications, and
wagers outside the source report limit the available conclusions.

The policy must be declared before reviewing the family's results. The tool
pins that policy to the publication. Prior exposure to the same history is an
analyst responsibility. The approximate cluster tests are exploratory, with
Holm at 0.05 over four slots per rule, including blocked slots. A directional
difference compares the rule with its complement. A positive difference can
coexist with a negative absolute return. Components have descriptive results.

## Publish and attach

Use the full report ID and a report whose optional sizing diagnostics stage
completed. Publish into a separate private directory.

```bash
poetry run python scripts/build_broad_discovery.py \
  --report-root data/processed/weekly_research \
  --run-id "$REPORT_ID" \
  --policy "$POLICY_FILE" \
  --output-root data/processed/broad_discovery
```

To attach a versioned R16 brief, supply `--brief-root`, `--brief-id` and
`--brief-version-id` together. The exact version must be tied to the same
report. The output retains the brief version ID and derived fit information,
including venue requests and the owner-reported access status. Keep the
result private. Free-text notes are not copied or used to generate predicates.
The builder preserves prior publications and writes a complete result
atomically. A budget failure exits before publishing results.

In [dashboard configuration](../DASHBOARD_WORKSPACE.md), set `evidence_root`
to the private directory and add the report-to-publication mapping.

```yaml
evidence_root: data/processed/broad_discovery
broad_discovery_publications:
  FULL_REPORT_ID: FULL_PUBLICATION_DIRECTORY_NAME
```

Select the attached report and open **Compare hypotheses → Broad hypotheses**,
or choose **Broad hypotheses** from the **Explore** sidebar with the task shell
disabled. Each rule keeps its declared funding, product and parent. Drill into
component and sizing evidence, recorded field coverage, brief fit when pinned,
and the full set of four tests per rule. The page reads archived results
and performs no evaluation on navigation. Remove the mapping to hide the view.
