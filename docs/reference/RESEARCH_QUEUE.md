# Research queue

R18 selects a small prospective review queue from one verified
[broad discovery publication](BROAD_DISCOVERY.md). It keeps the original
rule, component, parent, and correction family. A slot can remain open
when a rule lacks historical support, accessible venue scope, review time
or sufficient distinction from a selected proposal.

A proposal must satisfy the published R17 support policy and have positive
absolute returns and positive corrected contrasts for both return measures.
Queue preferences then affect which qualifying proposals are shown. The
queue compares shared eligible wagers and recorded event-proxy groups
within the same report. Event groups can be shared across products, so the
overlap audit compares exposure without pooling product economics.
Equivalent and nested eligible wager sets are flagged, and any pair
meeting the declared wager or event Jaccard limit is redundant for selection.
Recorded activity describes the source sample. Review minutes are owner
estimates and scanner supply remains unverified.

## Set operating preferences

A minimal local policy can set `contract_version: 1`. Defaults reserve
three slots, balanced scope and an overlap limit of 0.50. Unknown access
blocks selection. Set 1–3 slots and use a scoped venue-access statement.
A review estimate and any guidance are keyed by the full `candidate_id`
in the upstream R17 `results.json`. The IDs below are placeholders.

```yaml
contract_version: 1
slots: 3
max_review_minutes: 40
overlap_limit: 0.50
breadth: balanced
venue_access:
  Demo Book:
    status: reported_access
    reference: Fictional owner review fixture
review_minutes:
  "rule:FULL_R17_RULE_ID": 15
guidance:
  "rule:FULL_R17_RULE_ID":
    - kind: manual
      status: owner_heuristic
      trigger: Quote changes during review
      response: Hold the observation for another review
      observations: Decision-time quote and timestamp
      missing: Record the unavailable observation
      reference: Fictional prospective owner statement
defer: []
```

Venue access can be `reported_access` or `unavailable`. The analysis
checks recorded venue coverage independently. Each branch needs an exact
venue for selection. A supplied review time limit makes an estimate
necessary for selection. Use `defer` with exact rule IDs for ideas already
covered by another study. A custom card can be `manual` or `discretionary`.
Its status is `owner_heuristic` or `prospective_hypothesis`. The source
report cannot measure the historical effects of new manual guidance.
The exact historical predicate is shown as proposed scanner scope, with
scanner implementation and owner setup review still required.

## Publish and review

```bash
poetry run python scripts/build_research_queue.py \
  --report-root data/processed/weekly_research \
  --run-id "$REPORT_ID" \
  --broad-publication "$R17_PUBLICATION" \
  --policy "$QUEUE_POLICY" \
  --output-root data/processed/research_queues
```

Optionally supply `--brief-root`, `--brief-id` and `--brief-version-id`
together to use capacity and breadth from the exact R16 version pinned by
R17. Positive brief capacity limits tighten the policy. An explicit
policy breadth preference takes precedence. The brief's published fit is
shown alongside proposals. Notes remain private, and the queue uses no
free-text conversion to executable rules.

Configure both verified attachments relative to the same `evidence_root`.

```yaml
evidence_root: data/processed
broad_discovery_publications:
  FULL_REPORT_ID: broad_discovery/FULL_R17_PUBLICATION_ID
research_queue_publications:
  FULL_REPORT_ID: research_queues/FULL_R18_PUBLICATION_ID
```

Select the report and open **Compare hypotheses → Research queue**. Inspect
a proposal to review its scope, historical comparisons, venue and access
coverage, overlap with comparable proposals, and prospective scanner/manual
guidance. **Open this rule in Broad hypotheses** opens the exact historical
rule. Remove the queue mapping to hide the view. The publication and
dashboard are read-only with respect to studies and external settings.
