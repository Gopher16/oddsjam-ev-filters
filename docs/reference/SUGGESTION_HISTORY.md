# Suggestion history and paper-study handoff

Use R19 to record how a published [research queue](RESEARCH_QUEUE.md) idea
was reviewed and, when its rule and configuration are supported, connect it
to the existing paper-study workflow. Use the same private decision
journal for suggestions, proposal review and experiment registration. Older
proposal decisions keep their existing format and behavior.

## Save and review an exact suggestion

Save a revision using the report ID, both immutable publication directories,
and the full `candidate_id` in the research queue. Choose a stable lowercase
key such as `exchange-review`, and record the reviewer and reason.

```bash
poetry run python scripts/manage_research_suggestions.py --register "$DECISIONS" save \
  --key exchange-review --actor "$REVIEWER" --rationale "Review this published candidate" \
  --report-root "$REPORTS" --run-id "$REPORT_ID" --broad "$R17" --queue "$R18" \
  --candidate-id "$RULE_ID"
```

Optional `--brief-root`, `--brief-id` and `--brief-version-id` pin the
exact brief already named by the R17 publication. The suggestion contains
the version reference and derived fit; the linked brief store retains
private answers. To record a later revision with the same stable key, supply
`--expected-event` with the latest suggestion event ID and point to the
updated evidence. Identical revisions are rejected.

```bash
poetry run python scripts/manage_research_suggestions.py --register "$DECISIONS" review \
  --key exchange-review --expected-event "$CURRENT_EVENT_ID" --action defer \
  --actor "$REVIEWER" --rationale "Wait for sufficient decision-time quote evidence"

poetry run python scripts/manage_research_suggestions.py --register "$DECISIONS" list \
  --key exchange-review
```

The supported dispositions are `reject`, `defer`, `no-change` and
`modify`. A modify decision records intent. Publish any changed rules or
guidance through the upstream stage before saving a new version.

## Connect a paper definition

First create and publish an exact [configuration-bound definition](../PROSPECTIVE_PAPER_DEFINITIONS.md)
using the existing prospective workflow. The reviewed suggestion must come
from the pinned queue selection. Its definition must support the exact
AND rule, economic scope, archived parent and matching wagers, and have a
ready configuration sheet and matching effective baseline. A global rule
can be linked if the supported definition's full historical parent and
matching wagers are identical to the published global comparison. Compound
OR rules remain reviewable pending a prospective contract that can represent
them. These gates prevent an unverified translation from becoming the
definition of a study.

```bash
poetry run python scripts/manage_research_suggestions.py --register "$DECISIONS" link \
  --key exchange-review --expected-event "$CURRENT_EVENT_ID" --actor "$REVIEWER" \
  --rationale "Verified the exact paper rule and baseline" \
  --definitions "$DEFINITION_PUBLICATION" --definition-register "$DEFINITION_REGISTER" \
  --version-id "$DEFINITION_VERSION" --discovery "$WITHIN_FILTER_DISCOVERY" \
  --configuration "$PARAMETER_SHEETS" --experiments "$EXPERIMENTS"
```

Link before approving a proposal. Use that same definition publication with
the existing definition proposal, human approval, and experiment commands.
The approval pins the handoff. Registration and first launch recheck it.
A newer suggestion or definition invalidates pending approval for the older
handoff. An existing launched study keeps its original recorded scope.
When a linked definition becomes stale, use a new verified definition and
a newly recorded review revision before creating the replacement proposal.

## Read the history in the dashboard

In the trusted local dashboard YAML, configure `suggestion_journal_root`
to the same private decision journal and optionally set
`suggestion_experiment_root` to the existing experiment journal. Open
**Compare hypotheses → Suggestion history**. Choose a suggestion and
revision to see human rationale, the exact source report, a field-by-field
revision diff, and any linked configuration, approval or study. Removing
the suggestion mapping hides the view. The dashboard reads existing
journals without writing transitions or accessing venue accounts.
