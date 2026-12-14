# Active studies and operator decisions

Enable `workspace_shell: true` and `study_stages: true` in the trusted
dashboard YAML. Attach a matching paper-definition publication and optionally
an exact prospective report and lifecycle report. Open **Active studies**.
The sidebar funding and product select the historical evidence for paper
definitions. Confirmed filter configurations show the separately pinned
lifecycle publication's own scope and cutoff.

The paper stage follows the exact version's evidence. A legacy definition
without a pinned configuration is a draft. A configuration-bound definition
can be reviewed. An attached registration carries the explicit approval and
still awaits a recorded launch. An optional `suggestion_journal_root` can
also show current R19 approvals before a registration is included in a report.
After launch, operational transitions govern Active, Paused, Awaiting outcomes
and Closed. An outstanding scheduled review can make a running or
awaiting-outcomes study Review due. Paused studies display their due date
without changing stage. A review date alone never launches a study.

The configuration cards identify operator-confirmed applications and separate
TEST and PROD. A recorded review can call for a pause or rollback, while the
stage still follows the confirmed application history. A pilot expiry prompts
review and does not assert external retirement. Previous periods stay
inspectable. Pending and unavailable evidence remain visible.

Enable [study review](STUDY_REVIEW.md) for linked trends, support and pinned
review evidence.

## Record an operator decision for a paper TEST

First use the existing `ENROLL` command to record the decision-time observation,
stable identity, exact parent membership, feature timestamps and quote. This
is required for a pass as well as for a paper execution. During that same
active capture period and before the event starts, save a decision payload.
For example, an execution can use:

```json
{
  "definition_version_id": "exact-definition-version-id",
  "enrollment_id": "existing-prospective-enrollment-id",
  "decision": "paper_execute",
  "kelly_stake_usd": 12,
  "checked_capacity_usd": 4,
  "evidence_reference": "decision-time quote and capacity observation"
}
```

Use `"decision": "pass"` for a TEST pass. Omit Kelly or capacity when unknown.
The Kelly recommendation is required for a recorded paper execution. Capacity
is the operator's decision-time observation in USD, including zero when
verified; leave it unknown when the quote cannot be checked. Neither amount
attests to a funded fill.

```bash
poetry run python scripts/manage_experiments.py --register "$EXPERIMENT_REGISTER" event \
  --experiment-id "$EXPERIMENT_ID" --kind RECORD_PAPER_DECISION \
  --payload "$DECISION_JSON" --expected-event-id "$EXPERIMENT_HEAD" \
  --actor "$REVIEWER" --rationale "Explain the decision in plain language"
```

Use `inspect` to find the current event ID and verify the saved decision.
The writer rejects stale heads, duplicate decisions, capture during a pause,
late records, and wrong versions. The decision adds no new enrollment, settlement
or tracker record. The study's published hypothetical returns still follow its
preregistered standardized stake. The overview shows the number of recorded
decisions among enrolled observations. The total number of opportunities,
including unrecorded passes, remains unknown.

## Optional local PROD pass note

Keep PROD passes out of Bet Tracker. If a local note is useful, explicitly use
`manage_filter_lifecycle.py record --kind LOCAL_PROD_PASS` with the current
journal head, actor and rationale. Supply a JSON payload containing
`application_id`, `observation_key`, `observed_at_utc`, `event_start_utc`
and `evidence_reference`. The applied configuration must be the current
operator-confirmed PROD version and the event must still be in the future.
Keep the journal and its immutable audit publication private. The note does
not join monitoring executions or funded economics.

Republish via `build_experiment_report.py` and `build_filter_lifecycle_report.py`
as applicable, then explicitly repin the dashboard attachment paths. Existing
reports stay readable; older prospective publications predate decision
coverage. Disable `study_stages` or pin an earlier publication to return to
the prior presentation or evidence.
