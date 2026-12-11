# ADR-001 — Keep Streamlit for the first task-oriented workspace

- State: accepted for the R12 implementation direction.
- Date and authority: 2026-12-11, owner walkthrough and authorization to merge after review in PR #45.
- Roadmap / requirement IDs: R11, REQ10. R12 implements the selected shell.
- Supersedes: none.

## Context and constraints

The owner needs a local-first research viewer with clear routes, consistent
scope, accessible controls and timely historical exploration. R07 supplies a
versioned context and verified handoffs. R10 supplies private CSV preview,
durable operations and explicit activation. The current dashboard already
verifies immutable artifacts and has interactive charts and accessible data
views. Its dense layout and manual discovery path are the observed problems.
One local owner and local artifacts describe the current operating assumption.
A hosted multiuser service, authorization model and deployment budget await R59.

## Options and decision

| Option | Benefits | Costs and limits |
| --- | --- | --- |
| Retain the current navigation | Lowest delivery cost and an immediate fallback | Key tasks remain scattered among views. It misses the R11 usability goal. |
| Incremental Streamlit shell | Reuses verified loaders, R10 controls and Python query/render tests. Can ship as a reversible local change. | Rerun latency and focus control need browser checks. Complex cross-filter interactions may need stronger client state or accessible control alternatives. |
| Python API and React | Greater control over focus, routing, client state, progressive loading and virtualized tables | Adds API contracts and serialization, browser build/dependency maintenance, access and data boundaries, and duplicated migration effort. The current task has no evidence that these costs are required. |

Use incremental Streamlit through the R12 shell and R13 chart contracts.
The [wireframes and scope contract](../roadmap/workspace-design.md) are portable
across frameworks. A second runtime prototype would be warranted if measured
accessibility, route behavior or latency could change the decision. Changing
runtime now would add a data boundary before validating the task hierarchy.

## Consequences, verification and rollback

R12 should adapt existing views and verified query contexts, restrict browser
state to supported scope, and retain a legacy entry point behind a reversible
local setting. Preserve configuration/publication versions and R10 report
activation. A rollback selects the old shell with the same reports and
permissions. No rewrite or new service is deployed by R11.

Revisit if the R12 pass cannot achieve reliable keyboard navigation or the
accepted latency/memory budget after profiling, or if R59 introduces justified
multiuser hosting/access needs. If revisited, compare the same report-selection
and cross-view cohort handoff against both frameworks. Compare file and API
lineage verification, reset/Back behavior, accessibility, latency, RSS,
maintenance and migration cost. Use the same fixture and acceptance budget.

[PR plan](../roadmap/pr-plans/R11.md) · [Architecture](../ARCHITECTURE.md) ·
[Shared context](../ANALYSIS_CONTEXT.md) · [R10 refresh](../DASHBOARD_REFRESH.md)
