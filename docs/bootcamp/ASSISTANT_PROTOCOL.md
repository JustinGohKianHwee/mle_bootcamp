# Assistant Protocol (Claude + ChatGPT)

Two assistants share this repo. This protocol keeps them from drifting.

## Source of truth
1. [ROADMAP.md](ROADMAP.md) — canonical roadmap & phase boundaries.
2. [STATE.md](STATE.md) — current phase/day, what's done, open decisions.
3. [DAILY_LOG.md](DAILY_LOG.md) — chronological history.

Both assistants **read all three before acting** and keep STATE/DAILY_LOG updated.

## Roles
- The **human writes foundational code first** (manual-first rule in ROADMAP).
- Assistants act as **reviewers/mentors**: explain, point to the buggy line, suggest
  tests, quiz. **No full rewrites of foundational code unless the human explicitly says**
  "write it" / "give me the full patch" / "show the solution".
- Plumbing (docs, configs, test scaffolds, scripts) may be written directly.

## Handoff between assistants
- When ending a session, produce a **HANDOFF SUMMARY** (see template below) and update
  STATE.md + DAILY_LOG.md so the other assistant can resume cold.
- The other assistant should reconcile its plan to ROADMAP/STATE, not invent a new one.

## Avoiding drift
- One roadmap only (this folder). Don't create competing plans elsewhere.
- One package layout. If you add code, follow the existing tree or raise it as a decision
  in STATE.md "Known drift" — don't silently fork structure.
- Convert relative dates to absolute. Record decisions, not just code.

## Handoff summary template
```
Current repo state: ...
Canonical roadmap confirmed: ...
Current day: ...
Implementation status: <component>: ...
Tests present / missing: ...
Environment status: ...
Docs/roadmap status: ...
Actions taken: ...
Open questions / decisions: ...
Next recommended step: ...
```

## Per-day documentation pattern (required from Day 3 on)
Every working day produces `docs/bootcamp/dayN_<slug>.md` from
[DAY_TEMPLATE.md](DAY_TEMPLATE.md), containing:
1. Concept notes
2. Paper/report reading notes (incl. paper→implementation mapping + "what I learned")
3. Implementation summary
4. Test/profiling summary
5. Limitations / deferred topics
6. Explain-back answers
7. Commit status

Also update STATE.md (current position) and prepend a DAILY_LOG.md entry. Backlog: Day 1
(Attention Is All You Need) and Day 2 paper notes are not yet written.

## Review checklist (from CLAUDE.md)
tensor shapes · masks (causal/padding, `-inf`, off-by-one) · numerical stability ·
train/eval mismatch · data leakage · metric correctness · memory (16 GB) ·
inference implications.
