# Day N — <topic>

_Phase <n> (<phase name>). Date: <YYYY-MM-DD>._

Standard daily doc. Copy this file to `dayN_<slug>.md` and fill every section. Keep it
honest — record what was simplified/deferred, not just what works.

---

## 1. Concept notes
- Core ideas in your own words; the one equation/diagram that matters; shapes.

## 2. Paper / report reading notes
> <Paper/report title, authors, year, link>
- Problem it solves · key method · why it matters for recsys/GPU/serving · one limitation.
- **Map paper → my implementation** (table: paper component → repo symbol).
- What my implementation simplifies vs the paper.
- **What I learned** (1 short paragraph, your voice).
- Follow-up questions for later days.

## 3. Implementation summary
- Files touched; key classes/functions; shapes in/out; correctness notes.

## 4. Test / profiling summary
- `pytest` result; properties independently verified; any GPU/throughput/memory numbers.

## OneTrans mapping
> North-star anchor — see [../papers/onetrans_master_note.md](../papers/onetrans_master_note.md).
- **Which part of OneTrans does today's concept explain?** (sequence tokens · feature tokens ·
  sequence-feature cross interaction · compression/shrinking · user memory · cache/serving ·
  calibration/GMV · data discipline)
- **What OneTrans / adaptation failure mode does this help diagnose?** (representation ·
  feature-interaction · cross-interaction · compression · cache/train-serve mismatch · slice
  regression · calibration · latency/p99/memory · heavy-vs-sparse / cold-vs-mature skew)
- **What repo module or toy experiment connects to this?**
- **What should I ask my mentor/team about this?** (add to the note's "Questions for team")

## 5. Limitations / deferred topics
- Honest list of what's not done yet and why.

## 6. Explain-back answers (optional but encouraged)
- 3–10 short Q&A to confirm understanding.

## 7. Commit status
- Ready / blocked; suggested commit message.
