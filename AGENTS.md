# Development rules

Read docs/SCIENTIFIC_SPEC.md, docs/NUMERICAL_CONVENTIONS.md and docs/IMPLEMENTATION_PLAN.md before changing numerical code.

- Keep the core independent of GraphAttention, training libraries and solver-specific formats.
- Use named SI fields; preserve source reference scales and normalization provenance. Do not infer missing metadata or clip invalid generated fields.
- Separate physical observables, numerical operators, statistics and comparisons. Do not add unused abstractions.
- For migrated metrics, retain legacy definitions, pin upstream paths and commit, and add regression tests before changing conventions.
- Require explicit integration measures; do not silently substitute equal node weights.
- Process ensembles lazily; avoid loading all snapshots when not required.
- Add analytical tests for every new numerical kernel. Distinguish tests run from tests merely added. Do not claim parity or physical validation without evidence.
- Record scientific changes in docs/TRACEABILITY.md and update milestone status only after verification.
- Do not modify GraphAttention as part of the extraction.
