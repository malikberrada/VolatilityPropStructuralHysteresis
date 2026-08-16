# Source archive cleanup audit

The supplied archive contained 430 ZIP entries and 90 top-level items, including the canonical source plus development artifacts.

Excluded from the clean public tree:

- `build/` and `src/vpsh.egg-info/`;
- `__pycache__/`;
- `.idea/`;
- nested `.zip`/`.rar` archives;
- `.bak` source copies;
- successive patch/hotfix directories (`v11`, `v12`, `v13`, `v14x`, etc.);
- obsolete rebuild scripts and one-off patch applicators;
- duplicate/intermediate paper files.

Retained:

- the final `src/vpsh/` implementation;
- final paper configuration;
- final SSRN paper PDF/DOCX;
- deterministic core tests;
- final follow-up H6/H7 utilities in a quarantined `research/` tree;
- H7-R planning utilities explicitly marked as incomplete for execution.

This cleanup does not rewrite historical scientific results; it removes redundant development state from the public repository surface.
