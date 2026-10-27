# Changelog 2026-10-27

- **rules_v5p (perception, no truth leak) finished** (2026-10-26 22:24, one attempt): results ledger R34. Nearest-first 51.0% within 243 s (full knowledge 80.5%); all rules tied with nearest-first, random included. Removing the leak changed nothing measurable, so the extra failures are not from the leak (most likely contacts plus failed-pose masking). Budget stays 243 s for both conditions.
- **Perception demonstrations get their own file** `demos_nearest_v8p.npz`: with the shared name, `--perception --collect-demos` would have resumed the full-knowledge file and recorded nothing. `check_imitation` extended. All 31 checks pass; install rebuilt.
