# Open questions / discussion points for Novi (running list)

Collected as we go; will be finalized in Phase 6.

1. **α mismatch**: paper's Table 2 uses α=0.3 as the default; the public code (`run_misob.py:377`) hardcodes α as `0.2`, with no CLI/config exposure at all. Was 0.2 an earlier/different run's setting, or a leftover from tuning? See `NOTES/phase3.md`.

2. **`burden_by_group` reporting metric vs. paper's `B^s` (Eq. 3)**: the code's logged per-group burden (`run_misob.py:509`, `:848`) is a mean over *all* instances in a group (including `Y=0`), which algebraically equals `B^s × P(Y=1|S=s)` rather than `B^s` itself — an extra base-rate factor creeps in. Training-time weighting (Eq. 4) is unaffected by this, only the reported/logged per-group burden metric. Worth asking whether this was intentional (e.g. a deliberate population-normalized variant) or an oversight, and whether it could shift which group looks "worst" in practice. See `NOTES/phase4.md`.
