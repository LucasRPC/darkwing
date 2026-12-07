---
name: systematic-debugging
description: Root-cause-first debugging protocol: reproduce first, trace the exact failing code path, apply a minimal fix, and verify with a regression test.
---

# Systematic Debugging

1. **Reproduce first**: Run the exact failing test or minimal reproducer via `terminal`.
2. **Locate the root cause**: Use `search_files(target='symbols')` and targeted `read_file` to inspect the failing function and its callers.
3. **Fix cleanly**: Apply the smallest atomic `patch` that fixes the root cause (not a superficial workaround).
4. **Verify**: Re-run the failing test and surrounding suite to confirm zero regressions.
