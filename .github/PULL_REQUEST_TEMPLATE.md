## Summary
Briefly describe your change.

## Verification Checklist
- [ ] `python -W error::SyntaxWarning -m compileall -q benchmarks demos docs tests .` passes
- [ ] `pytest tests/ -q` passes (including `test_retraction_residue.py` & `test_count_consistency.py`)
- [ ] `git ls-files *.md` passes all honesty & canonical-count gates
