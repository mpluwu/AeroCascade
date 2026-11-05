"""Shared pytest setup.

Hypothesis picks random examples by default, so a run could fail once and then pass on a rerun with
no code change. Loading a derandomized profile here makes every property test reproducible, which
is what golden rule 5 (determinism) asks of the test suite too.
"""

from hypothesis import settings

settings.register_profile("cascade", derandomize=True)
settings.load_profile("cascade")
