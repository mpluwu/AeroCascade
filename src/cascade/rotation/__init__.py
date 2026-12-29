"""Aircraft rotation: linking one tail's consecutive legs into chains and computing turn times.

Delay propagates along these chains, so they are the structural core of what Cascade predicts and
are kept separate from the features computed on top of them.
"""
