"""Long-running workers: processor, scorer, label sink and live pollers.

These are thin loops around ``cascade.features`` and the serving API. They own message handling and
failure recovery but no feature logic, which keeps batch and streaming results identical.
"""
