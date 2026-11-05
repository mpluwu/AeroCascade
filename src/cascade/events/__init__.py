"""The time-ordered event log: envelope and payload schemas, builder, bus and replay.

Every record is stamped with ``available_at``, the moment it could have been known. That single
field is what makes point-in-time correctness checkable, and the bus abstraction lets the same log
drive both in-memory tests and a real Kafka replay.
"""
