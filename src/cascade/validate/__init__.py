"""Great Expectations suites and the quarantine for rows that fail them.

Validation sits between ingest and the event log so a bad source file stops the pipeline before it
can reach features and models.
"""
