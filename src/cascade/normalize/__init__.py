"""Turns raw flights, METAR and TAF into typed tables with tz-aware UTC timestamps and OOOI times.

BTS reports local clock times, so this is where they become UTC. Everything downstream can then
compare timestamps across airports and time zones without knowing about local time.
"""
