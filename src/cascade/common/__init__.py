"""Shared plumbing: config, UTC helpers, logging, IO, deterministic IDs, HTTP client, database.

These live in one place so that golden rules such as "UTC everywhere" and "deterministic IDs" have a
single implementation that every other package reuses instead of re-deriving.
"""
