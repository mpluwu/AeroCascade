"""Cascade: a weather-aware flight-delay propagation risk platform on public US data.

The package is one installable unit shared by several images. Each image installs only the extras
it needs, so nothing here or in a subpackage ``__init__`` may import a heavy library: an image with
only the base dependencies must still be able to import ``cascade`` and run ``cascade --help``.
"""

__version__ = "0.1.0"
