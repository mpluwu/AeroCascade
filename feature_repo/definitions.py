"""Feast CLI entry point: the package's Feast objects over this checkout's data directory.

``feast apply`` imports every Python file here and registers the Feast objects it finds at module
level. The objects are built by the package, so ``cascade feast apply`` and the Feast CLI register
the same entities, views and service (chapter 04 section 11).
"""

from cascade.common.config import get_settings
from cascade.featurestore.store import objects

globals().update({str(item.name): item for item in objects(get_settings())})
