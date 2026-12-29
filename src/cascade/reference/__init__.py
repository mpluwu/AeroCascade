"""Airport reference data and the airport-to-weather-station mapping.

The mapping is its own package because flights and METAR only join through it: an airport that does
not map to a station silently loses all of its weather features.
"""
