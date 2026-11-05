"""Downloads from public sources: BTS, IEM METAR and TAF, AviationWeather.gov, FAA NAS status.

Everything that talks to a public API sits here so the etiquette rules (cache, sequential requests,
backoff, User-Agent) are enforced in one layer, not rediscovered by each caller.
"""
