"""The BentoML scoring service, its request and response schemas, and the model manager.

Serving reads models through registry aliases, so a champion can be promoted or rolled back without
redeploying the service.
"""
