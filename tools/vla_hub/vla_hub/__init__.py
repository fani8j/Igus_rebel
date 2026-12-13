"""vla_hub: catalog backend (datasets, models, inference runs, reports) for the VLA web UI.

Pure Python: no ROS, no HTTP.  Entry point for a server is ``vla_hub.catalog.Catalog``.
The data trees are read-only; the only writes go to the store directory (see ``vla_hub.store``).
"""
