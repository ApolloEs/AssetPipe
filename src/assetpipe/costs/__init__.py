"""What things cost: dollars written with each cost event, and what pages work out from them.

- prices: an API call's dollars, from prices.yaml.
- gpu: a GPU event's dollars, from the open session's $/h.
- report: per job, asset, session, stage and day, worked out when a page is
  shown, never stored. A session's overhead (its charge beyond its tasks' GPU
  time) is shared among the jobs it served, by their GPU-seconds.
"""
