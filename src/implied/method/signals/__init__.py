"""Method v1 signals: priors and evidence sizes learned from markets and outcomes (DESIGN_method_v0.md, signals 2-4).

``base_rate``: the base-rate service (signal 3), read from a small committed table. ``build_base_rates``: the
builder of that table, which reads the market databases (never imported by the service).
"""
