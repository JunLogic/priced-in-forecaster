"""The time machine: replay a forecast week by week through 2026 with only what was known on each date.

Design and rules: ``docs/method/TIME_MACHINE.md``. Steps, each its own command (``python -m implied.method.replay.<module>``):
``choose`` (which questions), ``inputs`` (what the model sees on each date, frozen), ``run`` (the local model, through the GPU queue),
``score`` (compare with the market and the outcome), ``page`` (the web page).
"""
