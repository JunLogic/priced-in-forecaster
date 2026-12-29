"""Dataset of resolved questions for training a small model on real outcomes (docs/model/DATASET_SPEC.md).

* ``rules``: the fixed constants, hashing, topics and dates of the plan.
* ``source``: reads the databases (read-only) into a :class:`~implied.outcomes.source.World`. Excluded events never get a settlement.
* ``links``: which events are the same question or hang on the same fact.
* ``select``: which events, markets and dates become rows. Never looks at an outcome or a price.
* ``facts``: everything a row shows, each fact with the time it became known.
* ``related`` / ``news``: prices of other questions, and headlines.
* ``build``: the whole build and its manifest. ``checks``: the leak checks on a finished build.
* ``load``: the only way in for trainers. It refuses the locked test labels.
"""
