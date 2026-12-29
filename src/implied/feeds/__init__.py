"""Dated reference-data feeds (F1): the underlying's value as of a task date, built to be leak-proof.

Nothing here is wired into prompts, scoring or any existing database. Feed values live only in a separate
``feeds.db``; policy-side reads go through :class:`implied.feeds.store.FeedView`, which follows
``forecaster.world.View``: it holds an ``as_of`` and raises ``LeakError`` for any later time.
"""
