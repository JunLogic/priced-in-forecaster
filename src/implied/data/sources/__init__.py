"""Venue adapters. Each exposes ``parse_market`` (pure, fixture-tested) and a client."""

from . import kalshi, polymarket
from .base import HttpClient, HttpError

__all__ = ["HttpClient", "HttpError", "kalshi", "polymarket"]
