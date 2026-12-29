"""Windows portability: date formatting must match the old glibc "%-d" output byte for byte.

The old code used strftime("%-d ...") (glibc/BSD only; Windows raises ValueError). These strings
reach prompts (synthetic market titles) and app answers, so any change would silently alter
prompts across platforms and would need a PROMPT_VERSION bump.
"""

import sys
from datetime import datetime, timezone

import pytest

from implied.app.pipeline import _fmt_rung
from implied.forecaster.synthetic import _fmt

DATES = [
    (datetime(2026, 1, 1, tzinfo=timezone.utc), "January 1, 2026", "1 Jan 2026"),
    (datetime(2026, 7, 5, tzinfo=timezone.utc), "July 5, 2026", "5 Jul 2026"),
    (datetime(2026, 9, 9, 23, 59, tzinfo=timezone.utc), "September 9, 2026", "9 Sep 2026"),
    (datetime(2026, 10, 10, tzinfo=timezone.utc), "October 10, 2026", "10 Oct 2026"),
    (datetime(2026, 12, 31, tzinfo=timezone.utc), "December 31, 2026", "31 Dec 2026"),
    (datetime(2027, 2, 28, 12, tzinfo=timezone.utc), "February 28, 2027", "28 Feb 2027"),
]


@pytest.mark.parametrize("dt,long_form,rung_form", DATES)
def test_date_formats_match_old_glibc_output(dt, long_form, rung_form):
    assert _fmt(dt).encode() == long_form.encode()
    assert _fmt_rung(dt.timestamp(), "date").encode() == rung_form.encode()
    if sys.platform != "win32":  # where "%-d" exists, compare with the old format string itself
        assert _fmt(dt) == dt.strftime("%B %-d, %Y")
        assert _fmt_rung(dt.timestamp(), "date") == dt.strftime("%-d %b %Y")
