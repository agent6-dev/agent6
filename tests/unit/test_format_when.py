# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A listing's time tells its year when it is not this one."""

from __future__ import annotations

import time

import pytest

from agent6.viewmodel import format


def _epoch(year: int, month: int) -> float:
    """Return 04:00 local time on the month's twelfth day."""
    return time.mktime((year, month, 12, 4, 0, 0, 0, 0, -1))


@pytest.mark.parametrize("short", [False, True])
@pytest.mark.parametrize("offset", [-1, 1])
def test_a_time_of_another_year_is_its_date_with_the_year(offset: int, short: bool) -> None:
    """Three commits of three years each read `11-12 04:00`."""
    year = time.localtime().tm_year + offset
    assert format.format_when(_epoch(year, 11), short=short) == f"{year}-11-12"


def test_a_time_of_this_year_reads_without_the_year() -> None:
    now = time.localtime()
    month = 2 if now.tm_mon == 1 else 1  # a day that is not today
    assert format.format_when(_epoch(now.tm_year, month)) == f"{month:02}-12 04:00"
    assert format.format_when(_epoch(now.tm_year, month), short=True) == f"{month:02}-12"
    assert format.format_when(time.mktime(now)) == time.strftime("%m-%d %H:%M", now)
    assert format.format_when(time.mktime(now), short=True) == time.strftime("%H:%M", now)
