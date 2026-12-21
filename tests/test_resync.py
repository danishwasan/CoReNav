"""Receiver-time re-synchronisation event (GNSS-SDR), incl. staggered restart."""
from types import SimpleNamespace as O

from corenav.nav.ekf import is_resync_event


def rows(prns):
    return [O(prn=p, rho=2.0e7) for p in prns]


def test_simultaneous_restart_after_gap():
    starts = {p: 10.4 for p in range(1, 6)}
    assert is_resync_event(10.4, rows(range(1, 6)), 10.0, starts, 0.15)


def test_staggered_restart_ds8():
    # one channel returns 0.1 s before the others (TEXBAT ds8, TOW 477934.3)
    starts = {1: 10.3, 2: 10.4, 3: 10.4, 4: 10.4, 5: 10.4}
    assert is_resync_event(10.4, rows(range(1, 6)), 10.0, starts, 0.15)


def test_no_event_without_gap_or_with_a_continuing_channel():
    starts = {p: 10.4 for p in range(1, 6)}
    assert not is_resync_event(10.4, rows(range(1, 6)), 10.3, starts, 0.15)   # no gap
    starts[3] = 5.0                                                              # channel 3 kept tracking
    assert not is_resync_event(10.4, rows(range(1, 6)), 10.0, starts, 0.15)
