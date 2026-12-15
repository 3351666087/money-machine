import datetime as dt

from moneymachine import optpaper as O

UTC = dt.timezone.utc


def test_friday_0800_and_first_roll_waits_for_next_friday(tmp_path, monkeypatch):
    tue = dt.datetime(2026, 12, 15, 9, 0, tzinfo=UTC)
    assert O.fridays_0800(tue) == int(dt.datetime(2026, 12, 11, 8, tzinfo=UTC).timestamp() * 1000)
    assert O.fridays_0800(dt.datetime(2026, 12, 18, 7, 59, tzinfo=UTC)) == O.fridays_0800(tue)
    monkeypatch.setattr(O, "DIR", tmp_path)
    calls = []

    def fake_roll(self, http, now):
        calls.append("roll")
        self.s["last_roll"] = O.fridays_0800(now)

    monkeypatch.setattr(O.Book, "roll", fake_roll)
    monkeypatch.setattr(O.Book, "mark", lambda self, http, now: calls.append("mark"))
    b = O.Book()
    b.s["started"] = int(tue.timestamp() * 1000)
    b.save()
    O.run_once(tue)                                                     # started Tuesday: no roll for last Friday
    O.run_once(dt.datetime(2026, 12, 18, 8, 5, tzinfo=UTC))             # inside the 10-minute delay
    assert "roll" not in calls
    O.run_once(dt.datetime(2026, 12, 18, 8, 15, tzinfo=UTC))
    O.run_once(dt.datetime(2026, 12, 18, 9, 15, tzinfo=UTC))            # same Friday again: no second roll
    assert calls.count("roll") == 1


def test_bs_put_intrinsic_at_expiry():
    assert O.bs_put(90.0, 100.0, 0.0, 0.5) == 10.0
    assert 0 < O.bs_put(100.0, 90.0, 7 / 365, 0.6) < 1.0
