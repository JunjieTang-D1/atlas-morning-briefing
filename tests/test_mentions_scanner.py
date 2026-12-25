# Copyright (c) 2026 Junjie Tang. MIT License. See LICENSE file for details.
"""Tests for mentions_scanner module. All API responses are mocked."""

from datetime import date, timedelta

import pytest
import requests

from scripts import mentions_scanner
from scripts.briefing_runner import BriefingRunner
from scripts.mentions_scanner import MentionsScanner

# Thursday; the newest day in the mocked replies is Tuesday, two days earlier
TODAY = date(2026, 12, 24)


class FakeResponse:
    def __init__(self, payload=None, status=200):
        self.payload = payload
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} error", response=self)

    def json(self):
        return self.payload


def days_ending(last, count=7):
    return [last - timedelta(days=offset) for offset in range(count - 1, -1, -1)]


def mentions_reply(values, last=TODAY - timedelta(days=2)):
    series = [
        {"date": day.isoformat(), "value": value}
        for day, value in zip(days_ending(last, len(values)), values)
    ]
    return FakeResponse({"success": True, "data": {"kind": "mentions", "series": series}})


def tone_reply(value, label, day=TODAY - timedelta(days=2)):
    series = [{"day": day.isoformat(), "value": value, "label": label}]
    return FakeResponse({"success": True, "data": {"series": series}})


@pytest.fixture
def api(monkeypatch):
    """Route mocked replies by (endpoint, ticker) and record every request."""
    replies = {}
    calls = []

    def fake_get(url, headers=None, params=None, timeout=None):
        endpoint = url.rsplit("/", 1)[-1]
        calls.append((endpoint, dict(params), dict(headers)))
        return replies[(endpoint, params["identifier"])]

    monkeypatch.setattr(mentions_scanner.requests, "get", fake_get)
    return replies, calls


def scan(symbols, today=TODAY, **kwargs):
    scanner = MentionsScanner("test-key", symbols, request_delay=0, today=today, **kwargs)
    return scanner.scan()


class TestScan:
    def test_busy_ticker_gets_tone_for_the_same_day(self, api):
        replies, calls = api
        # Wed..Tue, the weekend is quiet
        replies[("get_chart_data", "AAA")] = mentions_reply([100, 110, 90, 20, 10, 100, 300])
        replies[("get_market_index", "AAA")] = tone_reply(72, "Bullish")

        [row] = scan(["AAA"])

        assert row == {
            "symbol": "AAA",
            "date": "2026-12-22",
            "mentions": 300,
            "usual": 100,
            "above_usual": True,
            "tone": "Bullish (72/100)",
        }
        assert calls[0][1] == {"class": "stock", "identifier": "AAA", "kind": "mentions", "days": 7}
        assert calls[1][1] == {"class": "stock", "identifier": "AAA", "days": 7}
        assert calls[0][2] == {"Authorization": "Bearer test-key"}

    def test_quiet_ticker_costs_one_request(self, api):
        replies, calls = api
        replies[("get_chart_data", "AAA")] = mentions_reply([100, 110, 90, 20, 10, 100, 105])

        [row] = scan(["AAA"])

        assert row["above_usual"] is False
        assert [c[0] for c in calls] == ["get_chart_data"]

    def test_etfs_are_requested_as_etf(self, api):
        replies, calls = api
        replies[("get_chart_data", "SPY")] = mentions_reply([50] * 7)

        scan(["spy"], etfs=["SPY"])

        assert calls[0][1]["class"] == "etf"

    def test_small_counts_are_not_called_busy(self, api):
        replies, _ = api
        replies[("get_chart_data", "AAA")] = mentions_reply([1, 1, 1, 0, 0, 1, 6])

        [row] = scan(["AAA"])

        assert row["above_usual"] is False

    @pytest.mark.parametrize("offset", range(7))
    def test_weekend_drop_never_looks_like_a_spike(self, api, offset):
        replies, _ = api
        last = date(2026, 12, 16) + timedelta(days=offset)
        values = [200 if day.weekday() < 5 else 30 for day in days_ending(last)]
        replies[("get_chart_data", "AAA")] = mentions_reply(values, last=last)

        [row] = scan(["AAA"], today=last + timedelta(days=2))

        assert row["above_usual"] is False
        if last.weekday() < 5:
            assert row["usual"] == 200
        else:
            assert row["usual"] is None

    def test_null_days_are_not_counted_as_zero(self, api):
        replies, _ = api
        # latest day and one day in the middle are unknown
        replies[("get_chart_data", "AAA")] = mentions_reply([100, None, 90, 20, 10, 110, None])

        [row] = scan(["AAA"])

        assert row["date"] == "2026-12-21"
        assert row["mentions"] == 110
        assert row["usual"] is None  # only two earlier weekdays are known

    def test_today_is_ignored_because_the_day_is_not_over(self, api):
        replies, _ = api
        replies[("get_chart_data", "AAA")] = mentions_reply([100] * 6 + [5], last=TODAY)

        [row] = scan(["AAA"])

        assert row["date"] == "2026-12-23"

    def test_null_tone_is_reported_as_unknown(self, api):
        replies, _ = api
        replies[("get_chart_data", "AAA")] = mentions_reply([100, 100, 100, 9, 9, 100, 400])
        replies[("get_market_index", "AAA")] = tone_reply(None, None)

        [row] = scan(["AAA"])

        assert row["tone"] == "too few posts to tell"

    def test_failed_tone_request_keeps_the_count(self, api):
        replies, _ = api
        replies[("get_chart_data", "AAA")] = mentions_reply([100, 100, 100, 9, 9, 100, 400])
        replies[("get_market_index", "AAA")] = FakeResponse(status=500)

        [row] = scan(["AAA"])

        assert row["mentions"] == 400
        assert row["tone"] == "not available"

    def test_ticker_without_data_is_left_out(self, api):
        replies, _ = api
        replies[("get_chart_data", "AAA")] = FakeResponse(status=422)
        replies[("get_chart_data", "BBB")] = mentions_reply([40] * 7)

        assert [row["symbol"] for row in scan(["AAA", "BBB"])] == ["BBB"]

    # Statuses and error codes as the API returns them
    @pytest.mark.parametrize(
        "status, code, expected",
        [
            (401, "invalid_api_key", "did not accept the key"),
            (403, "tier_restricted", "does not include that many days, use 7 or fewer"),
            (429, "credits_exhausted", "no requests left for now"),
            (429, "rate_limited", "no requests left for now"),
        ],
    )
    def test_refused_key_stops_further_requests_and_says_why(self, api, status, code, expected):
        replies, calls = api
        body = {"success": False, "error": {"code": code, "message": "server text"}}
        replies[("get_chart_data", "AAA")] = FakeResponse(body, status=status)
        scanner = MentionsScanner("test-key", ["AAA", "BBB", "CCC"], request_delay=0, today=TODAY)

        assert scanner.scan() == []
        assert len(calls) == 1
        assert expected in scanner.problem

    def test_days_from_the_config_are_requested(self, api):
        replies, calls = api
        replies[("get_chart_data", "AAA")] = mentions_reply([40] * 30)

        scan(["AAA"], days=30)

        assert calls[0][1]["days"] == 30

    def test_unknown_window_is_rejected(self):
        with pytest.raises(ValueError, match="mentions.days"):
            MentionsScanner("test-key", ["AAA"], days=10)


ROWS = [
    {"symbol": "AAA", "date": "2026-12-22", "mentions": 300, "usual": 100,
     "above_usual": True, "tone": "too few posts to tell"},
    {"symbol": "BBB", "date": "2026-12-22", "mentions": 105, "usual": 100,
     "above_usual": False, "tone": None},
    {"symbol": "CCC", "date": "2026-12-20", "mentions": 12, "usual": None,
     "above_usual": False, "tone": None},
]


@pytest.fixture
def runner():
    config = {
        "arxiv_topics": [],
        "stocks": ["AAA"],
        "bedrock": {"enabled": False},
    }
    return BriefingRunner(config=config, dry_run=True)


class TestBriefingBlock:
    def test_block_appears_without_stock_quotes(self, runner):
        md = runner.generate_markdown_briefing([], [], [], [], [], mentions=ROWS)

        assert "## Mentions of Your Tickers" in md
        assert "| **AAA** | 300 on 2026-12-22 | 100 | too few posts to tell |" in md
        assert "Not well above usual: BBB (105 on 2026-12-22)" in md
        assert "Not compared: CCC (12 on 2026-12-20)" in md

    def test_no_table_when_nothing_is_busy(self, runner):
        md = runner.generate_markdown_briefing([], [], [], [], [], mentions=ROWS[1:])

        assert "| Ticker |" not in md

    def test_block_is_skipped_without_key(self, runner, monkeypatch):
        monkeypatch.delenv("ASSETFEED_API_KEY", raising=False)
        monkeypatch.setattr(mentions_scanner.requests, "get", pytest.fail)

        assert runner.run_mentions_scan() == []
        assert runner.errors == []

    def test_refused_key_is_listed_in_the_briefing(self, runner, api, monkeypatch):
        replies, _ = api
        monkeypatch.setenv("ASSETFEED_API_KEY", "test-key")
        replies[("get_chart_data", "AMZN")] = FakeResponse(
            {"success": False, "error": {"code": "credits_exhausted"}}, status=429
        )
        runner.config["stocks"] = ["AMZN"]

        mentions = runner.run_mentions_scan()
        md = runner.generate_markdown_briefing([], [], [], [], [], mentions=mentions)

        assert "this key has no requests left for now" in md
