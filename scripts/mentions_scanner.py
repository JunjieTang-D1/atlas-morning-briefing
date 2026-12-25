#!/usr/bin/env python3
# Copyright (c) 2026 Junjie Tang. MIT License. See LICENSE file for details.
"""
Ticker mentions scanner.

Fetches daily post counts and sentiment for stock and ETF tickers from the
AssetFeed market data API (https://assetfeed.com/market-data/api?utm_source=github&utm_medium=pr&utm_campaign=integrations&utm_content=atlas-morning-briefing).
"""

import argparse
import json
import logging
import os
import statistics
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import requests
import yaml


logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


class MentionsScanner:
    """Finds tickers that were mentioned more than usual."""

    API_URL = "https://api.assetfeed.com/api/v2"
    DEFAULT_DAYS = 7
    # The windows the API accepts; which of them work depends on the key
    DAY_CHOICES = (3, 7, 14, 30, 90, 180, 365)
    # Earlier days of the same kind (weekday or weekend) needed for a comparison
    MIN_SAME_DAYS = 3
    ABOVE_USUAL_RATIO = 1.5
    # Below this many posts a high ratio is mostly noise
    MIN_MENTIONS = 10

    def __init__(
        self,
        api_key: str,
        symbols: List[str],
        etfs: Optional[Iterable[str]] = None,
        request_delay: float = 0.5,
        today: Optional[date] = None,
        days: int = DEFAULT_DAYS,
    ):
        """
        Initialize MentionsScanner.

        Args:
            api_key: AssetFeed API key
            symbols: Stock and ETF tickers
            etfs: Which of the tickers are ETFs
            request_delay: Seconds to wait between API calls
            today: Current UTC date (defaults to now)
            days: History window in days

        Raises:
            ValueError: If the API has no window of that length
        """
        self.api_key = api_key
        self.symbols = [str(symbol).upper() for symbol in symbols]
        self.etfs = {str(symbol).upper() for symbol in etfs or []}
        self.request_delay = request_delay
        self.today = today or datetime.now(timezone.utc).date()
        if days not in self.DAY_CHOICES:
            choices = ", ".join(str(choice) for choice in self.DAY_CHOICES)
            raise ValueError(f"mentions.days must be one of {choices}")
        self.days = days
        # Set when the key itself is refused; the text is meant for the reader
        self.problem: Optional[str] = None
        self._requests_made = 0

    def _get(self, endpoint: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Return the `data` object of a reply, or None if the request failed."""
        if self.problem:
            return None
        if self._requests_made and self.request_delay > 0:
            time.sleep(self.request_delay)
        self._requests_made += 1

        try:
            response = requests.get(
                f"{self.API_URL}/{endpoint}",
                headers={"Authorization": f"Bearer {self.api_key}"},
                params=params,
                timeout=30,
            )
            if response.status_code in (401, 403, 429):
                # Asking again for the next ticker would not help
                self.problem = self._describe_refusal(response)
                logger.warning(self.problem)
                return None
            response.raise_for_status()
            return response.json()["data"]
        except (requests.RequestException, ValueError, KeyError, TypeError) as e:
            logger.warning(f"AssetFeed {endpoint} failed for {params['identifier']}: {e}")
            return None

    @staticmethod
    def _describe_refusal(response: requests.Response) -> str:
        """Say what a 401, 403 or 429 reply means and what to do about it."""
        try:
            code = response.json()["error"]["code"]
        except (ValueError, KeyError, TypeError):
            code = None
        if response.status_code == 401:
            return "AssetFeed did not accept the key (HTTP 401). Check ASSETFEED_API_KEY."
        if response.status_code == 429:
            return "AssetFeed: this key has no requests left for now (HTTP 429). Try again later."
        if code == "tier_restricted":
            return (
                "AssetFeed: this key does not include that many days, use 7 or fewer "
                "(HTTP 403). Change mentions.days."
            )
        return "AssetFeed: this key has no access to this data (HTTP 403)."

    def scan_symbol(self, symbol: str) -> Optional[Dict[str, Any]]:
        """
        Compare the latest day of one ticker with its usual level.

        Weekdays are compared with weekdays and weekends with weekends,
        because far fewer posts are written about stocks on weekends.

        Returns:
            Result dictionary, or None if there is no data for the ticker.
        """
        asset = {"class": "etf" if symbol in self.etfs else "stock", "identifier": symbol}
        data = self._get("get_chart_data", {**asset, "kind": "mentions", "days": self.days})
        if not data:
            return None

        # A null day is unknown, not zero. Today is not over yet.
        known = {}
        for point in data.get("series") or []:
            if point.get("value") is None:
                continue
            day = date.fromisoformat(point["date"])
            if day < self.today:
                known[day] = point["value"]
        if not known:
            return None

        latest = max(known)
        mentions = known[latest]
        same_kind = [
            value
            for day, value in known.items()
            if day != latest and (day.weekday() >= 5) == (latest.weekday() >= 5)
        ]
        usual = statistics.median(same_kind) if len(same_kind) >= self.MIN_SAME_DAYS else None
        above_usual = bool(
            usual
            and mentions >= self.MIN_MENTIONS
            and mentions >= self.ABOVE_USUAL_RATIO * usual
        )

        return {
            "symbol": symbol,
            "date": latest.isoformat(),
            "mentions": mentions,
            "usual": usual,
            "above_usual": above_usual,
            "tone": self._fetch_tone(asset, latest) if above_usual else None,
        }

    def _fetch_tone(self, asset: Dict[str, str], day: date) -> str:
        """Describe the sentiment of one day (0 very bearish, 100 very bullish)."""
        data = self._get("get_market_index", {**asset, "days": self.days}) or {}
        for point in data.get("series") or []:
            if point.get("day") == day.isoformat():
                if point.get("value") is None:
                    return "too few posts to tell"
                return f"{point.get('label')} ({point['value']}/100)"
        return "not available"

    def scan(self) -> List[Dict[str, Any]]:
        """
        Scan all configured tickers.

        Returns:
            One dictionary per ticker that has data.
        """
        results = []
        for symbol in self.symbols:
            result = self.scan_symbol(symbol)
            if result:
                results.append(result)
        logger.info(f"Fetched mentions for {len(results)} tickers")
        return results


def main() -> int:
    """
    Main entry point for mentions_scanner.

    Returns:
        Exit code (0 for success, 2 for failure)
    """
    parser = argparse.ArgumentParser(description="Scan ticker mentions")
    parser.add_argument("--config", type=str, required=True, help="Path to configuration YAML file")
    parser.add_argument("--output", type=str, default="mentions.json", help="Output JSON file path")
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level",
    )
    args = parser.parse_args()
    logger.setLevel(getattr(logging, args.log_level))

    api_key = os.environ.get("ASSETFEED_API_KEY")
    if not api_key:
        logger.error("ASSETFEED_API_KEY environment variable not set")
        return 2

    try:
        with open(args.config, "r") as f:
            config = yaml.safe_load(f)
    except (OSError, yaml.YAMLError) as e:
        logger.error(f"Failed to load config file: {e}")
        return 2

    symbols = config.get("stocks", [])
    if not symbols:
        logger.error("No stocks configured")
        return 2

    options = config.get("mentions") or {}
    try:
        scanner = MentionsScanner(
            api_key=api_key,
            symbols=symbols,
            etfs=options.get("etfs"),
            days=options.get("days", MentionsScanner.DEFAULT_DAYS),
        )
    except ValueError as e:
        logger.error(str(e))
        return 2
    results = scanner.scan()
    if not results:
        logger.error("No mention data fetched")
        return 2

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Saved mentions for {len(results)} tickers to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
