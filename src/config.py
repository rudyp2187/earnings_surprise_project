from dataclasses import dataclass

@dataclass
class Config:
    start_date: str = "2016-01-01"
    end_date: str = "2025-08-01"
    price_source: str = "yfinance"
    earnings_source: str = "alphavantage"  # or 'finnhub' or 'mock'
