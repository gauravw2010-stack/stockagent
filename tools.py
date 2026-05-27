"""
Tool implementations and schemas for the Multi-Bagger Stock Screener Agent.

Each tool is available to the Claude agent via tool_use. The agent calls
these tools in sequence to screen, score, and analyse Indian NSE stocks.
"""

import time
import traceback
from typing import Any, Optional

import pandas as pd
import yfinance as yf

from stock_universe import STOCK_UNIVERSE, get_all_symbols

# Demo data used as fallback when Yahoo Finance is unreachable (restricted networks).
# Import lazily so the module is always importable even if demo_data.py is missing.
try:
    from demo_data import get_demo_data as _get_demo_data
    _DEMO_AVAILABLE = True
except ImportError:
    _DEMO_AVAILABLE = False
    def _get_demo_data(symbols):  # type: ignore[override]
        return [{"symbol": s, "status": "no_data"} for s in symbols]

# ── Claude Tool Schemas ────────────────────────────────────────────────────────

TOOL_SCHEMAS: list[dict] = [
    {
        "name": "get_stock_universe",
        "description": (
            "Return the curated list of Indian NSE stocks that will be screened, "
            "organised by sector. Call this first to understand the analysis scope."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "sector": {
                    "type": "string",
                    "description": "Optional: restrict to a single sector name.",
                }
            },
            "required": [],
        },
    },
    {
        "name": "fetch_fundamental_data",
        "description": (
            "Fetch live fundamental financial data (revenue growth, profit growth, "
            "ROE, ROCE, D/E, margins, P/E, market cap, free cash flow, EPS) for a "
            "batch of NSE stocks from Yahoo Finance. Process at most 10 symbols per call."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "symbols": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "NSE ticker symbols, e.g. ['TCS', 'INFY']. Max 10.",
                }
            },
            "required": ["symbols"],
        },
    },
    {
        "name": "calculate_multibagger_scores",
        "description": (
            "Score each stock 0-10 on multi-bagger potential using eight weighted "
            "criteria: revenue CAGR, profit CAGR, ROE, ROCE, debt/equity, net margin, "
            "free cash flow, and valuation. Returns a ranked list; filter by min_score=8 "
            "to surface the strongest candidates. "
            "IMPORTANT: Do NOT pass stocks_data — leave it empty ([]) and the tool "
            "automatically uses all data accumulated from previous fetch_fundamental_data calls."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "stocks_data": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "Leave empty ([]) — tool uses the internal fetch cache automatically.",
                },
                "min_score": {
                    "type": "number",
                    "description": "Only return stocks at or above this score (default 0).",
                },
            },
            "required": [],
        },
    },
    {
        "name": "get_price_history",
        "description": (
            "Fetch historical price performance for a single NSE stock: total return, "
            "annualised return, and maximum drawdown over the requested period."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "description": "NSE ticker, e.g. 'TCS'."},
                "period": {
                    "type": "string",
                    "description": "Lookback period: '1y', '2y', '3y', or '5y'. Default '3y'.",
                },
            },
            "required": ["symbol"],
        },
    },
    {
        "name": "generate_stock_report",
        "description": (
            "Compile a structured investment summary for the top multi-bagger candidates. "
            "Call this after calculate_multibagger_scores. Pass top_stocks as the list "
            "returned by calculate_multibagger_scores (only the scored objects, not the raw data)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "top_stocks": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "Scored stock objects from calculate_multibagger_scores.",
                }
            },
            "required": ["top_stocks"],
        },
    },
]


# ── Internal helpers ───────────────────────────────────────────────────────────

def _safe_float(value, multiplier: float = 1.0, default: float = 0.0) -> float:
    try:
        return round(float(value or 0) * multiplier, 2)
    except (TypeError, ValueError):
        return default


def _revenue_cagr(financials: pd.DataFrame) -> Optional[float]:
    for key in ("Total Revenue", "Revenue"):
        if key in financials.index:
            series = financials.loc[key].dropna().sort_index(ascending=False)
            if len(series) >= 3 and series.iloc[2] > 0 and series.iloc[0] > 0:
                return round(((series.iloc[0] / series.iloc[2]) ** (1 / 3) - 1) * 100, 1)
    return None


def _pat_cagr(financials: pd.DataFrame) -> Optional[float]:
    for key in ("Net Income", "Net Income Common Stockholders"):
        if key in financials.index:
            series = financials.loc[key].dropna().sort_index(ascending=False)
            if len(series) >= 3 and series.iloc[2] > 0 and series.iloc[0] > 0:
                return round(((series.iloc[0] / series.iloc[2]) ** (1 / 3) - 1) * 100, 1)
    return None


def _roce(financials: pd.DataFrame, balance_sheet: pd.DataFrame) -> Optional[float]:
    ebit = None
    for key in ("Operating Income", "EBIT", "Normalized EBITDA"):
        if key in financials.index:
            ebit = financials.loc[key].iloc[0]
            break
    if ebit is None:
        return None
    total_assets = balance_sheet.loc["Total Assets"].iloc[0] if "Total Assets" in balance_sheet.index else 0
    cur_liab = balance_sheet.loc["Current Liabilities"].iloc[0] if "Current Liabilities" in balance_sheet.index else 0
    ce = total_assets - cur_liab
    if ce <= 0:
        return None
    return round((ebit / ce) * 100, 1)


# ── Tool: get_stock_universe ───────────────────────────────────────────────────

def get_stock_universe(sector: Optional[str] = None) -> dict:
    if sector:
        stocks = STOCK_UNIVERSE.get(sector, [])
        return {"sector": sector, "symbols": stocks, "count": len(stocks)}
    return {
        "sectors": list(STOCK_UNIVERSE.keys()),
        "stocks_by_sector": STOCK_UNIVERSE,
        "total_stocks": sum(len(v) for v in STOCK_UNIVERSE.values()),
    }


# ── Server-side data cache (avoids re-sending large payloads to the model) ────

_fetched_cache: list[dict] = []   # accumulates all fetched stock records


# ── Tool: fetch_fundamental_data ──────────────────────────────────────────────

def fetch_fundamental_data(symbols: list[str]) -> list[dict]:
    """Fetch fundamental data from Yahoo Finance, falling back to demo data on network errors."""
    results: list[dict] = []

    for symbol in symbols[:10]:
        try:
            ticker = yf.Ticker(f"{symbol}.NS")
            info = ticker.info or {}

            price = info.get("currentPrice") or info.get("regularMarketPrice")
            if not price:
                demo = _get_demo_data([symbol])
                if demo and demo[0].get("status") == "ok":
                    results.append({**demo[0], "_source": "demo"})
                else:
                    results.append({"symbol": symbol, "status": "no_data"})
                continue

            stock: dict = {
                "symbol": symbol,
                "status": "ok",
                "name": info.get("longName") or info.get("shortName", symbol),
                "sector": info.get("sector", "Unknown"),
                "industry": info.get("industry", "Unknown"),
                "current_price": _safe_float(price),
                "market_cap_cr": _safe_float(info.get("marketCap"), 1 / 1e7),
                "pe_ratio": _safe_float(info.get("trailingPE")),
                "forward_pe": _safe_float(info.get("forwardPE")),
                "pb_ratio": _safe_float(info.get("priceToBook")),
                "roe_pct": _safe_float(info.get("returnOnEquity"), 100),
                "roa_pct": _safe_float(info.get("returnOnAssets"), 100),
                # yfinance gives debtToEquity as percentage (e.g. 45.3 means 0.453)
                "debt_to_equity": _safe_float(info.get("debtToEquity"), 1 / 100),
                "current_ratio": _safe_float(info.get("currentRatio")),
                "gross_margin_pct": _safe_float(info.get("grossMargins"), 100),
                "operating_margin_pct": _safe_float(info.get("operatingMargins"), 100),
                "net_margin_pct": _safe_float(info.get("profitMargins"), 100),
                "revenue_growth_yoy_pct": _safe_float(info.get("revenueGrowth"), 100),
                "earnings_growth_yoy_pct": _safe_float(info.get("earningsGrowth"), 100),
                "free_cashflow_cr": _safe_float(info.get("freeCashflow"), 1 / 1e7),
                "operating_cashflow_cr": _safe_float(info.get("operatingCashflow"), 1 / 1e7),
                "eps_ttm": _safe_float(info.get("trailingEps")),
                "eps_forward": _safe_float(info.get("forwardEps")),
                "dividend_yield_pct": _safe_float(info.get("dividendYield"), 100),
                "week52_high": _safe_float(info.get("fiftyTwoWeekHigh")),
                "week52_low": _safe_float(info.get("fiftyTwoWeekLow")),
                "beta": _safe_float(info.get("beta"), default=1.0),
                "promoter_holding_pct": None,  # Not directly available via yfinance
            }

            # Income statement — CAGR and ROCE
            try:
                fin = ticker.financials
                bs = ticker.balance_sheet
                if fin is not None and not fin.empty:
                    rc = _revenue_cagr(fin)
                    if rc is not None:
                        stock["revenue_cagr_3y_pct"] = rc
                    pc = _pat_cagr(fin)
                    if pc is not None:
                        stock["pat_cagr_3y_pct"] = pc
                    if bs is not None and not bs.empty:
                        rc2 = _roce(fin, bs)
                        if rc2 is not None:
                            stock["roce_pct"] = rc2
            except Exception:
                pass

            results.append(stock)
            time.sleep(0.25)  # gentle rate-limiting

        except Exception as exc:
            # Network / API error — try demo data before marking as failed
            demo = _get_demo_data([symbol])
            if demo and demo[0].get("status") == "ok":
                results.append({**demo[0], "_source": "demo"})
            else:
                results.append({"symbol": symbol, "status": "error", "error": str(exc)[:120]})

    # Accumulate into cache
    _fetched_cache.extend(results)

    # Return a compact summary so the tool result doesn't flood the context
    ok = [r for r in results if r.get("status") == "ok"]
    return {
        "fetched_this_batch": len(results),
        "ok_this_batch": len(ok),
        "total_in_cache": len(_fetched_cache),
        "symbols_ok": [r["symbol"] for r in ok],
        "symbols_failed": [r["symbol"] for r in results if r.get("status") != "ok"],
    }


# ── Tool: calculate_multibagger_scores ────────────────────────────────────────

def calculate_multibagger_scores(
    stocks_data: list[dict] | None, min_score: float = 0.0
) -> list[dict]:
    # If no data passed, use the accumulated cache from fetch_fundamental_data calls
    if not stocks_data:
        stocks_data = _fetched_cache
    scored: list[dict] = []

    for stock in stocks_data:
        if stock.get("status") != "ok":
            continue

        total = 0.0
        breakdown: list[str] = []

        # ── 1. Revenue CAGR 3Y (max 2.0) ──
        rev = stock.get("revenue_cagr_3y_pct") or stock.get("revenue_growth_yoy_pct", 0)
        if rev >= 30:      p, tag = 2.0, "Exceptional"
        elif rev >= 20:    p, tag = 1.5, "Strong"
        elif rev >= 10:    p, tag = 1.0, "Good"
        elif rev >= 0:     p, tag = 0.5, "Moderate"
        else:              p, tag = 0.0, "Declining"
        total += p
        breakdown.append(f"Revenue Growth [{tag}] {rev:.1f}%  → +{p}")

        # ── 2. PAT CAGR 3Y (max 2.0) ──
        pat = stock.get("pat_cagr_3y_pct") or stock.get("earnings_growth_yoy_pct", 0)
        if pat >= 35:      p, tag = 2.0, "Exceptional"
        elif pat >= 25:    p, tag = 1.5, "Strong"
        elif pat >= 15:    p, tag = 1.0, "Good"
        elif pat >= 0:     p, tag = 0.5, "Moderate"
        else:              p, tag = 0.0, "Declining"
        total += p
        breakdown.append(f"Profit Growth  [{tag}] {pat:.1f}%  → +{p}")

        # ── 3. ROE (max 1.5) ──
        roe = stock.get("roe_pct", 0)
        if roe >= 25:      p, tag = 1.5, "Excellent"
        elif roe >= 15:    p, tag = 1.0, "Good"
        elif roe >= 10:    p, tag = 0.5, "Average"
        else:              p, tag = 0.0, "Low"
        total += p
        breakdown.append(f"ROE            [{tag}] {roe:.1f}%  → +{p}")

        # ── 4. ROCE (max 1.0) ──
        roce = stock.get("roce_pct", 0)
        if roce >= 20:     p, tag = 1.0, "Excellent"
        elif roce >= 15:   p, tag = 0.75, "Good"
        elif roce >= 10:   p, tag = 0.5, "Average"
        else:              p, tag = 0.0, "Low"
        total += p
        breakdown.append(f"ROCE           [{tag}] {roce:.1f}%  → +{p}")

        # ── 5. Debt / Equity (max 1.5) ──
        de = stock.get("debt_to_equity", 99)
        if de == 0:        p, tag = 1.5, "Debt-Free"
        elif de <= 0.2:    p, tag = 1.5, "Very Low"
        elif de <= 0.5:    p, tag = 1.0, "Low"
        elif de <= 1.0:    p, tag = 0.5, "Moderate"
        else:              p, tag = 0.0, "High"
        total += p
        breakdown.append(f"Debt/Equity    [{tag}] {de:.2f}x  → +{p}")

        # ── 6. Net Margin (max 1.0) ──
        margin = stock.get("net_margin_pct", 0)
        if margin >= 20:   p, tag = 1.0, "Excellent"
        elif margin >= 10: p, tag = 0.75, "Good"
        elif margin >= 5:  p, tag = 0.5, "Average"
        else:              p, tag = 0.0, "Low"
        total += p
        breakdown.append(f"Net Margin     [{tag}] {margin:.1f}%  → +{p}")

        # ── 7. Free Cash Flow (max 0.5) ──
        fcf = stock.get("free_cashflow_cr", 0)
        p = 0.5 if fcf > 0 else 0.0
        total += p
        breakdown.append(f"Free Cash Flow [{'Positive' if fcf > 0 else 'Negative'}] ₹{fcf:.0f}Cr  → +{p}")

        # ── 8. Valuation / P/E (max 0.5) ──
        pe = stock.get("pe_ratio", 0)
        if 0 < pe <= 20:   p, tag = 0.5, "Attractive"
        elif 0 < pe <= 35: p, tag = 0.25, "Reasonable"
        else:              p, tag = 0.0, "Premium/N/A"
        total += p
        breakdown.append(f"Valuation P/E  [{tag}] {pe:.1f}x  → +{p}")

        final = min(10.0, round(total, 2))

        if final >= min_score:
            scored.append(
                {
                    "symbol": stock["symbol"],
                    "name": stock.get("name", stock["symbol"]),
                    "sector": stock.get("sector", "Unknown"),
                    "industry": stock.get("industry", "Unknown"),
                    "score": final,
                    "score_breakdown": breakdown,
                    "metrics": {
                        "current_price": stock.get("current_price"),
                        "market_cap_cr": stock.get("market_cap_cr"),
                        "pe_ratio": stock.get("pe_ratio"),
                        "pb_ratio": stock.get("pb_ratio"),
                        "roe_pct": stock.get("roe_pct"),
                        "roce_pct": stock.get("roce_pct"),
                        "revenue_cagr_3y_pct": stock.get("revenue_cagr_3y_pct"),
                        "pat_cagr_3y_pct": stock.get("pat_cagr_3y_pct"),
                        "revenue_growth_yoy_pct": stock.get("revenue_growth_yoy_pct"),
                        "earnings_growth_yoy_pct": stock.get("earnings_growth_yoy_pct"),
                        "net_margin_pct": stock.get("net_margin_pct"),
                        "operating_margin_pct": stock.get("operating_margin_pct"),
                        "debt_to_equity": stock.get("debt_to_equity"),
                        "free_cashflow_cr": stock.get("free_cashflow_cr"),
                        "operating_cashflow_cr": stock.get("operating_cashflow_cr"),
                        "eps_ttm": stock.get("eps_ttm"),
                        "eps_forward": stock.get("eps_forward"),
                        "dividend_yield_pct": stock.get("dividend_yield_pct"),
                        "week52_high": stock.get("week52_high"),
                        "week52_low": stock.get("week52_low"),
                        "beta": stock.get("beta"),
                    },
                }
            )

    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored


# ── Tool: get_price_history ────────────────────────────────────────────────────

def get_price_history(symbol: str, period: str = "3y") -> dict:
    try:
        hist = yf.Ticker(f"{symbol}.NS").history(period=period)
        if hist.empty:
            raise ValueError("empty history")

        start = hist["Close"].iloc[0]
        end = hist["Close"].iloc[-1]
        total_return = ((end - start) / start) * 100
        years = len(hist) / 252
        cagr = ((end / start) ** (1 / max(years, 0.1)) - 1) * 100

        rolling_max = hist["Close"].cummax()
        max_dd = ((hist["Close"] - rolling_max) / rolling_max * 100).min()

        return {
            "symbol": symbol,
            "period": period,
            "start_price": round(start, 2),
            "current_price": round(end, 2),
            "total_return_pct": round(total_return, 1),
            "cagr_pct": round(cagr, 1),
            "max_drawdown_pct": round(max_dd, 1),
            "_source": "live",
        }
    except Exception:
        # Demo fallback: derive approximate history from 52-week range in demo data
        from demo_data import DEMO_FUNDAMENTALS
        d = DEMO_FUNDAMENTALS.get(symbol, {})
        if d:
            cur = d.get("current_price", 100)
            lo = d.get("week52_low", cur * 0.7)
            # Assume linear recovery from 52W low over period
            period_map = {"1y": 1, "2y": 2, "3y": 3, "5y": 5}
            yrs = period_map.get(period, 3)
            approx_start = lo * (0.8 ** (yrs - 1))
            total_ret = ((cur - approx_start) / approx_start) * 100
            cagr_approx = ((cur / approx_start) ** (1 / yrs) - 1) * 100
            return {
                "symbol": symbol,
                "period": period,
                "current_price": cur,
                "total_return_pct": round(total_ret, 1),
                "cagr_pct": round(cagr_approx, 1),
                "max_drawdown_pct": round(-(1 - lo / cur) * 100, 1),
                "_source": "demo_estimate",
                "note": "Estimated from 52-week range; live data unavailable.",
            }
        return {"symbol": symbol, "error": "No data available"}


# ── Tool: generate_stock_report ───────────────────────────────────────────────

def generate_stock_report(top_stocks: list[dict]) -> dict:
    if not top_stocks:
        return {"message": "No qualifying stocks found", "stocks": []}

    stocks_out = []
    for i, stock in enumerate(top_stocks, 1):
        m = stock.get("metrics", {})

        def fmt(key, prefix="", suffix="", fallback="N/A"):
            v = m.get(key)
            return f"{prefix}{v:.2f}{suffix}" if v not in (None, 0) else fallback

        stocks_out.append(
            {
                "rank": i,
                "symbol": stock["symbol"],
                "name": stock["name"],
                "sector": stock["sector"],
                "industry": stock.get("industry", ""),
                "multibagger_score": stock["score"],
                "score_breakdown": stock["score_breakdown"],
                "key_financials": {
                    "Price (₹)": fmt("current_price", "₹"),
                    "Market Cap": f"₹{m.get('market_cap_cr', 0):.0f} Cr" if m.get("market_cap_cr") else "N/A",
                    "P/E (TTM)": fmt("pe_ratio", suffix="x"),
                    "P/B": fmt("pb_ratio", suffix="x"),
                    "ROE": fmt("roe_pct", suffix="%"),
                    "ROCE": fmt("roce_pct", suffix="%"),
                    "Revenue CAGR 3Y": fmt("revenue_cagr_3y_pct", suffix="%"),
                    "PAT CAGR 3Y": fmt("pat_cagr_3y_pct", suffix="%"),
                    "Net Margin": fmt("net_margin_pct", suffix="%"),
                    "Debt/Equity": fmt("debt_to_equity", suffix="x"),
                    "Free Cash Flow": f"₹{m.get('free_cashflow_cr', 0):.0f} Cr" if m.get("free_cashflow_cr") else "N/A",
                    "EPS (TTM)": fmt("eps_ttm", "₹"),
                    "Dividend Yield": fmt("dividend_yield_pct", suffix="%"),
                    "52W Range": f"₹{m.get('week52_low', 0):.0f} – ₹{m.get('week52_high', 0):.0f}",
                    "Beta": fmt("beta"),
                },
            }
        )

    return {
        "report_title": "Indian Multi-Bagger Stock Screening Report",
        "screening_criteria": "Score > 8 / 10 based on 8 fundamental parameters",
        "total_qualified": len(stocks_out),
        "stocks": stocks_out,
    }


# ── Dispatcher ────────────────────────────────────────────────────────────────

def execute_tool(name: str, inputs: dict) -> Any:
    try:
        match name:
            case "get_stock_universe":
                return get_stock_universe(inputs.get("sector"))
            case "fetch_fundamental_data":
                return fetch_fundamental_data(inputs.get("symbols", []))
            case "calculate_multibagger_scores":
                return calculate_multibagger_scores(
                    inputs.get("stocks_data", []),
                    float(inputs.get("min_score", 0)),
                )
            case "get_price_history":
                return get_price_history(inputs.get("symbol"), inputs.get("period", "3y"))
            case "generate_stock_report":
                return generate_stock_report(inputs.get("top_stocks", []))
            case _:
                return {"error": f"Unknown tool: {name}"}
    except Exception as exc:
        return {"error": str(exc), "trace": traceback.format_exc()[:600]}
