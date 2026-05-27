#!/usr/bin/env python3
"""
Indian Multi-Bagger Stock Screener — Agentic AI Application
============================================================
An autonomous Claude agent that screens 80+ NSE stocks, scores each one
0-10 on fundamental quality, and surfaces potential multi-baggers
(score > 8) with detailed investment analysis.

Usage:
    python main.py                      # full scan, all sectors
    python main.py --sector "Specialty Chemicals"   # single sector
    python main.py --min-score 7.5      # lower threshold
    python main.py --top 20             # show top-N regardless of score
"""

import argparse
import json
import os
import sys
import contextlib
import io

from anthropic import Anthropic
from dotenv import load_dotenv
from rich.console import Console

from display import (
    console,
    print_banner,
    print_section,
    print_score_table,
    print_stock_detail,
    print_tool_call,
)
from tools import TOOL_SCHEMAS, execute_tool

load_dotenv()

# ── System prompt ──────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are a senior Indian equity research analyst and AI agent specialised in \
identifying multi-bagger stocks — stocks capable of delivering 2x–10x returns \
over a 3-to-5-year horizon.

Your workflow for every run:
1. Call get_stock_universe to confirm the analysis scope.
2. Iterate through every sector, calling fetch_fundamental_data with up to \
   10 symbols per call until all stocks in the universe are covered.
3. Collect all successfully fetched stock objects into a single list and call \
   calculate_multibagger_scores with min_score=0 to score every stock.
4. Call calculate_multibagger_scores again with min_score=8 to isolate the \
   top candidates (or use the min_score supplied by the user).
5. For each qualifying stock, call get_price_history to enrich the analysis \
   with recent price performance.
6. Call generate_stock_report with the qualifying stocks to produce a \
   structured summary object.
7. Write your final response as a well-formatted markdown report that includes:
   a. Executive summary (number screened, number qualified, date)
   b. Methodology note (8 criteria, weights)
   c. A table of top candidates with score and key ratios
   d. For EACH qualifying stock (score > 8):
      - Investment thesis (2–4 bullet points on WHY it is a multi-bagger)
      - Key growth drivers and catalysts
      - Key risks
      - Indicative 1-to-3-year upside scenario (qualitative)
   e. Disclaimer

Scoring criteria and weights (total = 10):
  Revenue CAGR 3Y  →  max 2.0 pts  (≥30% exceptional, ≥20% strong, ≥10% good)
  PAT CAGR 3Y      →  max 2.0 pts  (≥35% exceptional, ≥25% strong, ≥15% good)
  ROE              →  max 1.5 pts  (≥25% excellent, ≥15% good)
  ROCE             →  max 1.0 pt   (≥20% excellent, ≥15% good)
  Debt / Equity    →  max 1.5 pts  (0 = debt-free → 1.5, ≤0.5 → 1.0)
  Net Margin       →  max 1.0 pt   (≥20% excellent, ≥10% good)
  Free Cash Flow   →  max 0.5 pts  (positive FCF → 0.5)
  Valuation P/E    →  max 0.5 pts  (≤20x attractive → 0.5, ≤35x → 0.25)

Always use real fetched data. Never fabricate numbers. \
If data is missing, note it and score conservatively.\
"""

# ── Argument parsing ───────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Indian Multi-Bagger Stock Screener")
    p.add_argument("--sector", default=None, help="Restrict to a specific sector")
    p.add_argument("--min-score", type=float, default=8.0, help="Minimum rating (default 8.0)")
    p.add_argument("--top", type=int, default=0, help="Show top-N stocks regardless of score")
    p.add_argument("--max-iter", type=int, default=40, help="Max agent iterations (default 40)")
    p.add_argument("--quiet", action="store_true", help="Suppress tool-call progress lines")
    return p.parse_args()


# ── Agentic loop ───────────────────────────────────────────────────────────────

def _make_client() -> Anthropic:
    """Build Anthropic client, preferring API key then OAuth Bearer token."""
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if api_key:
        return Anthropic(api_key=api_key)

    # Claude Code remote environment: read OAuth token from the session file
    token_file = os.getenv("CLAUDE_SESSION_INGRESS_TOKEN_FILE", "")
    if token_file:
        try:
            token = open(token_file).read().strip()
            if token:
                return Anthropic(auth_token=token)
        except OSError:
            pass

    console.print(
        "[bold red]Error:[/bold red] No API credentials found.\n"
        "Set ANTHROPIC_API_KEY in your environment or .env file."
    )
    sys.exit(1)


def run_agent(args: argparse.Namespace) -> None:
    client = _make_client()
    print_banner()

    # Build user instructions
    instructions: list[str] = [
        "Please perform a comprehensive multi-bagger stock analysis on the Indian NSE universe.",
        f"Flag all stocks with a multi-bagger score ABOVE {args.min_score}.",
    ]
    if args.sector:
        instructions.append(f"Restrict the scan to the '{args.sector}' sector only.")
    if args.top:
        instructions.append(f"Also show the top {args.top} stocks regardless of score.")
    instructions.append(
        "After completing the scan, produce a full investment report with thesis, "
        "catalysts, risks, and upside scenario for each qualifying stock."
    )

    messages: list[dict] = [{"role": "user", "content": " ".join(instructions)}]

    console.print(f"\n[bold]Scanning NSE universe  ·  min score = {args.min_score}[/bold]")
    if args.sector:
        console.print(f"[dim]Sector filter: {args.sector}[/dim]")
    console.print()

    # Reset the fetch cache for a fresh run
    import tools as _tools_module
    _tools_module._fetched_cache.clear()

    all_scored: list[dict] = []
    iteration = 0

    while iteration < args.max_iter:
        iteration += 1

        with console.status(f"[dim]Agent thinking … (step {iteration})[/dim]", spinner="dots"):
            with client.messages.stream(
                model="claude-sonnet-4-6",
                max_tokens=16000,
                system=SYSTEM_PROMPT,
                tools=TOOL_SCHEMAS,
                messages=messages,
            ) as stream:
                response = stream.get_final_message()

        messages.append({"role": "assistant", "content": response.content})

        # ── Final answer ──
        if response.stop_reason == "end_turn":
            print_section("AI Investment Report")
            for block in response.content:
                if hasattr(block, "text"):
                    console.print(block.text)

            # Render score table + detail cards for top stocks
            if all_scored:
                qualifying = [s for s in all_scored if s["score"] >= args.min_score]
                if args.top:
                    qualifying = all_scored[: args.top]

                if qualifying:
                    print_section(f"Scored Detail Cards  ({len(qualifying)} stocks)")
                    print_score_table(qualifying, args.min_score)
                    for stock in qualifying:
                        print_stock_detail(stock)
            break

        # ── Tool calls ──
        if response.stop_reason == "tool_use":
            tool_results: list[dict] = []

            for block in response.content:
                if block.type != "tool_use":
                    continue

                tool_name = block.name
                tool_input = block.input

                if not args.quiet:
                    detail = ""
                    if tool_name == "fetch_fundamental_data":
                        syms = tool_input.get("symbols", [])
                        detail = f"symbols={syms}"
                    elif tool_name == "calculate_multibagger_scores":
                        n = len(tool_input.get("stocks_data", []))
                        detail = f"{n} stocks, min_score={tool_input.get('min_score', 0)}"
                    elif tool_name == "get_price_history":
                        detail = f"{tool_input.get('symbol')} / {tool_input.get('period', '3y')}"
                    print_tool_call(tool_name, detail)

                # suppress yfinance 403 noise to stderr
                with contextlib.redirect_stderr(io.StringIO()):
                    result = execute_tool(tool_name, tool_input)

                # Cache scored results for local rendering
                if tool_name == "calculate_multibagger_scores" and isinstance(result, list):
                    all_scored.extend(result)
                    # deduplicate by symbol, keep highest score
                    seen: dict[str, dict] = {}
                    for s in all_scored:
                        sym = s["symbol"]
                        if sym not in seen or s["score"] > seen[sym]["score"]:
                            seen[sym] = s
                    all_scored = sorted(seen.values(), key=lambda x: x["score"], reverse=True)

                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps(result, default=str),
                    }
                )

            messages.append({"role": "user", "content": tool_results})

        else:
            # Unexpected stop reason
            console.print(f"[yellow]Unexpected stop_reason: {response.stop_reason}[/yellow]")
            break

    if iteration >= args.max_iter:
        console.print(f"[bold red]Reached max iterations ({args.max_iter}). Stopping.[/bold red]")


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    run_agent(parse_args())
