"""Rich terminal display helpers for the stock screener."""

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box

console = Console()


def print_banner() -> None:
    console.print(
        Panel.fit(
            "[bold green]  Indian Multi-Bagger Stock Screener[/bold green]\n"
            "[dim]Powered by Claude AI  |  Fundamental Analysis  |  NSE Universe[/dim]",
            border_style="bright_green",
            padding=(1, 4),
        )
    )


def print_tool_call(tool_name: str, detail: str = "") -> None:
    label = f"[bold cyan]→ Tool:[/bold cyan] [yellow]{tool_name}[/yellow]"
    if detail:
        label += f"  [dim]{detail}[/dim]"
    console.print(label)


def print_section(title: str) -> None:
    console.rule(f"[bold white]{title}[/bold white]", style="bright_blue")


def print_score_table(scored_stocks: list[dict], min_score: float = 0) -> None:
    table = Table(
        title=f"[bold]Stocks scoring ≥ {min_score} / 10[/bold]",
        box=box.ROUNDED,
        show_lines=True,
        header_style="bold magenta",
    )
    table.add_column("Rank", justify="center", style="dim", width=5)
    table.add_column("Symbol", style="bold cyan", width=12)
    table.add_column("Name", width=28)
    table.add_column("Sector", width=22)
    table.add_column("Score", justify="center", width=8)
    table.add_column("P/E", justify="right", width=7)
    table.add_column("ROE%", justify="right", width=7)
    table.add_column("Rev CAGR", justify="right", width=10)

    for i, s in enumerate(scored_stocks, 1):
        score = s["score"]
        if score >= 9:
            score_style = "bold bright_green"
        elif score >= 8:
            score_style = "bold green"
        elif score >= 7:
            score_style = "yellow"
        else:
            score_style = "dim"

        m = s.get("metrics", {})
        pe = m.get("pe_ratio") or 0
        roe = m.get("roe_pct") or 0
        rev_cagr = m.get("revenue_cagr_3y_pct") or m.get("revenue_growth_yoy_pct") or 0

        table.add_row(
            str(i),
            s["symbol"],
            s.get("name", "")[:27],
            s.get("sector", "")[:21],
            f"[{score_style}]{score:.2f}[/{score_style}]",
            f"{pe:.1f}x" if pe else "N/A",
            f"{roe:.1f}%" if roe else "N/A",
            f"{rev_cagr:.1f}%" if rev_cagr else "N/A",
        )

    console.print(table)


def print_stock_detail(stock: dict) -> None:
    m = stock.get("metrics", {})
    score = stock["score"]

    def v(key, suffix="", fallback="N/A"):
        val = m.get(key)
        return f"{val:.2f}{suffix}" if val not in (None, 0) else fallback

    rows = [
        ("Price",          f"₹{m.get('current_price', 0):.2f}"),
        ("Market Cap",     f"₹{m.get('market_cap_cr', 0):.0f} Cr"),
        ("P/E (TTM)",      v("pe_ratio", "x")),
        ("P/B",            v("pb_ratio", "x")),
        ("EPS (TTM)",      f"₹{m.get('eps_ttm', 0):.2f}"),
        ("EPS (Fwd)",      f"₹{m.get('eps_forward', 0):.2f}"),
        ("ROE",            v("roe_pct", "%")),
        ("ROCE",           v("roce_pct", "%")),
        ("Rev CAGR 3Y",    v("revenue_cagr_3y_pct", "%")),
        ("PAT CAGR 3Y",    v("pat_cagr_3y_pct", "%")),
        ("Net Margin",     v("net_margin_pct", "%")),
        ("Op. Margin",     v("operating_margin_pct", "%")),
        ("Debt/Equity",    v("debt_to_equity", "x")),
        ("Free Cash Flow", f"₹{m.get('free_cashflow_cr', 0):.0f} Cr"),
        ("Div. Yield",     v("dividend_yield_pct", "%")),
        ("52W High",       f"₹{m.get('week52_high', 0):.2f}"),
        ("52W Low",        f"₹{m.get('week52_low', 0):.2f}"),
        ("Beta",           v("beta")),
    ]

    table = Table(box=box.SIMPLE, show_header=False, padding=(0, 1))
    table.add_column("Metric", style="dim", width=18)
    table.add_column("Value", style="bold white")
    for metric, value in rows:
        table.add_row(metric, value)

    score_color = "bright_green" if score >= 9 else "green" if score >= 8 else "yellow"
    header = (
        f"[bold]{stock['symbol']}[/bold]  –  {stock.get('name', '')}\n"
        f"[dim]{stock.get('sector', '')}  |  {stock.get('industry', '')}[/dim]\n"
        f"Multi-Bagger Score: [bold {score_color}]{score:.2f} / 10[/bold {score_color}]"
    )

    console.print(Panel(table, title=header, border_style=score_color, expand=False))

    # Score breakdown
    bd_table = Table(box=box.SIMPLE, show_header=False, padding=(0, 1))
    bd_table.add_column("Criterion", style="dim")
    bd_table.add_column("Points", style="cyan")
    for line in stock.get("score_breakdown", []):
        parts = line.rsplit("→ +", 1)
        bd_table.add_row(parts[0].strip(), f"+{parts[1].strip()}" if len(parts) == 2 else line)
    console.print(bd_table)
