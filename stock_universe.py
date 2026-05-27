"""NSE stock universe for multi-bagger screening — 80+ stocks across 9 sectors."""

STOCK_UNIVERSE = {
    "Information Technology": [
        "TCS", "INFY", "WIPRO", "HCLTECH", "TECHM",
        "LTIM", "COFORGE", "PERSISTENT", "MPHASIS", "HAPPSTMNDS",
    ],
    "Pharmaceuticals & Healthcare": [
        "SUNPHARMA", "DRREDDY", "CIPLA", "DIVISLAB", "ALKEM",
        "IPCALAB", "LAURUSLABS", "AUROPHARMA", "TORNTPHARM", "APOLLOHOSP",
    ],
    "Specialty Chemicals": [
        "SRF", "NAVINFLUOR", "AARTIIND", "PIIND", "DEEPAKNTR",
        "VINATIORGA", "FINEORG", "SUDARSCHEM", "TATACHEM",
    ],
    "FMCG & Consumer Staples": [
        "HINDUNILVR", "ITC", "NESTLEIND", "BRITANNIA", "DABUR",
        "MARICO", "COLPAL", "TATACONSUM", "VBL",
    ],
    "Automobiles & Auto Ancillaries": [
        "MARUTI", "BAJAJ-AUTO", "EICHERMOT", "TVSMOTORS",
        "BALKRISIND", "BOSCHLTD", "TIINDIA", "SUNDRMFAST",
    ],
    "Banking & Financial Services": [
        "HDFCBANK", "ICICIBANK", "KOTAKBANK", "AXISBANK",
        "BAJFINANCE", "CHOLAFIN", "MUTHOOTFIN", "CDSL",
    ],
    "Capital Goods & Manufacturing": [
        "SIEMENS", "ABB", "THERMAX", "CGPOWER",
        "BHARTFORGE", "KAYNES", "GRINDWELL", "TRITURBINE",
    ],
    "Consumer Discretionary": [
        "TITAN", "ASIANPAINT", "PIDILITIND", "HAVELLS",
        "VOLTAS", "VGUARD", "DMART",
    ],
    "New Economy & Infrastructure": [
        "LT", "BHARTIARTL", "IRCTC", "ZOMATO", "KNRCON",
    ],
}


def get_all_symbols() -> list[str]:
    symbols = []
    for stocks in STOCK_UNIVERSE.values():
        symbols.extend(stocks)
    return list(dict.fromkeys(symbols))  # preserve order, deduplicate


def get_symbols_by_sector(sector: str) -> list[str]:
    return STOCK_UNIVERSE.get(sector, [])


def get_sectors() -> list[str]:
    return list(STOCK_UNIVERSE.keys())
