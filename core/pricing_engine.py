"""
Pricing Engine — Universal INR Pricing for all scrapers
========================================================
Formula (all currencies):
  selling_price = ((price × (live_rate + 12)) + 2000) × markup

Markup rules:
  USD < $1,000   → × 1.25  (25%)
  USD ≥ $1,000   → × 1.22  (22%)
  EUR < €1,000   → × 1.25  (25%)
  EUR ≥ €1,000   → × 1.22  (22%)
  GBP < £1,000   → × 1.25  (25%)
  GBP ≥ £1,000   → × 1.25  (25%)

Exchange rates are fetched live from open.er-api.com every hour.
Compare price = selling_price × 1.25 (fallback when no ticket price available).
"""

import re
import time
import logging

logger = logging.getLogger(__name__)

# ── Configuration — sourced from scraper_config (reads pricing_algo= env var)
# Falls back to hardcoded values if the env var is missing or unparseable.

try:
    from core.scraper_config import PRICING as _PC
    RATE_OFFSET      = _PC["RATE_OFFSET"]
    FIXED_FEE        = _PC["FIXED_FEE"]
    MARKUP_USD_BELOW = _PC["MARKUP_USD_BELOW"]
    MARKUP_USD_ABOVE = _PC["MARKUP_USD_ABOVE"]
    MARKUP_EUR_BELOW = _PC.get("MARKUP_EUR_BELOW", 1.25)
    MARKUP_EUR_ABOVE = _PC.get("MARKUP_EUR_ABOVE", 1.22)
    MARKUP_GBP_BELOW = _PC["MARKUP_GBP_BELOW"]
    MARKUP_GBP_ABOVE = _PC["MARKUP_GBP_ABOVE"]
    logger.info(
        f"[PricingEngine] Loaded from env (pricing_algo=): "
        f"offset=+{RATE_OFFSET} fee=+{FIXED_FEE} "
        f"USD<1k×{MARKUP_USD_BELOW} USD≥1k×{MARKUP_USD_ABOVE} "
        f"EUR<1k×{MARKUP_EUR_BELOW} EUR≥1k×{MARKUP_EUR_ABOVE} "
        f"GBP<1k×{MARKUP_GBP_BELOW} GBP≥1k×{MARKUP_GBP_ABOVE}"
    )
except Exception as _pricing_err:
    logger.warning(f"[PricingEngine] env var unavailable — hardcoded fallback: {_pricing_err}")
    RATE_OFFSET      = 12
    FIXED_FEE        = 2000
    MARKUP_USD_BELOW = 1.25
    MARKUP_USD_ABOVE = 1.22
    MARKUP_EUR_BELOW = 1.25
    MARKUP_EUR_ABOVE = 1.22
    MARKUP_GBP_BELOW = 1.25
    MARKUP_GBP_ABOVE = 1.25

RATES_TTL = 3600      # Refresh live rates every 1 hour

# Fallback rates if live fetch fails (updated May 2025)
LAST_KNOWN_RATES = {
    "USD": 95.23,
    "GBP": 128.94,
    "EUR": 107.41,
}

# ── State ────────────────────────────────────────────────────────────────────

_cached_rates:      dict  = {}
_rates_fetched_at:  float = 0.0
_rates_source:      str   = "uninitialised"

# ── Exchange Rate Fetching ────────────────────────────────────────────────────

def get_exchange_rates() -> dict:
    """
    Returns {USD: float, GBP: float, EUR: float} rates to INR.
    Refreshes from open.er-api.com at most once per RATES_TTL seconds.
    Falls back to LAST_KNOWN_RATES on any failure.
    """
    global _cached_rates, _rates_fetched_at, _rates_source

    now = time.time()
    if _cached_rates and (now - _rates_fetched_at) < RATES_TTL:
        return _cached_rates

    try:
        # Use curl_cffi if available, fall back to requests
        try:
            from curl_cffi import requests as cffi_requests
            res = cffi_requests.get(
                "https://open.er-api.com/v6/latest/USD",
                timeout=8,
                impersonate="chrome131"
            )
        except ImportError:
            import requests as std_requests
            res = std_requests.get("https://open.er-api.com/v6/latest/USD", timeout=8)

        if res.ok:
            data  = res.json()
            rates = data.get("rates", {})
            inr   = rates.get("INR")   # INR per 1 USD
            gbp   = rates.get("GBP")   # GBP per 1 USD
            eur   = rates.get("EUR")   # EUR per 1 USD

            if inr and gbp and gbp > 0:
                gbp_to_inr = round(inr / gbp, 4)
                eur_to_inr = round(inr / eur, 4) if eur and eur > 0 else round(inr * 0.924, 4)
                _cached_rates = {
                    "USD": round(inr, 4),
                    "GBP": gbp_to_inr,
                    "EUR": eur_to_inr,
                }
                LAST_KNOWN_RATES.update(_cached_rates)
                _rates_fetched_at = now
                _rates_source = "live"
                logger.info(
                    "💱 Live rates fetched: USD=%.4f  GBP=%.4f  EUR=%.4f",
                    inr, gbp_to_inr, eur_to_inr,
                )
                return _cached_rates
    except Exception as e:
        logger.warning("⚠️ Rate fetch failed (%s), using cached/fallback.", e)

    _cached_rates = LAST_KNOWN_RATES.copy()
    _rates_fetched_at = now  # Don't hammer the API on repeated failures
    _rates_source = "fallback"
    logger.warning(
        "⚠️  Using fallback rates: USD=%.4f  GBP=%.4f  EUR=%.4f",
        _cached_rates["USD"], _cached_rates["GBP"], _cached_rates["EUR"],
    )
    return _cached_rates


# ── Helpers ───────────────────────────────────────────────────────────────────

def _parse_price(price) -> float | None:
    """Safely parse price from float, int, or string. Returns None on failure."""
    if price is None:
        return None
    try:
        if isinstance(price, (int, float)):
            return float(price)
        cleaned = re.sub(r"[^\d.]", "", str(price))
        return float(cleaned) if cleaned else None
    except (TypeError, ValueError):
        return None


def _normalize_currency(currency) -> str:
    """Normalize currency string to 'GBP', 'USD', 'EUR', or 'INR'."""
    if not currency:
        return "USD"
    c = str(currency).upper().strip()
    if c in ("GBP", "£", "UKP", "UK"):
        return "GBP"
    if c in ("USD", "$", "US"):
        return "USD"
    if c in ("EUR", "€", "EURO"):
        return "EUR"
    if c in ("INR", "₹", "RS", "RS."):
        return "INR"
    return c  # Pass through unknown currencies


# ── Core Functions ────────────────────────────────────────────────────────────

def calculate_cost_inr(price, currency, rates: dict) -> float | None:
    """
    Formula: cost_inr = price × (rate + 12) + 2000
    INR prices are already in INR — pass through with fixed fee only.
    """
    p = _parse_price(price)
    if p is None or p <= 0:
        return None

    curr = _normalize_currency(currency)

    if curr == "INR":
        return round(p + FIXED_FEE, 2)

    # Rate lookup: live cache first, then LAST_KNOWN_RATES, then USD fallback
    rate_source = "live"
    rate = rates.get(curr)
    if not rate:
        rate = LAST_KNOWN_RATES.get(curr)
        rate_source = "fallback"
    if not rate:
        rate = LAST_KNOWN_RATES["USD"]
        rate_source = "USD-fallback"

    cost = (p * (rate + RATE_OFFSET)) + FIXED_FEE
    return round(cost, 2)


def calculate_price_inr(price, currency, rates: dict, _log: bool = False) -> float | None:
    """
    Calculate final INR selling price with optional step-by-step logging.

    Formula: ((price × (rate + 12)) + 2000) × markup

    USD < $1,000  → × 1.25
    USD ≥ $1,000  → × 1.22
    EUR < €1,000  → × 1.25
    EUR ≥ €1,000  → × 1.22
    GBP < £1,000  → × 1.25
    GBP ≥ £1,000  → × 1.25

    Pass _log=True to emit a step-by-step trace at INFO level.
    """
    p = _parse_price(price)
    if p is None or p <= 0:
        return None

    curr = _normalize_currency(currency)

    if curr == "INR":
        result = float(int(round(p * 1.25)))
        if _log:
            logger.info(
                "[Pricing] INR pass-through: ₹%.2f × 1.25 = ₹%.0f", p, result
            )
        return result

    # ── Rate lookup ─────────────────────────────────────────────────────────
    rate_source = "live"
    rate = rates.get(curr)
    if not rate:
        rate = LAST_KNOWN_RATES.get(curr)
        rate_source = "fallback"
    if not rate:
        rate = LAST_KNOWN_RATES["USD"]
        rate_source = "USD-fallback"

    # ── Markup tier ──────────────────────────────────────────────────────────
    if curr == "USD":
        markup = MARKUP_USD_ABOVE if p >= 1000 else MARKUP_USD_BELOW
    elif curr == "EUR":
        markup = MARKUP_EUR_ABOVE if p >= 1000 else MARKUP_EUR_BELOW
    elif curr == "GBP":
        markup = MARKUP_GBP_ABOVE if p >= 1000 else MARKUP_GBP_BELOW
    else:
        markup = 1.25

    # ── Calculation steps ────────────────────────────────────────────────────
    adjusted_rate   = rate + RATE_OFFSET          # rate + 12
    converted_inr   = p * adjusted_rate           # price × adjusted_rate
    after_fee       = converted_inr + FIXED_FEE   # + ₹2,000
    selling         = int(round(after_fee * markup))

    if _log:
        logger.info(
            "[Pricing] %s %.2f → ₹%d\n"
            "  1. Supplier price     : %s %.2f\n"
            "  2. Live %s→INR rate   : %.4f  (source: %s)\n"
            "  3. Adjusted rate (+%d): %.4f\n"
            "  4. Converted INR      : %.2f × %.4f = ₹%.2f\n"
            "  5. After ₹%d fee      : ₹%.2f\n"
            "  6. Markup ×%.2f       : ₹%d",
            curr, p, selling,
            curr, p,
            curr, rate, rate_source,
            RATE_OFFSET, adjusted_rate,
            p, adjusted_rate, converted_inr,
            FIXED_FEE, after_fee,
            markup, selling,
        )

    return float(selling)


def log_price_calculation(price, currency, rates: dict) -> float | None:
    """
    Convenience wrapper: always emits the step-by-step log and returns the price.
    Useful for debugging specific products.
    """
    return calculate_price_inr(price, currency, rates, _log=True)


def calculate_compare_price(final_price) -> float | None:
    """
    Fallback compare price: 25% above selling price.
    Rounded to nearest whole INR per spec.
    """
    p = _parse_price(final_price)
    if p is None or p <= 0:
        return None
    return float(int(round(p * 1.25)))


def calculate_compare_price_from_ticket(ticket_price, currency, rates: dict) -> float | None:
    """
    Convert the real ticketPrice (original RRP) to INR.
    """
    return calculate_price_inr(ticket_price, currency, rates)
