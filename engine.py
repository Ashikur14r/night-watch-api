"""
Core Night Watch engine: strict validation, built-in facts, all 48 history
features, rule AST evaluation, bank ledger mechanics, holds, freezes, and
analyst verdicts.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from compiler import (
    BUILTIN_FACTS,
    CompilationError,
    CompiledRule,
    CompiledRuleset,
    EVENT_FIELDS,
    FEATURE_KEYWORDS,
    KNOWN_KEYWORDS,
    compile_ruleset,
)

# ---------------------------------------------------------------------------
# Constants & Enums
# ---------------------------------------------------------------------------

DHAKA_TZ = timezone(timedelta(hours=6))

ALL_EVENT_TYPES: Set[str] = {
    "ANALYST_VERDICT",
    "BENEFICIARY_ADD",
    "BILL_PAY",
    "CARD_TXN",
    "DEVICE_CHANGE",
    "LOGIN",
    "MFS_CASHOUT",
    "PASSWORD_RESET",
    "REMITTANCE_IN",
    "RULES_UPDATE",
    "SALARY_CREDIT",
    "SESSION_END",
    "SESSION_START",
    "SIM_SWAP",
    "TRANSFER",
}

MONEY_IN_TYPES: Set[str] = {"SALARY_CREDIT", "REMITTANCE_IN"}
MONEY_OUT_TYPES: Set[str] = {"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"}
MONEY_TYPES: Set[str] = MONEY_IN_TYPES | MONEY_OUT_TYPES

VALID_SEGMENTS: Set[str] = {
    "STUDENT",
    "SALARIED",
    "BUSINESS",
    "ELDERLY",
    "EXPAT_FAMILY",
    "GENERAL",
}
VALID_AGE_BANDS: Set[str] = {"18-25", "26-35", "36-45", "46-59", "60+"}
VALID_RAILS: Set[str] = {"NPSB", "BEFTN", "RTGS", "INTERNAL"}
VALID_ENTRY_MODES: Set[str] = {"ONLINE", "POS"}
VALID_VERDICTS: Set[str] = {"FRAUD", "LEGIT"}

DECISION_SEVERITY: Dict[str, int] = {
    "APPROVE": 0,
    "HOLD": 1,
    "DECLINE": 2,
}

TS_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})\+06:00$")
DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")

ACK_BODY: Dict[str, Any] = {
    "decision": "ACK",
    "reason_codes": ["NONE"],
    "matched_rules": [],
    "actions": [],
}

MISSING = object()


class ValidationError(Exception):
    def __init__(self, status: int, code: str) -> None:
        super().__init__(code)
        self.status = status
        self.code = code


# ---------------------------------------------------------------------------
# Strict Type Helpers & Timestamp Parsing
# ---------------------------------------------------------------------------

def is_strict_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def is_strict_bool(v: Any) -> bool:
    return isinstance(v, bool)


def is_strict_str(v: Any) -> bool:
    return isinstance(v, str)


def canonical_payload(payload: Dict[str, Any]) -> str:
    """Canonical JSON string preserving strict types (bool vs int) and ignoring key order."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def parse_dhaka_ts(ts_str: Any) -> Tuple[int, date, int, str]:
    """
    Validate and parse YYYY-MM-DDTHH:MM:SS+06:00.
    Returns (epoch_seconds, dhaka_date, dhaka_hour, dhaka_hour_key).
    """
    if not is_strict_str(ts_str):
        raise ValidationError(400, "INVALID_FIELD")
    m = TS_RE.match(ts_str)
    if not m:
        raise ValidationError(400, "INVALID_FIELD")
    yr, mo, dy, hr, mn, sc = (int(x) for x in m.groups())
    try:
        dt = datetime(yr, mo, dy, hr, mn, sc, tzinfo=DHAKA_TZ)
    except ValueError as exc:
        raise ValidationError(400, "INVALID_FIELD") from exc
    epoch = int(dt.timestamp())
    return epoch, date(yr, mo, dy), hr, ts_str[:13]


def parse_date_str(d_str: Any) -> date:
    if not is_strict_str(d_str):
        raise ValidationError(400, "INVALID_FIELD")
    m = DATE_RE.match(d_str)
    if not m:
        raise ValidationError(400, "INVALID_FIELD")
    yr, mo, dy = (int(x) for x in m.groups())
    try:
        return date(yr, mo, dy)
    except ValueError as exc:
        raise ValidationError(400, "INVALID_FIELD") from exc


def _require_key(obj: Dict[str, Any], key: str) -> Any:
    if key not in obj or obj[key] is None:
        raise ValidationError(400, "MISSING_FIELD")
    return obj[key]


def _require_str(obj: Dict[str, Any], key: str, non_empty: bool = False) -> str:
    val = _require_key(obj, key)
    if not is_strict_str(val):
        raise ValidationError(400, "INVALID_FIELD")
    if non_empty and len(val) == 0:
        raise ValidationError(400, "INVALID_FIELD")
    return val


def _require_int(obj: Dict[str, Any], key: str, min_val: Optional[int] = None) -> int:
    val = _require_key(obj, key)
    if not is_strict_int(val):
        raise ValidationError(400, "INVALID_FIELD")
    if min_val is not None and val < min_val:
        raise ValidationError(400, "INVALID_FIELD")
    return val


def _require_enum(obj: Dict[str, Any], key: str, allowed: Set[str]) -> str:
    val = _require_key(obj, key)
    if not is_strict_str(val) or val not in allowed:
        raise ValidationError(400, "INVALID_FIELD")
    return val


def _validate_customer(event: Dict[str, Any]) -> None:
    cust = _require_key(event, "customer")
    if not isinstance(cust, dict):
        raise ValidationError(400, "INVALID_FIELD")
    _require_str(cust, "id", non_empty=True)
    _require_enum(cust, "segment", VALID_SEGMENTS)
    _require_enum(cust, "age_band", VALID_AGE_BANDS)
    _require_int(cust, "account_age_days", min_val=0)
    _require_int(cust, "last_active_days", min_val=0)
    _require_int(cust, "avg_monthly_out", min_val=0)
    _require_str(cust, "home_geo")


def _validate_counterparty(event: Dict[str, Any]) -> None:
    cp = _require_key(event, "counterparty")
    if not isinstance(cp, dict):
        raise ValidationError(400, "INVALID_FIELD")
    _require_str(cp, "account_id", non_empty=True)
    _require_str(cp, "bank")
    _require_str(cp, "name")
    if "first_seen" not in cp:
        raise ValidationError(400, "MISSING_FIELD")
    if cp["first_seen"] is not None:
        parse_date_str(cp["first_seen"])


def _validate_beneficiary(event: Dict[str, Any]) -> None:
    ben = _require_key(event, "beneficiary")
    if not isinstance(ben, dict):
        raise ValidationError(400, "INVALID_FIELD")
    _require_str(ben, "account_id", non_empty=True)
    _require_str(ben, "bank")
    _require_str(ben, "name")


def _validate_merchant(event: Dict[str, Any]) -> None:
    merch = _require_key(event, "merchant")
    if not isinstance(merch, dict):
        raise ValidationError(400, "INVALID_FIELD")
    _require_str(merch, "id", non_empty=True)
    _require_str(merch, "category")
    _require_str(merch, "country")


def _validate_optional_memo(event: Dict[str, Any]) -> None:
    if "memo" in event and event["memo"] is not None:
        if not is_strict_str(event["memo"]):
            raise ValidationError(400, "INVALID_FIELD")


def _validate_config(event: Dict[str, Any]) -> None:
    cfg = _require_key(event, "config")
    if not isinstance(cfg, dict):
        raise ValidationError(400, "INVALID_FIELD")
    parse_dhaka_ts(_require_key(cfg, "night_start"))
    parse_dhaka_ts(_require_key(cfg, "night_end"))
    _require_int(cfg, "hold_capacity_per_hour", min_val=0)
    _require_int(cfg, "gap_timeout_ms", min_val=0)
    accounts = _require_key(cfg, "accounts")
    if not isinstance(accounts, list):
        raise ValidationError(400, "INVALID_FIELD")
    for acc in accounts:
        if not isinstance(acc, dict):
            raise ValidationError(400, "INVALID_FIELD")
        _require_str(acc, "account_id", non_empty=True)
        _require_str(acc, "customer_id", non_empty=True)
        _require_int(acc, "balance", min_val=0)
    rules = _require_key(cfg, "rules")
    if not isinstance(rules, dict):
        raise ValidationError(400, "INVALID_FIELD")


def validate_event_schema(event: Dict[str, Any]) -> Tuple[int, date, int, str]:
    """
    Validate envelope and type-specific schema.
    Raises ValidationError(400, CODE) on any violation.
    Returns parsed ts info: (ts_epoch, dhaka_date, dhaka_hour, dhaka_hour_key).
    """
    _require_str(event, "session_id", non_empty=True)
    seq = _require_int(event, "seq", min_val=1)
    ev_type = _require_key(event, "type")
    if not is_strict_str(ev_type):
        raise ValidationError(400, "INVALID_FIELD")
    if ev_type not in ALL_EVENT_TYPES:
        raise ValidationError(400, "UNKNOWN_TYPE")

    ts_raw = _require_key(event, "ts")
    rec_raw = _require_key(event, "received_at")
    ts_epoch, dhaka_date, dhaka_hour, dhaka_hour_key = parse_dhaka_ts(ts_raw)
    rec_epoch, _, _, _ = parse_dhaka_ts(rec_raw)
    if rec_epoch < ts_epoch:
        raise ValidationError(400, "INVALID_FIELD")

    if ev_type == "SESSION_START":
        if seq != 1:
            raise ValidationError(400, "INVALID_FIELD")
        _validate_config(event)
    elif ev_type == "SESSION_END":
        pass
    elif ev_type == "RULES_UPDATE":
        rules = _require_key(event, "rules")
        if not isinstance(rules, dict):
            raise ValidationError(400, "INVALID_FIELD")
    elif ev_type == "ANALYST_VERDICT":
        _require_int(event, "ref_seq", min_val=1)
        _require_enum(event, "verdict", VALID_VERDICTS)
    elif ev_type == "BENEFICIARY_ADD":
        _validate_customer(event)
        _validate_beneficiary(event)
    elif ev_type == "BILL_PAY":
        _validate_customer(event)
        _require_str(event, "account_id", non_empty=True)
        _require_int(event, "amount", min_val=1)
        _require_str(event, "biller_category")
    elif ev_type == "CARD_TXN":
        _validate_customer(event)
        _require_str(event, "account_id", non_empty=True)
        _require_int(event, "amount", min_val=1)
        _require_str(event, "card_id", non_empty=True)
        _validate_merchant(event)
        _require_enum(event, "entry_mode", VALID_ENTRY_MODES)
    elif ev_type == "DEVICE_CHANGE":
        _validate_customer(event)
        _require_str(event, "old_device_id", non_empty=True)
        _require_str(event, "new_device_id", non_empty=True)
    elif ev_type == "LOGIN":
        _validate_customer(event)
        _require_str(event, "device_id", non_empty=True)
        _require_str(event, "geo")
        succ = _require_key(event, "success")
        if not is_strict_bool(succ):
            raise ValidationError(400, "INVALID_FIELD")
    elif ev_type == "MFS_CASHOUT":
        _validate_customer(event)
        _require_str(event, "account_id", non_empty=True)
        _require_int(event, "amount", min_val=1)
        _require_str(event, "agent_id", non_empty=True)
        _require_str(event, "geo")
        _validate_optional_memo(event)
    elif ev_type == "PASSWORD_RESET":
        _validate_customer(event)
        _require_str(event, "device_id", non_empty=True)
        _require_str(event, "method")
    elif ev_type == "REMITTANCE_IN":
        _validate_customer(event)
        _require_str(event, "account_id", non_empty=True)
        _require_int(event, "amount", min_val=1)
        _require_str(event, "source_country")
    elif ev_type == "SALARY_CREDIT":
        _validate_customer(event)
        _require_str(event, "account_id", non_empty=True)
        _require_int(event, "amount", min_val=1)
        _require_str(event, "source")
    elif ev_type == "SIM_SWAP":
        _validate_customer(event)
    elif ev_type == "TRANSFER":
        _validate_customer(event)
        _require_str(event, "account_id", non_empty=True)
        _require_int(event, "amount", min_val=1)
        _require_enum(event, "rail", VALID_RAILS)
        _require_str(event, "device_id", non_empty=True)
        _require_str(event, "geo")
        _validate_counterparty(event)
        _validate_optional_memo(event)

    return ts_epoch, dhaka_date, dhaka_hour, dhaka_hour_key


# ---------------------------------------------------------------------------
# Event Schema Sanitizer (§7.2: ignore unlisted fields) & Dotted-Path Access
# ---------------------------------------------------------------------------

_ENVELOPE_KEYS = ("session_id", "seq", "type", "ts", "received_at")
_CUSTOMER_KEYS = ("id", "segment", "age_band", "account_age_days", "last_active_days", "avg_monthly_out", "home_geo")
_COUNTERPARTY_KEYS = ("account_id", "bank", "name", "first_seen")
_BENEFICIARY_KEYS = ("account_id", "bank", "name")
_MERCHANT_KEYS = ("id", "category", "country")

_TYPE_FIELDS: Dict[str, Tuple[str, ...]] = {
    "ANALYST_VERDICT": ("ref_seq", "verdict"),
    "BENEFICIARY_ADD": ("customer", "beneficiary"),
    "BILL_PAY": ("customer", "account_id", "amount", "biller_category"),
    "CARD_TXN": ("customer", "account_id", "amount", "card_id", "merchant", "entry_mode"),
    "DEVICE_CHANGE": ("customer", "old_device_id", "new_device_id"),
    "LOGIN": ("customer", "device_id", "geo", "success"),
    "MFS_CASHOUT": ("customer", "account_id", "amount", "agent_id", "geo", "memo"),
    "PASSWORD_RESET": ("customer", "device_id", "method"),
    "REMITTANCE_IN": ("customer", "account_id", "amount", "source_country"),
    "RULES_UPDATE": ("rules",),
    "SALARY_CREDIT": ("customer", "account_id", "amount", "source"),
    "SESSION_END": (),
    "SESSION_START": ("config",),
    "SIM_SWAP": ("customer",),
    "TRANSFER": ("customer", "account_id", "amount", "rail", "device_id", "geo", "counterparty", "memo"),
}


def sanitize_event(event: Dict[str, Any]) -> Dict[str, Any]:
    """Return a copy keeping only documented §7.2–7.7 fields for this event type."""
    ev_type = event["type"]
    clean: Dict[str, Any] = {k: event[k] for k in _ENVELOPE_KEYS if k in event}
    for k in _TYPE_FIELDS.get(ev_type, ()):
        if k not in event:
            continue
        val = event[k]
        if k == "customer" and isinstance(val, dict):
            clean[k] = {ck: val[ck] for ck in _CUSTOMER_KEYS if ck in val}
        elif k == "counterparty" and isinstance(val, dict):
            clean[k] = {ck: val[ck] for ck in _COUNTERPARTY_KEYS if ck in val}
        elif k == "beneficiary" and isinstance(val, dict):
            clean[k] = {ck: val[ck] for ck in _BENEFICIARY_KEYS if ck in val}
        elif k == "merchant" and isinstance(val, dict):
            clean[k] = {ck: val[ck] for ck in _MERCHANT_KEYS if ck in val}
        else:
            clean[k] = val
    return clean


def get_event_path(event: Dict[str, Any], dotted: str) -> Any:
    """Resolve dotted path (without leading 'event.') on event dict. Returns MISSING if absent or None."""
    cur: Any = event
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return MISSING
        cur = cur[part]
        if cur is None:
            return MISSING
    return cur


# ---------------------------------------------------------------------------
# Feature Specification Table (All 48 Features from Rule Language §2)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FeatureSpec:
    agg: str  # "count", "sum", "max", "distinct", "last_field", "mins_since"
    types: frozenset[str]
    key_path: str  # dotted path without "event."
    window_min: Optional[int] = None
    include_current: bool = False
    value_path: Optional[str] = None  # dotted path without "event."
    filter_fn: Optional[Callable[[Dict[str, Any]], bool]] = None
    empty_is_zero: bool = True  # True -> 0 when empty; False -> None (missing)


def _filt_amount_gte_10000(ev: Dict[str, Any]) -> bool:
    amt = ev.get("amount")
    return is_strict_int(amt) and amt >= 10000


def _filt_amount_lte_100(ev: Dict[str, Any]) -> bool:
    amt = ev.get("amount")
    return is_strict_int(amt) and amt <= 100


def _filt_login_fail(ev: Dict[str, Any]) -> bool:
    return ev.get("success") is False


def _filt_login_ok(ev: Dict[str, Any]) -> bool:
    return ev.get("success") is True


def _filt_first_seen_null(ev: Dict[str, Any]) -> bool:
    cp = ev.get("counterparty")
    return isinstance(cp, dict) and cp.get("first_seen") is None


OUTGOING_TYPES = frozenset({"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"})

FEATURE_SPECS: Dict[str, FeatureSpec] = {
    "f.agents_90m": FeatureSpec(
        agg="distinct",
        types=frozenset({"MFS_CASHOUT"}),
        key_path="account_id",
        window_min=90,
        include_current=True,
        value_path="agent_id",
        empty_is_zero=True,
    ),
    "f.bills_20m": FeatureSpec(
        agg="count",
        types=frozenset({"BILL_PAY"}),
        key_path="account_id",
        window_min=20,
        include_current=False,
        empty_is_zero=True,
    ),
    "f.card_30m": FeatureSpec(
        agg="count",
        types=frozenset({"CARD_TXN"}),
        key_path="card_id",
        window_min=30,
        include_current=False,
        empty_is_zero=True,
    ),
    "f.card_cnt_5m": FeatureSpec(
        agg="count",
        types=frozenset({"CARD_TXN"}),
        key_path="card_id",
        window_min=5,
        include_current=False,
        empty_is_zero=True,
    ),
    "f.card_count_10m": FeatureSpec(
        agg="count",
        types=frozenset({"CARD_TXN"}),
        key_path="card_id",
        window_min=10,
        include_current=False,
        empty_is_zero=True,
    ),
    "f.card_max_120m": FeatureSpec(
        agg="max",
        types=frozenset({"CARD_TXN"}),
        key_path="card_id",
        window_min=120,
        include_current=True,
        value_path="amount",
        empty_is_zero=False,
    ),
    "f.card_max_30m": FeatureSpec(
        agg="max",
        types=frozenset({"CARD_TXN"}),
        key_path="card_id",
        window_min=30,
        include_current=False,
        value_path="amount",
        empty_is_zero=False,
    ),
    "f.card_txn_15m": FeatureSpec(
        agg="count",
        types=frozenset({"CARD_TXN"}),
        key_path="card_id",
        window_min=15,
        include_current=False,
        empty_is_zero=True,
    ),
    "f.cash_count_60m": FeatureSpec(
        agg="count",
        types=frozenset({"MFS_CASHOUT"}),
        key_path="customer.id",
        window_min=60,
        include_current=False,
        empty_is_zero=True,
    ),
    "f.cash_max_45m": FeatureSpec(
        agg="max",
        types=frozenset({"MFS_CASHOUT"}),
        key_path="account_id",
        window_min=45,
        include_current=False,
        value_path="amount",
        empty_is_zero=False,
    ),
    "f.cashouts_10m": FeatureSpec(
        agg="count",
        types=frozenset({"MFS_CASHOUT"}),
        key_path="account_id",
        window_min=10,
        include_current=False,
        empty_is_zero=True,
    ),
    "f.cp_senders_30m": FeatureSpec(
        agg="distinct",
        types=frozenset({"TRANSFER"}),
        key_path="counterparty.account_id",
        window_min=30,
        include_current=True,
        value_path="account_id",
        empty_is_zero=True,
    ),
    "f.cust_amt_60m": FeatureSpec(
        agg="sum",
        types=frozenset({"TRANSFER", "LOGIN"}),
        key_path="customer.id",
        window_min=60,
        include_current=False,
        value_path="amount",
        empty_is_zero=True,
    ),
    "f.dev_big_60m": FeatureSpec(
        agg="count",
        types=frozenset({"TRANSFER", "MFS_CASHOUT"}),
        key_path="device_id",
        window_min=60,
        include_current=False,
        filter_fn=_filt_amount_gte_10000,
        empty_is_zero=True,
    ),
    "f.dev_fail_30m": FeatureSpec(
        agg="count",
        types=frozenset({"LOGIN"}),
        key_path="device_id",
        window_min=30,
        include_current=False,
        filter_fn=_filt_login_fail,
        empty_is_zero=True,
    ),
    "f.dev_people_60m": FeatureSpec(
        agg="distinct",
        types=frozenset({"LOGIN", "TRANSFER"}),
        key_path="device_id",
        window_min=60,
        include_current=False,
        value_path="customer.id",
        empty_is_zero=True,
    ),
    "f.devices_60m": FeatureSpec(
        agg="distinct",
        types=frozenset({"LOGIN"}),
        key_path="customer.id",
        window_min=60,
        include_current=False,
        value_path="device_id",
        empty_is_zero=True,
    ),
    "f.failed_25m": FeatureSpec(
        agg="count",
        types=frozenset({"LOGIN"}),
        key_path="customer.id",
        window_min=25,
        include_current=False,
        filter_fn=_filt_login_fail,
        empty_is_zero=True,
    ),
    "f.failed_logins_20m": FeatureSpec(
        agg="count",
        types=frozenset({"LOGIN"}),
        key_path="customer.id",
        window_min=20,
        include_current=False,
        filter_fn=_filt_login_fail,
        empty_is_zero=True,
    ),
    "f.failed_logins_30m": FeatureSpec(
        agg="count",
        types=frozenset({"LOGIN"}),
        key_path="customer.id",
        window_min=30,
        include_current=False,
        filter_fn=_filt_login_fail,
        empty_is_zero=True,
    ),
    "f.failed_logins_45m": FeatureSpec(
        agg="count",
        types=frozenset({"LOGIN"}),
        key_path="customer.id",
        window_min=45,
        include_current=False,
        filter_fn=_filt_login_fail,
        empty_is_zero=True,
    ),
    "f.failed_logins_60m": FeatureSpec(
        agg="count",
        types=frozenset({"LOGIN"}),
        key_path="customer.id",
        window_min=60,
        include_current=False,
        filter_fn=_filt_login_fail,
        empty_is_zero=True,
    ),
    "f.last_memo": FeatureSpec(
        agg="last_field",
        types=frozenset({"TRANSFER"}),
        key_path="account_id",
        value_path="memo",
        empty_is_zero=False,
    ),
    "f.last_out_memo": FeatureSpec(
        agg="last_field",
        types=frozenset({"TRANSFER", "MFS_CASHOUT"}),
        key_path="account_id",
        value_path="memo",
        empty_is_zero=False,
    ),
    "f.last_reset_method": FeatureSpec(
        agg="last_field",
        types=frozenset({"PASSWORD_RESET"}),
        key_path="customer.id",
        value_path="method",
        empty_is_zero=False,
    ),
    "f.mins_since_device_change": FeatureSpec(
        agg="mins_since",
        types=frozenset({"DEVICE_CHANGE"}),
        key_path="customer.id",
        empty_is_zero=False,
    ),
    "f.mins_since_fail": FeatureSpec(
        agg="mins_since",
        types=frozenset({"LOGIN"}),
        key_path="customer.id",
        filter_fn=_filt_login_fail,
        empty_is_zero=False,
    ),
    "f.mins_since_login": FeatureSpec(
        agg="mins_since",
        types=frozenset({"LOGIN"}),
        key_path="customer.id",
        filter_fn=_filt_login_ok,
        empty_is_zero=False,
    ),
    "f.mins_since_out": FeatureSpec(
        agg="mins_since",
        types=OUTGOING_TYPES,
        key_path="account_id",
        empty_is_zero=False,
    ),
    "f.mins_since_reset": FeatureSpec(
        agg="mins_since",
        types=frozenset({"PASSWORD_RESET"}),
        key_path="customer.id",
        empty_is_zero=False,
    ),
    "f.mins_since_sim_swap": FeatureSpec(
        agg="mins_since",
        types=frozenset({"SIM_SWAP"}),
        key_path="customer.id",
        empty_is_zero=False,
    ),
    "f.new_device": FeatureSpec(
        agg="last_field",
        types=frozenset({"DEVICE_CHANGE"}),
        key_path="customer.id",
        value_path="new_device_id",
        empty_is_zero=False,
    ),
    "f.out_cnt_60m": FeatureSpec(
        agg="count",
        types=OUTGOING_TYPES,
        key_path="account_id",
        window_min=60,
        include_current=False,
        empty_is_zero=True,
    ),
    "f.out_count_10m": FeatureSpec(
        agg="count",
        types=OUTGOING_TYPES,
        key_path="account_id",
        window_min=10,
        include_current=False,
        empty_is_zero=True,
    ),
    "f.out_count_15m": FeatureSpec(
        agg="count",
        types=OUTGOING_TYPES,
        key_path="account_id",
        window_min=15,
        include_current=False,
        empty_is_zero=True,
    ),
    "f.out_count_20m": FeatureSpec(
        agg="count",
        types=OUTGOING_TYPES,
        key_path="account_id",
        window_min=20,
        include_current=False,
        empty_is_zero=True,
    ),
    "f.out_count_25m": FeatureSpec(
        agg="count",
        types=OUTGOING_TYPES,
        key_path="account_id",
        window_min=25,
        include_current=False,
        empty_is_zero=True,
    ),
    "f.out_count_30m": FeatureSpec(
        agg="count",
        types=OUTGOING_TYPES,
        key_path="account_id",
        window_min=30,
        include_current=False,
        empty_is_zero=True,
    ),
    "f.out_new_sum_90m": FeatureSpec(
        agg="sum",
        types=frozenset({"TRANSFER"}),
        key_path="account_id",
        window_min=90,
        include_current=False,
        value_path="amount",
        filter_fn=_filt_first_seen_null,
        empty_is_zero=True,
    ),
    "f.out_sum_30m_inc": FeatureSpec(
        agg="sum",
        types=OUTGOING_TYPES,
        key_path="account_id",
        window_min=30,
        include_current=True,
        value_path="amount",
        empty_is_zero=True,
    ),
    "f.out_sum_15m": FeatureSpec(
        agg="sum",
        types=OUTGOING_TYPES,
        key_path="account_id",
        window_min=15,
        include_current=False,
        value_path="amount",
        empty_is_zero=True,
    ),
    "f.out_sum_30m": FeatureSpec(
        agg="sum",
        types=OUTGOING_TYPES,
        key_path="account_id",
        window_min=30,
        include_current=False,
        value_path="amount",
        empty_is_zero=True,
    ),
    "f.out_sum_60m": FeatureSpec(
        agg="sum",
        types=OUTGOING_TYPES,
        key_path="account_id",
        window_min=60,
        include_current=False,
        value_path="amount",
        empty_is_zero=True,
    ),
    "f.out_sum_90m": FeatureSpec(
        agg="sum",
        types=OUTGOING_TYPES,
        key_path="account_id",
        window_min=90,
        include_current=False,
        value_path="amount",
        empty_is_zero=True,
    ),
    "f.payers_60m": FeatureSpec(
        agg="distinct",
        types=frozenset({"TRANSFER"}),
        key_path="counterparty.account_id",
        window_min=60,
        include_current=False,
        value_path="account_id",
        empty_is_zero=True,
    ),
    "f.senders_15m": FeatureSpec(
        agg="distinct",
        types=frozenset({"TRANSFER"}),
        key_path="counterparty.account_id",
        window_min=15,
        include_current=True,
        value_path="account_id",
        empty_is_zero=True,
    ),
    "f.senders_to_cp_60m": FeatureSpec(
        agg="distinct",
        types=frozenset({"TRANSFER"}),
        key_path="counterparty.account_id",
        window_min=60,
        include_current=True,
        value_path="account_id",
        empty_is_zero=True,
    ),
    "f.small_card_10m": FeatureSpec(
        agg="count",
        types=frozenset({"CARD_TXN"}),
        key_path="card_id",
        window_min=10,
        include_current=False,
        filter_fn=_filt_amount_lte_100,
        empty_is_zero=True,
    ),
    "f.tr_max_60m": FeatureSpec(
        agg="max",
        types=frozenset({"TRANSFER"}),
        key_path="account_id",
        window_min=60,
        include_current=False,
        value_path="amount",
        empty_is_zero=False,
    ),
}

assert set(FEATURE_SPECS.keys()) == FEATURE_KEYWORDS, "Feature spec table mismatch!"


# ---------------------------------------------------------------------------
# Rule AST Evaluator (Strict JSON Typing & Missing Semantics)
# ---------------------------------------------------------------------------

def _json_type_tag(v: Any) -> str:
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, int):
        return "int"
    if isinstance(v, str):
        return "str"
    if v is None:
        return "null"
    return type(v).__name__


def _strict_eq(a: Any, b: Any) -> bool:
    return _json_type_tag(a) == _json_type_tag(b) and a == b


def eval_condition(
    cond: Dict[str, Any],
    event: Dict[str, Any],
    computed_facts: Dict[str, Any],
) -> bool:
    if "all" in cond:
        return all(eval_condition(c, event, computed_facts) for c in cond["all"])
    if "any" in cond:
        return any(eval_condition(c, event, computed_facts) for c in cond["any"])
    if "not" in cond:
        return not eval_condition(cond["not"], event, computed_facts)

    fact_name = cond["fact"]
    op = cond["op"]
    target = cond.get("value")

    # Resolve fact value
    if fact_name not in KNOWN_KEYWORDS:
        val: Any = MISSING
    elif fact_name.startswith("event."):
        val = get_event_path(event, fact_name[6:])
    else:
        raw = computed_facts.get(fact_name, MISSING)
        val = MISSING if raw is None else raw

    if op == "is_missing":
        return val is MISSING or val is None

    # Every other operator is False when fact is missing or null
    if val is MISSING or val is None:
        return False

    if op == "eq":
        if _json_type_tag(val) != _json_type_tag(target):
            return False
        return val == target

    if op == "neq":
        if _json_type_tag(val) != _json_type_tag(target):
            return False
        return val != target

    if op in ("gt", "gte", "lt", "lte"):
        if not (is_strict_int(val) and is_strict_int(target)):
            return False
        if op == "gt":
            return val > target
        if op == "gte":
            return val >= target
        if op == "lt":
            return val < target
        return val <= target

    if op == "in":
        if not isinstance(target, list):
            return False
        return any(_strict_eq(val, elem) for elem in target)

    if op == "not_in":
        if not isinstance(target, list):
            return False
        return all(not _strict_eq(val, elem) for elem in target)

    if op == "contains_any":
        if not is_strict_str(val) or not isinstance(target, list):
            return False
        val_norm = unicodedata.normalize("NFC", val).lower()
        for elem in target:
            if is_strict_str(elem):
                elem_norm = unicodedata.normalize("NFC", elem).lower()
                if elem_norm in val_norm:
                    return True
        return False

    return False


# ---------------------------------------------------------------------------
# Session State & Bank Mechanics
# ---------------------------------------------------------------------------

@dataclass
class HistoryEntry:
    seq: int
    ts_epoch: int
    event: Dict[str, Any]


@dataclass
class OpenHold:
    seq: int
    account_id: str
    amount: int
    is_internal: bool
    receiver_account_id: Optional[str]


@dataclass
class SessionState:
    session_id: str
    hold_capacity_per_hour: int
    gap_timeout_ms: int
    balances: Dict[str, int]
    account_customer: Dict[str, str]
    ruleset: CompiledRuleset
    frozen_accounts: Set[str] = field(default_factory=set)
    holds_by_hour: Dict[str, int] = field(default_factory=dict)
    open_holds: Dict[int, OpenHold] = field(default_factory=dict)
    confirmed_fraud_payees: Set[str] = field(default_factory=set)
    history: List[HistoryEntry] = field(default_factory=list)
    history_by_seq: Dict[int, HistoryEntry] = field(default_factory=dict)
    # Idempotency cache: seq -> (canonical_payload_str, status_code, response_body)
    processed: Dict[int, Tuple[str, int, Dict[str, Any]]] = field(default_factory=dict)
    next_expected_seq: int = 2

    def check_accounts(self, event: Dict[str, Any]) -> None:
        ev_type = event["type"]
        if ev_type in MONEY_TYPES:
            if event["account_id"] not in self.balances:
                raise ValidationError(400, "UNKNOWN_ACCOUNT")
            if ev_type == "TRANSFER" and event["rail"] == "INTERNAL":
                cp_acc = event["counterparty"]["account_id"]
                if cp_acc not in self.balances:
                    raise ValidationError(400, "UNKNOWN_ACCOUNT")

    def compute_builtin_fact(
        self,
        fact_name: str,
        event: Dict[str, Any],
        ts_epoch: int,
        dhaka_date: date,
        dhaka_hour: int,
    ) -> Any:
        ev_type = event["type"]
        if fact_name == "account.balance":
            return self.balances[event["account_id"]]
        if fact_name == "txn.hour":
            return dhaka_hour
        if fact_name == "txn.geo_is_home":
            if ev_type not in ("TRANSFER", "MFS_CASHOUT"):
                return None
            if "geo" not in event or event["geo"] is None:
                return None
            return event["geo"] == event["customer"]["home_geo"]
        if fact_name == "txn.amount_pct_of_monthly_avg":
            denom = max(1, event["customer"]["avg_monthly_out"])
            return (event["amount"] * 100) // denom
        if fact_name == "counterparty.is_new":
            if ev_type != "TRANSFER":
                return None
            return event["counterparty"]["first_seen"] is None
        if fact_name == "counterparty.first_seen_days":
            if ev_type != "TRANSFER":
                return None
            fs = event["counterparty"]["first_seen"]
            if fs is None:
                return None
            fs_date = parse_date_str(fs)
            return (dhaka_date - fs_date).days
        if fact_name == "counterparty.confirmed_fraud":
            if ev_type != "TRANSFER":
                return None
            return event["counterparty"]["account_id"] in self.confirmed_fraud_payees
        if fact_name == "counterparty.mins_since_beneficiary_add":
            if ev_type != "TRANSFER":
                return None
            cust_id = event["customer"]["id"]
            payee_acc = event["counterparty"]["account_id"]
            for entry in reversed(self.history):
                pev = entry.event
                if (
                    pev["type"] == "BENEFICIARY_ADD"
                    and pev["customer"]["id"] == cust_id
                    and pev["beneficiary"]["account_id"] == payee_acc
                ):
                    return (ts_epoch - entry.ts_epoch) // 60
            return None
        return None

    def compute_feature(self, feat_name: str, event: Dict[str, Any], ts_epoch: int) -> Any:
        spec = FEATURE_SPECS[feat_name]
        cur_key = get_event_path(event, spec.key_path)
        if cur_key is MISSING:
            return None

        # Non-windowed "latest earlier" features
        if spec.agg in ("last_field", "mins_since"):
            for entry in reversed(self.history):
                pev = entry.event
                if pev["type"] not in spec.types:
                    continue
                pkey = get_event_path(pev, spec.key_path)
                if pkey is MISSING or not _strict_eq(pkey, cur_key):
                    continue
                if spec.filter_fn is not None and not spec.filter_fn(pev):
                    continue
                if spec.agg == "mins_since":
                    return (ts_epoch - entry.ts_epoch) // 60
                # last_field: return field value of THAT latest event (None if absent/null)
                assert spec.value_path is not None
                fval = get_event_path(pev, spec.value_path)
                return None if fval is MISSING else fval
            return None

        # Windowed features: [t - W*60, t] inclusive on both ends
        assert spec.window_min is not None
        win_start = ts_epoch - (spec.window_min * 60)

        matched_events: List[Dict[str, Any]] = []
        # History is strictly increasing in ts (since strictly increasing with seq)
        for entry in reversed(self.history):
            if entry.ts_epoch < win_start:
                break
            if entry.ts_epoch > ts_epoch:
                continue
            pev = entry.event
            if pev["type"] not in spec.types:
                continue
            pkey = get_event_path(pev, spec.key_path)
            if pkey is MISSING or not _strict_eq(pkey, cur_key):
                continue
            if spec.filter_fn is not None and not spec.filter_fn(pev):
                continue
            matched_events.append(pev)

        if spec.include_current:
            if event["type"] in spec.types:
                if spec.filter_fn is None or spec.filter_fn(event):
                    matched_events.append(event)

        if spec.agg == "count":
            return len(matched_events)

        if spec.agg == "sum":
            assert spec.value_path is not None
            total = 0
            for mev in matched_events:
                v = get_event_path(mev, spec.value_path)
                if v is not MISSING and is_strict_int(v):
                    total += v
            return total

        if spec.agg == "max":
            assert spec.value_path is not None
            best: Optional[int] = None
            for mev in matched_events:
                v = get_event_path(mev, spec.value_path)
                if v is not MISSING and is_strict_int(v):
                    if best is None or v > best:
                        best = v
            return best

        if spec.agg == "distinct":
            assert spec.value_path is not None
            seen: Set[Tuple[str, Any]] = set()
            for mev in matched_events:
                v = get_event_path(mev, spec.value_path)
                if v is not MISSING:
                    seen.add((_json_type_tag(v), v))
            return len(seen)

        return None

    def process_event(
        self,
        event: Dict[str, Any],
        ts_epoch: int,
        dhaka_date: date,
        dhaka_hour: int,
        dhaka_hour_key: str,
        canon: str,
    ) -> Tuple[int, Dict[str, Any]]:
        """Process a validated, in-order event and store its response under seq."""
        event = sanitize_event(event)
        seq = event["seq"]
        ev_type = event["type"]

        # Non-money events
        if ev_type not in MONEY_TYPES:
            status = 200
            body = dict(ACK_BODY)

            if ev_type == "RULES_UPDATE":
                try:
                    new_rs = compile_ruleset(event["rules"])
                    self.ruleset = new_rs
                except CompilationError:
                    status = 422
                    body = {"error": "COMPILATION_FAILED"}
                    # Previous ruleset stays in force; still takes its seq turn
                    self.processed[seq] = (canon, status, body)
                    return status, body

            elif ev_type == "ANALYST_VERDICT":
                ref_seq = event["ref_seq"]
                verdict = event["verdict"]
                ref_entry = self.history_by_seq.get(ref_seq)
                if ref_entry is not None:
                    ref_ev = ref_entry.event
                    if ref_ev["type"] == "TRANSFER" and verdict == "FRAUD":
                        self.confirmed_fraud_payees.add(ref_ev["counterparty"]["account_id"])
                hold = self.open_holds.pop(ref_seq, None)
                if hold is not None:
                    if verdict == "FRAUD":
                        self.balances[hold.account_id] += hold.amount
                    elif verdict == "LEGIT":
                        if hold.is_internal and hold.receiver_account_id is not None:
                            self.balances[hold.receiver_account_id] += hold.amount

            entry = HistoryEntry(seq=seq, ts_epoch=ts_epoch, event=event)
            self.history.append(entry)
            self.history_by_seq[seq] = entry
            self.processed[seq] = (canon, status, body)
            return status, body

        # --- Money Events Decision Pipeline (Problem Statement §10.2) ---
        acc_id = event["account_id"]
        amount = event["amount"]

        # Step 1: Money coming in
        if ev_type in MONEY_IN_TYPES:
            self.balances[acc_id] += amount
            bal_after = self.balances[acc_id]
            body = {
                "decision": "APPROVE",
                "reason_codes": ["NONE"],
                "matched_rules": [],
                "actions": [],
                "balance_after": bal_after,
                "explanation": f"APPROVE incoming {ev_type} of {amount} Taka; new balance {bal_after}.",
            }
            self._record_processed(seq, ts_epoch, event, canon, 200, body)
            return 200, body

        # Step 2: Frozen account
        if acc_id in self.frozen_accounts:
            bal_after = self.balances[acc_id]
            body = {
                "decision": "DECLINE",
                "reason_codes": ["ACCOUNT_FROZEN"],
                "matched_rules": [],
                "actions": [],
                "balance_after": bal_after,
                "explanation": f"DECLINE (ACCOUNT_FROZEN); account {acc_id} is frozen.",
            }
            self._record_processed(seq, ts_epoch, event, canon, 200, body)
            return 200, body

        # Step 3: Funds check
        if self.balances[acc_id] < amount:
            bal_after = self.balances[acc_id]
            body = {
                "decision": "DECLINE",
                "reason_codes": ["INSUFFICIENT_FUNDS"],
                "matched_rules": [],
                "actions": [],
                "balance_after": bal_after,
                "explanation": f"DECLINE (INSUFFICIENT_FUNDS); available balance {bal_after} < {amount}.",
            }
            self._record_processed(seq, ts_epoch, event, canon, 200, body)
            return 200, body

        # Step 4: Rule engine
        # Compute every built-in fact and feature read by any enabled rule in the live ruleset
        computed_facts: Dict[str, Any] = {}
        for fname in sorted(self.ruleset.enabled_facts):
            if fname in BUILTIN_FACTS:
                computed_facts[fname] = self.compute_builtin_fact(
                    fname, event, ts_epoch, dhaka_date, dhaka_hour
                )
            elif fname in FEATURE_KEYWORDS:
                computed_facts[fname] = self.compute_feature(fname, event, ts_epoch)

        matched: List[CompiledRule] = []
        for rule in self.ruleset.rules:
            if not rule.enabled:
                continue
            if eval_condition(rule.when, event, computed_facts):
                matched.append(rule)
                if rule.stop:
                    break

        if not matched:
            decision = self.ruleset.default_decision
            reason_codes = [self.ruleset.default_reason]
            matched_ids: List[str] = []
        else:
            matched_ids = [r.id for r in matched]
            decision = max(matched, key=lambda r: DECISION_SEVERITY[r.decision]).decision
            reasons_ordered: List[str] = []
            for r in matched:
                if r.reason != "NONE" and r.reason not in reasons_ordered:
                    reasons_ordered.append(r.reason)
            reason_codes = reasons_ordered if reasons_ordered else ["NONE"]

        # Step 5: Hold capacity
        if decision == "HOLD":
            used = self.holds_by_hour.get(dhaka_hour_key, 0)
            if used >= self.hold_capacity_per_hour:
                decision = "APPROVE"
                reason_codes = ["HOLD_CAPACITY_EXCEEDED"]
            else:
                self.holds_by_hour[dhaka_hour_key] = used + 1

        # Step 6: Freeze
        actions: List[Dict[str, str]] = []
        if decision == "DECLINE" and any(r.decision == "DECLINE" and r.freeze for r in matched):
            actions = [{"type": "FREEZE", "account_id": acc_id}]
            self.frozen_accounts.add(acc_id)

        # Step 7: Apply and store
        is_internal = ev_type == "TRANSFER" and event["rail"] == "INTERNAL"
        receiver_acc = event["counterparty"]["account_id"] if is_internal else None

        if decision == "APPROVE":
            self.balances[acc_id] -= amount
            if is_internal and receiver_acc is not None:
                self.balances[receiver_acc] += amount
        elif decision == "HOLD":
            self.balances[acc_id] -= amount
            self.open_holds[seq] = OpenHold(
                seq=seq,
                account_id=acc_id,
                amount=amount,
                is_internal=is_internal,
                receiver_account_id=receiver_acc,
            )
        # DECLINE changes no balance

        bal_after = self.balances[acc_id]
        facts_summary = ", ".join(
            f"{k}={json.dumps(v)}" for k, v in computed_facts.items()
        )
        rules_part = f"by {', '.join(matched_ids)}" if matched_ids else "by default"
        explanation = f"{decision} {rules_part} ({', '.join(reason_codes)})"
        if facts_summary:
            explanation += f"; facts: {facts_summary}"
        explanation += "."

        body = {
            "decision": decision,
            "reason_codes": reason_codes,
            "matched_rules": matched_ids,
            "actions": actions,
            "balance_after": bal_after,
            "facts": computed_facts,
            "explanation": explanation,
        }
        self._record_processed(seq, ts_epoch, event, canon, 200, body)
        return 200, body

    def _record_processed(
        self,
        seq: int,
        ts_epoch: int,
        event: Dict[str, Any],
        canon: str,
        status: int,
        body: Dict[str, Any],
    ) -> None:
        entry = HistoryEntry(seq=seq, ts_epoch=ts_epoch, event=event)
        self.history.append(entry)
        self.history_by_seq[seq] = entry
        self.processed[seq] = (canon, status, body)


def create_session_from_start(
    event: Dict[str, Any],
    ts_epoch: int,
    canon: str,
) -> Tuple[SessionState, int, Dict[str, Any]]:
    """
    Create a SessionState from a validated SESSION_START event (seq=1).
    Returns (session, status_code, response_body).
    Per Rule Language §1.8: on compilation failure, still create the session with
    its config & accounts and an empty ruleset (using default), and return 422.
    """
    cfg = event["config"]
    balances: Dict[str, int] = {}
    account_customer: Dict[str, str] = {}
    for acc in cfg["accounts"]:
        balances[acc["account_id"]] = acc["balance"]
        account_customer[acc["account_id"]] = acc["customer_id"]

    rules_raw = cfg["rules"]
    default_block = rules_raw.get("default", {"decision": "APPROVE", "reason": "NONE"})
    version = rules_raw.get("version", "")

    status = 200
    body: Dict[str, Any] = dict(ACK_BODY)
    try:
        compiled = compile_ruleset(rules_raw)
    except CompilationError:
        status = 422
        body = {"error": "COMPILATION_FAILED"}
        compiled = CompiledRuleset(
            version=version,
            default_decision=default_block.get("decision", "APPROVE"),
            default_reason=default_block.get("reason", "NONE"),
            rules=[],
            enabled_facts=set(),
        )

    session = SessionState(
        session_id=event["session_id"],
        hold_capacity_per_hour=cfg["hold_capacity_per_hour"],
        gap_timeout_ms=cfg["gap_timeout_ms"],
        balances=balances,
        account_customer=account_customer,
        ruleset=compiled,
        next_expected_seq=2,
    )
    entry = HistoryEntry(seq=1, ts_epoch=ts_epoch, event=event)
    session.history.append(entry)
    session.history_by_seq[1] = entry
    session.processed[1] = (canon, status, body)
    return session, status, body
