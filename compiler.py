"""
Deterministic English-to-AST rule compiler for Night Watch (RUET CSE Fest 2K27).

Compiles spoken English rules following Rule Language §1.7 and the closed
Keyword Table (§2) into exact compiled rule ASTs with zero external API calls.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple


class CompilationError(Exception):
    """Raised when a ruleset or rule text cannot be compiled."""


# ---------------------------------------------------------------------------
# Closed Keyword Table (Rule Language §2)
# ---------------------------------------------------------------------------

EVENT_TYPES: Set[str] = {
    "LOGIN",
    "DEVICE_CHANGE",
    "SIM_SWAP",
    "PASSWORD_RESET",
    "BENEFICIARY_ADD",
    "TRANSFER",
    "MFS_CASHOUT",
    "CARD_TXN",
    "BILL_PAY",
    "SALARY_CREDIT",
    "REMITTANCE_IN",
    "ANALYST_VERDICT",
}

BUILTIN_FACTS: Set[str] = {
    "account.balance",
    "txn.hour",
    "txn.geo_is_home",
    "txn.amount_pct_of_monthly_avg",
    "counterparty.is_new",
    "counterparty.first_seen_days",
    "counterparty.confirmed_fraud",
    "counterparty.mins_since_beneficiary_add",
}

EVENT_FIELDS: Set[str] = {
    "event.type",
    "event.amount",
    "event.account_id",
    "event.customer.id",
    "event.customer.segment",
    "event.customer.age_band",
    "event.customer.account_age_days",
    "event.customer.last_active_days",
    "event.customer.avg_monthly_out",
    "event.customer.home_geo",
    "event.geo",
    "event.device_id",
    "event.rail",
    "event.memo",
    "event.counterparty.account_id",
    "event.counterparty.bank",
    "event.counterparty.name",
    "event.counterparty.first_seen",
    "event.agent_id",
    "event.card_id",
    "event.merchant.id",
    "event.merchant.category",
    "event.merchant.country",
    "event.entry_mode",
    "event.biller_category",
    "event.source",
    "event.source_country",
    "event.success",
    "event.old_device_id",
    "event.new_device_id",
    "event.method",
    "event.beneficiary.account_id",
    "event.beneficiary.bank",
    "event.beneficiary.name",
    "event.ref_seq",
    "event.verdict",
}

FEATURE_KEYWORDS: Set[str] = {
    "f.agents_90m",
    "f.bills_20m",
    "f.card_30m",
    "f.card_cnt_5m",
    "f.card_count_10m",
    "f.card_max_120m",
    "f.card_max_30m",
    "f.card_txn_15m",
    "f.cash_count_60m",
    "f.cash_max_45m",
    "f.cashouts_10m",
    "f.cp_senders_30m",
    "f.cust_amt_60m",
    "f.dev_big_60m",
    "f.dev_fail_30m",
    "f.dev_people_60m",
    "f.devices_60m",
    "f.failed_25m",
    "f.failed_logins_20m",
    "f.failed_logins_30m",
    "f.failed_logins_45m",
    "f.failed_logins_60m",
    "f.last_memo",
    "f.last_out_memo",
    "f.last_reset_method",
    "f.mins_since_device_change",
    "f.mins_since_fail",
    "f.mins_since_login",
    "f.mins_since_out",
    "f.mins_since_reset",
    "f.mins_since_sim_swap",
    "f.new_device",
    "f.out_cnt_60m",
    "f.out_count_10m",
    "f.out_count_15m",
    "f.out_count_20m",
    "f.out_count_25m",
    "f.out_count_30m",
    "f.out_new_sum_90m",
    "f.out_sum_30m_inc",
    "f.out_sum_15m",
    "f.out_sum_30m",
    "f.out_sum_60m",
    "f.out_sum_90m",
    "f.payers_60m",
    "f.senders_15m",
    "f.senders_to_cp_60m",
    "f.small_card_10m",
    "f.tr_max_60m",
}

KNOWN_KEYWORDS: Set[str] = EVENT_FIELDS | BUILTIN_FACTS | FEATURE_KEYWORDS
GRADED_FACT_KEYWORDS: Set[str] = BUILTIN_FACTS | FEATURE_KEYWORDS

# Allowed enum mappings (plain English -> canonical enum)
SEGMENT_MAP = {
    "student": "STUDENT",
    "students": "STUDENT",
    "salaried": "SALARIED",
    "business": "BUSINESS",
    "elderly": "ELDERLY",
    "senior": "ELDERLY",
    "expat_family": "EXPAT_FAMILY",
    "expat family": "EXPAT_FAMILY",
    "expat families": "EXPAT_FAMILY",
    "expatriate family": "EXPAT_FAMILY",
    "expatriate families": "EXPAT_FAMILY",
    "expat": "EXPAT_FAMILY",
    "general": "GENERAL",
}

RAIL_MAP = {
    "npsb": "NPSB",
    "beftn": "BEFTN",
    "rtgs": "RTGS",
    "internal": "INTERNAL",
    "internally": "INTERNAL",
}

AGE_BAND_MAP = {
    "18-25": "18-25",
    "18 to 25": "18-25",
    "26-35": "26-35",
    "26 to 35": "26-35",
    "36-45": "36-45",
    "36 to 45": "36-45",
    "46-59": "46-59",
    "46 to 59": "46-59",
    "60+": "60+",
    "60 or more": "60+",
    "60 or older": "60+",
    "60 and older": "60+",
    "60 and above": "60+",
}

ENTRY_MODE_MAP = {
    "online": "ONLINE",
    "pos": "POS",
    "point of sale": "POS",
    "point-of-sale": "POS",
    "at a point of sale": "POS",
}

VERDICT_MAP = {
    "fraud": "FRAUD",
    "legit": "LEGIT",
    "legitimate": "LEGIT",
}

EVENT_TYPE_PHRASES: List[Tuple[str, str]] = [
    ("incoming remittance", "REMITTANCE_IN"),
    ("remittance_in", "REMITTANCE_IN"),
    ("remittance", "REMITTANCE_IN"),
    ("salary credit", "SALARY_CREDIT"),
    ("salary_credit", "SALARY_CREDIT"),
    ("mfs cash-out", "MFS_CASHOUT"),
    ("mfs cash-outs", "MFS_CASHOUT"),
    ("mfs cashout", "MFS_CASHOUT"),
    ("mfs cashouts", "MFS_CASHOUT"),
    ("mfs cash out", "MFS_CASHOUT"),
    ("mfs_cashout", "MFS_CASHOUT"),
    ("cash-out", "MFS_CASHOUT"),
    ("cashout", "MFS_CASHOUT"),
    ("card payment", "CARD_TXN"),
    ("card payments", "CARD_TXN"),
    ("card_txn", "CARD_TXN"),
    ("bill payment", "BILL_PAY"),
    ("bill payments", "BILL_PAY"),
    ("bill_pay", "BILL_PAY"),
    ("device change", "DEVICE_CHANGE"),
    ("device_change", "DEVICE_CHANGE"),
    ("sim swap", "SIM_SWAP"),
    ("sim_swap", "SIM_SWAP"),
    ("password reset", "PASSWORD_RESET"),
    ("password_reset", "PASSWORD_RESET"),
    ("beneficiary add", "BENEFICIARY_ADD"),
    ("beneficiary_add", "BENEFICIARY_ADD"),
    ("analyst verdict", "ANALYST_VERDICT"),
    ("analyst_verdict", "ANALYST_VERDICT"),
    ("transfer", "TRANSFER"),
    ("transfers", "TRANSFER"),
    ("login", "LOGIN"),
    ("logins", "LOGIN"),
]

REASON_PHRASES: List[Tuple[str, str]] = [
    ("account takeover", "ACCOUNT_TAKEOVER"),
    ("mule activity", "MULE_ACTIVITY"),
    ("social engineering scam", "SOCIAL_ENGINEERING_SCAM"),
    ("card testing", "CARD_TESTING"),
    ("dormant reactivation", "DORMANT_REACTIVATION"),
    ("no fraud reason", "NONE"),
]


@dataclass
class CompiledRule:
    id: str
    priority: int
    enabled: bool
    when: Dict[str, Any]
    decision: str
    reason: str
    freeze: bool
    stop: bool
    facts_read: Set[str]


@dataclass
class CompiledRuleset:
    version: str
    default_decision: str
    default_reason: str
    rules: List[CompiledRule]  # sorted by (priority, id)
    enabled_facts: Set[str]  # union of built-in facts + f.* features read by enabled rules


# ---------------------------------------------------------------------------
# String and Parenthetical Masking
# ---------------------------------------------------------------------------

class MaskContext:
    def __init__(self) -> None:
        self.strings: List[str] = []
        self.parens: List[str] = []
        self.value_lists: List[str] = []

    def mask_strings(self, text: str) -> str:
        """Mask double-quoted literals verbatim, normalizing quotes/dashes outside."""
        out: List[str] = []
        i = 0
        n = len(text)
        while i < n:
            ch = text[i]
            if ch == '"':
                j = i + 1
                buf: List[str] = []
                closed = False
                while j < n:
                    if text[j] == "\\" and j + 1 < n:
                        buf.append(text[j + 1])
                        j += 2
                    elif text[j] == '"':
                        closed = True
                        j += 1
                        break
                    else:
                        buf.append(text[j])
                        j += 1
                if closed:
                    idx = len(self.strings)
                    self.strings.append("".join(buf))
                    out.append(f"__STR_{idx}__")
                    i = j
                    continue
            # Normalize typographic quotes/dashes outside quoted strings
            if ch in ("\u2018", "\u2019"):
                out.append("'")
            elif ch in ("\u201c", "\u201d"):
                out.append('"')
            elif ch in ("\u2013", "\u2014"):
                out.append("-")
            else:
                out.append(ch)
            i += 1
        res = "".join(out)
        # Re-run if curly double quotes were normalized into straight double quotes
        if '"' in res:
            out2: List[str] = []
            i = 0
            n = len(res)
            while i < n:
                if res[i] == '"':
                    j = i + 1
                    buf = []
                    closed = False
                    while j < n:
                        if res[j] == "\\" and j + 1 < n:
                            buf.append(res[j + 1])
                            j += 2
                        elif res[j] == '"':
                            closed = True
                            j += 1
                            break
                        else:
                            buf.append(res[j])
                            j += 1
                    if closed:
                        idx = len(self.strings)
                        self.strings.append("".join(buf))
                        out2.append(f"__STR_{idx}__")
                        i = j
                        continue
                out2.append(res[i])
                i += 1
            res = "".join(out2)
        return res

    def mask_explanatory_parens(self, text: str) -> str:
        """Mask non-logical parenthetical notes like '(transfers, MFS cash-outs, ...)'."""
        logical_re = re.compile(
            r"\b(?:is\s+not|equals|equal\s+to|more\s+than|less\s+than|at\s+least|"
            r"no\s+more\s+than|or\s+more|or\s+less|contains\s+any|missing\s+or\s+null|"
            r"not\s+the\s+case|is\s+one\s+of|is\s+none\s+of)\b",
            re.IGNORECASE,
        )

        def _repl(m: re.Match) -> str:
            inner = m.group(1)
            if logical_re.search(inner):
                return m.group(0)
            idx = len(self.parens)
            self.parens.append(inner)
            return f"__PAR_{idx}__"

        # Iteratively mask innermost non-logical parens
        prev = None
        cur = text
        while prev != cur:
            prev = cur
            cur = re.sub(r"\(([^()]*)\)", _repl, cur)
        return cur

    def unmask_parens(self, text: str) -> str:
        def _repl(m: re.Match) -> str:
            return f"({self.parens[int(m.group(1))]})"
        return re.sub(r"__PAR_(\d+)__", _repl, text)

    def get_str(self, token: str) -> Optional[str]:
        m = re.fullmatch(r"__STR_(\d+)__", token.strip())
        if m:
            return self.strings[int(m.group(1))]
        return None


# ---------------------------------------------------------------------------
# Outcome Extraction & Condition Isolation
# ---------------------------------------------------------------------------

STOP_TRUE_RE = re.compile(
    r"\b(?:don't\s+check\s+any\s+further\s+rules|do\s+not\s+check\s+any\s+further\s+rules|"
    r"don't\s+check\s+further\s+rules|do\s+not\s+check\s+further\s+rules|"
    r"don't\s+check\s+any\s+more\s+rules|do\s+not\s+check\s+any\s+more\s+rules|"
    r"check\s+no\s+further\s+rules|no\s+further\s+rules)\b",
    re.IGNORECASE,
)

STOP_FALSE_RE = re.compile(
    r"\b(?:keep\s+checking\s+the\s+rest|keep\s+checking(?:\s+further\s+rules|\s+the\s+remaining\s+rules|\s+other\s+rules)?|"
    r"continue\s+checking(?:\s+the\s+rest|\s+further\s+rules)?|"
    r"check\s+the\s+rest(?:\s+of\s+the\s+rules)?)\b",
    re.IGNORECASE,
)


def _extract_outcome_fields(
    outcome_text: str,
    stop_val: Optional[bool],
    freeze_override: bool = False,
) -> Tuple[str, str, bool, bool]:
    low = outcome_text.lower()

    # Decision
    dec_m = re.search(r"\b(approve|hold|decline)\b", low)
    if not dec_m:
        raise CompilationError(f"Could not find decision in outcome: {outcome_text!r}")
    decision = dec_m.group(1).upper()

    # Reason
    reason = None
    for phrase, code in REASON_PHRASES:
        if phrase in low:
            reason = code
            break
    if reason is None:
        raise CompilationError(f"Could not find reason in outcome: {outcome_text!r}")

    # Freeze
    freeze = (freeze_override or bool(re.search(r"\bfreeze\b", low))) and decision == "DECLINE"

    # Stop
    if stop_val is None:
        if STOP_TRUE_RE.search(low):
            stop_val = True
        elif STOP_FALSE_RE.search(low):
            stop_val = False
        else:
            raise CompilationError(f"Could not find stop flag in outcome: {outcome_text!r}")

    return decision, reason, freeze, stop_val


def _split_outcome_and_condition(masked_text: str) -> Tuple[str, str, str, bool, bool]:
    """Return (condition_text, decision, reason, freeze, stop)."""
    text = masked_text.strip()
    if text.endswith("."):
        text = text[:-1].strip()

    # 1. Detect and strip trailing stop sentence or clause
    stop_val: Optional[bool] = None
    freeze_override = False
    sentences = [s.strip() for s in re.split(r"(?<!\d)\.(?!\d)\s+", text) if s.strip()]

    # Check if the last sentence is purely a stop (and optional freeze) instruction
    if len(sentences) >= 2:
        last_s = sentences[-1]
        has_dec = bool(re.search(r"\b(approve|hold|decline)\b", last_s, re.IGNORECASE))
        if not has_dec:
            if STOP_TRUE_RE.search(last_s):
                stop_val = True
                if re.search(r"\bfreeze\b", last_s, re.IGNORECASE):
                    freeze_override = True
                sentences.pop()
            elif STOP_FALSE_RE.search(last_s):
                stop_val = False
                if re.search(r"\bfreeze\b", last_s, re.IGNORECASE):
                    freeze_override = True
                sentences.pop()

    # Check if we have two sentences where one is condition and one is outcome
    cond_text: Optional[str] = None
    outcome_text: Optional[str] = None

    if len(sentences) >= 2:
        # Check if last sentence is the outcome (has decision + reason, no leading if/when)
        last_s = sentences[-1]
        if (
            re.search(r"\b(approve|hold|decline)\b", last_s, re.IGNORECASE)
            and any(p in last_s.lower() for p, _ in REASON_PHRASES)
            and not re.match(r"^(?:if|when|whenever|provided\s+that|in\s+case|given\s+that)\b", last_s, re.IGNORECASE)
        ):
            first_part = ". ".join(sentences[:-1]).strip()
            cond_text = re.sub(
                r"^(?:if|when|whenever|provided\s+that|in\s+case|given\s+that)\s+",
                "",
                first_part,
                flags=re.IGNORECASE,
            ).strip()
            outcome_text = last_s

    joined = ". ".join(sentences).strip()

    if cond_text is None:
        # Strip inline stop clause from the very end if present (keeping it in outcome_text when outcome is last)
        # Case 1: Condition-first ("If ..., then <outcome>" or "If ..., <outcome>")
        if re.match(r"^(?:if|when|whenever|provided\s+that|in\s+case|given\s+that)\b", joined, re.IGNORECASE):
            body = re.sub(
                r"^(?:if|when|whenever|provided\s+that|in\s+case|given\s+that)\s+",
                "",
                joined,
                flags=re.IGNORECASE,
            ).strip()
            # Find the outcome delimiter (prefer ", then <dec>", then ", <dec>", ": <dec>", "; <dec>")
            m_list = list(
                re.finditer(
                    r"(?:,\s*then\s+|\bthen\s+|,\s+|;\s+|:\s+)(?=(?:approve|hold|decline)\b)",
                    body,
                    re.IGNORECASE,
                )
            )
            if not m_list:
                raise CompilationError(f"Cannot locate outcome in condition-first rule: {joined!r}")
            # Pick the match whose right side contains a valid reason phrase
            chosen = None
            for m in reversed(m_list):
                right = body[m.end():]
                if any(p in right.lower() for p, _ in REASON_PHRASES):
                    chosen = m
                    break
            if chosen is None:
                chosen = m_list[-1]
            cond_text = body[:chosen.start()].strip()
            outcome_text = body[chosen.end():].strip()

        # Case 2: Outcome-first ("Decline it as ... when/if <cond>")
        elif re.match(r"^(?:approve|hold|decline)\b", joined, re.IGNORECASE):
            # Also check if stop clause is trailing at the end of the condition: ", and don't check..." / ", and keep checking..."
            trail_stop = re.search(
                r"(?:,\s*(?:and\s+)?|;\s*|\.\s+)(?:(?:once|if)\s+that\s+matches,\s*)?"
                r"(?:don't\s+check\s+any\s+further\s+rules|do\s+not\s+check\s+any\s+further\s+rules|"
                r"don't\s+check\s+further\s+rules|do\s+not\s+check\s+further\s+rules|"
                r"keep\s+checking\s+the\s+rest|keep\s+checking|continue\s+checking(?:\s+the\s+rest)?)$",
                joined,
                re.IGNORECASE,
            )
            if trail_stop and stop_val is None:
                seg = trail_stop.group(0)
                if STOP_TRUE_RE.search(seg):
                    stop_val = True
                    joined = joined[:trail_stop.start()].strip()
                elif STOP_FALSE_RE.search(seg):
                    stop_val = False
                    joined = joined[:trail_stop.start()].strip()

            # Find the condition introducer after the reason phrase
            reason_end = 0
            low_j = joined.lower()
            for phrase, _ in REASON_PHRASES:
                idx = low_j.find(phrase)
                if idx != -1:
                    reason_end = max(reason_end, idx + len(phrase))
            m = re.search(
                r"\b(?:if|when|whenever|provided\s+that|in\s+case|where)\b",
                joined[reason_end:],
                re.IGNORECASE,
            )
            if not m:
                raise CompilationError(f"Cannot locate condition introducer in outcome-first rule: {joined!r}")
            split_pos = reason_end + m.start()
            outcome_text = joined[:split_pos].strip().rstrip(",;:")
            cond_text = joined[reason_end + m.end():].strip()
        else:
            # Fallback: try to find ", then <dec>" or split on " when " / " if "
            m = re.search(r"(?:,\s*then\s+|,\s+)(?=(?:approve|hold|decline)\b)", joined, re.IGNORECASE)
            if m:
                cond_text = joined[:m.start()].strip()
                outcome_text = joined[m.end():].strip()
            else:
                raise CompilationError(f"Unrecognized rule structure: {joined!r}")

    assert cond_text is not None and outcome_text is not None
    decision, reason, freeze, final_stop = _extract_outcome_fields(
        outcome_text, stop_val, freeze_override=freeze_override
    )
    return cond_text, decision, reason, freeze, final_stop


# ---------------------------------------------------------------------------
# List-Operator Protection & Logical Condition Parser
# ---------------------------------------------------------------------------

def _is_pure_value_item(tok: str) -> bool:
    """Return True if tok looks like a single value item inside an in/not_in/contains_any list."""
    t = tok.strip().rstrip(".")
    if not t:
        return False
    # Remove optional leading "the string ", "the number ", "the boolean "
    t2 = re.sub(r"^(?:the\s+)?(?:string|number|boolean)\s+", "", t, flags=re.IGNORECASE).strip()
    if re.fullmatch(r"__STR_\d+__", t2):
        return True
    if re.fullmatch(r"-?\d+", t2):
        return True
    if t2.lower() in ("true", "false", "null"):
        return True
    tl = t2.lower()
    # Strip optional trailing "customer"/"customers" for segment enum lists
    tl_seg = re.sub(r"\s+customers?$", "", tl).strip()
    if tl in SEGMENT_MAP or tl_seg in SEGMENT_MAP or tl in RAIL_MAP or tl in AGE_BAND_MAP or tl in ENTRY_MODE_MAP or tl in VERDICT_MAP:
        return True
    for phrase, _ in EVENT_TYPE_PHRASES:
        if tl == phrase or tl == f"a {phrase}" or tl == f"an {phrase}":
            return True
    # Check "aged 60 or more" etc.
    if re.fullmatch(r"(?:aged\s+)?(?:18-25|26-35|36-45|46-59|60\+|60\s+or\s+more)", tl):
        return True
    return False


def _protect_value_lists(text: str, ctx: MaskContext) -> str:
    """
    Mask value lists following list operators (is one of, is none of, contains any of)
    so their internal commas, colons, 'and', and 'or' are never split as clause connectors.
    """
    # Empty list phrases first
    empty_re = re.compile(
        r"(\b(?:is\s+one\s+of|one\s+of|is\s+none\s+of|none\s+of|is\s+not\s+one\s+of|contains\s+any\s+of)\s+"
        r"(?:an\s+)?empty\s+list(?:\s+of\s+values)?(?:\s*,\s*which\s+is\s+(?:never|always)\s+true)?)",
        re.IGNORECASE,
    )

    def _mask_empty(m: re.Match) -> str:
        idx = len(ctx.value_lists)
        ctx.value_lists.append(m.group(1))
        return f"__VLIST_{idx}__"

    text = empty_re.sub(_mask_empty, text)

    # Non-empty list operators
    list_op_re = re.compile(
        r"\b(?:"
        r"contain(?:s|ing)?\s+any\s+of(?:\s+these(?:\s+\w+)?)?(?:\s*,\s*ignoring\s+case)?(?:\s*:\s*|\s+)|"
        r"is\s+none\s+of(?:\s+these(?:\s+\w+)?)?(?:\s*:\s*|\s+)|"
        r"is\s+not\s+one\s+of(?:\s+these(?:\s+\w+)?)?(?:\s*:\s*|\s+)|"
        r"is\s+one\s+of(?:\s+these(?:\s+\w+)?)?(?:\s*:\s*|\s+)"
        r")",
        re.IGNORECASE,
    )

    result: List[str] = []
    pos = 0
    while pos < len(text):
        m = list_op_re.search(text, pos)
        if not m:
            result.append(text[pos:])
            break
        result.append(text[pos:m.start()])
        op_prefix = m.group(0)
        cur = m.end()

        # Greedily consume pure value items separated by ',', ', or', ', and', 'or', 'and'
        items_end = cur
        # Scan token by token
        # First item starts at cur
        first = True
        scan = cur
        while scan < len(text):
            # Look ahead to next separator or end of string
            # Separator candidates: ', and ', ', or ', ', ', ' and ', ' or ', ';', ')'
            sep_m = re.search(
                r"(?:,\s*(?:and|or)\s+|,\s+|\s+(?:and|or)\s+|;|\))",
                text[scan:],
                re.IGNORECASE,
            )
            if sep_m:
                candidate = text[scan:scan + sep_m.start()].strip()
                # Check if candidate itself is a pure value item (be careful with "60 or more"!)
                # Peek if candidate + ' or more' is an age band
                if re.match(r"^\s*or\s+more\b", text[scan + sep_m.start():], re.IGNORECASE) and candidate.endswith("60"):
                    # Extend past "or more"
                    m_more = re.match(r"^\s*or\s+more\b", text[scan + sep_m.start():], re.IGNORECASE)
                    ext_end = scan + sep_m.start() + m_more.end()
                    candidate = text[scan:ext_end].strip()
                    sep_m2 = re.search(
                        r"(?:,\s*(?:and|or)\s+|,\s+|\s+(?:and|or)\s+|;|\))",
                        text[ext_end:],
                        re.IGNORECASE,
                    )
                    if _is_pure_value_item(candidate):
                        items_end = ext_end
                        if sep_m2 and text[ext_end + sep_m2.start()] not in (";", ")"):
                            scan = ext_end + sep_m2.end()
                            first = False
                            continue
                        break

                if _is_pure_value_item(candidate):
                    items_end = scan + sep_m.start()
                    sep_str = sep_m.group(0)
                    if sep_str in (";", ")"):
                        break
                    # Peek whether the token AFTER separator is ALSO a pure value item
                    next_start = scan + sep_m.end()
                    next_sep = re.search(
                        r"(?:,\s*(?:and|or)\s+|,\s+|\s+(?:and|or)\s+|;|\))",
                        text[next_start:],
                        re.IGNORECASE,
                    )
                    next_cand = (
                        text[next_start:next_start + next_sep.start()].strip()
                        if next_sep
                        else text[next_start:].strip()
                    )
                    if _is_pure_value_item(next_cand):
                        scan = next_start
                        first = False
                        continue
                    else:
                        break
                else:
                    if first:
                        # Consume nothing? Shouldn't happen for valid rules; don't advance
                        pass
                    break
            else:
                candidate = text[scan:].strip()
                if _is_pure_value_item(candidate):
                    items_end = len(text)
                break

        full_chunk = op_prefix + text[cur:items_end]
        idx = len(ctx.value_lists)
        ctx.value_lists.append(full_chunk)
        result.append(f"__VLIST_{idx}__")
        pos = items_end

    return "".join(result)


def _unmask_value_lists(text: str, ctx: MaskContext) -> str:
    return re.sub(r"__VLIST_(\d+)__", lambda m: ctx.value_lists[int(m.group(1))], text)


# Regexes for group introducers
COLON_ALL_RE = re.compile(
    r"^(?:(?:all(?:\s+of)?|every(?:\s+one)?\s+of|both\s+of)\s+"
    r"(?:(?:these|the\s+following)(?:\s+(?:\d+|two|three|four|five|six|seven|eight|nine|ten))?"
    r"(?:\s+(?:things|conditions|checks|criteria))?|"
    r"(?:\d+|two|three|four|five|six|seven|eight|nine|ten)\s+(?:of\s+these|things|conditions))?"
    r"(?:\s+(?:hold|are\s+met|are\s+true|come\s+together|apply|happen))?|"
    r"(?:\d+|two|three|four|five|six|seven|eight|nine|ten)\s+(?:things|conditions)"
    r"(?:\s+(?:hold|are\s+met|are\s+true|come\s+together|apply|happen|at\s+once))?"
    r")\s*:\s*(.*)$",
    re.IGNORECASE | re.DOTALL,
)

COLON_ANY_RE = re.compile(
    r"^(?:(?:any(?:\s+one)?|at\s+least\s+one|one\s+or\s+more|either(?:\s+one)?|one)\s+of\s+"
    r"(?:these|the\s+following)?(?:\s+(?:\d+|two|three|four|five|six|seven|eight|nine|ten))?"
    r"(?:\s+(?:things|conditions|checks|criteria))?"
    r"(?:\s+(?:holds?|is\s+met|are\s+met|is\s+true|are\s+true|applies|apply))?"
    r"|any\s+of)\s*:\s*(.*)$",
    re.IGNORECASE | re.DOTALL,
)

EMPTY_ALL_RE = re.compile(
    r"^(?:all|every\s+one)\s+of\s+an\s+empty\s+list\s+of\s+conditions(?:\s+are\s+met)?(?:\s*,\s*which\s+is\s+always\s+true)?$",
    re.IGNORECASE,
)

EMPTY_ANY_RE = re.compile(
    r"^(?:any(?:\s+one)?|at\s+least\s+one)\s+of\s+an\s+empty\s+list\s+of\s+conditions(?:\s+(?:is|are)\s+met)?(?:\s*,\s*which\s+is\s+never\s+true)?$",
    re.IGNORECASE,
)

NOT_PREFIX_RE = re.compile(
    r"^(?:it\s+is\s+not\s+the\s+case\s+that|it's\s+not\s+the\s+case\s+that|not\s+the\s+case\s+that)\s+(.*)$",
    re.IGNORECASE | re.DOTALL,
)

# Protected phrases containing "or" / "and" / "," inside a single leaf
PROTECTED_CONN_RE = re.compile(
    r"(?:"
    r",\s*(?:including\s+(?:this|the\s+current)\s+(?:event|one|transfer|payment|transaction)|"
    r"not\s+counting\s+(?:this|the\s+current)\s+(?:event|one|transfer|payment|transaction)|"
    r"excluding\s+(?:this|the\s+current)\s+(?:event|one|transfer|payment|transaction)|"
    r"counting\s+(?:this|the\s+current)\s+(?:event|one|transfer|payment|transaction)|"
    r"rounded\s+down|"
    r"when\s+this\s+event\s+happened|"
    r"counted\s+on\s+a\s+calendar\s+in\s+dhaka|"
    r"both\s+ends(?:\s+of\s+the\s+window)?\s+included|"
    r"ignoring\s+case|"
    r"which\s+is\s+(?:never|always)\s+true|"
    r"for\s+the\s+analysts|"
    r"whose\s+"
    r")\s*,?"
    r"|\b(?:"
    r"or\s+more|or\s+less|or\s+fewer|or\s+higher|or\s+greater|or\s+older|"
    r"missing\s+or\s+null|null\s+or\s+missing|"
    r"transfers?\s+or\s+mfs\s+cash-?outs?|mfs\s+cash-?outs?\s+or\s+transfers?|"
    r"transfers?\s+or\s+logins?|logins?\s+or\s+transfers?|"
    r"log\s+in\s+or\s+transfers?|transfers?\s+or\s+log\s+in|"
    r"city\s+or\s+district|cities\s+or\s+districts|"
    r"one\s+or\s+more|and\s+above|and\s+older|"
    r"greater\s+than\s+or\s+equal\s+to|less\s+than\s+or\s+equal\s+to|"
    r"both\s+of\s+those|both\s+ends|both\s+sides|"
    r"either\s+way|either\s+one\s+of|"
    r"online\s+or\s+at\s+a\s+point\s+of\s+sale"
    r")\b)",
    re.IGNORECASE,
)


def _find_protected_spans(text: str) -> List[Tuple[int, int]]:
    return [(m.start(), m.end()) for m in PROTECTED_CONN_RE.finditer(text)]


def _in_spans(pos: int, spans: List[Tuple[int, int]]) -> bool:
    for s, e in spans:
        if s <= pos < e:
            return True
    return False


def _strip_outer_parens(text: str) -> str:
    t = text.strip()
    while t.startswith("(") and t.endswith(")"):
        depth = 0
        wraps = True
        for i, ch in enumerate(t):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i < len(t) - 1:
                    wraps = False
                    break
        if wraps and depth == 0:
            t = t[1:-1].strip()
        else:
            break
    return t


def _clean_clause(text: str) -> str:
    t = text.strip().rstrip(";.")
    # Strip filler connectors left over after splitting
    t = re.sub(
        r"^(?:on\s+top\s+of\s+(?:both\s+of\s+those|all\s+of\s+that|that)\s*,?\s*|"
        r"in\s+addition\s*,?\s*|also\s*,?\s*|furthermore\s*,?\s*)",
        "",
        t,
        flags=re.IGNORECASE,
    ).strip()
    return _strip_outer_parens(t)


def _split_top_level(text: str, mode: str = "auto") -> Tuple[Optional[str], List[str]]:
    """
    Split `text` into top-level logical clauses.
    mode:
      - "auto": detect top-level 'and' vs 'or' outside parentheses, both/either pairs, and colon groups.
      - "colon_all": split items inside an `all of these: ...` list.
      - "colon_any": split items inside an `any of these: ...` list.
    Returns (op, parts) where op is "all", "any", or None if no split.
    """
    t = text.strip()
    protected = _find_protected_spans(t)

    # First, if colon list mode and top-level semicolons exist, split on semicolons
    if mode in ("colon_all", "colon_any"):
        semi_positions = []
        pdepth = 0
        for i, ch in enumerate(t):
            if ch == "(":
                pdepth += 1
            elif ch == ")":
                pdepth = max(0, pdepth - 1)
            elif ch == ";" and pdepth == 0:
                semi_positions.append(i)
        if semi_positions:
            parts = []
            prev = 0
            for sp in semi_positions:
                parts.append(t[prev:sp].strip())
                prev = sp + 1
            parts.append(t[prev:].strip())
            cleaned = []
            for p in parts:
                p = re.sub(r"^(?:and|or)\s+", "", p, flags=re.IGNORECASE).strip()
                if p:
                    cleaned.append(p)
            if len(cleaned) >= 2:
                return ("all" if mode == "colon_all" else "any"), cleaned

    # Tokenize key structural markers with positions
    # Track:
    # - paren depth
    # - stack of open binary groups: 'both' (expects 'and') / 'either' (expects 'or')
    # - colon_group: once a nested 'all of these:' / 'any of these:' starts, it runs until a semicolon or matching boundary
    marker_re = re.compile(
        r"\(|\)|"
        r",\s*(?:and|or)\b|"
        r",|"
        r"\b(?:both|either|and|or)\b|"
        r"\b(?:all(?:\s+of)?|both\s+of|any(?:\s+one)?\s+of|either(?:\s+one)?\s+of|at\s+least\s+one\s+of|one\s+or\s+more\s+of|"
        r"(?:\d+|two|three|four|five|six|seven|eight|nine|ten)\s+(?:things|conditions))[^:,;()]*:",
        re.IGNORECASE,
    )

    # Unified stack of open inner groups: each entry is [kind, seen_final_op]
    # kind in ("both", "either", "colon_all", "colon_any")
    pdepth = 0
    group_stack: List[List[Any]] = []
    splits: List[Tuple[int, int, str]] = []  # (start, end, kind: 'and'|'or'|'comma')

    colon_any_start_re = re.compile(
        r"^(?:any|either|at\s+least\s+one|one\s+or\s+more|one\s+of)\b", re.IGNORECASE
    )

    for m in marker_re.finditer(t):
        s, e = m.start(), m.end()
        if _in_spans(s, protected):
            continue
        tok = m.group(0)
        low = tok.lower().strip()

        if tok == "(":
            pdepth += 1
            continue
        if tok == ")":
            pdepth = max(0, pdepth - 1)
            continue
        if pdepth > 0:
            continue

        # Colon group introducer (push at s==0 too in auto mode so 'all of these: A, B, and C and D' stays grouped!)
        if tok.endswith(":"):
            if s > 0 or mode == "auto":
                ckind = "colon_any" if colon_any_start_re.match(low) else "colon_all"
                group_stack.append([ckind, False])
            continue

        if low == "both":
            if not re.match(r"\s+(?:of|ends|sides)\b", t[e:], re.IGNORECASE):
                group_stack.append(["both", False])
            continue

        if low == "either":
            if not re.match(r"\s+(?:of|way|one\s+of)\b", t[e:], re.IGNORECASE):
                group_stack.append(["either", False])
            continue

        # Classify connector token
        is_comma_and = bool(re.match(r"^,\s*and$", low))
        is_comma_or = bool(re.match(r"^,\s*or$", low))
        is_bare_comma = low == ","
        is_bare_and = low == "and"
        is_bare_or = low == "or"
        is_and = is_comma_and or is_bare_and
        is_or = is_comma_or or is_bare_or

        # Unwind any completed inner groups whose final op was already seen
        while group_stack:
            top_kind, top_seen = group_stack[-1]
            if top_kind in ("both", "either"):
                if not top_seen:
                    # Does this token satisfy the binary group's middle op?
                    if (top_kind == "both" and is_and) or (top_kind == "either" and is_or):
                        group_stack[-1][1] = True
                        break
                    # Bare comma or opposite op inside first branch: stay inside
                    break
                else:
                    # Binary group already has both branches; ANY connector (or parent list comma) closes it!
                    if is_and or is_or or (is_bare_comma and mode in ("colon_all", "colon_any")):
                        group_stack.pop()
                        continue
                    break
            else:
                # Nested colon_all / colon_any
                if not top_seen:
                    # Bare comma stays inside the colon list
                    if is_bare_comma:
                        break
                    # Matching conjunction marks the last item of the colon list
                    if (top_kind == "colon_all" and is_and) or (top_kind == "colon_any" and is_or):
                        group_stack[-1][1] = True
                        break
                    # Opposite conjunction before seeing final conj: stay inside
                    break
                else:
                    # Nested colon group already saw its final conjunction; next connector closes it!
                    if is_and or is_or or (is_bare_comma and mode in ("colon_all", "colon_any")):
                        group_stack.pop()
                        continue
                    break

        if group_stack:
            continue

        # Top-level connector!
        if is_and:
            splits.append((s, e, "and"))
        elif is_or:
            splits.append((s, e, "or"))
        elif is_bare_comma:
            splits.append((s, e, "comma"))

    if not splits:
        return None, [t]

    if mode == "colon_all":
        # Split on all 'comma' and 'and' splits
        use = [sp for sp in splits if sp[2] in ("comma", "and")]
        if not use:
            return None, [t]
        parts = _apply_splits(t, use)
        return "all", parts

    if mode == "colon_any":
        use = [sp for sp in splits if sp[2] in ("comma", "or")]
        if not use:
            return None, [t]
        parts = _apply_splits(t, use)
        return "any", parts

    # Auto mode:
    has_and = any(sp[2] == "and" for sp in splits)
    has_or = any(sp[2] == "or" for sp in splits)

    if has_and and not has_or:
        use = [sp for sp in splits if sp[2] in ("and", "comma")]
        # Verify commas are actually clause separators (not stray commas inside a single leaf like "for the analysts, ...")
        parts = _apply_splits_smart_commas(t, splits, "and")
        if len(parts) >= 2:
            return "all", parts
    elif has_or and not has_and:
        parts = _apply_splits_smart_commas(t, splits, "or")
        if len(parts) >= 2:
            return "any", parts
    elif has_and and has_or:
        # Both present at top level (rare, e.g., unparenthesized mixed); split on 'or' lower precedence or comma-connectors first
        comma_and = [sp for sp in splits if sp[2] == "and" and t[sp[0]] == ","]
        comma_or = [sp for sp in splits if sp[2] == "or" and t[sp[0]] == ","]
        if comma_and and not comma_or:
            parts = _apply_splits(t, comma_and)
            return "all", parts
        if comma_or and not comma_and:
            parts = _apply_splits(t, comma_or)
            return "any", parts
        # Fallback: split on 'and'
        use = [sp for sp in splits if sp[2] == "and"]
        return "all", _apply_splits(t, use)

    return None, [t]


def _apply_splits(text: str, splits: List[Tuple[int, int, str]]) -> List[str]:
    parts: List[str] = []
    prev = 0
    for s, e, _ in splits:
        seg = _clean_clause(text[prev:s])
        if seg:
            parts.append(seg)
        prev = e
    tail = _clean_clause(text[prev:])
    if tail:
        parts.append(tail)
    return parts


def _apply_splits_smart_commas(text: str, splits: List[Tuple[int, int, str]], primary: str) -> List[str]:
    """
    Use `primary` ('and'|'or') splits, plus any bare comma that precedes a `primary` split
    and whose left side looks like a complete clause (prevents splitting 'in the 10 minutes, ...').
    """
    primary_positions = [s for s, _, k in splits if k == primary]
    last_primary = max(primary_positions) if primary_positions else -1
    chosen: List[Tuple[int, int, str]] = []
    prev = 0
    for s, e, k in splits:
        if k == primary:
            chosen.append((s, e, k))
            prev = e
        elif k == "comma" and s < last_primary:
            left = text[prev:s].strip()
            # Only treat comma as a list separator if left side has at least a verb/comparison/condition
            if re.search(
                r"\b(?:is|was|are|were|has|have|had|equals?|made|sent|paid|swapped|failed|contains|aged|at\s+least|more\s+than|less\s+than|or\s+more|or\s+less|missing|not\s+the\s+case)\b|__VLIST_\d+__",
                left,
                re.IGNORECASE,
            ):
                chosen.append((s, e, k))
                prev = e
    return _apply_splits(text, chosen)


def _parse_condition(text: str, ctx: MaskContext) -> Dict[str, Any]:
    t = _clean_clause(text)
    if not t:
        raise CompilationError("Empty condition")

    # 1. Empty condition lists
    if EMPTY_ALL_RE.match(t):
        return {"all": []}
    if EMPTY_ANY_RE.match(t):
        return {"any": []}

    # 2. Check explicit colon-group wrappers FIRST (if the whole string is a colon group)
    # Wait: what if we have "all of these: A, B, and C, and D"? Usually top-level check handles that.
    # Check if t starts with a colon group introducer:
    m_all = COLON_ALL_RE.match(t)
    if m_all:
        body = m_all.group(1).strip()
        if EMPTY_ALL_RE.match(body):
            return {"all": []}
        op, parts = _split_top_level(body, mode="colon_all")
        if op == "all" and len(parts) >= 1:
            return {"all": [_parse_condition(p, ctx) for p in parts]}
        return {"all": [_parse_condition(body, ctx)]}

    m_any = COLON_ANY_RE.match(t)
    if m_any:
        body = m_any.group(1).strip()
        if EMPTY_ANY_RE.match(body):
            return {"any": []}
        op, parts = _split_top_level(body, mode="colon_any")
        if op == "any" and len(parts) >= 1:
            return {"any": [_parse_condition(p, ctx) for p in parts]}
        return {"any": [_parse_condition(body, ctx)]}

    # 3. Check top-level split BEFORE stripping `not`, `both`, `either`
    # so "both A and B, and C" or "it is not the case that A, and B" splits properly!
    op, parts = _split_top_level(t, mode="auto")
    if op is not None and len(parts) >= 2:
        return {op: [_parse_condition(p, ctx) for p in parts]}

    # 4. Negation ("it is not the case that ...")
    m_not = NOT_PREFIX_RE.match(t)
    if m_not:
        inner = m_not.group(1).strip()
        return {"not": _parse_condition(inner, ctx)}

    # 5. Binary wrappers: "both X and Y" / "either X or Y"
    if re.match(r"^both\s+(?!of\b|ends\b|sides\b)", t, re.IGNORECASE):
        inner = re.sub(r"^both\s+", "", t, flags=re.IGNORECASE).strip()
        op2, parts2 = _split_top_level(inner, mode="auto")
        if op2 == "all" and len(parts2) >= 2:
            return {"all": [_parse_condition(p, ctx) for p in parts2]}
        # Fallback: find first unprotected 'and'
        parts2 = _split_single_binary(inner, "and")
        if len(parts2) >= 2:
            return {"all": [_parse_condition(p, ctx) for p in parts2]}

    if re.match(r"^either\s+", t, re.IGNORECASE):
        inner = re.sub(r"^either\s+", "", t, flags=re.IGNORECASE).strip()
        op2, parts2 = _split_top_level(inner, mode="auto")
        if op2 == "any" and len(parts2) >= 2:
            return {"any": [_parse_condition(p, ctx) for p in parts2]}
        parts2 = _split_single_binary(inner, "or")
        if len(parts2) >= 2:
            return {"any": [_parse_condition(p, ctx) for p in parts2]}

    # 6. Atomic leaf condition
    return _parse_leaf(t, ctx)


def _split_single_binary(text: str, kw: str) -> List[str]:
    protected = _find_protected_spans(text)
    pdepth = 0
    for m in re.finditer(rf"\(|\)|,\s*{kw}\b|\b{kw}\b", text, re.IGNORECASE):
        if _in_spans(m.start(), protected):
            continue
        tok = m.group(0)
        if tok == "(":
            pdepth += 1
        elif tok == ")":
            pdepth = max(0, pdepth - 1)
        elif pdepth == 0:
            left = _clean_clause(text[:m.start()])
            right = _clean_clause(text[m.end():])
            if left and right:
                return [left, right]
    return [text]


# ---------------------------------------------------------------------------
# Leaf Condition Parser (Fact Identification + Operator + Typed Value)
# ---------------------------------------------------------------------------

def _extract_window_minutes(low: str) -> Optional[int]:
    """Extract window duration N from 'in the N minutes before this ...' or 'last N minutes' / 'past N minutes'."""
    patterns = [
        r"\bin\s+the\s+(?:last\s+|past\s+)?(\d+)\s+minutes?(?:\s+before\s+this\b|\s+prior\s+to\b|\b)",
        r"\b(?:last|past|previous|preceding)\s+(\d+)\s+minutes?\b",
        r"\bover\s+the\s+(?:last\s+|past\s+)?(\d+)\s+minutes?\b",
        r"\bwithin\s+(?:the\s+(?:last\s+|past\s+)?)?(\d+)\s+minutes?\b",
    ]
    for pat in patterns:
        m = re.search(pat, low)
        if m:
            return int(m.group(1))
    return None


def _strip_window_phrase(text: str) -> str:
    """Remove 'in the N minutes before this ...' / 'last N minutes' so window N isn't mistaken for leaf value."""
    patterns = [
        r"\bwhose\s+time\s+is\s+in\s+the\s+\d+\s+minutes?\s+before\s+this\s+(?:event|one|transaction|payment)(?:\s*__PAR_\d+__)?",
        r"\bin\s+the\s+(?:last\s+|past\s+)?\d+\s+minutes?\s+before\s+this\s+(?:event|one|transaction|payment)(?:\s*__PAR_\d+__)?",
        r"\bin\s+the\s+(?:last\s+|past\s+)?\d+\s+minutes?(?:\s+prior\s+to\s+this\s+(?:event|one))?",
        r"\b(?:over|during)\s+the\s+(?:last\s+|past\s+|previous\s+)?\d+\s+minutes?\b",
        r"\b(?:the\s+)?(?:last|past|previous|preceding)\s+\d+\s+minutes?\b",
    ]
    res = text
    for pat in patterns:
        res = re.sub(pat, " ", res, flags=re.IGNORECASE)
    return res


def _detect_include_current(low: str) -> bool:
    if re.search(
        r"\b(?:current\s+event\s+does\s+not\s+count|does\s+not\s+count\s+this|not\s+counting\s+this|"
        r"excluding\s+this|excluding\s+the\s+current|without\s+this\s+one)\b",
        low,
    ):
        return False
    return bool(
        re.search(
            r"\b(?:current\s+event\s+also\s+counts|current\s+one\s+counts|also\s+counts\s+this|"
            r"including\s+this|including\s+the\s+current|including\s+itself|inclusive\s+of\s+this|"
            r"counting\s+this|counting\s+the\s+current|with\s+this\s+(?:one|event|transfer|payment|transaction|cash-?out)|"
            r"with\s+the\s+current\s+(?:event|one|transfer|payment)|plus\s+this|together\s+with\s+this|"
            r"along\s+with\s+this|this\s+(?:event|one)\s+also\s+counts|this\s+(?:one|event|transfer|payment)\s+(?:is\s+)?included)\b",
            low,
        )
    )


# ---------------------------------------------------------------------------
# Layer 1: Canonical Synonym Normalizer & Layer 2: §2 Keyword Semantic Fallback
# ---------------------------------------------------------------------------

_SYNONYM_RULES: List[Tuple[re.Pattern, str]] = [
    # Actors & entities
    (re.compile(r"\b(?:account\s+holders?|card\s+holders?|cardholders?|clients?)\b"), "customer"),
    (re.compile(r"\b(?:recipients?|receivers?|destination\s+accounts?)\b"), "payee"),
    (re.compile(r"\b(?:handsets?|mobile\s+devices?|smartphones?)\b"), "device"),
    # Event / action synonyms
    (re.compile(r"\b(?:sign[\s-]?ins?|signed\s+in|log[\s-]?ons?|log[\s-]?ins?|logging\s+in|authentications?)\b"), "login"),
    (re.compile(r"\b(?:sim\s+card\s+replacement|sim\s+replacement|replaced\s+(?:their|the|his|her)\s+sim(?:\s+card)?|changed\s+(?:their|the|his|her)\s+sim(?:\s+card)?|swapped\s+(?:their|the|his|her)\s+sim(?:\s+card)?)\b"), "sim swap"),
    (re.compile(r"\b(?:switched\s+(?:their|the|his|her)?\s*device|changed\s+(?:their|the|his|her)?\s*phone|migrated\s+(?:to\s+a\s+new\s+)?device)\b"), "device change"),
    (re.compile(r"\b(?:changed\s+(?:their|the|his|her)\s+password|password\s+change|reset\s+(?:their|the|his|her)\s+password)\b"), "password reset"),
    (re.compile(r"\b(?:mobile\s+financial\s+services\s+cash-?outs?|mobile\s+money\s+cash-?outs?|cash\s+withdrawals?)\b"), "mfs cash-out"),
    (re.compile(r"\b(?:card\s+charges?|card\s+purchases?|card\s+transactions?|debit\s+card\s+payments?|credit\s+card\s+payments?)\b"), "card payment"),
    (re.compile(r"\b(?:utility\s+bills?|bill\s+pays?)\b"), "bill payment"),
    (re.compile(r"\b(?:fund\s+transfers?|money\s+transfers?|wire\s+transfers?)\b"), "transfer"),
    # Text / attribute synonyms
    (re.compile(r"\b(?:remarks|narration|description|comment)\b"), "memo"),
    (re.compile(r"\b(?:combined|cumulative|aggregate|altogether|in\s+total)\b"), "total"),
    (re.compile(r"\b(?:separate|individual)\b"), "different"),
    (re.compile(r"\b(?:peak)\b"), "largest"),
    (re.compile(r"\b(?:idle|quiet|silent)\b"), "inactive"),
    (re.compile(r"\b(?:hometown|home\s+town|usual\s+area|usual\s+place|registered\s+city)\b"), "home city"),
    (re.compile(r"\b(?:never\s+sent\s+(?:money\s+)?to|never\s+transferred\s+to|first-?time\s+payee|unseen\s+payee|brand-?new\s+payee)\b"), "never paid before"),
    (re.compile(r"\b(?:known\s+fraudster|confirmed\s+scammer|flagged\s+as\s+fraud|marked\s+as\s+fraud)\b"), "confirmed fraud"),
]

# Non-table concepts that MUST stay __unknown__ per Rule Language §1.6(5)
_NON_TABLE_CONCEPTS_RE = re.compile(
    r"\b(?:risk\s+score|credit\s+score|fraud\s+score|trust\s+score|score|ip\s+address|email|browser|"
    r"channel|currency|fee|velocity|balance\s+after|latitude|longitude|distance)\b"
)

# Official §2 descriptions for non-windowed facts & event fields (semantic fallback)
_FALLBACK_DOCS: Dict[str, Set[str]] = {
    "account.balance": {"available", "balance", "spend", "remaining", "funds", "spendable"},
    "txn.hour": {"hour", "clock", "dhaka", "time", "day"},
    "txn.geo_is_home": {"home", "city", "district", "location", "matches", "away", "outside", "usual"},
    "txn.amount_pct_of_monthly_avg": {"percent", "percentage", "monthly", "average", "outgoing", "ratio"},
    "counterparty.is_new": {"new", "payee", "never", "paid", "before", "first", "transfer"},
    "counterparty.first_seen_days": {"days", "ago", "calendar", "dhaka", "first", "paid", "payee"},
    "counterparty.confirmed_fraud": {"confirmed", "fraud", "fraudster", "analysts", "payee"},
    "counterparty.mins_since_beneficiary_add": {"minutes", "passed", "since", "added", "saved", "beneficiary", "payee"},
    "event.customer.account_age_days": {"days", "account", "opened", "age", "old"},
    "event.customer.last_active_days": {"days", "last", "active", "activity", "inactive", "dormant", "tonight"},
    "event.customer.avg_monthly_out": {"average", "monthly", "outgoing", "amount", "spend"},
    "event.customer.home_geo": {"customer", "usual", "home", "city", "district"},
    "event.geo": {"city", "district", "location", "place", "made", "where"},
    "event.rail": {"rail", "npsb", "beftn", "rtgs", "internal", "transfer"},
    "event.memo": {"memo", "free", "text", "wrote", "message", "note"},
    "event.merchant.category": {"merchant", "sells", "category"},
    "event.merchant.country": {"merchant", "country"},
    "event.biller_category": {"biller", "kind", "bill", "category"},
    "event.entry_mode": {"entry", "mode", "card", "online", "point", "sale", "pos"},
    "event.source_country": {"remittance", "came", "abroad", "source", "country"},
    "event.source": {"salary", "paid", "employer", "source"},
    "event.method": {"password", "reset", "method", "how"},
}


def _normalize_synonyms(low: str) -> str:
    """Normalize natural English banking/fraud synonyms into canonical vocabulary (masked __str_k__ untouched)."""
    res = low
    for pat, repl in _SYNONYM_RULES:
        res = pat.sub(repl, res)
    return res


def _semantic_fallback_match(norm_low: str) -> str:
    """
    Conservative token-overlap fallback against official §2 non-windowed keywords.
    Returns '__unknown__' unless a single keyword clearly dominates and no non-table concept is present.
    """
    if _NON_TABLE_CONCEPTS_RE.search(norm_low):
        return "__unknown__"
    if _extract_window_minutes(norm_low) is not None:
        return "__unknown__"
    tokens = set(re.findall(r"[a-z]+", norm_low))
    if not tokens:
        return "__unknown__"
    scored: List[Tuple[float, str]] = []
    for kw, doc_tokens in _FALLBACK_DOCS.items():
        overlap = len(tokens & doc_tokens)
        if overlap < 2:
            continue
        score = overlap / len(doc_tokens)
        scored.append((score, kw))
    if not scored:
        return "__unknown__"
    scored.sort(reverse=True)
    best_score, best_kw = scored[0]
    second_score = scored[1][0] if len(scored) > 1 else 0.0
    if best_score >= 0.5 and (best_score - second_score) >= 0.15:
        return best_kw
    return "__unknown__"


def _identify_feature(full_low: str) -> Optional[Tuple[str, List[str]]]:
    """
    Identify a feature keyword `f.<name>` (or `__unknown__` if a feature mentions an unsupported window).
    Returns (keyword, extra_strip_patterns) or None if not a feature.
    """
    # 1. "Minutes since ..." / "... ago" features
    has_mins_since = bool(
        re.search(
            r"\b(?:minutes?\s+(?:since|ago|that\s+had\s+passed|passed|elapsed|from\s+the\s+latest)|"
            r"minutes?\b[^,]*\bsince\b|"
            r"minutes?\b(?:\s+(?:or\s+(?:less|more|fewer)|ago))?\s+before\s+this\b|"
            r"time\s+since\b|"
            r"whole\s+minutes?.*from\s+the\s+latest|was\s+swapped\s+\d+|was\s+reset\s+\d+|"
            r"was\s+changed\s+\d+|swapped\s+.*\bminutes?\b|reset\s+.*\bminutes?\b|"
            r"device\s+change\s+.*\bminutes?\b|added\s+.*beneficiary.*\bminutes?\b|"
            r"latest\s+(?:earlier\s+)?(?:sim\s+swap|device\s+change|password\s+reset|failed\s+login|successful\s+login|login|outgoing\s+payment)\s+was\s+.*minutes?)\b",
            full_low,
        )
    )
    if has_mins_since and not _extract_window_minutes(full_low):
        if "beneficiar" in full_low or (("added" in full_low or "saved" in full_low) and "payee" in full_low):
            return ("counterparty.mins_since_beneficiary_add", [])
        if "sim swap" in full_low or "sim was swapped" in full_low or "sim card was replaced" in full_low:
            return ("f.mins_since_sim_swap", [])
        if "device change" in full_low or "changed device" in full_low or "moved the account" in full_low or "changed their device" in full_low:
            return ("f.mins_since_device_change", [])
        if "password reset" in full_low or "reset their password" in full_low or "password was reset" in full_low:
            return ("f.mins_since_reset", [])
        if ("failed" in full_low or "fail" in full_low or "unsuccessful" in full_low or "did not work" in full_low or "equals false" in full_low) and (
            "login" in full_low or "log in" in full_low
        ):
            return ("f.mins_since_fail", [r"\bwhose\s+(?:event\.)?success\s+equals\s+false\b"])
        if "login" in full_low or "log in" in full_low or "logged in" in full_low:
            return ("f.mins_since_login", [r"\bwhose\s+(?:event\.)?success\s+equals\s+true\b"])
        if "outgoing" in full_low or (
            "transfer" in full_low and "cash-out" in full_low and "card payment" in full_low and "bill payment" in full_low
        ):
            return ("f.mins_since_out", [])

    # 2. Latest-field features (f.last_memo, f.last_out_memo, f.last_reset_method, f.new_device)
    if re.search(r"\b(?:latest|last|most\s+recent)\s+(?:earlier\s+)?", full_low):
        if "memo" in full_low:
            if "cash-out" in full_low or "cashout" in full_low or "outgoing" in full_low:
                return ("f.last_out_memo", [])
            if "transfer" in full_low:
                return ("f.last_memo", [])
        if "password reset" in full_low and ("method" in full_low or "how" in full_low):
            return ("f.last_reset_method", [])
        if "device change" in full_low and ("new device" in full_low or "device after" in full_low or "after the change" in full_low):
            return ("f.new_device", [])
    # Also phrasing like "the memo of the latest earlier transfer..."
    if "memo" in full_low and ("earlier" in full_low or "latest" in full_low or "last" in full_low or "previous" in full_low):
        if "cash-out" in full_low or "cashout" in full_low or "outgoing" in full_low:
            return ("f.last_out_memo", [])
        if "transfer" in full_low:
            return ("f.last_memo", [])
    if ("reset method" in full_low or "password reset" in full_low) and (
        "latest" in full_low or "last" in full_low or "earlier" in full_low or "previous" in full_low or "most recent" in full_low
    ):
        return ("f.last_reset_method", [])
    if ("new device" in full_low or "device after" in full_low) and (
        "latest" in full_low or "last" in full_low or "earlier" in full_low or "previous" in full_low
    ):
        return ("f.new_device", [])

    # 3. Windowed features
    w = _extract_window_minutes(full_low)
    if w is not None:
        inc = _detect_include_current(full_low)

        # 3a. Distinct features ("number of different ...", "distinct ...", "unique ...")
        if re.search(r"\b(?:different|distinct|unique)\b", full_low):
            if "agent" in full_low:
                return ("f.agents_90m" if w == 90 else "__unknown__", [])
            # Distinguish different customers on same device (f.dev_people_60m) vs different devices of same customer (f.devices_60m)
            if re.search(r"\b(?:different|distinct|unique)\s+(?:values\s+of\s+(?:event\.)?)?(?:customer|customers|people|persons|users)\b", full_low):
                return ("f.dev_people_60m" if w == 60 else "__unknown__", [])
            if re.search(r"\b(?:different|distinct|unique)\s+(?:values\s+of\s+(?:event\.)?)?device", full_low):
                return ("f.devices_60m" if w == 60 else "__unknown__", [])
            if ("customer" in full_low or "people" in full_low) and ("same device" in full_low or "this device" in full_low):
                return ("f.dev_people_60m" if w == 60 else "__unknown__", [])
            if "device" in full_low and ("same customer" in full_low or "this customer" in full_low):
                return ("f.devices_60m" if w == 60 else "__unknown__", [])
            # Distinct senders/accounts paying same payee
            if ("payee" in full_low or "counterparty" in full_low) or (
                "sender" in full_low or "payer" in full_low or "account" in full_low
            ):
                if w == 15:
                    return ("f.senders_15m", [])
                if w == 30:
                    return ("f.cp_senders_30m", [])
                if w == 60:
                    return ("f.senders_to_cp_60m" if inc else "f.payers_60m", [])
                return ("__unknown__", [])
            return ("__unknown__", [])

        # 3b. Max features ("largest ...", "maximum ...", "max ...", "biggest ...", "highest ...")
        if re.search(r"\b(?:largest|maximum|max|biggest|highest)\b", full_low):
            if "card" in full_low:
                if w == 30:
                    return ("f.card_max_30m", [])
                if w == 120:
                    return ("f.card_max_120m", [])
                return ("__unknown__", [])
            if "cash-out" in full_low or "cashout" in full_low or "mfs" in full_low:
                return ("f.cash_max_45m" if w == 45 else "__unknown__", [])
            if "transfer" in full_low:
                return ("f.tr_max_60m" if w == 60 else "__unknown__", [])
            return ("__unknown__", [])

        # 3c. Sum features ("sum of ...", "total amount ...", or "<N> Taka ..." without count/filter cues)
        is_taka_sum = (
            bool(re.search(r"\b\d+\s+taka\b", full_low))
            and not re.search(r"\b(?:number\s+of|times?|count)\b", full_low)
            and not ("card" in full_low and re.search(r"\b(?:at\s+most\s+100|100(?:\s+taka)?\s+or\s+less|no\s+more\s+than\s+100)\b", full_low))
            and not ("device" in full_low and "10000" in full_low)
        )
        if re.search(r"\b(?:sum|total(?:\s+amount|\s+value|\s+of|\s+outgoing)?)\b", full_low) or is_taka_sum:
            # New-payee transfers sum (f.out_new_sum_90m)
            if (
                "never paid" in full_low
                or "new payee" in full_low
                or "first_seen" in full_low
                or "first-seen" in full_low
                or "first paid" in full_low
            ):
                strip_pats = [
                    r"\b(?:whose|where)\s+[^,]*?\bis\s+missing\s+or\s+null\b",
                ]
                return ("f.out_new_sum_90m" if w == 90 else "__unknown__", strip_pats)
            # Transfers or logins of same customer (f.cust_amt_60m)
            if "login" in full_low and "transfer" in full_low:
                return ("f.cust_amt_60m" if w == 60 else "__unknown__", [])
            # Outgoing payments sum (f.out_sum_{N}m / f.out_sum_30m_inc)
            if "outgoing" in full_low or (
                "transfer" in full_low and ("cash-out" in full_low or "card" in full_low or "bill" in full_low)
            ):
                if w == 30:
                    return ("f.out_sum_30m_inc" if inc else "f.out_sum_30m", [])
                if w in (15, 60, 90):
                    return (f"f.out_sum_{w}m", [])
                return ("__unknown__", [])
            return ("__unknown__", [])

        # 3d. Count features
        # Failed logins
        if ("failed" in full_low or "fail" in full_low or "unsuccessful" in full_low or "did not work" in full_low or "equals false" in full_low) and (
            "login" in full_low or "log in" in full_low
        ):
            strip_pats = [r"\bwhose\s+(?:event\.)?success\s+equals\s+false\b"]
            if re.search(r"\b(?:same\s+device|this\s+device|the\s+device|customer's\s+device)\b", full_low) or (
                "device" in full_low and "customer" not in full_low
            ):
                return ("f.dev_fail_30m" if w == 30 else "__unknown__", strip_pats)
            if w == 25:
                return ("f.failed_25m", strip_pats)
            if w in (20, 30, 45, 60):
                return (f"f.failed_logins_{w}m", strip_pats)
            return ("__unknown__", strip_pats)

        # Big transfers or MFS cash-outs of same device (amount >= 10000)
        if ("device" in full_low) and (
            "10000" in full_low
        ) and ("transfer" in full_low or "cash-out" in full_low or "cashout" in full_low):
            strip_pats = [
                r"\(\s*(?:(?:the\s+|event\.)?amount\s+is\s+)?(?:at\s+least\s+10000|10000(?:\s+taka)?\s+or\s+more)(?:\s+taka)?\s*\)",
                r"\b(?:whose|where)\s+(?:the\s+|event\.)?amount\s+is\s+(?:at\s+least\s+10000|10000(?:\s+taka)?\s+or\s+more)\b",
                r"\b(?:of|for)\s+(?:at\s+least\s+10000|10000(?:\s+taka)?\s+or\s+more)(?:\s+taka)?\b",
                r"\bwith\s+(?:an?\s+)?amount\s+(?:of\s+)?(?:at\s+least\s+10000|10000(?:\s+taka)?\s+or\s+more)\b",
            ]
            return ("f.dev_big_60m" if w == 60 else "__unknown__", strip_pats)

        # Outgoing payments count (check BEFORE individual bill/card/mfs because parenthetical lists all 4!)
        if "outgoing" in full_low or (
            "transfer" in full_low and ("cash-out" in full_low or "cashout" in full_low) and "card" in full_low and "bill" in full_low
        ):
            if w == 60:
                return ("f.out_cnt_60m", [])
            if w in (10, 15, 20, 25, 30):
                return (f"f.out_count_{w}m", [])
            return ("__unknown__", [])

        # Card payments count (including small_card_10m)
        if "card" in full_low:
            if re.search(r"\b(?:at\s+most\s+100|100(?:\s+taka)?\s+or\s+less|no\s+more\s+than\s+100)\b", full_low):
                strip_pats = [
                    r"\(\s*(?:(?:the\s+|event\.)?amount\s+is\s+)?(?:at\s+most\s+100|no\s+more\s+than\s+100|100(?:\s+taka)?\s+or\s+less)(?:\s+taka)?\s*\)",
                    r"\b(?:whose|where)\s+(?:the\s+|event\.)?amount\s+is\s+(?:at\s+most\s+100|no\s+more\s+than\s+100|100(?:\s+taka)?\s+or\s+less)\b",
                    r"\b(?:of|for)\s+(?:at\s+most\s+100|no\s+more\s+than\s+100|100(?:\s+taka)?\s+or\s+less)(?:\s+taka)?\b",
                    r"\bwith\s+(?:an?\s+)?amount\s+(?:of\s+)?(?:at\s+most\s+100|no\s+more\s+than\s+100|100(?:\s+taka)?\s+or\s+less)\b",
                ]
                return ("f.small_card_10m" if w == 10 else "__unknown__", strip_pats)
            card_map = {5: "f.card_cnt_5m", 10: "f.card_count_10m", 15: "f.card_txn_15m", 30: "f.card_30m"}
            return (card_map.get(w, "__unknown__"), [])

        # Bill payments count
        if "bill" in full_low:
            return ("f.bills_20m" if w == 20 else "__unknown__", [])

        # MFS cash-outs count
        if "cash-out" in full_low or "cashout" in full_low or "mfs" in full_low:
            if w == 10 and ("account" in full_low or "customer" not in full_low):
                return ("f.cashouts_10m", [])
            if w == 60 and ("customer" in full_low or "account" not in full_low):
                return ("f.cash_count_60m", [])
            return ("__unknown__", [])

        # Any other windowed count/stat not in table -> missing/unknown!
        return ("__unknown__", [])

    return None


def _identify_builtin_or_event_fact(leaf_low: str, has_str_or_vlist: bool) -> Optional[str]:
    """Identify one of the 8 built-in facts or 36 event fields."""
    # --- Built-in facts ---
    # 1. txn.amount_pct_of_monthly_avg
    if (re.search(r"\b(?:percent|percentage)\b", leaf_low) or "%" in leaf_low) and ("monthly" in leaf_low or "average" in leaf_low):
        return "txn.amount_pct_of_monthly_avg"

    # 2. counterparty.mins_since_beneficiary_add
    if ("beneficiar" in leaf_low) and ("minute" in leaf_low or "since" in leaf_low or "passed" in leaf_low or "ago" in leaf_low):
        return "counterparty.mins_since_beneficiary_add"

    # 3. counterparty.confirmed_fraud
    if "confirmed" in leaf_low and ("fraud" in leaf_low or "fraudster" in leaf_low):
        return "counterparty.confirmed_fraud"

    # 4. counterparty.first_seen_days
    if ("days" in leaf_low or "day" in leaf_low) and (
        "first paid" in leaf_low or "first seen" in leaf_low or "first-seen" in leaf_low or "first sent" in leaf_low
    ):
        return "counterparty.first_seen_days"

    # 5. event.counterparty.first_seen (the DATE itself, not days ago and not boolean is_new)
    if (
        "date" in leaf_low and ("first paid" in leaf_low or "first seen" in leaf_low or "first-seen" in leaf_low)
    ) or ("first_seen" in leaf_low and "days" not in leaf_low):
        return "event.counterparty.first_seen"

    # 6. counterparty.is_new
    if (
        "never paid" in leaf_low
        or "new payee" in leaf_low
        or "payee is new" in leaf_low
        or "payee is a new" in leaf_low
        or "paid this payee before" in leaf_low
        or "first time paying" in leaf_low
        or "counterparty is new" in leaf_low
    ):
        return "counterparty.is_new"

    # 7. account.balance
    if "balance" in leaf_low or "could still spend" in leaf_low or "still spend" in leaf_low:
        return "account.balance"

    # 8. txn.hour
    if re.search(r"\b(?:hour|clock\s+in\s+dhaka|dhaka\s+hour|hour\s+of\s+(?:the\s+)?day)\b", leaf_low):
        return "txn.hour"

    # 9. txn.geo_is_home vs event.customer.home_geo vs event.geo
    if (
        "home" in leaf_low
        or "usual city" in leaf_low
        or "usual district" in leaf_low
        or "usual location" in leaf_low
    ):
        # If comparing to a string value/list or is_missing of the home city itself -> event.customer.home_geo
        is_explicit_bool_home = bool(
            re.search(
                r"\b(?:whether\s+.*(?:home|usual)|away\s+from|outside\s+.*home|matches\s+the\s+customer's\s+(?:home|usual)|"
                r"same\s+as\s+the\s+customer's\s+(?:home|usual)|at\s+the\s+customer's\s+home|"
                r"from\s+the\s+customer's\s+home|in\s+the\s+customer's\s+home|"
                r"at\s+home|from\s+home|geo\s+is\s+home|location\s+is\s+(?:not\s+)?the\s+customer's\s+(?:home|usual))\b",
                leaf_low,
            )
        )
        if is_explicit_bool_home:
            return "txn.geo_is_home"
        if re.search(r"\b(?:equals\s+(?:true|false|the\s+number)|is\s+(?:true|false))\b", leaf_low) and not has_str_or_vlist:
            return "txn.geo_is_home"
        return "event.customer.home_geo"

    # --- Event fields ---
    # Customer fields
    if (
        "account_age" in leaf_low
        or "account age" in leaf_low
        or "account's age" in leaf_low
        or "account was opened" in leaf_low
        or "account has been open" in leaf_low
        or "days old" in leaf_low
        or re.search(r"\bopened\b.*\bdays?\b", leaf_low)
    ):
        return "event.customer.account_age_days"
    if (
        "last_active" in leaf_low
        or "last active" in leaf_low
        or "last activity" in leaf_low
        or "inactive for" in leaf_low
        or "inactivity" in leaf_low
        or "no activity for" in leaf_low
        or "dormant for" in leaf_low
    ):
        return "event.customer.last_active_days"
    if "avg_monthly_out" in leaf_low or "average monthly outgoing" in leaf_low or "monthly average outgoing" in leaf_low or "average monthly spend" in leaf_low:
        return "event.customer.avg_monthly_out"
    if "age_band" in leaf_low or "age band" in leaf_low or "age group" in leaf_low or re.search(r"\baged\b", leaf_low) or any(
        ab in leaf_low for ab in ("18-25", "26-35", "36-45", "46-59", "60+", "18 to 25", "26 to 35", "36 to 45", "46 to 59")
    ):
        return "event.customer.age_band"
    if "segment" in leaf_low or re.search(
        r"\b(?:student|students|salaried|business|elderly|expat\s+family|expat\s+families|expatriate|general)\s+customer",
        leaf_low,
    ) or re.search(
        r"\bcustomer(?:'s)?\s+(?:is|are)\s+(?:an?\s+)?(?:student|salaried|business|elderly|expat|general)\b",
        leaf_low,
    ):
        return "event.customer.segment"

    # Merchant fields (CARD_TXN)
    if "merchant" in leaf_low or "what the merchant sells" in leaf_low:
        if "category" in leaf_low or "sells" in leaf_low:
            return "event.merchant.category"
        if "country" in leaf_low:
            return "event.merchant.country"
        return "event.merchant.id"

    # Entry mode (CARD_TXN)
    if "entry mode" in leaf_low or "entry_mode" in leaf_low or "how the card was used" in leaf_low or re.search(
        r"\b(?:used\s+online|online\s+card|point\s+of\s+sale|point-of-sale|\bpos\b)\b", leaf_low
    ):
        return "event.entry_mode"

    # Biller category
    if "biller" in leaf_low or "kind of bill" in leaf_low or "bill category" in leaf_low or "type of bill" in leaf_low or re.search(r"\bthe\s+bill\s+is\b", leaf_low):
        return "event.biller_category"

    # Source country / salary source
    if "remittance" in leaf_low and ("country" in leaf_low or "came from" in leaf_low or "from" in leaf_low):
        return "event.source_country"
    if "source_country" in leaf_low or "source country" in leaf_low:
        return "event.source_country"
    if "salary" in leaf_low and ("who paid" in leaf_low or "paid the salary" in leaf_low or "source" in leaf_low or "payer" in leaf_low or "employer" in leaf_low):
        return "event.source"

    # Beneficiary fields (BENEFICIARY_ADD)
    if "beneficiar" in leaf_low or "saved payee" in leaf_low or "saved as a payee" in leaf_low:
        if "bank" in leaf_low:
            return "event.beneficiary.bank"
        if "name" in leaf_low:
            return "event.beneficiary.name"
        return "event.beneficiary.account_id"

    # Counterparty fields (TRANSFER)
    if "payee" in leaf_low or "counterparty" in leaf_low or "recipient" in leaf_low:
        if "bank" in leaf_low:
            return "event.counterparty.bank"
        if "name" in leaf_low:
            return "event.counterparty.name"
        if "account" in leaf_low:
            return "event.counterparty.account_id"

    # Device change fields
    if "device before" in leaf_low or "old device" in leaf_low or "old_device" in leaf_low:
        return "event.old_device_id"
    if "device after" in leaf_low or "new device" in leaf_low or "new_device" in leaf_low:
        return "event.new_device_id"

    # Password reset method
    if "reset method" in leaf_low or "how the password was reset" in leaf_low or (
        "method" in leaf_low and "password" in leaf_low
    ):
        return "event.method"

    # Login success
    if "login worked" in leaf_low or "login succeeded" in leaf_low or "login was successful" in leaf_low or "event.success" in leaf_low:
        return "event.success"

    # Analyst verdict fields
    if "ref_seq" in leaf_low or "seq of the earlier event" in leaf_low:
        return "event.ref_seq"
    if "verdict" in leaf_low:
        return "event.verdict"

    # Rail
    if "rail" in leaf_low or re.search(
        r"\b(?:(?:sent|made|paid|done|over|via|by|using)\s+(?:by\s+|via\s+|over\s+)?(?:npsb|beftn|rtgs|internal)|(?:npsb|beftn|rtgs)\s+transfer|"
        r"internal\s+transfer|sent\s+internally|is\s+(?:npsb|beftn|rtgs|internal))\b",
        leaf_low,
    ):
        return "event.rail"

    # Memo
    if "memo" in leaf_low or "free text" in leaf_low or "message the customer wrote" in leaf_low or "note the customer wrote" in leaf_low:
        return "event.memo"

    # Agent / Card / Device
    if "agent" in leaf_low:
        return "event.agent_id"
    if "card_id" in leaf_low or "card used" in leaf_low or "card id" in leaf_low or "the card is" in leaf_low:
        return "event.card_id"
    if "device" in leaf_low:
        return "event.device_id"

    # Geo / location
    if re.search(r"\b(?:city|district|location|place|where\s+this\s+event\s+was\s+made|made\s+(?:in|from|at)|geo)\b", leaf_low):
        return "event.geo"

    # Amount
    if "amount" in leaf_low or re.search(r"\b\d+\s+taka\b", leaf_low):
        return "event.amount"

    # Account ID / Customer ID
    if (
        "account_id" in leaf_low
        or "account id" in leaf_low
        or "customer's own account" in leaf_low
        or "source account" in leaf_low
        or re.search(r"\b(?:the|this|customer's)\s+account\b", leaf_low)
    ):
        return "event.account_id"
    if (
        "customer_id" in leaf_low
        or "customer id" in leaf_low
        or (has_str_or_vlist and re.search(r"\b(?:the|this)\s+customer\s+(?:is|equals|does\s+not\s+equal)\b", leaf_low))
    ):
        return "event.customer.id"

    # Event type
    if "event type" in leaf_low or "event_type" in leaf_low or "kind of event" in leaf_low or "type of event" in leaf_low:
        return "event.type"
    if re.search(
        r"\b(?:this|the|it)\s*(?:event\s+|transaction\s+|payment\s+)?(?:is|'s|is\s+not|isn't)\s+"
        r"(?:a|an|(?:one|none)\s+of(?:\s+these(?:\s+\w+)?)?:?|not\s+a|not\s+an|not\s+equal\s+to|something\s+other\s+than)?\s*"
        r"(?:transfer|mfs\s+cash-?out|card\s+payment|bill\s+payment|salary\s+credit|incoming\s+remittance|"
        r"login|device\s+change|sim\s+swap|password\s+reset|beneficiary\s+add|analyst\s+verdict)\b",
        leaf_low,
    ):
        return "event.type"

    # Unknown fact (e.g. "risk score", "credit score", anything not in the keyword table -> missing!)
    return "__unknown__"


def _parse_typed_scalar(raw: str, fact: str, ctx: MaskContext) -> Any:
    """Parse a single scalar value respecting explicit type annotations and published enum values."""
    t = raw.strip().rstrip(".,;")

    # Strip trailing units ("Taka", "minutes", "days", ...) ONLY when parsing a numeric quantity
    if re.match(r"^-?\d+", t):
        t_clean = re.sub(
            r"(?:\s*%|\s+(?:taka|minutes?(?:\s+ago)?|days?(?:\s+ago)?|times?|percent|outgoing\s+payments?|"
            r"transfers?|card\s+payments?|bill\s+payments?|mfs\s+cash-?outs?|cash-?outs?|logins?|agents?|devices?|senders?|payers?|customers?))$",
            "",
            t,
            flags=re.IGNORECASE,
        ).strip()
    else:
        t_clean = t

    # 1. Explicit type overrides (Rule Language §1.7: "the number 1", "the string \"7000\"", "the boolean true")
    m_num = re.match(r"^(?:the\s+)?(?:number|integer)\s+(-?\d+)$", t_clean, re.IGNORECASE)
    if m_num:
        return int(m_num.group(1))

    m_str = re.match(r"^(?:the\s+)?string\s+(__STR_\d+__)$", t_clean, re.IGNORECASE)
    if m_str:
        return ctx.get_str(m_str.group(1))

    m_bool = re.match(r"^(?:the\s+)?boolean\s+(true|false)$", t_clean, re.IGNORECASE)
    if m_bool:
        return m_bool.group(1).lower() == "true"

    # 2. Quoted string placeholder
    s_val = ctx.get_str(t_clean)
    if s_val is not None:
        return s_val
    # Sometimes a placeholder has trailing words
    m_str_any = re.search(r"__STR_(\d+)__", t)
    if m_str_any and fact not in ("event.amount",):
        return ctx.strings[int(m_str_any.group(1))]

    # 3. Booleans & null
    tl = t_clean.lower()
    if tl == "true":
        return True
    if tl == "false":
        return False
    if tl == "null":
        return None

    # 4. Published enums based on fact (check BEFORE plain integer so "60 or more" -> "60+" for age_band!)
    if fact == "event.customer.age_band":
        for k, v in AGE_BAND_MAP.items():
            if k in tl:
                return v
    if fact == "event.customer.segment":
        for k, v in sorted(SEGMENT_MAP.items(), key=lambda x: -len(x[0])):
            if re.search(rf"\b{re.escape(k)}\b", tl):
                return v
    if fact == "event.rail":
        for k, v in RAIL_MAP.items():
            if re.search(rf"\b{re.escape(k)}\b", tl):
                return v
    if fact == "event.entry_mode":
        for k, v in sorted(ENTRY_MODE_MAP.items(), key=lambda x: -len(x[0])):
            if k in tl:
                return v
    if fact == "event.verdict":
        for k, v in VERDICT_MAP.items():
            if re.search(rf"\b{re.escape(k)}\b", tl):
                return v
    if fact == "event.type":
        for phrase, code in EVENT_TYPE_PHRASES:
            if phrase in tl:
                return code

    # 5. Plain integer
    m_int = re.search(r"(?<![A-Za-z0-9_])(-?\d+)(?![A-Za-z0-9_])", t_clean)
    if m_int:
        return int(m_int.group(1))

    # 6. Fallback: string
    return t_clean


def _parse_value_list(raw_list: str, fact: str, ctx: MaskContext) -> List[Any]:
    """Parse a comma/and/or separated list of values from an in/not_in/contains_any clause."""
    s = raw_list.strip()
    if not s or re.search(r"\bempty\s+list\b", s, re.IGNORECASE):
        return []
    # Protect "60 or more" before splitting on " or "
    s = re.sub(r"\b60\s+or\s+more\b", "60+", s, flags=re.IGNORECASE)
    # Split on ", and ", ", or ", ", ", " and ", " or "
    tokens = re.split(r"(?:,\s*(?:and|or)\s+|,\s+|\s+(?:and|or)\s+)", s, flags=re.IGNORECASE)
    vals: List[Any] = []
    for tok in tokens:
        tok = tok.strip()
        if not tok:
            continue
        vals.append(_parse_typed_scalar(tok, fact, ctx))
    return vals


def _parse_leaf(leaf_masked: str, ctx: MaskContext) -> Dict[str, Any]:
    """Compile a single atomic leaf clause into {fact, op, value}."""
    # Unmask value lists and explanatory parens for feature identification
    full_with_vlist = _unmask_value_lists(leaf_masked, ctx)
    full_unmasked_parens = ctx.unmask_parens(full_with_vlist)
    full_low = full_unmasked_parens.lower()

    has_str_or_vlist = ("__STR_" in full_with_vlist) or ("__VLIST_" in leaf_masked)

    # 1. Identify the fact/feature using canonicalized synonyms + conservative semantic fallback
    norm_low = _normalize_synonyms(full_low)
    feat_res = _identify_feature(norm_low)
    extra_strips: List[str] = []
    if feat_res is not None:
        fact, extra_strips = feat_res
    else:
        fact = _identify_builtin_or_event_fact(norm_low, has_str_or_vlist) or "__unknown__"
        if fact == "__unknown__":
            fact = _semantic_fallback_match(norm_low)

    # Prepare comparison text (keep __PAR_k__ masked so parentheticals don't interfere,
    # strip embedded window & filter phrases from feature descriptions)
    comp = full_with_vlist
    if feat_res is not None:
        comp = _strip_window_phrase(comp)
        for pat in extra_strips:
            comp = re.sub(pat, " ", comp, flags=re.IGNORECASE)
    comp = re.sub(r"\s+", " ", comp).strip()
    comp_low = comp.lower()

    # 2. Detect operator & value (in exact precedence order!)

    # 2a. is_missing
    if re.search(r"\b(?:is\s+missing\s+or\s+null|is\s+null\s+or\s+missing|is\s+missing|is\s+null)\b", comp_low):
        return {"fact": fact, "op": "is_missing", "value": True}

    # 2b. contains_any
    m_ca = re.search(
        r"\bcontain(?:s|ing)?\s+any\s+of(?:\s+these(?:\s+\w+)?)?(?:\s*,\s*ignoring\s+case)?(?:\s*:\s*|\s+)(.*)$",
        comp,
        re.IGNORECASE,
    )
    if m_ca:
        rhs = m_ca.group(1).strip()
        rhs = re.sub(r",?\s*ignoring\s+case\s*:?", "", rhs, flags=re.IGNORECASE).strip()
        rhs = re.sub(r",?\s*which\s+is\s+(?:never|always)\s+true\s*$", "", rhs, flags=re.IGNORECASE).strip()
        vals = _parse_value_list(rhs, fact, ctx)
        return {"fact": fact, "op": "contains_any", "value": vals}

    # 2c. not_in ("is none of", "is not one of")
    m_nin = re.search(
        r"\b(?:is\s+none\s+of|is\s+not\s+one\s+of|none\s+of)(?:\s+these(?:\s+\w+)?)?(?:\s*:\s*|\s+)(.*)$",
        comp,
        re.IGNORECASE,
    )
    if m_nin:
        rhs = m_nin.group(1).strip()
        rhs = re.sub(r",?\s*which\s+is\s+(?:never|always)\s+true\s*$", "", rhs, flags=re.IGNORECASE).strip()
        vals = _parse_value_list(rhs, fact, ctx)
        return {"fact": fact, "op": "not_in", "value": vals}

    # 2d. in ("is one of")
    m_in = re.search(
        r"\b(?:is\s+one\s+of|one\s+of)(?:\s+these(?:\s+\w+)?)?(?:\s*:\s*|\s+)(.*)$",
        comp,
        re.IGNORECASE,
    )
    if m_in:
        rhs = m_in.group(1).strip()
        rhs = re.sub(r",?\s*which\s+is\s+(?:never|always)\s+true\s*$", "", rhs, flags=re.IGNORECASE).strip()
        vals = _parse_value_list(rhs, fact, ctx)
        return {"fact": fact, "op": "in", "value": vals}

    # 2e. Special enum shorthand: age_band "aged 60 or more" (MUST precede numeric gte!)
    if fact == "event.customer.age_band":
        if re.search(r"\b(?:is\s+not\s+equal\s+to|does\s+not\s+equal|is\s+something\s+other\s+than)\b", comp_low):
            m_neq = re.search(r"\b(?:is\s+not\s+equal\s+to|does\s+not\s+equal|is\s+something\s+other\s+than)\s+(.*)$", comp, re.IGNORECASE)
            return {"fact": fact, "op": "neq", "value": _parse_typed_scalar(m_neq.group(1), fact, ctx)}
        for k, v in AGE_BAND_MAP.items():
            if k in comp_low:
                return {"fact": fact, "op": "eq", "value": v}

    # 2f. Explicit neq ("is not equal to", "does not equal", "is something other than")
    m_neq = re.search(
        r"\b(?:is\s+not\s+equal\s+to|isn't\s+equal\s+to|does\s+not\s+equal|doesn't\s+equal|"
        r"is\s+something\s+other\s+than|is\s+other\s+than|not\s+equal\s+to)\s+(.*)$",
        comp,
        re.IGNORECASE,
    )
    if m_neq:
        return {"fact": fact, "op": "neq", "value": _parse_typed_scalar(m_neq.group(1), fact, ctx)}

    # 2g. Explicit eq ("equals", "is equal to") — check BEFORE numeric comparisons so "equals the number 1" / "equals the string ..." works!
    m_eq_exp = re.search(r"\b(?:is\s+equal\s+to|equals)\s+(.*)$", comp, re.IGNORECASE)
    if m_eq_exp:
        return {"fact": fact, "op": "eq", "value": _parse_typed_scalar(m_eq_exp.group(1), fact, ctx)}

    # 2h. Numeric comparisons (lte, gte, lt, gt)
    # Check "no more than" / "at most" / "X ... or less" / "less than or equal to" BEFORE "more than" / "less than"!
    unit_opt = r"(?:\s*%|(?:\s+(?:taka|minutes?(?:\s+ago)?|days?(?:\s+ago)?|times?|percent)))*"

    m_lte1 = re.search(rf"\b(?:no\s+more\s+than|at\s+most|less\s+than\s+or\s+equal\s+to)\s+(-?\d+)\b", comp_low)
    if m_lte1:
        return {"fact": fact, "op": "lte", "value": int(m_lte1.group(1))}

    m_lte2 = re.search(rf"(-?\d+){unit_opt}\s+or\s+(?:less|fewer)\b", comp_low)
    if m_lte2:
        return {"fact": fact, "op": "lte", "value": int(m_lte2.group(1))}

    m_gte1 = re.search(rf"\b(?:at\s+least|no\s+less\s+than|greater\s+than\s+or\s+equal\s+to)\s+(-?\d+)\b", comp_low)
    if m_gte1:
        return {"fact": fact, "op": "gte", "value": int(m_gte1.group(1))}

    m_gte2 = re.search(rf"(-?\d+){unit_opt}\s+or\s+(?:more|higher|greater)\b", comp_low)
    if m_gte2:
        return {"fact": fact, "op": "gte", "value": int(m_gte2.group(1))}

    m_gt = re.search(rf"\b(?:more\s+than|greater\s+than|exceeds?)\s+(-?\d+)\b", comp_low)
    if m_gt:
        return {"fact": fact, "op": "gt", "value": int(m_gt.group(1))}

    m_lt = re.search(rf"\b(?:less\s+than|fewer\s+than)\s+(-?\d+)\b", comp_low)
    if m_lt:
        return {"fact": fact, "op": "lt", "value": int(m_lt.group(1))}

    # 2i. Boolean facts expressed naturally without "equals true/false"
    if fact == "counterparty.is_new":
        if re.search(r"\b(?:not\s+(?:a\s+)?new|already\s+paid|paid\s+(?:this\s+payee\s+)?before|known\s+payee|is\s+false)\b", comp_low) and "never" not in comp_low:
            return {"fact": fact, "op": "eq", "value": False}
        return {"fact": fact, "op": "eq", "value": True}

    if fact == "counterparty.confirmed_fraud":
        if re.search(r"\b(?:not\s+confirmed|is\s+false)\b", comp_low):
            return {"fact": fact, "op": "eq", "value": False}
        return {"fact": fact, "op": "eq", "value": True}

    if fact == "txn.geo_is_home":
        if re.search(r"\b(?:away\s+from|outside|not\s+(?:at|in|from|the\s+same)|differs\s+from|different\s+from|is\s+false)\b", comp_low):
            return {"fact": fact, "op": "eq", "value": False}
        return {"fact": fact, "op": "eq", "value": True}

    if fact == "event.success":
        if re.search(r"\b(?:failed|did\s+not\s+work|unsuccessful|is\s+false)\b", comp_low):
            return {"fact": fact, "op": "eq", "value": False}
        return {"fact": fact, "op": "eq", "value": True}

    # 2j. General `eq` (e.g. "is \"GROCERY\"", "sent by RTGS", "elderly customer", "is a transfer", "is 500")
    m_is = re.search(r"\b(?:is|was|'s)\s+(?:an?\s+)?(.*)$", comp, re.IGNORECASE)
    if m_is:
        rhs = m_is.group(1).strip()
        return {"fact": fact, "op": "eq", "value": _parse_typed_scalar(rhs, fact, ctx)}

    # 2k. Direct enum / string / number match without "is" (e.g., "sent by RTGS", "elderly customers")
    return {"fact": fact, "op": "eq", "value": _parse_typed_scalar(comp, fact, ctx)}


# ---------------------------------------------------------------------------
# AST Fact Collection & Public API
# ---------------------------------------------------------------------------

def _collect_facts(cond: Dict[str, Any], out: Set[str]) -> None:
    if "fact" in cond:
        f = cond["fact"]
        if f in GRADED_FACT_KEYWORDS:
            out.add(f)
    elif "all" in cond:
        for c in cond["all"]:
            _collect_facts(c, out)
    elif "any" in cond:
        for c in cond["any"]:
            _collect_facts(c, out)
    elif "not" in cond:
        _collect_facts(cond["not"], out)


def compile_rule(rule_dict: Dict[str, Any]) -> CompiledRule:
    """Compile a single JSON rule object (id, priority, enabled, text) into a CompiledRule."""
    rule_id = rule_dict["id"]
    priority = rule_dict["priority"]
    enabled = rule_dict["enabled"]
    text = rule_dict["text"]

    if not isinstance(text, str) or not text.strip():
        raise CompilationError(f"Rule {rule_id} has empty text")

    ctx = MaskContext()
    masked = ctx.mask_strings(text)
    masked = ctx.mask_explanatory_parens(masked)

    cond_text, decision, reason, freeze, stop = _split_outcome_and_condition(masked)
    cond_text = _protect_value_lists(cond_text, ctx)
    when_ast = _parse_condition(cond_text, ctx)

    facts_read: Set[str] = set()
    _collect_facts(when_ast, facts_read)

    return CompiledRule(
        id=rule_id,
        priority=priority,
        enabled=enabled,
        when=when_ast,
        decision=decision,
        reason=reason,
        freeze=freeze,
        stop=stop,
        facts_read=facts_read,
    )


def compile_ruleset(ruleset_dict: Dict[str, Any]) -> CompiledRuleset:
    """Compile a full ruleset JSON object into a CompiledRuleset sorted by (priority, id)."""
    try:
        version = ruleset_dict["version"]
        default_block = ruleset_dict["default"]
        default_decision = default_block["decision"]
        default_reason = default_block["reason"]
        raw_rules = ruleset_dict["rules"]
    except (KeyError, TypeError) as exc:
        raise CompilationError(f"Malformed ruleset structure: {exc}") from exc

    compiled_rules: List[CompiledRule] = []
    enabled_facts: Set[str] = set()

    for r in raw_rules:
        if not r.get("enabled", True):
            # Disabled rules are skipped completely and their facts are not echoed;
            # still compile or store placeholder so priority order is preserved.
            compiled_rules.append(
                CompiledRule(
                    id=r["id"],
                    priority=r["priority"],
                    enabled=False,
                    when={"any": []},
                    decision="APPROVE",
                    reason="NONE",
                    freeze=False,
                    stop=False,
                    facts_read=set(),
                )
            )
            continue
        try:
            cr = compile_rule(r)
        except CompilationError:
            raise
        except Exception as exc:
            raise CompilationError(f"Unexpected error compiling rule {r.get('id')}: {exc}") from exc
        compiled_rules.append(cr)
        enabled_facts.update(cr.facts_read)

    # Sort by priority ascending, then id ascending code-point order (Python str sort is Unicode code-point order)
    compiled_rules.sort(key=lambda x: (x.priority, x.id))

    return CompiledRuleset(
        version=version,
        default_decision=default_decision,
        default_reason=default_reason,
        rules=compiled_rules,
        enabled_facts=enabled_facts,
    )
