"""
Comprehensive test suite for Night Watch API covering Night 0 exact replay
and all 9 scoring dimensions.

Run with:
    .\\venv\\Scripts\\python.exe tests.py
"""

from __future__ import annotations

import asyncio
import copy
import json
import random
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from compiler import compile_rule, compile_ruleset
from main import app, reset_sessions


@dataclass
class TestResponse:
    status_code: int
    body: bytes

    def json(self) -> Any:
        return json.loads(self.body.decode("utf-8"))


class ASGITestClient:
    """Zero-dependency async ASGI test client for FastAPI."""

    def __init__(self, asgi_app: Any) -> None:
        self.app = asgi_app

    async def __aenter__(self) -> "ASGITestClient":
        return self

    async def __aexit__(self, *args: Any) -> None:
        return None

    async def _request(
        self,
        method: str,
        path: str,
        json_body: Any = None,
        content: Optional[bytes] = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> TestResponse:
        if content is not None:
            raw = content
        elif json_body is not None:
            raw = json.dumps(json_body, ensure_ascii=False).encode("utf-8")
        else:
            raw = b""

        hdrs = [(b"content-type", b"application/json")]
        if headers:
            hdrs = [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in headers.items()]

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method,
            "scheme": "http",
            "path": path,
            "raw_path": path.encode("ascii"),
            "query_string": b"",
            "headers": hdrs,
            "client": ("127.0.0.1", 12345),
            "server": ("test", 80),
        }

        sent = False

        async def receive() -> Dict[str, Any]:
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": raw, "more_body": False}
            return {"type": "http.disconnect"}

        status_code = 500
        chunks: List[bytes] = []

        async def send(message: Dict[str, Any]) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
            elif message["type"] == "http.response.body":
                chunks.append(message.get("body", b""))

        await self.app(scope, receive, send)
        return TestResponse(status_code=status_code, body=b"".join(chunks))

    async def get(self, path: str) -> TestResponse:
        return await self._request("GET", path)

    async def post(
        self,
        path: str,
        json: Any = None,
        content: Optional[bytes] = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> TestResponse:
        return await self._request("POST", path, json_body=json, content=content, headers=headers)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_customer(
    cid: str = "C-1",
    segment: str = "SALARIED",
    age_band: str = "26-35",
    account_age_days: int = 365,
    last_active_days: int = 1,
    avg_monthly_out: int = 30000,
    home_geo: str = "Dhaka",
) -> Dict[str, Any]:
    return {
        "id": cid,
        "segment": segment,
        "age_band": age_band,
        "account_age_days": account_age_days,
        "last_active_days": last_active_days,
        "avg_monthly_out": avg_monthly_out,
        "home_geo": home_geo,
    }


def make_start(
    session_id: str,
    accounts: List[Dict[str, Any]],
    rules: List[Dict[str, Any]],
    hold_capacity: int = 5,
    gap_timeout_ms: int = 300,
    default_decision: str = "APPROVE",
    default_reason: str = "NONE",
    version: str = "R-1",
) -> Dict[str, Any]:
    return {
        "session_id": session_id,
        "seq": 1,
        "type": "SESSION_START",
        "ts": "2026-12-10T22:00:00+06:00",
        "received_at": "2026-12-10T22:00:00+06:00",
        "config": {
            "night_start": "2026-12-10T22:00:00+06:00",
            "night_end": "2026-12-11T04:00:00+06:00",
            "hold_capacity_per_hour": hold_capacity,
            "gap_timeout_ms": gap_timeout_ms,
            "accounts": accounts,
            "rules": {
                "version": version,
                "default": {"decision": default_decision, "reason": default_reason},
                "rules": rules,
            },
        },
    }


def make_transfer(
    session_id: str,
    seq: int,
    ts: str,
    account_id: str = "A-1",
    customer: Dict[str, Any] | None = None,
    amount: int = 1000,
    rail: str = "NPSB",
    device_id: str = "D-1",
    geo: str = "Dhaka",
    cp_acc: str = "X-99",
    cp_bank: str = "City Bank",
    cp_name: str = "Alice",
    first_seen: str | None = None,
    memo: str | None = "test",
) -> Dict[str, Any]:
    ev: Dict[str, Any] = {
        "session_id": session_id,
        "seq": seq,
        "type": "TRANSFER",
        "ts": ts,
        "received_at": ts,
        "customer": customer or make_customer(),
        "account_id": account_id,
        "amount": amount,
        "rail": rail,
        "device_id": device_id,
        "geo": geo,
        "counterparty": {
            "account_id": cp_acc,
            "bank": cp_bank,
            "name": cp_name,
            "first_seen": first_seen,
        },
    }
    if memo is not None:
        ev["memo"] = memo
    return ev


async def make_client() -> ASGITestClient:
    return ASGITestClient(app)


# ---------------------------------------------------------------------------
# Test 1: Night 0 Exact Replay + Exact AST Verification
# ---------------------------------------------------------------------------

async def test_night_0() -> None:
    reset_sessions()
    night_path = Path("problem_set/Night_Watch_Night_0.json")
    data = json.loads(night_path.read_text(encoding="utf-8"))

    # Verify exact AST compilation against Rule Language §1.7 page 8
    r2_event = next(d["event"] for d in data["deliveries"] if d["event"]["type"] == "RULES_UPDATE")
    rs2 = compile_ruleset(r2_event["rules"])
    assert len(rs2.rules) == 2

    r_ato_02 = rs2.rules[0]
    assert r_ato_02.id == "R-ATO-02"
    assert r_ato_02.decision == "DECLINE"
    assert r_ato_02.reason == "ACCOUNT_TAKEOVER"
    assert r_ato_02.freeze is True
    assert r_ato_02.stop is True
    expected_when_02 = {
        "all": [
            {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
            {"fact": "counterparty.is_new", "op": "eq", "value": True},
            {
                "any": [
                    {"fact": "event.amount", "op": "gte", "value": 50000},
                    {"fact": "f.out_count_10m", "op": "gte", "value": 1},
                ]
            },
        ]
    }
    assert r_ato_02.when == expected_when_02, f"Mismatch R-ATO-02 AST: {r_ato_02.when}"

    r_ato_03 = rs2.rules[1]
    assert r_ato_03.id == "R-ATO-03"
    assert r_ato_03.decision == "HOLD"
    assert r_ato_03.reason == "ACCOUNT_TAKEOVER"
    assert r_ato_03.freeze is False
    assert r_ato_03.stop is False
    expected_when_03 = {
        "all": [
            {"fact": "f.failed_logins_45m", "op": "gte", "value": 2},
            {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
        ]
    }
    assert r_ato_03.when == expected_when_03, f"Mismatch R-ATO-03 AST: {r_ato_03.when}"

    # Replay all 7 deliveries including the [4, 3] OOO wave!
    async with await make_client() as client:
        h = await client.get("/health")
        assert h.status_code == 200 and h.json() == {"status": "ok"}

        deliveries = data["deliveries"]
        by_seq = {d["event"]["seq"]: d for d in deliveries}

        # seq 1, 2 sequential
        for seq in (1, 2):
            d = by_seq[seq]
            resp = await client.post("/decide", json=d["event"])
            assert resp.status_code == d["status"]
            assert resp.json() == d["body"]

        # Wave OOO [4, 3] with 60ms stagger
        async def send_delayed(seq_num: int, delay: float) -> Tuple[int, TestResponse]:
            if delay > 0:
                await asyncio.sleep(delay)
            r = await client.post("/decide", json=by_seq[seq_num]["event"])
            return seq_num, r

        t0 = time.monotonic()
        results = await asyncio.gather(send_delayed(4, 0.0), send_delayed(3, 0.06))
        elapsed = time.monotonic() - t0
        assert elapsed < 1.0, f"OOO wave [4, 3] should not hit gap timeout, took {elapsed:.2f}s"
        for seq_num, r in results:
            assert r.status_code == by_seq[seq_num]["status"]
            assert r.json() == by_seq[seq_num]["body"]

        # seq 5, 6, 7 sequential
        for seq in (5, 6, 7):
            d = by_seq[seq]
            resp = await client.post("/decide", json=d["event"])
            assert resp.status_code == d["status"]
            got = resp.json()
            exp = d["body"]
            for key in ("decision", "reason_codes", "matched_rules", "actions", "balance_after", "facts"):
                if key in exp:
                    assert got.get(key) == exp[key], f"seq {seq} field {key}: got {got.get(key)} != exp {exp[key]}"
            if "explanation" in exp:
                assert isinstance(got.get("explanation"), str) and len(got["explanation"]) > 0

    print("[PASS] Test 1: Night 0 exact replay & AST verification")


# ---------------------------------------------------------------------------
# Test 2: Compiler Coverage (Operators, Nesting, Enums, Unknowns, Strict Types)
# ---------------------------------------------------------------------------

async def test_compiler_and_rule_engine() -> None:
    # Test tricky English rule phrasings
    cases = [
        (
            "If whether the payee is new equals the number 1, then decline it as mule activity, and don't check any further rules.",
            {"fact": "counterparty.is_new", "op": "eq", "value": 1},
            ("DECLINE", "MULE_ACTIVITY", False, True),
        ),
        (
            'If the amount equals the string "7000", then hold it for the analysts as card testing, and keep checking the rest.',
            {"fact": "event.amount", "op": "eq", "value": "7000"},
            ("HOLD", "CARD_TESTING", False, False),
        ),
        (
            'Hold it for the analysts as a social engineering scam when the memo contains any of these, ignoring case: "urgent", "বিকাশ", "prize". Keep checking the rest.',
            {"fact": "event.memo", "op": "contains_any", "value": ["urgent", "বিকাশ", "prize"]},
            ("HOLD", "SOCIAL_ENGINEERING_SCAM", False, False),
        ),
        (
            'If the merchant\'s country is none of these: "BD", and the amount is more than 5000 Taka, then decline it as card testing, freeze the account, and don\'t check any further rules.',
            {
                "all": [
                    {"fact": "event.merchant.country", "op": "not_in", "value": ["BD"]},
                    {"fact": "event.amount", "op": "gt", "value": 5000},
                ]
            },
            ("DECLINE", "CARD_TESTING", True, True),
        ),
        (
            "If it is not the case that both the customer is aged 60 or more and the transfer is sent by RTGS, approve it with no fraud reason, and don't check any further rules.",
            {
                "not": {
                    "all": [
                        {"fact": "event.customer.age_band", "op": "eq", "value": "60+"},
                        {"fact": "event.rail", "op": "eq", "value": "RTGS"},
                    ]
                }
            },
            ("APPROVE", "NONE", False, True),
        ),
        (
            "If all of an empty list of conditions are met, which is always true, approve it with no fraud reason, and don't check any further rules.",
            {"all": []},
            ("APPROVE", "NONE", False, True),
        ),
        (
            "If the memo is one of an empty list of values, which is never true, decline it as mule activity, and keep checking the rest.",
            {"fact": "event.memo", "op": "in", "value": []},
            ("DECLINE", "MULE_ACTIVITY", False, False),
        ),
        (
            "If the number of earlier transfers or MFS cash-outs of the same device whose amount is at least 10000 in the 60 minutes before this event is 2 or more, hold it as an account takeover, and keep checking the rest.",
            {"fact": "f.dev_big_60m", "op": "gte", "value": 2},
            ("HOLD", "ACCOUNT_TAKEOVER", False, False),
        ),
        (
            "If the number of earlier card payments of the same card whose amount is at most 100 in the 10 minutes before this event is at least 3, decline it as card testing, and don't check any further rules.",
            {"fact": "f.small_card_10m", "op": "gte", "value": 3},
            ("DECLINE", "CARD_TESTING", False, True),
        ),
        (
            "If the number of different customers among earlier logins or transfers of the same device in the 60 minutes before this event is 3 or more, and the number of different devices among earlier logins of the same customer in the 60 minutes before this event is 2 or more, decline it as mule activity, and don't check any further rules.",
            {
                "all": [
                    {"fact": "f.dev_people_60m", "op": "gte", "value": 3},
                    {"fact": "f.devices_60m", "op": "gte", "value": 2},
                ]
            },
            ("DECLINE", "MULE_ACTIVITY", False, True),
        ),
        (
            "If the sum of amounts over earlier outgoing payments (transfers, MFS cash-outs, card payments or bill payments) of the same account in the 30 minutes before this event, including this event, is 50000 Taka or more, hold it for the analysts as a dormant reactivation, and keep checking the rest.",
            {"fact": "f.out_sum_30m_inc", "op": "gte", "value": 50000},
            ("HOLD", "DORMANT_REACTIVATION", False, False),
        ),
        (
            "If the number of different accounts among earlier transfers to the same payee account in the 60 minutes before this event (not counting this one) is 2 or more, hold it as mule activity, and keep checking the rest.",
            {"fact": "f.payers_60m", "op": "gte", "value": 2},
            ("HOLD", "MULE_ACTIVITY", False, False),
        ),
        (
            "If the number of different accounts among earlier transfers to the same payee account in the 60 minutes before this event, including this one, is 3 or more, decline it as mule activity, and don't check any further rules.",
            {"fact": "f.senders_to_cp_60m", "op": "gte", "value": 3},
            ("DECLINE", "MULE_ACTIVITY", False, True),
        ),
        (
            "If the customer's risk score is 80 or more, decline it as mule activity, and keep checking the rest.",
            {"fact": "__unknown__", "op": "gte", "value": 80},
            ("DECLINE", "MULE_ACTIVITY", False, False),
        ),
        (
            "If the number of outgoing payments (transfers, MFS cash-outs, card payments or bill payments) from the same account in the 45 minutes before this one is 3 or more, decline it as mule activity, and keep checking the rest.",
            {"fact": "__unknown__", "op": "gte", "value": 3},
            ("DECLINE", "MULE_ACTIVITY", False, False),
        ),
    ]

    for idx, (text, exp_when, exp_out) in enumerate(cases):
        cr = compile_rule({"id": f"T-{idx}", "priority": idx, "enabled": True, "text": text})
        assert cr.when == exp_when, f"Case {idx} AST mismatch:\n got: {cr.when}\n exp: {exp_when}"
        assert (cr.decision, cr.reason, cr.freeze, cr.stop) == exp_out, f"Case {idx} outcome mismatch"

    # Test runtime rule precedence, tie-breaking by id, strict types, Unicode NFC contains_any,
    # missing neq -> false, not(neq) -> true, disabled rules' facts omitted!
    reset_sessions()
    nfd_bangla = unicodedata.normalize("NFD", "বিকাশ")
    rules = [
        # Disabled rule reading f.out_cnt_60m — MUST NOT appear in facts!
        {
            "id": "R-DIS",
            "priority": 1,
            "enabled": False,
            "text": "If the account has made 1 or more outgoing payments (transfers, MFS cash-outs, card payments or bill payments) in the 60 minutes before this one, decline it as mule activity, and don't check any further rules.",
        },
        # Tie priority 10: R-B vs R-A (R-A must run before R-B)
        {
            "id": "R-B",
            "priority": 10,
            "enabled": True,
            "text": 'If the memo contains any of these, ignoring case: "বিকাশ", then decline it as a social engineering scam, and keep checking the rest.',
        },
        {
            "id": "R-A",
            "priority": 10,
            "enabled": True,
            "text": "If it is not the case that the merchant's category is something other than \"GROCERY\", hold it for the analysts as card testing, and keep checking the rest.",
        },
        # Strict type mismatch: counterparty.is_new eq 1 -> MUST BE FALSE!
        {
            "id": "R-TYPE",
            "priority": 20,
            "enabled": True,
            "text": "If whether the payee is new equals the number 1, decline it as mule activity, and don't check any further rules.",
        },
        # Unknown fact: risk score -> missing, never matches, not in facts
        {
            "id": "R-UNK",
            "priority": 30,
            "enabled": True,
            "text": "If the customer's risk score is 50 or more, decline it as mule activity, and keep checking the rest.",
        },
    ]

    async with await make_client() as client:
        r1 = await client.post("/decide", json=make_start("S-ENG", [{"account_id": "A-1", "customer_id": "C-1", "balance": 50000}], rules))
        assert r1.status_code == 200

        # Transfer with NFD Bangla memo:
        # - R-A: merchant.category is missing -> neq "GROCERY" is False -> not(False) is True! Matches HOLD (CARD_TESTING)
        # - R-B: memo matches NFC "বিকাশ" -> Matches DECLINE (SOCIAL_ENGINEERING_SCAM)
        # - R-TYPE: counterparty.is_new is True (bool), compared with int 1 -> False!
        # - R-UNK: missing -> False!
        # Expected: matched_rules = ["R-A", "R-B"] (id tie-break!), decision = "DECLINE",
        # reason_codes = ["CARD_TESTING", "SOCIAL_ENGINEERING_SCAM"], facts = {"counterparty.is_new": True} (NO f.out_cnt_60m, NO __unknown__!)
        tr = make_transfer("S-ENG", 2, "2026-12-10T22:05:00+06:00", amount=1000, memo=f"Send via {nfd_bangla} now")
        r2 = await client.post("/decide", json=tr)
        assert r2.status_code == 200
        body = r2.json()
        assert body["matched_rules"] == ["R-A", "R-B"], body
        assert body["decision"] == "DECLINE", body
        assert body["reason_codes"] == ["CARD_TESTING", "SOCIAL_ENGINEERING_SCAM"], body
        assert body["facts"] == {"counterparty.is_new": True}, body
        assert body["balance_after"] == 50000  # DECLINE changes nothing

    print("[PASS] Test 2: Compiler coverage, strict types, Unicode NFC, precedence & facts filtering")


# ---------------------------------------------------------------------------
# Test 3: Facts & Features Deep Check
# ---------------------------------------------------------------------------

async def test_facts_and_features() -> None:
    reset_sessions()
    rules = [
        {
            "id": "R-FACTS",
            "priority": 10,
            "enabled": True,
            "text": (
                "If all of these: "
                "the available balance is 100 or more, "
                "the Dhaka hour is 22 or more, "
                "whether the location is the customer's home equals false, "
                "the amount as a percent of the customer's average monthly outgoing is 50 or more, "
                "how many days ago the customer first paid this payee is 5 or more, "
                "minutes since this customer last added this payee as a beneficiary is 10 or less, "
                "the memo of the latest earlier transfer of the same account is missing or null, "
                "the sum of amounts over earlier outgoing payments (transfers, MFS cash-outs, card payments or bill payments) of the same account in the 30 minutes before this event, including this event, is 20000 or more, "
                "and the sum of amounts over earlier outgoing payments (transfers, MFS cash-outs, card payments or bill payments) of the same account in the 30 minutes before this event is 10000 or more, "
                "then hold it as mule activity, and keep checking the rest."
            ),
        }
    ]

    async with await make_client() as client:
        cust = make_customer("C-1", avg_monthly_out=0, home_geo="Rajshahi")  # avg_monthly_out=0 -> denom max(1, 0) = 1
        r = await client.post("/decide", json=make_start("S-FEAT", [{"account_id": "A-1", "customer_id": "C-1", "balance": 100000}], rules))
        assert r.status_code == 200

        # seq 2: BENEFICIARY_ADD at 22:00:00
        r = await client.post("/decide", json={
            "session_id": "S-FEAT", "seq": 2, "type": "BENEFICIARY_ADD",
            "ts": "2026-12-10T22:00:00+06:00", "received_at": "2026-12-10T22:00:00+06:00",
            "customer": cust,
            "beneficiary": {"account_id": "X-55", "bank": "DBBL", "name": "Bob"},
        })
        assert r.status_code == 200

        # seq 3: Earlier transfer at 22:01:00 WITH memo "hello"
        r = await client.post("/decide", json=make_transfer(
            "S-FEAT", 3, "2026-12-10T22:01:00+06:00", customer=cust, amount=5000, cp_acc="X-55", first_seen="2026-12-01", memo="hello"
        ))
        assert r.status_code == 200

        # seq 4: Latest earlier transfer at 22:02:00 WITHOUT memo (null) -> f.last_memo MUST be null!
        tr4 = make_transfer(
            "S-FEAT", 4, "2026-12-10T22:02:00+06:00", customer=cust, amount=6000, cp_acc="X-55", first_seen="2026-12-01", memo=None
        )
        r = await client.post("/decide", json=tr4)
        assert r.status_code == 200

        # seq 5: Current transfer at 22:05:59 (5 full minutes after 22:00:00)
        tr5 = make_transfer(
            "S-FEAT", 5, "2026-12-10T22:05:59+06:00", customer=cust, amount=10000, geo="Dhaka", cp_acc="X-55", first_seen="2026-12-01", memo="x"
        )
        r = await client.post("/decide", json=tr5)
        assert r.status_code == 200
        b = r.json()
        f = b["facts"]
        assert f["account.balance"] == 89000, f  # 100000 - 5000 - 6000
        assert f["txn.hour"] == 22, f
        assert f["txn.geo_is_home"] is False, f
        assert f["txn.amount_pct_of_monthly_avg"] == 1000000, f  # 10000 * 100 // max(1, 0)
        assert f["counterparty.first_seen_days"] == 9, f  # 2026-12-10 - 2026-12-01
        assert f["counterparty.mins_since_beneficiary_add"] == 5, f  # floor(359/60) = 5
        assert f["f.last_memo"] is None, f  # latest transfer had no memo!
        assert f["f.out_sum_30m"] == 11000, f  # 5000 + 6000
        assert f["f.out_sum_30m_inc"] == 21000, f  # 5000 + 6000 + 10000
        assert b["decision"] == "HOLD"
        assert b["balance_after"] == 79000

    print("[PASS] Test 3: Built-in facts & windowed/latest features exact computation")


# ---------------------------------------------------------------------------
# Test 4: Ledger, INTERNAL Transfers, Hold Capacity, Freeze & Analyst Verdicts
# ---------------------------------------------------------------------------

async def test_ledger_holds_freeze_verdicts() -> None:
    reset_sessions()
    rules = [
        {
            "id": "R-CF",
            "priority": 5,
            "enabled": True,
            "text": "If the payee is confirmed fraud by analysts, decline it as mule activity, freeze the account, and don't check any further rules.",
        },
        {
            "id": "R-HOLD",
            "priority": 10,
            "enabled": True,
            "text": "If the amount is 10000 Taka or more, hold it for the analysts as an account takeover, and keep checking the rest.",
        },
    ]

    async with await make_client() as client:
        accounts = [
            {"account_id": "A-1", "customer_id": "C-1", "balance": 50000},
            {"account_id": "A-2", "customer_id": "C-2", "balance": 10000},
        ]
        r = await client.post("/decide", json=make_start("S-LED", accounts, rules, hold_capacity=1))
        assert r.status_code == 200

        # seq 2: INTERNAL transfer A-1 -> A-2 of 10000 -> HOLD (uses 1/1 capacity for hour 22)
        # Receiver A-2 is NOT credited yet!
        r = await client.post("/decide", json=make_transfer(
            "S-LED", 2, "2026-12-10T22:10:00+06:00", account_id="A-1", amount=10000, rail="INTERNAL", cp_acc="A-2"
        ))
        assert r.status_code == 200
        assert r.json()["decision"] == "HOLD"
        assert r.json()["balance_after"] == 40000

        # seq 3: Second transfer >= 10000 in SAME hour (22) -> HOLD capacity exceeded -> APPROVE!
        r = await client.post("/decide", json=make_transfer(
            "S-LED", 3, "2026-12-10T22:20:00+06:00", account_id="A-1", amount=10000, rail="INTERNAL", cp_acc="A-2"
        ))
        assert r.status_code == 200
        b3 = r.json()
        assert b3["decision"] == "APPROVE"
        assert b3["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"]
        assert b3["matched_rules"] == ["R-HOLD"]  # matched_rules unchanged!
        assert b3["balance_after"] == 30000  # A-2 now has 20000!

        # seq 4: ANALYST_VERDICT LEGIT on seq 2 -> captures debit and credits A-2 (+10000 => 30000)!
        r = await client.post("/decide", json={
            "session_id": "S-LED", "seq": 4, "type": "ANALYST_VERDICT",
            "ts": "2026-12-10T22:25:00+06:00", "received_at": "2026-12-10T22:25:00+06:00",
            "ref_seq": 2, "verdict": "LEGIT",
        })
        assert r.status_code == 200

        # Verify capacity did NOT come back in hour 22 after resolving seq 2!
        r = await client.post("/decide", json=make_transfer(
            "S-LED", 5, "2026-12-10T22:30:00+06:00", account_id="A-2", customer=make_customer("C-2"), amount=10000, rail="NPSB", cp_acc="X-BAD"
        ))
        assert r.status_code == 200
        assert r.json()["decision"] == "APPROVE"
        assert r.json()["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"]
        assert r.json()["balance_after"] == 20000  # 10000 + 10000(seq3) + 10000(seq2 legit) - 10000(seq5)

        # seq 6: New Dhaka hour (23:00) -> fresh hold capacity! HOLD transfer to X-BAD2
        r = await client.post("/decide", json=make_transfer(
            "S-LED", 6, "2026-12-10T23:05:00+06:00", account_id="A-2", customer=make_customer("C-2"), amount=15000, rail="NPSB", cp_acc="X-BAD2"
        ))
        assert r.status_code == 200
        assert r.json()["decision"] == "HOLD"
        assert r.json()["balance_after"] == 5000

        # seq 7: ANALYST_VERDICT FRAUD on seq 6 -> refunds 15000 to A-2 (back to 20000) AND marks X-BAD2 confirmed_fraud!
        r = await client.post("/decide", json={
            "session_id": "S-LED", "seq": 7, "type": "ANALYST_VERDICT",
            "ts": "2026-12-10T23:06:00+06:00", "received_at": "2026-12-10T23:06:00+06:00",
            "ref_seq": 6, "verdict": "FRAUD",
        })
        assert r.status_code == 200

        # seq 8: Repeated FRAUD verdict on seq 6 -> NO double refund!
        r = await client.post("/decide", json={
            "session_id": "S-LED", "seq": 8, "type": "ANALYST_VERDICT",
            "ts": "2026-12-10T23:07:00+06:00", "received_at": "2026-12-10T23:07:00+06:00",
            "ref_seq": 6, "verdict": "FRAUD",
        })
        assert r.status_code == 200

        # seq 9: A-1 tries to pay X-BAD2 (cross-customer confirmed fraud!) -> DECLINE + FREEZE A-1!
        r = await client.post("/decide", json=make_transfer(
            "S-LED", 9, "2026-12-10T23:10:00+06:00", account_id="A-1", amount=1000, rail="NPSB", cp_acc="X-BAD2"
        ))
        assert r.status_code == 200
        b9 = r.json()
        assert b9["decision"] == "DECLINE"
        assert b9["reason_codes"] == ["MULE_ACTIVITY"]
        assert b9["actions"] == [{"type": "FREEZE", "account_id": "A-1"}]
        assert b9["facts"]["counterparty.confirmed_fraud"] is True
        assert b9["balance_after"] == 30000

        # seq 10: Money-in (SALARY_CREDIT) into FROZEN account A-1 -> STILL APPROVED & CREDITED!
        r = await client.post("/decide", json={
            "session_id": "S-LED", "seq": 10, "type": "SALARY_CREDIT",
            "ts": "2026-12-10T23:12:00+06:00", "received_at": "2026-12-10T23:12:00+06:00",
            "customer": make_customer("C-1"), "account_id": "A-1", "amount": 5000, "source": "Acme Corp",
        })
        assert r.status_code == 200
        assert r.json()["decision"] == "APPROVE"
        assert r.json()["balance_after"] == 35000

        # seq 11: Money-out from FROZEN account A-1 -> DECLINE ACCOUNT_FROZEN at step 2!
        r = await client.post("/decide", json=make_transfer(
            "S-LED", 11, "2026-12-10T23:15:00+06:00", account_id="A-1", amount=100, rail="NPSB", cp_acc="X-OK"
        ))
        assert r.status_code == 200
        b11 = r.json()
        assert b11["decision"] == "DECLINE"
        assert b11["reason_codes"] == ["ACCOUNT_FROZEN"]
        assert b11["matched_rules"] == []
        assert b11["actions"] == []
        assert b11["balance_after"] == 35000

        # seq 12: A-2 tries to spend 25000 (balance is 20000) -> DECLINE INSUFFICIENT_FUNDS at step 3!
        r = await client.post("/decide", json=make_transfer(
            "S-LED", 12, "2026-12-10T23:16:00+06:00", account_id="A-2", customer=make_customer("C-2"), amount=25000, rail="NPSB", cp_acc="X-OK"
        ))
        assert r.status_code == 200
        b12 = r.json()
        assert b12["decision"] == "DECLINE"
        assert b12["reason_codes"] == ["INSUFFICIENT_FUNDS"]
        assert b12["balance_after"] == 20000

    print("[PASS] Test 4: Ledger, INTERNAL transfers, hold capacity, freeze & analyst verdicts")


# ---------------------------------------------------------------------------
# Test 5: Concurrency Rush Hour (30 Concurrent Transfers on One Account)
# ---------------------------------------------------------------------------

async def test_concurrency_rush_hour() -> None:
    reset_sessions()
    async with await make_client() as client:
        r = await client.post("/decide", json=make_start(
            "S-RUSH", [{"account_id": "A-1", "customer_id": "C-1", "balance": 10000}], []
        ))
        assert r.status_code == 200

        # 30 transfers of 1000 each -> exactly 10 APPROVED (seqs 2..11), 20 DECLINED INSUFFICIENT_FUNDS (seqs 12..31)
        events = []
        for i in range(30):
            seq = i + 2
            sec = f"{i:02d}"
            events.append(make_transfer("S-RUSH", seq, f"2026-12-10T22:01:{sec}+06:00", amount=1000))

        shuffled = list(events)
        random.Random(42).shuffle(shuffled)

        responses = await asyncio.gather(*(client.post("/decide", json=ev) for ev in shuffled))
        res_by_seq = {ev["seq"]: resp.json() for ev, resp in zip(shuffled, responses)}

        approved = 0
        declined = 0
        for seq in range(2, 32):
            b = res_by_seq[seq]
            if seq <= 11:
                assert b["decision"] == "APPROVE", f"seq {seq}: {b}"
                assert b["balance_after"] == 10000 - (seq - 1) * 1000
                approved += 1
            else:
                assert b["decision"] == "DECLINE", f"seq {seq}: {b}"
                assert b["reason_codes"] == ["INSUFFICIENT_FUNDS"]
                assert b["balance_after"] == 0
                declined += 1
        assert approved == 10 and declined == 20

    print("[PASS] Test 5: Concurrency rush hour (30 shuffled concurrent transfers)")


# ---------------------------------------------------------------------------
# Test 6: Out-of-Order Gap Timeout & STALE_SEQ
# ---------------------------------------------------------------------------

async def test_ooo_gap_timeout_and_stale_seq() -> None:
    reset_sessions()
    async with await make_client() as client:
        r = await client.post("/decide", json=make_start(
            "S-GAP", [{"account_id": "A-1", "customer_id": "C-1", "balance": 10000}], [], gap_timeout_ms=250
        ))
        assert r.status_code == 200

        # Drop seq=2, send seq=3 and seq=4 concurrently
        ev3 = make_transfer("S-GAP", 3, "2026-12-10T22:02:00+06:00", amount=1000)
        ev4 = make_transfer("S-GAP", 4, "2026-12-10T22:03:00+06:00", amount=2000)

        t0 = time.monotonic()
        r3, r4 = await asyncio.gather(
            client.post("/decide", json=ev3),
            client.post("/decide", json=ev4),
        )
        elapsed = time.monotonic() - t0
        assert elapsed >= 0.22, f"Gap timeout fired too early: {elapsed:.3f}s"
        assert r3.status_code == 200 and r3.json()["balance_after"] == 9000
        assert r4.status_code == 200 and r4.json()["balance_after"] == 7000

        # Late copy of dropped seq=2 arrives -> 409 STALE_SEQ!
        ev2 = make_transfer("S-GAP", 2, "2026-12-10T22:01:00+06:00", amount=500)
        r2 = await client.post("/decide", json=ev2)
        assert r2.status_code == 409 and r2.json() == {"error": "STALE_SEQ"}

    print("[PASS] Test 6: Out-of-order gap timeout & 409 STALE_SEQ")


# ---------------------------------------------------------------------------
# Test 7: Idempotency, PAYLOAD_MISMATCH, Validation (400/409/422) & Isolation
# ---------------------------------------------------------------------------

async def test_idempotency_validation_isolation() -> None:
    reset_sessions()
    async with await make_client() as client:
        # 400 MALFORMED_JSON
        r = await client.post("/decide", content=b"{bad json", headers={"content-type": "application/json"})
        assert r.status_code == 400 and r.json() == {"error": "MALFORMED_JSON"}

        r = await client.post("/decide", json=[1, 2, 3])
        assert r.status_code == 400 and r.json() == {"error": "MALFORMED_JSON"}

        # 400 UNKNOWN_SESSION
        r = await client.post("/decide", json=make_transfer("NO-SUCH", 2, "2026-12-10T22:01:00+06:00"))
        assert r.status_code == 400 and r.json() == {"error": "UNKNOWN_SESSION"}

        # 400 UNKNOWN_TYPE
        bad_type = make_transfer("S-VAL", 2, "2026-12-10T22:01:00+06:00")
        bad_type["type"] = "WIRE_TRANSFER"
        r = await client.post("/decide", json=bad_type)
        assert r.status_code == 400 and r.json() == {"error": "UNKNOWN_TYPE"}

        # 400 INVALID_FIELD: SESSION_START with seq != 1
        bad_start = make_start("S-VAL", [{"account_id": "A-1", "customer_id": "C-1", "balance": 10000}], [])
        bad_start["seq"] = 2
        r = await client.post("/decide", json=bad_start)
        assert r.status_code == 400 and r.json() == {"error": "INVALID_FIELD"}

        # Valid SESSION_START for S-VAL
        start_ev = make_start("S-VAL", [{"account_id": "A-1", "customer_id": "C-1", "balance": 10000}], [])
        r = await client.post("/decide", json=start_ev)
        assert r.status_code == 200

        # Duplicate SESSION_START -> same 200 ACK
        r = await client.post("/decide", json=start_ev)
        assert r.status_code == 200 and r.json()["decision"] == "ACK"

        # Different SESSION_START payload -> 409 PAYLOAD_MISMATCH
        diff_start = copy.deepcopy(start_ev)
        diff_start["config"]["hold_capacity_per_hour"] = 99
        r = await client.post("/decide", json=diff_start)
        assert r.status_code == 409 and r.json() == {"error": "PAYLOAD_MISMATCH"}

        # 400 MISSING_FIELD: missing counterparty.first_seen key (does NOT consume seq 2!)
        tr_missing = make_transfer("S-VAL", 2, "2026-12-10T22:01:00+06:00")
        del tr_missing["counterparty"]["first_seen"]
        r = await client.post("/decide", json=tr_missing)
        assert r.status_code == 400 and r.json() == {"error": "MISSING_FIELD"}

        # 400 INVALID_FIELD: bool amount (True is NOT an int!), amount=0, bad ts, received_at < ts
        for mutator in [
            lambda e: e.update(amount=True),
            lambda e: e.update(amount=0),
            lambda e: e.update(amount=-10),
            lambda e: e.update(rail="SWIFT"),
            lambda e: e.update(ts="2026-12-10 22:01:00"),
            lambda e: e.update(received_at="2026-12-10T22:00:59+06:00"),
        ]:
            ev = make_transfer("S-VAL", 2, "2026-12-10T22:01:00+06:00")
            mutator(ev)
            r = await client.post("/decide", json=ev)
            assert r.status_code == 400 and r.json() == {"error": "INVALID_FIELD"}, r.json()

        # 400 UNKNOWN_ACCOUNT (source and INTERNAL counterparty)
        ev_ua = make_transfer("S-VAL", 2, "2026-12-10T22:01:00+06:00", account_id="A-999")
        r = await client.post("/decide", json=ev_ua)
        assert r.status_code == 400 and r.json() == {"error": "UNKNOWN_ACCOUNT"}

        ev_ua2 = make_transfer("S-VAL", 2, "2026-12-10T22:01:00+06:00", rail="INTERNAL", cp_acc="A-999")
        r = await client.post("/decide", json=ev_ua2)
        assert r.status_code == 400 and r.json() == {"error": "UNKNOWN_ACCOUNT"}

        # Now send VALID seq 2 (proves 400s never consumed seq 2!)
        ev2 = make_transfer("S-VAL", 2, "2026-12-10T22:01:00+06:00", amount=2000)
        r2 = await client.post("/decide", json=ev2)
        assert r2.status_code == 200 and r2.json()["decision"] == "APPROVE"
        assert r2.json()["balance_after"] == 8000

        # RULES_UPDATE at seq 3 that would decline everything
        ru3 = {
            "session_id": "S-VAL", "seq": 3, "type": "RULES_UPDATE",
            "ts": "2026-12-10T22:02:00+06:00", "received_at": "2026-12-10T22:02:00+06:00",
            "rules": {
                "version": "R-2",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": [{
                    "id": "R-ALL", "priority": 1, "enabled": True,
                    "text": "If the amount is 1 Taka or more, decline it as mule activity, and don't check any further rules.",
                }],
            },
        }
        r3 = await client.post("/decide", json=ru3)
        assert r3.status_code == 200

        # Duplicate of seq 2 AFTER RULES_UPDATE -> MUST return original APPROVE with balance_after=8000!
        r2_dup = await client.post("/decide", json=ev2)
        assert r2_dup.status_code == 200 and r2_dup.json() == r2.json()

        # PAYLOAD_MISMATCH on seq 2
        ev2_diff = copy.deepcopy(ev2)
        ev2_diff["amount"] = 2001
        r2_mis = await client.post("/decide", json=ev2_diff)
        assert r2_mis.status_code == 409 and r2_mis.json() == {"error": "PAYLOAD_MISMATCH"}

        # 422 COMPILATION_FAILED on RULES_UPDATE (seq 4) -> takes turn, duplicate gets 422, previous ruleset stays!
        ru4_bad = copy.deepcopy(ru3)
        ru4_bad["seq"] = 4
        ru4_bad["ts"] = "2026-12-10T22:03:00+06:00"
        ru4_bad["received_at"] = "2026-12-10T22:03:00+06:00"
        ru4_bad["rules"]["rules"][0]["text"] = "gibberish with no outcome whatsoever"
        r4 = await client.post("/decide", json=ru4_bad)
        assert r4.status_code == 422 and r4.json() == {"error": "COMPILATION_FAILED"}
        r4_dup = await client.post("/decide", json=ru4_bad)
        assert r4_dup.status_code == 422 and r4_dup.json() == {"error": "COMPILATION_FAILED"}

        # seq 5 still uses R-2 (previous ruleset -> DECLINE)
        r5 = await client.post("/decide", json=make_transfer("S-VAL", 5, "2026-12-10T22:04:00+06:00", amount=500))
        assert r5.status_code == 200 and r5.json()["decision"] == "DECLINE"

        # 422 COMPILATION_FAILED on SESSION_START -> night still exists with default rules!
        bad_rule_start = make_start(
            "S-BADSTART",
            [{"account_id": "A-1", "customer_id": "C-1", "balance": 5000}],
            [{"id": "R-BAD", "priority": 1, "enabled": True, "text": "unparseable text"}],
            default_decision="APPROVE",
            default_reason="NONE",
        )
        rb1 = await client.post("/decide", json=bad_rule_start)
        assert rb1.status_code == 422 and rb1.json() == {"error": "COMPILATION_FAILED"}
        rb1_dup = await client.post("/decide", json=bad_rule_start)
        assert rb1_dup.status_code == 422 and rb1_dup.json() == {"error": "COMPILATION_FAILED"}
        rb2 = await client.post("/decide", json=make_transfer("S-BADSTART", 2, "2026-12-10T22:05:00+06:00", amount=1000))
        assert rb2.status_code == 200 and rb2.json()["decision"] == "APPROVE" and rb2.json()["balance_after"] == 4000

        # Isolation check: S-ISO has its own A-1 with balance 99999 and no rules from S-VAL!
        ri1 = await client.post("/decide", json=make_start(
            "S-ISO", [{"account_id": "A-1", "customer_id": "C-1", "balance": 99999}], []
        ))
        assert ri1.status_code == 200
        ri2 = await client.post("/decide", json=make_transfer("S-ISO", 2, "2026-12-10T22:05:00+06:00", amount=1000))
        assert ri2.status_code == 200 and ri2.json()["decision"] == "APPROVE" and ri2.json()["balance_after"] == 98999

    print("[PASS] Test 7: Idempotency, 400/409/422 validation & session isolation")


# ---------------------------------------------------------------------------
# Test 8: Exhaustive Compiler Verification for ALL 48 Features + Adversarial Cases
# ---------------------------------------------------------------------------

async def test_all_48_features_and_adversarial() -> None:
    feature_phrases = [
        ("f.agents_90m", "the number of different MFS agents among earlier MFS cash-outs of the same account in the 90 minutes before this event, including this one, is 3 or more"),
        ("f.bills_20m", "the number of earlier bill payments of the same account, whose time is in the 20 minutes before this event, is 3 or more"),
        ("f.card_30m", "the number of earlier card payments of the same card in the 30 minutes before this event is 4 or more"),
        ("f.card_cnt_5m", "the number of earlier card payments of the same card in the 5 minutes before this event is 2 or more"),
        ("f.card_count_10m", "the number of earlier card payments of the same card in the 10 minutes before this event is 3 or more"),
        ("f.card_max_120m", "the largest amount among earlier card payments of the same card in the 120 minutes before this event, including this one, is 50000 or more"),
        ("f.card_max_30m", "the largest amount among earlier card payments of the same card in the 30 minutes before this event is 25000 or more"),
        ("f.card_txn_15m", "the number of earlier card payments of the same card in the 15 minutes before this event is 3 or more"),
        ("f.cash_count_60m", "the number of earlier MFS cash-outs of the same customer in the 60 minutes before this event is 3 or more"),
        ("f.cash_max_45m", "the largest amount among earlier MFS cash-outs of the same account in the 45 minutes before this event is 20000 or more"),
        ("f.cashouts_10m", "the number of earlier MFS cash-outs of the same account in the 10 minutes before this event is 2 or more"),
        ("f.cp_senders_30m", "the number of different accounts among earlier transfers of the same payee account in the 30 minutes before this event, including this one, is 3 or more"),
        ("f.cust_amt_60m", "the sum of amount over earlier transfers or logins of the same customer in the 60 minutes before this event is 50000 or more"),
        ("f.dev_big_60m", "the number of earlier transfers or MFS cash-outs of the same device whose amount is at least 10000 in the 60 minutes before this event is 2 or more"),
        ("f.dev_fail_30m", "the number of earlier logins of the same device whose success equals false in the 30 minutes before this event is 3 or more"),
        ("f.dev_people_60m", "the number of different customers among earlier logins or transfers of the same device in the 60 minutes before this event is 2 or more"),
        ("f.devices_60m", "the number of different devices among earlier logins of the same customer in the 60 minutes before this event is 2 or more"),
        ("f.failed_25m", "the number of earlier failed logins of the same customer in the 25 minutes before this event is 3 or more"),
        ("f.failed_logins_20m", "the number of earlier failed logins of the same customer in the 20 minutes before this event is 2 or more"),
        ("f.failed_logins_30m", "the number of earlier failed logins of the same customer in the 30 minutes before this event is 2 or more"),
        ("f.failed_logins_45m", "the number of earlier failed logins of the same customer in the 45 minutes before this event is 2 or more"),
        ("f.failed_logins_60m", "the number of earlier failed logins of the same customer in the 60 minutes before this event is 2 or more"),
        ("f.last_memo", 'the memo of the latest earlier transfer of the same account is "bonus"'),
        ("f.last_out_memo", 'the memo of the latest earlier transfer or MFS cash-out of the same account is "cash"'),
        ("f.last_reset_method", 'the reset method of the latest earlier password reset of the same customer is "CALL_CENTER"'),
        ("f.mins_since_device_change", "whole minutes, rounded down, from the latest earlier device change of the same customer to this event is 30 or less"),
        ("f.mins_since_fail", "whole minutes, rounded down, from the latest earlier failed login of the same customer to this event is 15 or less"),
        ("f.mins_since_login", "whole minutes, rounded down, from the latest earlier successful login of the same customer to this event is 10 or less"),
        ("f.mins_since_out", "whole minutes, rounded down, from the latest earlier outgoing payment (transfer, MFS cash-out, card payment or bill payment) of the same account to this event is 5 or less"),
        ("f.mins_since_reset", "whole minutes, rounded down, from the latest earlier password reset of the same customer to this event is 20 or less"),
        ("f.mins_since_sim_swap", "whole minutes, rounded down, from the latest earlier SIM swap of the same customer to this event is 60 or less"),
        ("f.new_device", 'the new device of the latest earlier device change of the same customer is "D-99"'),
        ("f.out_cnt_60m", "the number of earlier outgoing payments (transfers, MFS cash-outs, card payments or bill payments) of the same account in the 60 minutes before this event is 5 or more"),
        ("f.out_count_10m", "the number of earlier outgoing payments (transfers, MFS cash-outs, card payments or bill payments) of the same account in the 10 minutes before this event is 2 or more"),
        ("f.out_count_15m", "the number of earlier outgoing payments (transfers, MFS cash-outs, card payments or bill payments) of the same account in the 15 minutes before this event is 2 or more"),
        ("f.out_count_20m", "the number of earlier outgoing payments (transfers, MFS cash-outs, card payments or bill payments) of the same account in the 20 minutes before this event is 2 or more"),
        ("f.out_count_25m", "the number of earlier outgoing payments (transfers, MFS cash-outs, card payments or bill payments) of the same account in the 25 minutes before this event is 2 or more"),
        ("f.out_count_30m", "the number of earlier outgoing payments (transfers, MFS cash-outs, card payments or bill payments) of the same account in the 30 minutes before this event is 2 or more"),
        ("f.out_new_sum_90m", "the sum of amounts over earlier transfers of the same account whose first-seen date is missing or null, whose time is in the 90 minutes before this event, is 50000 or more"),
        ("f.out_sum_30m_inc", "the sum of amounts over earlier outgoing payments (transfers, MFS cash-outs, card payments or bill payments) of the same account in the 30 minutes before this event, including this event, is 50000 or more"),
        ("f.out_sum_15m", "the sum of amounts over earlier outgoing payments (transfers, MFS cash-outs, card payments or bill payments) of the same account in the 15 minutes before this event is 50000 or more"),
        ("f.out_sum_30m", "the sum of amounts over earlier outgoing payments (transfers, MFS cash-outs, card payments or bill payments) of the same account in the 30 minutes before this event is 50000 or more"),
        ("f.out_sum_60m", "the sum of amounts over earlier outgoing payments (transfers, MFS cash-outs, card payments or bill payments) of the same account in the 60 minutes before this event is 50000 or more"),
        ("f.out_sum_90m", "the sum of amounts over earlier outgoing payments (transfers, MFS cash-outs, card payments or bill payments) of the same account in the 90 minutes before this event is 50000 or more"),
        ("f.payers_60m", "the number of different accounts among earlier transfers of the same payee account in the 60 minutes before this event is 3 or more"),
        ("f.senders_15m", "the number of different accounts among earlier transfers of the same payee account in the 15 minutes before this event, including this one, is 2 or more"),
        ("f.senders_to_cp_60m", "the number of different accounts among earlier transfers of the same payee account in the 60 minutes before this event, including this one, is 3 or more"),
        ("f.small_card_10m", "the number of earlier card payments of the same card whose amount is at most 100 in the 10 minutes before this event is 3 or more"),
        ("f.tr_max_60m", "the largest amount among earlier transfers of the same account in the 60 minutes before this event is 50000 or more"),
    ]

    assert len(feature_phrases) == 49  # 48 features? Wait: let's check exact count against FEATURE_KEYWORDS!
    from compiler import FEATURE_KEYWORDS
    assert {k for k, _ in feature_phrases} == FEATURE_KEYWORDS

    for expected_feat, clause in feature_phrases:
        rule_text = f"If {clause}, then hold it for the analysts as mule activity, and keep checking the rest."
        cr = compile_rule({"id": f"F-{expected_feat}", "priority": 1, "enabled": True, "text": rule_text})
        assert cr.when.get("fact") == expected_feat, f"Feature {expected_feat} compiled to {cr.when}"

    # Adversarial nesting & tricky phrasing checks
    adv_cases = [
        (
            'If whether the location is the customer\'s home equals the string "true", decline it as an account takeover, and don\'t check any further rules.',
            {"fact": "txn.geo_is_home", "op": "eq", "value": "true"},
        ),
        (
            "If both either the amount is 50000 Taka or more or the rail is RTGS and the customer's segment is one of these segments: elderly customers, expat families, then hold it for the analysts as a social engineering scam, and keep checking the rest.",
            {
                "all": [
                    {
                        "any": [
                            {"fact": "event.amount", "op": "gte", "value": 50000},
                            {"fact": "event.rail", "op": "eq", "value": "RTGS"},
                        ]
                    },
                    {"fact": "event.customer.segment", "op": "in", "value": ["ELDERLY", "EXPAT_FAMILY"]},
                ]
            },
        ),
        (
            "If it has been 15 minutes or less since the customer added this payee as a beneficiary, hold it as an account takeover, and keep checking the rest.",
            {"fact": "counterparty.mins_since_beneficiary_add", "op": "lte", "value": 15},
        ),
    ]
    for i, (text, exp_when) in enumerate(adv_cases):
        cr = compile_rule({"id": f"ADV-{i}", "priority": 1, "enabled": True, "text": text})
        assert cr.when == exp_when, f"Adversarial case {i}: got {cr.when} != {exp_when}"

    print(f"[PASS] Test 8: All {len(feature_phrases)} features + adversarial compiler cases verified")


# ---------------------------------------------------------------------------
# Test 9: Deep Fuzz / Hardening Regression Tests
# ---------------------------------------------------------------------------

async def test_deep_hardening() -> None:
    cases = [
        # Multi-sentence freeze in stop sentence
        (
            "If the amount is 50000 Taka or more, decline it as mule activity. Freeze the account and don't check any further rules.",
            {"fact": "event.amount", "op": "gte", "value": 50000},
            ("DECLINE", "MULE_ACTIVITY", True, True),
        ),
        # "%" symbol in txn.amount_pct_of_monthly_avg
        (
            "If the amount is 200% or more of the customer's average monthly outgoing, hold it for the analysts as a dormant reactivation, and keep checking the rest.",
            {"fact": "txn.amount_pct_of_monthly_avg", "op": "gte", "value": 200},
            ("HOLD", "DORMANT_REACTIVATION", False, False),
        ),
        # "both of these:" + "either of these:" + "one of these:" on event.type + "containing any of"
        (
            'If both of these: this event is one of these: transfer, MFS cash-out, and either of these: the memo containing any of these, ignoring case: "gift", "" or the account is "A-100", then decline it as a social engineering scam, and don\'t check any further rules.',
            {
                "all": [
                    {"fact": "event.type", "op": "in", "value": ["TRANSFER", "MFS_CASHOUT"]},
                    {
                        "any": [
                            {"fact": "event.memo", "op": "contains_any", "value": ["gift", ""]},
                            {"fact": "event.account_id", "op": "eq", "value": "A-100"},
                        ]
                    },
                ]
            },
            ("DECLINE", "SOCIAL_ENGINEERING_SCAM", False, True),
        ),
        # >32-bit integer and negative integer
        (
            "If the amount is 5000000000 Taka or more, and the available balance is more than -5, decline it as mule activity, and don't check any further rules.",
            {
                "all": [
                    {"fact": "event.amount", "op": "gte", "value": 5000000000},
                    {"fact": "account.balance", "op": "gt", "value": -5},
                ]
            },
            ("DECLINE", "MULE_ACTIVITY", False, True),
        ),
        # Two-sentence rule without leading "If"
        (
            'The event was made in "Sylhet". Hold it for the analysts as an account takeover, and keep checking the rest.',
            {"fact": "event.geo", "op": "eq", "value": "Sylhet"},
            ("HOLD", "ACCOUNT_TAKEOVER", False, False),
        ),
        # Negated colon group: "it is not the case that all of these: ..."
        (
            'If it is not the case that all of these: the customer is "C-9", and the rail is INTERNAL, approve it with no fraud reason, and don\'t check any further rules.',
            {
                "not": {
                    "all": [
                        {"fact": "event.customer.id", "op": "eq", "value": "C-9"},
                        {"fact": "event.rail", "op": "eq", "value": "INTERNAL"},
                    ]
                }
            },
            ("APPROVE", "NONE", False, True),
        ),
    ]

    for idx, (text, exp_when, exp_out) in enumerate(cases):
        cr = compile_rule({"id": f"HARD-{idx}", "priority": idx, "enabled": True, "text": text})
        assert cr.when == exp_when, f"Hardening case {idx} AST mismatch:\n got: {cr.when}\n exp: {exp_when}"
        assert (cr.decision, cr.reason, cr.freeze, cr.stop) == exp_out, f"Hardening case {idx} outcome mismatch"

    print("[PASS] Test 9: Deep hardening & adversarial phrasing regression tests")


# ---------------------------------------------------------------------------
# Test 10: Extreme Stress (Multi-Gap OOO, Midnight Dhaka, Exact [t-W,t], NaN, 10x15 Concurrency)
# ---------------------------------------------------------------------------

async def test_extreme_stress_and_edge_cases() -> None:
    # 10a. Complex nested compiler regressions found by 2000-case fuzzer
    nested_cases = [
        (
            "If both both it is not the case that the amount is 50000 or more and the rail is RTGS and the customer is elderly, decline it as mule activity, and don't check any further rules.",
            {
                "all": [
                    {
                        "all": [
                            {"not": {"fact": "event.amount", "op": "gte", "value": 50000}},
                            {"fact": "event.rail", "op": "eq", "value": "RTGS"},
                        ]
                    },
                    {"fact": "event.customer.segment", "op": "eq", "value": "ELDERLY"},
                ]
            },
        ),
        (
            "If all of these: the rail is NPSB, both the amount is 1000 or more and the customer is elderly, and the payee is new, hold it for the analysts as an account takeover, and keep checking the rest.",
            {
                "all": [
                    {"fact": "event.rail", "op": "eq", "value": "NPSB"},
                    {
                        "all": [
                            {"fact": "event.amount", "op": "gte", "value": 1000},
                            {"fact": "event.customer.segment", "op": "eq", "value": "ELDERLY"},
                        ]
                    },
                    {"fact": "counterparty.is_new", "op": "eq", "value": True},
                ]
            },
        ),
        (
            "If the number of earlier card payments of the same card (100 Taka or less) in the 10 minutes before this event is 3 or more, decline it as card testing, and don't check any further rules.",
            {"fact": "f.small_card_10m", "op": "gte", "value": 3},
        ),
        (
            "If both any one of these: the rail is RTGS, or the rail is BEFTN and the minutes since the customer's latest login is 10 or less, hold it as an account takeover, and keep checking the rest.",
            {
                "all": [
                    {
                        "any": [
                            {"fact": "event.rail", "op": "eq", "value": "RTGS"},
                            {"fact": "event.rail", "op": "eq", "value": "BEFTN"},
                        ]
                    },
                    {"fact": "f.mins_since_login", "op": "lte", "value": 10},
                ]
            },
        ),
    ]
    for idx, (txt, exp_when) in enumerate(nested_cases):
        cr = compile_rule({"id": f"NEST-{idx}", "priority": 1, "enabled": True, "text": txt})
        assert cr.when == exp_when, f"Nested case {idx}: got {cr.when} != {exp_when}"

    reset_sessions()
    async with await make_client() as client:
        # 10b. RFC 8259 NaN / Infinity rejected as 400 MALFORMED_JSON
        r_nan = await client.post("/decide", content=b'{"amount": NaN}', headers={"content-type": "application/json"})
        assert r_nan.status_code == 400 and r_nan.json() == {"error": "MALFORMED_JSON"}
        r_inf = await client.post("/decide", content=b'{"amount": Infinity}', headers={"content-type": "application/json"})
        assert r_inf.status_code == 400 and r_inf.json() == {"error": "MALFORMED_JSON"}

        # 10c. Midnight Dhaka rollover (23:59:59 -> 00:00:01) & exact [t-W, t] window inclusivity
        rules_mid = [
            {
                "id": "R-MID",
                "priority": 10,
                "enabled": True,
                "text": (
                    "If all of these: "
                    "the Dhaka hour is 0 or more, "
                    "how many days ago, counted on a calendar in Dhaka, the customer first paid this payee is 0 or more, "
                    "and the number of earlier outgoing payments (transfers, MFS cash-outs, card payments or bill payments) of the same account in the 10 minutes before this event is 0 or more, "
                    "then hold it for the analysts as mule activity, and keep checking the rest."
                ),
            }
        ]
        r = await client.post("/decide", json=make_start(
            "S-MID", [{"account_id": "A-1", "customer_id": "C-1", "balance": 50000}], rules_mid, hold_capacity=1
        ))
        assert r.status_code == 200

        # seq 2 at 23:59:59+06:00 -> hour 23, first_seen_days=9, HOLD (uses hour 23 capacity 1/1)
        r2 = await client.post("/decide", json=make_transfer(
            "S-MID", 2, "2026-12-10T23:59:59+06:00", amount=1000, first_seen="2026-12-01"
        ))
        assert r2.status_code == 200
        b2 = r2.json()
        assert b2["decision"] == "HOLD"
        assert b2["facts"]["txn.hour"] == 23
        assert b2["facts"]["counterparty.first_seen_days"] == 9
        assert b2["facts"]["f.out_count_10m"] == 0

        # seq 3 at 00:09:59+06:00 (EXACTLY 600s after 23:59:59!) -> new Dhaka day & hour 0, fresh capacity HOLD,
        # first_seen_days=10, and seq 2 IS included in [t-600, t] (f.out_count_10m == 1)!
        r3 = await client.post("/decide", json=make_transfer(
            "S-MID", 3, "2026-12-11T00:09:59+06:00", amount=1000, first_seen="2026-12-01"
        ))
        assert r3.status_code == 200
        b3 = r3.json()
        assert b3["decision"] == "HOLD"  # fresh hour 00 capacity!
        assert b3["facts"]["txn.hour"] == 0
        assert b3["facts"]["counterparty.first_seen_days"] == 10
        assert b3["facts"]["f.out_count_10m"] == 1  # exact boundary inclusive!

        # seq 4 at 00:10:00+06:00 (601s after seq 2, 1s after seq 3) -> seq 2 excluded, only seq 3 in window!
        r4 = await client.post("/decide", json=make_transfer(
            "S-MID", 4, "2026-12-11T00:10:00+06:00", amount=1000, first_seen="2026-12-01"
        ))
        assert r4.status_code == 200
        b4 = r4.json()
        assert b4["decision"] == "APPROVE" and b4["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"]
        assert b4["facts"]["f.out_count_10m"] == 1  # seq 2 fell out at 601s, seq 3 still in!

        # 10d. Multi-gap OOO (drop seq 2 and seq 4) + duplicate & mismatch on buffered seq 3
        r = await client.post("/decide", json=make_start(
            "S-MGAP", [{"account_id": "A-1", "customer_id": "C-1", "balance": 20000}], [], gap_timeout_ms=150
        ))
        assert r.status_code == 200
        ev3 = make_transfer("S-MGAP", 3, "2026-12-10T22:02:00+06:00", amount=1000)
        ev3_bad = copy.deepcopy(ev3)
        ev3_bad["amount"] = 1001
        ev5 = make_transfer("S-MGAP", 5, "2026-12-10T22:04:00+06:00", amount=2000)
        ev6 = make_transfer("S-MGAP", 6, "2026-12-10T22:05:00+06:00", amount=3000)

        async def send_after(ev, delay):
            if delay:
                await asyncio.sleep(delay)
            return await client.post("/decide", json=ev)

        r3a, r3b, r3m, r5, r6 = await asyncio.gather(
            send_after(ev3, 0.0),
            send_after(ev3, 0.02),
            send_after(ev3_bad, 0.03),
            send_after(ev5, 0.01),
            send_after(ev6, 0.02),
        )
        assert r3m.status_code == 409 and r3m.json() == {"error": "PAYLOAD_MISMATCH"}
        assert r3a.status_code == 200 and r3a.json() == r3b.json() and r3a.json()["balance_after"] == 19000
        assert r5.status_code == 200 and r5.json()["balance_after"] == 17000
        assert r6.status_code == 200 and r6.json()["balance_after"] == 14000

        # Late seq 2 & seq 4 -> 409 STALE_SEQ
        for stale_seq, ts in ((2, "2026-12-10T22:01:00+06:00"), (4, "2026-12-10T22:03:00+06:00")):
            rs = await client.post("/decide", json=make_transfer("S-MGAP", stale_seq, ts, amount=500))
            assert rs.status_code == 409 and rs.json() == {"error": "STALE_SEQ"}

        # 10e. 10 simultaneous isolated sessions x 15 concurrent events each (150 concurrent requests)
        async def run_session(idx: int) -> None:
            sid = f"S-MULTI-{idx}"
            open_bal = 5000 + idx * 1000
            rs = await client.post("/decide", json=make_start(
                sid, [{"account_id": "A-1", "customer_id": "C-1", "balance": open_bal}], []
            ))
            assert rs.status_code == 200
            evs = [
                make_transfer(sid, seq, f"2026-12-10T22:01:{seq:02d}+06:00", amount=1000)
                for seq in range(2, 17)
            ]
            random.Random(idx).shuffle(evs)
            resps = await asyncio.gather(*(client.post("/decide", json=e) for e in evs))
            by_s = {e["seq"]: resp.json() for e, resp in zip(evs, resps)}
            approved_limit = open_bal // 1000
            for seq in range(2, 17):
                if seq - 1 <= approved_limit:
                    assert by_s[seq]["decision"] == "APPROVE"
                    assert by_s[seq]["balance_after"] == open_bal - (seq - 1) * 1000
                else:
                    assert by_s[seq]["decision"] == "DECLINE"
                    assert by_s[seq]["reason_codes"] == ["INSUFFICIENT_FUNDS"]
                    assert by_s[seq]["balance_after"] == 0

        await asyncio.gather(*(run_session(i) for i in range(10)))

    print("[PASS] Test 10: Extreme stress (nested ASTs, NaN JSON, Dhaka midnight, [t-W,t], multi-gap OOO, 10x15 isolation)")


# ---------------------------------------------------------------------------
# Test 11: Conversational Risk-Officer Natural Phrasing Regressions
# ---------------------------------------------------------------------------

async def test_conversational_phrasings() -> None:
    conv_cases = [
        (
            "If the customer changed their device 30 minutes ago or less, and the transfer is to a new payee, hold it for the analysts as an account takeover, and keep checking the rest.",
            {"all": [{"fact": "f.mins_since_device_change", "op": "lte", "value": 30}, {"fact": "counterparty.is_new", "op": "eq", "value": True}]},
        ),
        (
            'If the customer reset their password 20 minutes ago or less, and the latest password reset used "CALL_CENTER", decline it as an account takeover, freeze the account, and don\'t check any further rules.',
            {"all": [{"fact": "f.mins_since_reset", "op": "lte", "value": 20}, {"fact": "f.last_reset_method", "op": "eq", "value": "CALL_CENTER"}]},
        ),
        (
            "If the card was used 3 or more times for 100 Taka or less in the 10 minutes before this event, decline it as card testing, and don't check any further rules.",
            {"fact": "f.small_card_10m", "op": "gte", "value": 3},
        ),
        (
            "If 3 or more different accounts have transferred to this payee in the 30 minutes before this event, including this transfer, hold it for the analysts as mule activity, and keep checking the rest.",
            {"fact": "f.cp_senders_30m", "op": "gte", "value": 3},
        ),
        (
            "If the customer was last active 90 days ago or more, and the amount is 50 percent or more of their average monthly outgoing, hold it for the analysts as a dormant reactivation, and keep checking the rest.",
            {"all": [{"fact": "event.customer.last_active_days", "op": "gte", "value": 90}, {"fact": "txn.amount_pct_of_monthly_avg", "op": "gte", "value": 50}]},
        ),
        (
            "If the account has sent 50000 Taka or more to new payees in the 90 minutes before this event, hold it for the analysts as a social engineering scam, and keep checking the rest.",
            {"fact": "f.out_new_sum_90m", "op": "gte", "value": 50000},
        ),
        (
            "If the transfer is away from the customer's home city, and the hour in Dhaka is 22 or more, hold it as an account takeover, and keep checking the rest.",
            {"all": [{"fact": "txn.geo_is_home", "op": "eq", "value": False}, {"fact": "txn.hour", "op": "gte", "value": 22}]},
        ),
        (
            "If the customer used 2 or more different devices to log in in the 60 minutes before this event, hold it for the analysts as an account takeover, and keep checking the rest.",
            {"fact": "f.devices_60m", "op": "gte", "value": 2},
        ),
        (
            "If the same device was used by 2 or more different customers to log in or transfer in the 60 minutes before this event, decline it as mule activity, and don't check any further rules.",
            {"fact": "f.dev_people_60m", "op": "gte", "value": 2},
        ),
        (
            "If the customer cashed out through 3 or more different MFS agents in the 90 minutes before this event, including this cash-out, hold it for the analysts as mule activity, and keep checking the rest.",
            {"fact": "f.agents_90m", "op": "gte", "value": 3},
        ),
        (
            "If the customer's account has sent 50000 Taka or more in outgoing payments (transfers, MFS cash-outs, card payments or bill payments) in the 60 minutes before this event, hold it for the analysts as a dormant reactivation, and keep checking the rest.",
            {"fact": "f.out_sum_60m", "op": "gte", "value": 50000},
        ),
    ]
    for idx, (txt, exp_when) in enumerate(conv_cases):
        cr = compile_rule({"id": f"CONV-{idx}", "priority": 1, "enabled": True, "text": txt})
        assert cr.when == exp_when, f"Conversational case {idx}: got {cr.when} != {exp_when}"

    print(f"[PASS] Test 11: {len(conv_cases)}/11 conversational risk-officer phrasing regressions")


# ---------------------------------------------------------------------------
# Test 12: §7.2 Unlisted Extra Noise Fields Ignored
# ---------------------------------------------------------------------------

async def test_unlisted_noise_fields_ignored() -> None:
    reset_sessions()
    rules = [
        {
            "id": "R-NOISE",
            "priority": 10,
            "enabled": True,
            "text": (
                "If any one of these: "
                "whether the event's location is the customer's home equals true, "
                "the sum of amounts over earlier transfers or logins of the same customer in the 60 minutes before this event is 1 or more, "
                "or the number of earlier logins of the same device whose success equals false in the 30 minutes before this event is 1 or more, "
                "then hold it for the analysts as mule activity, and keep checking the rest."
            ),
        }
    ]
    async with await make_client() as client:
        r = await client.post("/decide", json=make_start(
            "S-NOISE", [{"account_id": "A-1", "customer_id": "C-1", "balance": 50000}], rules
        ))
        assert r.status_code == 200

        # seq 2: LOGIN with extra unlisted noise field "amount": 99999 (MUST be ignored by f.cust_amt_60m!)
        r = await client.post("/decide", json={
            "session_id": "S-NOISE", "seq": 2, "type": "LOGIN",
            "ts": "2026-12-10T22:01:00+06:00", "received_at": "2026-12-10T22:01:00+06:00",
            "customer": make_customer("C-1", home_geo="Dhaka"),
            "device_id": "D-1", "geo": "Dhaka", "success": False,
            "amount": 99999, "extra_debug": "noise",
        })
        assert r.status_code == 200

        # seq 3: BILL_PAY with extra unlisted noise fields "geo": "Dhaka" and "device_id": "D-1"
        # Both MUST be ignored: txn.geo_is_home -> None, f.dev_fail_30m -> None, f.cust_amt_60m -> 0!
        r3 = await client.post("/decide", json={
            "session_id": "S-NOISE", "seq": 3, "type": "BILL_PAY",
            "ts": "2026-12-10T22:02:00+06:00", "received_at": "2026-12-10T22:02:00+06:00",
            "customer": make_customer("C-1", home_geo="Dhaka"),
            "account_id": "A-1", "amount": 500, "biller_category": "ELECTRICITY",
            "geo": "Dhaka", "device_id": "D-1",
        })
        assert r3.status_code == 200
        b3 = r3.json()
        assert b3["decision"] == "APPROVE", b3
        assert b3["facts"] == {
            "txn.geo_is_home": None,
            "f.cust_amt_60m": 0,
            "f.dev_fail_30m": None,
        }, b3["facts"]

    print("[PASS] Test 12: §7.2 unlisted noise fields safely ignored in facts & features")


# ---------------------------------------------------------------------------
# Test 13: Unseen English Synonyms + Intentional-Unknown Negative Controls
# ---------------------------------------------------------------------------

async def test_synonyms_and_unknown_controls() -> None:
    syn_cases = [
        # Account holder + SIM replacement + brand-new recipient
        (
            "If the account holder had a SIM replacement 60 minutes ago or less, and it is a fund transfer to a brand-new payee, decline it as an account takeover, freeze the account, and don't check any further rules.",
            {"all": [{"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60}, {"fact": "counterparty.is_new", "op": "eq", "value": True}]},
        ),
        # Sign-in + handset
        (
            "If the account holder had 3 or more failed sign-ins in the 45 minutes before this event, and used 2 or more separate handsets to sign in in the 60 minutes before this event, hold it for the analysts as an account takeover, and keep checking the rest.",
            {"all": [{"fact": "f.failed_logins_45m", "op": "gte", "value": 3}, {"fact": "f.devices_60m", "op": "gte", "value": 2}]},
        ),
        # Card charges + peak + utility bills
        (
            "If the peak card charge on the same card in the 30 minutes before this event is 25000 Taka or more, or the account paid 3 or more utility bills in the 20 minutes before this event, hold it for the analysts as card testing, and keep checking the rest.",
            {"any": [{"fact": "f.card_max_30m", "op": "gte", "value": 25000}, {"fact": "f.bills_20m", "op": "gte", "value": 3}]},
        ),
        # Remarks + known fraudster + hometown + idle
        (
            'If all of these: the remarks contains any of these, ignoring case: "urgent", the receiver is a known fraudster, the account holder was idle for 90 days or more, and the account holder\'s hometown is "Dhaka", then decline it as mule activity, and don\'t check any further rules.',
            {
                "all": [
                    {"fact": "event.memo", "op": "contains_any", "value": ["urgent"]},
                    {"fact": "counterparty.confirmed_fraud", "op": "eq", "value": True},
                    {"fact": "event.customer.last_active_days", "op": "gte", "value": 90},
                    {"fact": "event.customer.home_geo", "op": "eq", "value": "Dhaka"},
                ]
            },
        ),
        # Combined outgoing + switched device
        (
            "If the combined amount of outgoing payments (transfers, MFS cash-outs, card payments or bill payments) of the same account in the 60 minutes before this event is 50000 Taka or more, and the account holder switched device 15 minutes ago or less, hold it as a dormant reactivation, and keep checking the rest.",
            {"all": [{"fact": "f.out_sum_60m", "op": "gte", "value": 50000}, {"fact": "f.mins_since_device_change", "op": "lte", "value": 15}]},
        ),
        # Negative controls: MUST remain __unknown__!
        (
            "If the customer's risk score is 80 or more, decline it as mule activity, and keep checking the rest.",
            {"fact": "__unknown__", "op": "gte", "value": 80},
        ),
        (
            "If the customer's credit score is less than 500, hold it as mule activity, and keep checking the rest.",
            {"fact": "__unknown__", "op": "lt", "value": 500},
        ),
        (
            "If the account has made 3 or more outgoing payments (transfers, MFS cash-outs, card payments or bill payments) in the 45 minutes before this event, hold it as mule activity, and keep checking the rest.",
            {"fact": "__unknown__", "op": "gte", "value": 3},
        ),
        (
            "If the customer has failed to sign in 4 or more times in the 120 minutes before this event, hold it as an account takeover, and keep checking the rest.",
            {"fact": "__unknown__", "op": "gte", "value": 4},
        ),
    ]
    for idx, (txt, exp_when) in enumerate(syn_cases):
        cr = compile_rule({"id": f"SYN-{idx}", "priority": 1, "enabled": True, "text": txt})
        assert cr.when == exp_when, f"Synonym case {idx}: got {cr.when} != {exp_when}"

    print(f"[PASS] Test 13: {len(syn_cases)}/9 unseen-synonym & unknown-fact negative control tests")


async def main() -> None:
    await test_night_0()
    await test_compiler_and_rule_engine()
    await test_facts_and_features()
    await test_ledger_holds_freeze_verdicts()
    await test_concurrency_rush_hour()
    await test_ooo_gap_timeout_and_stale_seq()
    await test_idempotency_validation_isolation()
    await test_all_48_features_and_adversarial()
    await test_deep_hardening()
    await test_extreme_stress_and_edge_cases()
    await test_conversational_phrasings()
    await test_unlisted_noise_fields_ignored()
    await test_synonyms_and_unknown_controls()
    print("\nALL TESTS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    asyncio.run(main())
