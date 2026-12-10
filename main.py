"""
Night Watch FastAPI service (RUET CSE Fest 2K27 AI Hackathon — Mission 01).

Exposes:
  - GET  /health -> 200 {"status": "ok"}
  - POST /decide -> synchronous event decision engine with per-session
                    isolation, concurrency serialization, idempotency, and
                    out-of-order buffering with gap_timeout_ms recovery.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from datetime import date
from typing import Any, Dict, Optional, Tuple

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from engine import (
    SessionState,
    ValidationError,
    canonical_payload,
    create_session_from_start,
    validate_event_schema,
)

app = FastAPI(title="Night Watch Rule Engine", version="1.0.0")


@dataclass
class PendingEvent:
    event: Dict[str, Any]
    ts_epoch: int
    dhaka_date: date
    dhaka_hour: int
    dhaka_hour_key: str
    canon: str
    future: asyncio.Future[Tuple[int, Dict[str, Any]]]


class SessionController:
    """Manages per-session lock, out-of-order buffer, and gap timeout timer."""

    def __init__(self, state: SessionState) -> None:
        self.state = state
        self.lock = asyncio.Lock()
        self.pending: Dict[int, PendingEvent] = {}
        self.gap_timer: Optional[asyncio.TimerHandle] = None
        self.gap_timer_target_seq: Optional[int] = None

    def _cancel_gap_timer_locked(self) -> None:
        if self.gap_timer is not None:
            self.gap_timer.cancel()
            self.gap_timer = None
            self.gap_timer_target_seq = None

    def _ensure_gap_timer_locked(self) -> None:
        if not self.pending:
            self._cancel_gap_timer_locked()
            return
        target = self.state.next_expected_seq
        if self.gap_timer is not None and self.gap_timer_target_seq == target:
            return
        self._cancel_gap_timer_locked()
        loop = asyncio.get_running_loop()
        delay_sec = max(0.0, self.state.gap_timeout_ms / 1000.0)
        self.gap_timer_target_seq = target
        self.gap_timer = loop.call_later(
            delay_sec,
            self._schedule_gap_timeout,
            target,
        )

    def _schedule_gap_timeout(self, expected_seq_snapshot: int) -> None:
        asyncio.create_task(self._on_gap_timeout(expected_seq_snapshot))

    async def _on_gap_timeout(self, expected_seq_snapshot: int) -> None:
        async with self.lock:
            if (
                self.state.next_expected_seq != expected_seq_snapshot
                or not self.pending
            ):
                return
            self.gap_timer = None
            self.gap_timer_target_seq = None

            # Give up on all missing seqs prior to the earliest buffered seq
            min_pending_seq = min(self.pending.keys())
            if min_pending_seq > self.state.next_expected_seq:
                self.state.next_expected_seq = min_pending_seq

            self._drain_contiguous_locked()
            self._ensure_gap_timer_locked()

    def _drain_contiguous_locked(self) -> None:
        while self.state.next_expected_seq in self.pending:
            seq = self.state.next_expected_seq
            p = self.pending.pop(seq)
            status, body = self.state.process_event(
                p.event,
                p.ts_epoch,
                p.dhaka_date,
                p.dhaka_hour,
                p.dhaka_hour_key,
                p.canon,
            )
            self.state.next_expected_seq += 1
            if not p.future.done():
                p.future.set_result((status, body))

    async def handle_event(
        self,
        event: Dict[str, Any],
        ts_epoch: int,
        dhaka_date: date,
        dhaka_hour: int,
        dhaka_hour_key: str,
        canon: str,
    ) -> Tuple[int, Dict[str, Any]]:
        seq = event["seq"]
        wait_future: Optional[asyncio.Future[Tuple[int, Dict[str, Any]]]] = None

        async with self.lock:
            # Validate account existence against config.accounts (400 changes no state)
            self.state.check_accounts(event)

            # 1. Duplicate or payload mismatch on already-processed seq
            if seq in self.state.processed:
                orig_canon, orig_status, orig_body = self.state.processed[seq]
                if orig_canon != canon:
                    return 409, {"error": "PAYLOAD_MISMATCH"}
                return orig_status, orig_body

            # 2. Duplicate or payload mismatch on currently-buffered seq
            if seq in self.pending:
                p = self.pending[seq]
                if p.canon != canon:
                    return 409, {"error": "PAYLOAD_MISMATCH"}
                wait_future = p.future
            # 3. Stale seq (skipped after gap timeout)
            elif seq < self.state.next_expected_seq:
                return 409, {"error": "STALE_SEQ"}
            # 4. Exactly the next expected seq -> process immediately and drain buffer
            elif seq == self.state.next_expected_seq:
                self._cancel_gap_timer_locked()
                status, body = self.state.process_event(
                    event,
                    ts_epoch,
                    dhaka_date,
                    dhaka_hour,
                    dhaka_hour_key,
                    canon,
                )
                self.state.next_expected_seq += 1
                self._drain_contiguous_locked()
                self._ensure_gap_timer_locked()
                return status, body
            # 5. Future seq -> buffer and start/keep gap timer
            else:
                loop = asyncio.get_running_loop()
                fut: asyncio.Future[Tuple[int, Dict[str, Any]]] = loop.create_future()
                self.pending[seq] = PendingEvent(
                    event=event,
                    ts_epoch=ts_epoch,
                    dhaka_date=dhaka_date,
                    dhaka_hour=dhaka_hour,
                    dhaka_hour_key=dhaka_hour_key,
                    canon=canon,
                    future=fut,
                )
                self._ensure_gap_timer_locked()
                wait_future = fut

        # Release lock while waiting for earlier seq(s) or gap timeout
        assert wait_future is not None
        return await asyncio.shield(wait_future)


# Global registry of isolated sessions (keyed by session_id)
sessions: Dict[str, SessionController] = {}


def reset_sessions() -> None:
    """Helper for tests to clear all in-memory sessions cleanly."""
    for ctrl in sessions.values():
        ctrl._cancel_gap_timer_locked()
    sessions.clear()


@app.get("/health")
async def health() -> JSONResponse:
    return JSONResponse(status_code=200, content={"status": "ok"})


def _reject_json_constant(val: str) -> None:
    raise ValueError(f"Invalid JSON constant: {val}")


@app.post("/decide")
async def decide(request: Request) -> JSONResponse:
    # 1. Raw JSON parsing (400 MALFORMED_JSON on bad JSON, NaN/Infinity, or non-object)
    raw_bytes = await request.body()
    try:
        payload = json.loads(raw_bytes, parse_constant=_reject_json_constant)
    except Exception:
        return JSONResponse(status_code=400, content={"error": "MALFORMED_JSON"})

    if not isinstance(payload, dict):
        return JSONResponse(status_code=400, content={"error": "MALFORMED_JSON"})

    # 2. Schema validation (400 MISSING_FIELD / INVALID_FIELD / UNKNOWN_TYPE)
    try:
        ts_epoch, dhaka_date, dhaka_hour, dhaka_hour_key = validate_event_schema(payload)
    except ValidationError as exc:
        return JSONResponse(status_code=exc.status, content={"error": exc.code})

    session_id: str = payload["session_id"]
    ev_type: str = payload["type"]
    canon = canonical_payload(payload)

    # 3. SESSION_START handling
    if ev_type == "SESSION_START":
        existing = sessions.get(session_id)
        if existing is not None:
            status, body = await existing.handle_event(
                payload, ts_epoch, dhaka_date, dhaka_hour, dhaka_hour_key, canon
            )
            return JSONResponse(status_code=status, content=body)

        state, status, body = create_session_from_start(payload, ts_epoch, canon)
        sessions[session_id] = SessionController(state)
        return JSONResponse(status_code=status, content=body)

    # 4. Non-SESSION_START must target an existing session
    ctrl = sessions.get(session_id)
    if ctrl is None:
        return JSONResponse(status_code=400, content={"error": "UNKNOWN_SESSION"})

    try:
        status, body = await ctrl.handle_event(
            payload, ts_epoch, dhaka_date, dhaka_hour, dhaka_hour_key, canon
        )
    except ValidationError as exc:
        return JSONResponse(status_code=exc.status, content={"error": exc.code})

    return JSONResponse(status_code=status, content=body)
