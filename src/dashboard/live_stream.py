"""
Direct 1-Second Local Telemetry Stream Hub (ESP32 -> FastAPI Localhost -> Browser SSE/WS).

Maintains an in-memory rolling buffer of high-frequency packets pushed directly by
the ESP32 over local Wi-Fi (1s cadence) while seamlessly merging with ThingSpeak
cloud backup history. Zero heavy dependencies (Vercel serverless safe).
"""

import asyncio
from collections import deque
from datetime import datetime, timezone
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

try:
    from .thingspeak import FIELD_MAPPING, _parse_numeric, parse_timestamp
except (ImportError, ValueError):
    from src.dashboard.thingspeak import FIELD_MAPPING, _parse_numeric, parse_timestamp


# Map semantic payload keys alongside ThingSpeak field1..field8 aliases
_SEMANTIC_TO_FIELD = {
    meta["key"]: field_key for field_key, meta in FIELD_MAPPING.items()
}
_FIELD_ALIASES = {
    "temp": "field1",
    "temperature": "field1",
    "humidity": "field2",
    "temp2": "field3",
    "pressure": "field4",
    "vibration": "field5",
    "vib_g": "field5",
    "current": "field6",
    "anomaly": "field7",
    "anomaly_flag": "field7",
    "alert": "field8",
    "alert_flag": "field8",
    "buzzer": "field8",
}

LOCAL_ENTRY_ID_OFFSET = 1_000_000


class DirectStreamHub:
    """Thread-safe rolling buffer and async pub/sub broadcaster for 1-second ESP32 packets."""

    def __init__(self, maxlen: int = 600):
        self._lock = threading.Lock()
        self._samples: Deque[Dict[str, Any]] = deque(maxlen=maxlen)
        self._seq: int = 0
        self._total_packets: int = 0
        self._last_ingest_mono: Optional[float] = None
        self._last_ingest_iso: Optional[str] = None
        self._last_source_ip: Optional[str] = None
        # Subscribers stored as (asyncio.AbstractEventLoop, asyncio.Queue)
        self._subscribers: List[Tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = []

    def clear(self) -> None:
        """Reset buffered local packets (primarily for deterministic unit tests)."""
        with self._lock:
            self._samples.clear()
            self._seq = 0
            self._total_packets = 0
            self._last_ingest_mono = None
            self._last_ingest_iso = None
            self._last_source_ip = None

    def normalize_packet(
        self, payload: Dict[str, Any], entry_id: Optional[int] = None
    ) -> Dict[str, Any]:
        """Normalize an ESP32 JSON payload (field1..8 or semantic keys) into canonical sample shape."""
        now_dt = datetime.now(timezone.utc)
        ts_raw = payload.get("timestamp") or payload.get("created_at")
        dt = parse_timestamp(ts_raw) or now_dt
        iso_ts = dt.isoformat()

        # Build canonical field dictionary supporting field1..8, semantic keys, and short aliases
        canonical_raw: Dict[str, Any] = {}
        for k, v in payload.items():
            if k in FIELD_MAPPING:
                canonical_raw[k] = v
            elif k in _SEMANTIC_TO_FIELD:
                canonical_raw[_SEMANTIC_TO_FIELD[k]] = v
            elif k in _FIELD_ALIASES:
                canonical_raw[_FIELD_ALIASES[k]] = v

        sample: Dict[str, Any] = {
            "entry_id": entry_id,
            "timestamp": iso_ts,
            "created_at": iso_ts,
            "status": str(payload.get("status") or ""),
            "out_of_range": [],
            "stream_source": "DIRECT_LOCAL_1S",
        }

        for field_key, meta in FIELD_MAPPING.items():
            name = meta["key"]
            raw_val = canonical_raw.get(field_key)
            val = _parse_numeric(raw_val, target_type=meta["type"])

            if val is not None and "valid_range" in meta:
                low, high = meta["valid_range"]
                if not (low <= val <= high):
                    sample["out_of_range"].append(name)

            sample[name] = val

        return sample

    def ingest_sample(
        self, payload: Dict[str, Any], source_ip: Optional[str] = None
    ) -> Tuple[Dict[str, Any], int]:
        """Store a normalized 1s packet and notify active SSE/WS subscribers immediately."""
        with self._lock:
            self._seq += 1
            self._total_packets += 1
            raw_eid = _parse_numeric(payload.get("entry_id"), target_type=int)
            entry_id = raw_eid if raw_eid is not None else (LOCAL_ENTRY_ID_OFFSET + self._seq)

            sample = self.normalize_packet(payload, entry_id=entry_id)
            self._samples.append(sample)
            self._last_ingest_mono = time.monotonic()
            self._last_ingest_iso = sample["timestamp"]
            if source_ip:
                self._last_source_ip = source_ip

            subscribers_snapshot = list(self._subscribers)

        notified = 0
        for loop, queue in subscribers_snapshot:
            try:
                if not loop.is_closed():
                    loop.call_soon_threadsafe(self._enqueue_latest, queue, sample)
                    notified += 1
            except Exception:
                continue

        return sample, notified

    @staticmethod
    def _enqueue_latest(queue: asyncio.Queue, item: Dict[str, Any]) -> None:
        """Non-blocking bounded enqueue keeping freshest event if a slow consumer lags."""
        if queue.full():
            try:
                queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            queue.put_nowait(item)
        except asyncio.QueueFull:
            pass

    def subscribe(self) -> asyncio.Queue:
        """Register current running event loop for instant push notifications."""
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue(maxsize=32)
        with self._lock:
            self._subscribers.append((loop, queue))
        return queue

    def unsubscribe(self, queue: asyncio.Queue) -> None:
        """Remove subscriber queue cleanly on disconnect."""
        with self._lock:
            self._subscribers = [
                (lp, q) for (lp, q) in self._subscribers if q is not queue
            ]

    def get_buffered_samples(self) -> List[Dict[str, Any]]:
        """Return shallow copies of buffered local packets in chronological order."""
        with self._lock:
            return [dict(s) for s in self._samples]

    def is_active(self, ttl_seconds: float = 15.0) -> bool:
        """True if direct 1s packet arrived within ttl_seconds."""
        with self._lock:
            if self._last_ingest_mono is None or not self._samples:
                return False
            return (time.monotonic() - self._last_ingest_mono) <= ttl_seconds

    def get_status(self, ttl_seconds: float = 15.0) -> Dict[str, Any]:
        """Return diagnostic metadata for the direct 1s stream channel."""
        with self._lock:
            age = (
                round(max(0.0, time.monotonic() - self._last_ingest_mono), 1)
                if self._last_ingest_mono is not None
                else None
            )
            active = bool(self._samples and age is not None and age <= ttl_seconds)
            return {
                "active": active,
                "buffered_samples": len(self._samples),
                "total_packets_received": self._total_packets,
                "last_ingest_at": self._last_ingest_iso,
                "age_seconds": age,
                "last_source_ip": self._last_source_ip,
                "subscribers": len(self._subscribers),
                "ingest_endpoints": ["POST /api/live/ingest", "WS /ws/esp32"],
            }


def merge_thingspeak_and_local(
    ts_samples: List[Dict[str, Any]],
    local_samples: List[Dict[str, Any]],
    max_total: int = 300,
    reference_time: Optional[datetime] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], bool]:
    """
    Merge historical ThingSpeak samples with fresher direct 1-second local samples.

    Returns:
        (merged_samples, recomputed_health_dict, local_stream_is_fresher)
    """
    if not local_samples:
        return ts_samples, {}, False

    ts_parsed: List[Tuple[datetime, Dict[str, Any]]] = []
    for s in ts_samples:
        dt = parse_timestamp(s.get("timestamp") or s.get("created_at"))
        if dt is not None:
            item = dict(s)
            item.setdefault("stream_source", "THINGSPEAK")
            ts_parsed.append((dt, item))

    latest_ts_dt = max((dt for dt, _ in ts_parsed), default=None)

    local_parsed: List[Tuple[datetime, Dict[str, Any]]] = []
    local_fresher = False
    for s in local_samples:
        dt = parse_timestamp(s.get("timestamp") or s.get("created_at"))
        if dt is None:
            continue
        # Only append local packets strictly newer than ThingSpeak's latest sample (or >= if TS empty)
        if latest_ts_dt is None or dt > latest_ts_dt:
            local_parsed.append((dt, dict(s)))
            local_fresher = True

    if not local_parsed and ts_samples:
        return ts_samples, {}, False

    combined = ts_parsed + local_parsed
    combined.sort(key=lambda pair: pair[0])
    if len(combined) > max_total:
        combined = combined[-max_total:]

    merged_samples = [pair[1] for pair in combined]
    merged_dts = [pair[0] for pair in combined]

    now_dt = reference_time or datetime.now(timezone.utc)
    latest_dt = merged_dts[-1]
    age_seconds = max(0.0, (now_dt - latest_dt).total_seconds())

    intervals: List[float] = []
    for i in range(1, len(merged_dts)):
        diff = (merged_dts[i] - merged_dts[i - 1]).total_seconds()
        if diff > 0:
            intervals.append(diff)
    sample_interval = float(sorted(intervals)[len(intervals) // 2]) if intervals else 1.0
    offline_threshold = max(300.0, 12.0 * sample_interval)

    # Gap detection (avoid synthetic jump alerts at the ThingSpeak -> Local ID boundary)
    gaps: List[Dict[str, Any]] = []
    for i in range(1, len(merged_samples)):
        prev_s = merged_samples[i - 1]
        curr_s = merged_samples[i]
        dt_diff = (merged_dts[i] - merged_dts[i - 1]).total_seconds()

        entry_gap = 0
        prev_eid = prev_s.get("entry_id")
        curr_eid = curr_s.get("entry_id")
        same_id_space = (
            prev_eid is not None
            and curr_eid is not None
            and (prev_eid < LOCAL_ENTRY_ID_OFFSET) == (curr_eid < LOCAL_ENTRY_ID_OFFSET)
        )
        if same_id_space:
            entry_gap = curr_eid - prev_eid - 1

        # Don't flag expected transition gap between 20s ThingSpeak archive and 1s local stream
        if prev_s.get("stream_source") != curr_s.get("stream_source"):
            entry_gap = 0

        if dt_diff > max(30.0, sample_interval * 2.5) or entry_gap > 0:
            gaps.append({
                "from_entry": prev_eid,
                "to_entry": curr_eid,
                "missing_entries": max(0, entry_gap),
                "from_time": prev_s["timestamp"],
                "to_time": curr_s["timestamp"],
                "duration_seconds": round(dt_diff, 1),
            })

    total = len(merged_samples)
    essential_missing = 0
    out_of_range_count = 0
    for s in merged_samples:
        for k in ("temperature_c", "humidity_pct", "vibration_g"):
            if s.get(k) is None:
                essential_missing += 1
        out_of_range_count += len(s.get("out_of_range", []))

    essential_ratio = 1.0 - (essential_missing / max(1, total * 3))
    range_ratio = 1.0 - min(1.0, (out_of_range_count / max(1, total)))
    gap_penalty = min(30.0, len(gaps) * 5.0)
    quality_score = max(
        0.0,
        round((essential_ratio * 50.0) + (range_ratio * 20.0) + (30.0 - gap_penalty), 1),
    )

    recomputed_health = {
        "online": age_seconds <= offline_threshold,
        "age_seconds": round(age_seconds, 1),
        "sample_interval_seconds": round(sample_interval, 1),
        "offline_threshold_seconds": round(offline_threshold, 1),
        "gaps": gaps,
        "gap_count": len(gaps),
        "quality_score": quality_score,
        "total_samples": total,
        "latest_timestamp": latest_dt.isoformat(),
    }
    return merged_samples, recomputed_health, local_fresher


stream_hub = DirectStreamHub()

