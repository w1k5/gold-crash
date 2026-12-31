"""Shared session and input-quality rules for the static monitors."""
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo


def eastern_day():
    return datetime.now(ZoneInfo("America/New_York")).date()


def baseline(previous, session, current):
    """Replay revisions from the state before this session, never from another run today."""
    last = previous.get("session")
    if last and last > session:
        raise ValueError(f"Refusing session regression from {last} to {session}")
    if last == session:
        return previous["session_baseline"]
    return current


def freshness(observed, reference, tolerance=1, cadence="daily"):
    lag = None
    if observed:
        day = date.fromisoformat(observed)
        if day > reference:
            raise ValueError(f"Future observation {observed}")
        lag = sum((day + timedelta(days=i)).weekday() < 5
                  for i in range(1, (reference - day).days + 1))
    return {
        "source_date": observed, "stale_days": lag, "cadence": cadence,
        "lag_tolerance_bdays": tolerance, "available": lag is not None,
        "eligible": lag is not None and lag <= tolerance,
        "status": status(lag, tolerance),
    }


def status(lag, tolerance):
    if lag is None:
        return "missing"
    if lag > tolerance:
        return "stale"
    return "delayed" if lag else "current"


def assess(inputs, critical):
    for item in inputs.values():
        item["status"] = status(item["stale_days"], item["lag_tolerance_bdays"])
    problems = [key for key, item in inputs.items() if not item["eligible"]]
    label = "Current"
    if problems:
        label = "Degraded" if critical.intersection(problems) else "Partial"
    elif any(item["stale_days"] for item in inputs.values()):
        label = "Within tolerance"
    return {"label": label, "issues": problems, "inputs": inputs}


def daily_quality(series, critical, today):
    inputs = {key: freshness(rows[-1][0].date().isoformat() if rows else None, today)
              for key, rows in series.items()}
    return assess(inputs, {critical})


def save_snapshot(filename, data):
    """Serialize before replacing the previous good snapshot."""
    import json
    from pathlib import Path

    payload = json.dumps(data, indent=2, allow_nan=False) + "\n"
    target = Path(filename)
    temp = target.with_suffix(".json.tmp")
    temp.write_text(payload, encoding="utf-8")
    temp.replace(target)
