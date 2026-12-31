"""Build daily archives from published Git blobs, then upsert the working snapshot."""
import argparse
from datetime import date
import json
from pathlib import Path
import re
import subprocess

FILES = {"gold": "data.json", "silver": "silver.json", "dislocation": "dislocation.json"}


def snapshot(name, data):
    if data.get("notes", {}).get("fetch_ok") is False:
        return None
    if name == "gold":
        regime = data.get("regime") or {}
        state = regime.get("state") or data.get("flag")
        metrics = data.get("metrics") or {}
        horizon = metrics.get("horizons", {}).get("3M", {})
        flows, macro = metrics.get("flows", {}), metrics.get("macro", {})
        session = data.get("session") or (data.get("updated_at") or "")[:10]
        row = dict(state=state, stability=regime.get("stability", {}).get("score_0_100"),
                   price=metrics.get("gld_price"), drivers={
                       "return": horizon.get("ret_pctile_5y"),
                       "extension": metrics.get("pct_above_200dma_pctile_5y"),
                       "drawdown": horizon.get("max_drawdown_pctile_5y"),
                       "flows": flows.get("holdings_change_21d_pct_pctile_5y"),
                       "yields": macro.get("real_yield_change_1m_bp_pctile_5y"),
                       "correlation": macro.get("corr_gld_ret_vs_real_yield_chg_20d_pctile_5y"),
                   }, spark={"extension": horizon.get("ret"), "flows": flows.get("holdings_change_21d_pct"),
                             "macro": macro.get("real_yield_change_1m_bp")})
        if not data.get("session"):
            row["date_basis"] = "publication"
    elif name == "silver":
        match = re.search(r"SLV through (\d{4}-\d\d-\d\d)", data.get("data_dates", ""))
        session = data.get("session") or (match and match[1])
        row = dict(state=data.get("regime"), stability=data.get("stability", {}).get("score_0_100"),
                   scores=data.get("now_cards", {}))
    else:
        session = data.get("data_dates", {}).get("equity_session_date")
        row = dict(state=data.get("status"), count=data.get("signals_triggered_count"),
                   scores={k: v for k, v in data.get("dashboard", {}).items() if k.endswith("_score") or "_score_" in k})
    if not session or not row["state"]:
        return None
    date.fromisoformat(session)
    return {"updated_at": session, **row}


def archive(name, ref):
    filename = FILES[name]
    # First-parent order keeps the final published revision for each date.
    commits = subprocess.check_output(["git", "log", "--first-parent", "--reverse",
                                       "--format=%H", ref, "--", filename], text=True)
    rows = {}
    for commit in commits.splitlines():
        blob = subprocess.run(["git", "show", f"{commit}:{filename}"], capture_output=True)
        if blob.returncode:
            raise RuntimeError(blob.stderr.decode())
        row = snapshot(name, json.loads(blob.stdout))
        if row:
            rows[row["updated_at"]] = row
    return rows


def publish(name, ref):
    path = Path("history", name + ".json")
    rows = {}
    if path.exists():
        rows.update({row["updated_at"]: row for row in json.loads(path.read_text())})
    if ref:
        rows.update(archive(name, ref))
    if not ref or ref == "HEAD":
        row = snapshot(name, json.loads(Path(FILES[name]).read_text()))
        if not row:
            raise ValueError("Incomplete snapshot")
        rows[row["updated_at"]] = row
    lines = [json.dumps(rows[key], allow_nan=False, sort_keys=True) for key in sorted(rows)]
    for dest in (path, Path("public") / path):
        dest.parent.mkdir(exist_ok=True)
        dest.write_text("[\n" + ",\n".join(lines) + "\n]\n")
    print(name, len(lines), min(rows), max(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("monitor", choices=FILES)
    parser.add_argument("--backfill", metavar="REF")
    args = parser.parse_args()
    publish(args.monitor, args.backfill)
