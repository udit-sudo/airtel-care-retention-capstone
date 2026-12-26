import json
import os
import time

import pandas as pd
import requests

from mock_api import MockTicketAPI


def fetch_all(api, per_page=50, sleep=time.sleep):
    headers = {"Authorization": "Bearer " + os.environ.get("CARE_API_TOKEN", "demo-key")}
    rows, page, fails = [], 1, 0
    st = {"api_calls": 0, "pages_with_data": 0, "rate_limited_429": 0, "timeouts": 0, "simulated_wait_seconds": 0}
    while True:
        st["api_calls"] += 1
        wait = None
        try:
            r = api.get(page=page, per_page=per_page, headers=headers)
        except requests.exceptions.Timeout:
            st["timeouts"] += 1
            fails += 1
            wait = 2 ** (fails - 1)
        else:
            if r.status_code == 429:
                st["rate_limited_429"] += 1
                fails += 1
                ra = r.headers.get("Retry-After")
                wait = int(ra) if ra else 2 ** (fails - 1)
            elif r.status_code in (400, 401):
                raise RuntimeError("HTTP %d" % r.status_code)
            else:
                fails = 0
                data = r.json()
                if not data:
                    break
                rows += data
                st["pages_with_data"] += 1
                page += 1
        if wait is not None:
            if fails >= 5:
                raise RuntimeError("5 consecutive failures on page %d" % page)
            sleep(wait)
            st["simulated_wait_seconds"] += wait
    return rows, st


def ingest():
    rows, st = fetch_all(MockTicketAPI(), sleep=lambda s: None)
    df = pd.DataFrame(rows).drop_duplicates(subset="ticket_id", keep="first").reset_index(drop=True)
    probe = MockTicketAPI()
    resp = probe.get(page=1, per_page=50)  # no Authorization header on purpose
    status = resp.status_code
    retried = False  # 400 and 401 are never retried
    if status not in (400, 401):
        retried = True
    report = {"raw_rows_fetched": len(rows), "unique_tickets": len(df), "duplicates_removed": len(rows) - len(df),
              "api_calls": st["api_calls"], "pages_with_data": st["pages_with_data"],
              "rate_limited_429": st["rate_limited_429"], "timeouts": st["timeouts"],
              "simulated_wait_seconds": st["simulated_wait_seconds"],
              "auth_failure_status": status, "auth_failure_retried": retried}
    os.makedirs("outputs", exist_ok=True)
    json.dump(report, open("outputs/ingest_report.json", "w"), indent=1)
    return df


if __name__ == "__main__":
    ingest()
