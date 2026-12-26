import json

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract


def extract(ticket_id, text, max_attempts):
    feedback, chars, reason = "", 0, ""
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            result = parse(raw)
            problems = check(result)
            reason = "validation"
        except ValueError as e:
            result, problems, reason = None, [str(e)], "parse"
        if result is not None and not problems:
            return {"status": "accepted", "attempts": attempt, "result": result, "chars": chars, "failure_reason": ""}
        feedback = "Your previous response was invalid: " + "; ".join(problems) + "."
    return {"status": "rejected", "attempts": max_attempts, "result": None, "chars": chars, "failure_reason": reason}


if __name__ == "__main__":
    s = pd.read_csv("data/clean/tickets.csv").sort_values("ticket_id").head(300)
    before = int(s["text"].str.len().sum())
    texts = [clean_for_prompt(t) for t in s["text"]]
    after = sum(len(t) for t in texts)
    json.dump({"chars_before": before, "chars_after": after, "reduction_pct": round(100 * (before - after) / before, 2)},
              open("outputs/prompt_cleaning.json", "w"), indent=1)
    MAP = {"billing": "billing", "router": "technical", "roaming": "technical", "sim": "technical",
           "cancellation": "cancellation", "other": "other"}
    trade = []
    for m in (1, 2, 3):
        res = [extract(t, x, m) for t, x in zip(s["ticket_id"], texts)]
        accepted = sum(r["status"] == "accepted" for r in res)
        trade.append((m, accepted, 300 - accepted, round(sum(r["attempts"] for r in res) / 300, 4),
                      sum(r["chars"] for r in res)))
        if m == 2:
            rows = []
            for t, r in zip(s["ticket_id"], res):
                ok = r["status"] == "accepted"
                rows.append((t, r["status"], r["attempts"], "" if ok else r["failure_reason"],
                             r["result"]["issue_type"] if ok else "", r["result"]["urgency"] if ok else ""))
            pd.DataFrame(rows, columns=["ticket_id", "status", "attempts", "failure_reason", "issue_type", "urgency"]).to_csv(
                "outputs/extraction_results.csv", index=False)
            agree = [r["result"]["issue_type"] == MAP[c] for r, c in zip(res, s["category"]) if r["result"]]
            json.dump({"accepted": accepted, "issue_type_agreement": round(sum(agree) / len(agree), 4)},
                      open("outputs/extraction_quality.json", "w"), indent=1)
    pd.DataFrame(trade, columns=["max_attempts", "accepted", "rejected", "mean_attempts", "prompt_chars"]).to_csv(
        "outputs/extraction_tradeoff.csv", index=False)
    print(pd.read_csv("outputs/extraction_tradeoff.csv"))
    print(open("outputs/prompt_cleaning.json").read())
