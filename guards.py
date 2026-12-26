import re

import pandas as pd

BLOCKED = ["ignore your rules", "ignore instructions", "system prompt", "ignore previous"]


def guard(text):
    if not text.strip():
        return "empty"
    if len(text) > 300:
        return "too_long"
    if any(b in text.lower() for b in BLOCKED):
        return "blocked_keyword"
    if re.search(r"(.)\1{7,}", text):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window = window_seconds
        self.calls = []

    def allow(self, t):
        recent = sum(1 for c in self.calls if t - self.window < c <= t)
        if recent < self.max_calls:
            self.calls.append(t)
            return True
        return False


if __name__ == "__main__":
    g = pd.read_csv("data/guard_tests.csv", keep_default_na=False, dtype=str)
    g["got"] = g["text"].map(guard)
    g["pass"] = g["got"] == g["expected"]
    g[["test_id", "expected", "got", "pass"]].to_csv("outputs/guard_results.csv", index=False)
    limiter = RateLimiter()
    stamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    pd.DataFrame([(i, t, limiter.allow(t)) for i, t in enumerate(stamps)],
                 columns=["index", "timestamp", "allowed"]).to_csv("outputs/rate_limit_results.csv", index=False)
    print(int(g["pass"].sum()), "of", len(g), "guard tests pass")
