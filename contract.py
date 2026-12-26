import json

CONTRACT = {
    "reasoning": {"type": "string"},
    "customer_name": {"type": "string", "nullable": True},
    "product": {"type": "string", "nullable": True},
    "issue_type": {"type": "string", "allowed": ["billing", "technical", "cancellation", "other"]},
    "urgency": {"type": "string", "allowed": ["urgent", "normal", "low"]},
    "refund_requested": {"type": "boolean"},
    "amount_inr": {"type": "number", "nullable": True},
}


def clean_for_prompt(text):
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    head = "Write only valid JSON following this contract\n" + json.dumps(CONTRACT) + "\n"
    if feedback:
        head += feedback + "\n"
    return head + "MESSAGE: " + text


def parse(raw):
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError("reply is not JSON") from e
    if not isinstance(obj, dict):
        raise ValueError("reply is not a JSON object")
    return obj


def check(result):
    problems = []
    for key, rule in CONTRACT.items():
        if key not in result:
            problems.append("missing key " + key)
            continue
        v = result[key]
        if v is None:
            if not rule.get("nullable"):
                problems.append(key + " must not be null")
            continue
        if rule["type"] == "string":
            ok = isinstance(v, str)
        elif rule["type"] == "boolean":
            ok = isinstance(v, bool)
        else:
            ok = isinstance(v, (int, float)) and not isinstance(v, bool)
        if not ok:
            problems.append("%s must be of type %s" % (key, rule["type"]))
        elif "allowed" in rule and v not in rule["allowed"]:
            problems.append("%s must be one of %s" % (key, rule["allowed"]))
    return problems
