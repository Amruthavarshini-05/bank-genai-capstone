"""Function (tool) calling for the transaction-explanation use case.

The model never sees data directly. It REQUESTS a tool call; this service validates the caller's
ownership (by calling account-service with the caller's own JWT -> 403 if not theirs), executes the
call, minimises/masks the data and returns it to the model."""
from __future__ import annotations

import json
import logging

from .common import ApiError, CurrentUser, call_service_sync, log_event

logger = logging.getLogger("ai-assistant-service.tools")

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_recent_transactions",
            "description": "Get the most recent transactions for one of the logged-in customer's own accounts.",
            "parameters": {
                "type": "object",
                "properties": {
                    "account_id": {"type": "integer", "description": "Internal account id of the customer's account"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 20, "description": "How many transactions (default 3)"},
                },
                "required": ["account_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_my_accounts",
            "description": "List the logged-in customer's own accounts (id, type, masked number). Use when no account id was given.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


def _mask_acc(number: str) -> str:
    return "XXXXXX" + number[-4:] if number else ""


def execute_tool(name: str, raw_args: str, user: CurrentUser, settings) -> tuple[dict, dict]:
    """Returns (result_for_model, trace_for_audit)."""
    try:
        args = json.loads(raw_args or "{}")
    except json.JSONDecodeError:
        return {"error": "INVALID_ARGUMENTS"}, {"tool": name, "args": raw_args, "outcome": "invalid_arguments"}

    if name == "list_my_accounts":
        r = call_service_sync("GET", f"{settings.account_service_url}/accounts", token=user.token)
        if r.status_code != 200:
            return {"error": "UNAVAILABLE"}, {"tool": name, "args": args, "outcome": f"http_{r.status_code}"}
        accounts = [{"account_id": a["account_id"], "account_type": a["account_type"],
                     "account_number": _mask_acc(a["account_number"]), "balance": a["balance"]} for a in r.json()]
        return {"accounts": accounts}, {"tool": name, "args": args, "outcome": "ok", "rows": len(accounts)}

    if name == "get_recent_transactions":
        try:
            account_id = int(args["account_id"])
            limit = max(1, min(int(args.get("limit", 3)), 20))
        except (KeyError, TypeError, ValueError):
            return {"error": "INVALID_ARGUMENTS"}, {"tool": name, "args": args, "outcome": "invalid_arguments"}
        # 1) Ownership validation with the caller's OWN token (account-service returns 403 if not theirs)
        own = call_service_sync("GET", f"{settings.account_service_url}/accounts/{account_id}", token=user.token)
        if own.status_code in (403, 404):
            log_event(logger, "tool_access_denied", level=logging.WARNING, tool=name, account_id=account_id, user_id=user.user_id)
            return ({"error": "ACCESS_DENIED: this account does not belong to the logged-in customer"},
                    {"tool": name, "args": args, "outcome": "access_denied"})
        if own.status_code != 200:
            raise ApiError(502, "upstream_error", "Account service unavailable")
        acc = own.json()
        # 2) Execute
        st = call_service_sync("GET", f"{settings.transaction_service_url}/accounts/{account_id}/statement",
                               token=user.token, params={"limit": limit})
        if st.status_code != 200:
            raise ApiError(502, "upstream_error", "Transaction service unavailable")
        # 3) Minimise: only what the model needs
        txns = [{"date": t["date"], "type": t["type"], "amount": t["amount"], "running_balance": t["running_balance"],
                 "description": t["description"]} for t in st.json()["transactions"]]
        result = {"account": {"account_id": account_id, "account_type": acc["account_type"],
                              "account_number": _mask_acc(acc["account_number"]), "current_balance": acc["balance"],
                              "currency": acc["currency"]},
                  "transactions_newest_first": txns}
        log_event(logger, "tool_executed", tool=name, account_id=account_id, rows=len(txns))
        return result, {"tool": name, "args": args, "outcome": "ok", "rows": len(txns)}

    return {"error": "UNKNOWN_TOOL"}, {"tool": name, "args": args, "outcome": "unknown_tool"}
