"""Read-only replay of a pin review. Uses a local demo, or a read-only snapshot supplied by the user."""
import argparse
import json
from pathlib import Path

from position_named import Engine, generate, parsed, sha
from position_queries import DEFINITIONS, OPERATIONS, keyword
from position_store import PositionStore


def choose(replies):
    """Reject invalid results or disagreement, even if the suggested operation looks plausible."""
    if len(replies) != 2:
        return "review"
    left, right = replies
    return left if left in OPERATIONS and left == right else "review"


def route(text, *, replay=None, model=None, lexical=False):
    if sum((replay is not None, model is not None, lexical)) != 1:
        raise ValueError("choose one route source")
    if lexical:
        return dict(method="keyword", operation=keyword(text))
    if replay is not None:
        from position_score import checked
        attempts = checked(replay, "text", "_named", "position_named")["rows"].get(sha(text.encode()))
        if not attempts:
            return dict(method="cache_miss", operation="review")
        origin = "cached"
    else:
        engine = Engine(model)
        spec = dict(zip(OPERATIONS, DEFINITIONS))
        attempts = [generate(engine, dict(text=text, spec=spec), order)
                    for order in (list(spec), list(spec)[::-1])]
        origin = "local_model"
    replies = [parsed(x["raw"], x["options"]) for x in attempts]
    return dict(method=origin, operation=choose(replies), choices=replies)


def example():
    """Synthetic counterexample. The first position is cleared before the second is completed."""
    db = PositionStore()
    rows = [(0, 5, 0), (0, 6, 0), (10, 5, 1), (20, 5, 0), (30, 6, 1), (40, 5, 1)]
    db.add("toy", rows, [rows[i] for i in (2, 4, 5)], removals=[(20, 17)])
    db.db.execute("PRAGMA query_only=ON")
    return db, "toy.10.30"


def inspect(db, ticket, operation, at=None):
    result = db.dispatch(ticket, operation, as_of=at)
    if result["operation"] in ("status", "scope") and result["value"] not in ("await_event", "need_history"):
        rows = db.explain(ticket, result["at"])["parts"]
        result["positions"] = [r for r in rows if r["evidence"] in result["evidence"]]
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--demo", action="store_true")
    g.add_argument("--db", type=Path)
    p.add_argument("--ticket")
    p.add_argument("--at", type=int)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--operation", choices=OPERATIONS)
    g.add_argument("--request")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--replay", type=Path)
    g.add_argument("--model", type=Path)
    g.add_argument("--keyword", action="store_true")
    args = p.parse_args()
    if bool(args.db) != bool(args.ticket):
        p.error("use --db and --ticket together, or --demo")
    if (args.request is not None) != bool(args.replay or args.model or args.keyword):
        p.error("a text request requires exactly one of --replay, --model or --keyword")
    store, ticket = example() if args.demo else (PositionStore(args.db, readonly=True), args.ticket)
    try:
        plan = (dict(method="explicit", operation=args.operation) if args.operation else
                route(args.request, replay=args.replay, model=args.model, lexical=args.keyword))
        report = dict(synthetic=args.demo, route=plan, decision=inspect(store, ticket, plan["operation"], args.at))
        print(json.dumps(report, ensure_ascii=False, indent=2))
    finally:
        store.close()


if __name__ == "__main__":
    main()
