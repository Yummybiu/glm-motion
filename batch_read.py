"""A resumable, bounded series of read-only inference calls.

Caller owns the journal and supplies stable, non-sensitive item names. Pack a
hash of the source, prompt, preprocessing and model revision in "revision".
No receipts are shared across caller namespaces. No exactly-once guarantee
for a worker that dies after inference but before the local commit.
"""
from dataclasses import dataclass
from typing import Any, Tuple

from request_journal import Journal, signature


class BudgetError(ValueError):
    def __init__(self, required, allowed):
        self.required = required
        self.allowed = allowed
        super().__init__(f"need {required} observations, limit {allowed}")


@dataclass(frozen=True)
class ReadBatch:
    items: Tuple[str, ...]
    output: Any
    reused: bool
    attempt: int


@dataclass(frozen=True)
class ReadReport:
    plan: str
    batches: Tuple[ReadBatch, ...]

    @property
    def selected(self):
        return sum(len(b.items) for b in self.batches)

    @property
    def fresh(self):
        return sum(len(b.items) for b in self.batches if not b.reused)

    @property
    def resumed(self):
        return self.selected - self.fresh


def read_batches(journal: Journal, caller, request, revision, items,
                 batch_size, limit, read, *, validate=None, lease=180):
    """Read an ordered plan in batches, checkpointing only validated replies.

    "limit" bounds the number of distinct observations selected by this
    plan. A failed worker may still have used compute. Each item is a
    non-empty string. Results must be JSON serializable. "read" receives
    a tuple of item keys. Optional "validate(keys, result)" must raise on
    invalid data and must accept the JSON form of a successful result.
    Use a private caller namespace and stable item keys. No raw images
    or sensitive metadata need to be written to the journal.
    """
    if not isinstance(revision, str) or not revision:
        raise ValueError("empty revision")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("invalid batch size")
    if type(limit) is not int or limit < 0:
        raise ValueError("invalid limit")
    if isinstance(items, (str, bytes)) or not callable(read):
        raise ValueError("expected keys and a reader")
    if validate is not None and not callable(validate):
        raise ValueError("invalid validator")
    keys = tuple(items)
    if any(not isinstance(k, str) or not k for k in keys):
        raise ValueError("invalid item")
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate item")
    if len(keys) > limit:
        raise BudgetError(len(keys), limit)
    if any(not isinstance(k, str) or not k for k in (caller, request)):
        raise ValueError("missing caller or request")
    namespace = "read." + signature([caller, request])
    spec = dict(protocol=1, revision=revision, sequence=signature(keys),
                size=batch_size, count=len(keys), limit=limit)
    plan = signature(spec)
    saved, _, _ = journal.run(namespace, "plan", spec, lambda: plan, lease=lease)
    if saved != plan:
        raise RuntimeError("plan receipt mismatch")
    done = []
    for offset in range(0, len(keys), batch_size):
        group = keys[offset:offset + batch_size]
        batch = dict(plan=plan, offset=offset, keys=signature(group))

        def compute():
            result = read(group)
            if validate:
                validate(group, result)
            return dict(batch=signature(batch), value=result,
                        checksum=signature(result))

        row, replay, attempt = journal.run(namespace, str(offset), batch,
                                           compute, lease=lease)
        if (row["batch"] != signature(batch)
                or row["checksum"] != signature(row["value"])):
            raise RuntimeError("batch receipt mismatch")
        if validate:
            validate(group, row["value"])
        done.append(ReadBatch(group, row["value"], replay, attempt))
    return ReadReport(plan, tuple(done))


def example(path):
    journal = Journal(path)
    keys = tuple(str(i) for i in (3, 6, 9, 12, 15))
    calls = []

    def read(group):
        calls.append(group)
        if len(calls) == 2:
            raise ConnectionError("simulated interruption")
        return [int(k) for k in group]

    def call():
        return read_batches(journal, "demo", "episode", "example-v1",
                            keys, 2, 5, read)

    try:
        call()
    except ConnectionError:
        print("Connection lost. Kept the first two observations.")
    for label in ("retry", "replay"):
        receipt = call()
        print(f"{label}: selected {receipt.selected}, "
              f"new {receipt.fresh}, reused {receipt.resumed}")


if __name__ == "__main__":
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        example(Path(tmp) / "readings.sqlite")
