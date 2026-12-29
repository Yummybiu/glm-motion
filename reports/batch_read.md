# What does it mean to resume a video search?

A request asks the reader to revisit 38 timestamps, two wrist images per timestamp. If the connection fails after the second batch, the application should keep the 16 verified timestamps. The user should receive a complete answer or a failure with the ability to retry. Returning a partial result as if the whole job had succeeded is unsafe.

## Run without a model

```sh
python batch_read.py
python -m unittest -q test_batch_read test_request_journal
```

The first command uses five simulated observations in groups of two.

```text
Connection lost. Kept the first two observations.
retry: selected 5, new 3, reused 2
replay: selected 5, new 0, reused 5
```

Use a caller-specific journal, a stable request ID, an ordered list of opaque item keys and a revision covering the sources, reader, prompt and selection policy. The component binds the budget and batch size as well. Each batch is validated before it is committed. A retry checks the plan, the item order, the receipt checksum and the reply shape. A change to the plan under the same key raises a conflict. Only a completed series is returned to the application.

This small SQLite component targets trusted, single-machine, read-only work. It is not a multi-tenant access-control layer. Journal contents are local JSON and must be protected appropriately. Supply a validator for the application response schema. The quota counts distinct selected times. A worker may run twice if its result is lost before commit or its lease expires. An upstream system has to account for actual billable attempts.

## Development check on a real worker

Two different failures occurred in a private test of the [interval checker](episode_check.md).

* During a 226-timestamp request an SSH connection failed. The original request-level journal recorded failure. Retrying read all 226 timestamps again. At least one earlier batch had received a reply. The successful retry matched the archived evaluation on 82 of 90 references with 10 unmatched returns and 16 pending.
* With per-batch receipts enabled, a controlled exception was raised just before batch three of a **different 38-timestamp request**. Two batches covering 16 timestamps had been acknowledged by a real GLM worker. The local application was recreated while the remote model stayed warm. An attempt with a changed strategy returned HTTP 409. Retrying the original request read 22 timestamps in three batches. The completed and uninterrupted outputs agreed on every interval, status and stored observation. A final replay read zero images.

These tests establish specific recovery behavior. They do not establish a general latency improvement, run-to-run determinism across hardware, or exactly-once inference. The model was frozen, the videos were preprocessed, and existing development labels were used for the retrieval checks. The real worker and data are not included.

[Resumable reader](../batch_read.py) · [Synthetic tests](../test_batch_read.py) · [Request journal](../request_journal.py) · [Duration rules](duration_bounds.md)
