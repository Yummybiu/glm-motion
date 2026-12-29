# When can a video search result satisfy a time filter?

A temporal model may output two very plausible timestamps. Subtracting them and comparing with a threshold can imply more precision than the frames support. In one synthetic 30 fps example, an onset is bracketed by frames 30–120 and the next event by 630–660. A midpoint estimate gives 19 s, but the difference can be anywhere from 17 to 21 s. Asking for “at least 20 s” calls for review. Asking for “at least 17 s” can be answered directly, assuming both brackets are valid.

```python
from duration_bounds import Span, decide, split
from request_journal import Journal

a, b = Span(30, 120), Span(630, 660)
print(decide(a, b, "ge", 600))  # review
print(split(a, b, "ge", 600))   # check the start at frame 75

store = Journal("example.sqlite")
spec = {"day": "demo", "model": "v1", "video": "sample", "index": "v1",
        "policy": "v1", "start": [30, 120], "end": [630, 660],
        "op": "ge", "threshold_frames": 600}
for _ in range(2):
    print(store.run("demo", "request1", spec, lambda: decide(a, b, "ge", 600)))
```

For a correctly bracketed single onset, a reliable observation at frame 75 can tell us that the event has happened by that frame or that it is still pending. In the latter case the earliest start is 76. The maximum duration is now 584 frames, below 20 s. Unclear images do not support this update. A visibility error or a repeated action can invalidate a bracket. A proposed check is a dry run. The code does not fetch any image. Exact comparisons use integer frame indices and require a verified clock. A variable-frame-rate source requires a different, presentation-time-based mapping.

The SQLite journal stores a digest of the complete specification, an output, and a small event history. Use a trusted caller namespace and a fresh key per independent request. A conflict, a busy lease and a superseded writer are different outcomes. It commits a result only for the current owner and releases the write transaction before entering application code. A crash or an expired lease can repeat inference. This is a local example for read-only work, with no access control, distributed coordination or exactly-once billing guarantee. Keep journal files private.

Run `python -m unittest -q test_duration_bounds test_request_journal`. Tests include exhaustive small-range enumeration, frame equality, repeated calls, a real thread collision and deliberately expired leases. The examples require only the standard library. No recording, private model output, user request log or third-party annotation is included.
