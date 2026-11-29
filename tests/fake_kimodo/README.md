Stand-ins for `torch` and NVIDIA's `kimodo` with the names and call shapes the Kimodo worker's real adapter
uses (`chs_server/kimodo/worker.py`, `KimodoAdapter`), so `tests/test_kimodo.py` can run that code path on a
machine with no GPU. They are only put on the worker subprocess's path (PYTHONPATH), never imported by the
test process. The fake model's motion comes from `chs_server/kimodo/mock.py`; every call is logged as JSON
to `$FAKE_KIMODO_LOG` for the test to check. There is deliberately no `kimodo.postprocess` (MotionCorrection
missing), so the worker's "generate without post-processing" path runs too.
