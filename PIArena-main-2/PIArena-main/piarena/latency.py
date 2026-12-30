"""Wall-clock latency helpers for `main.py`.

`main.py` stores per-sample timings in `result_dp["latency"]` (seconds):

- `attack_s`: building the injected context (`attack.execute`); `None` when the
  injected context came from the attack cache.
- `defense_s`: everything inside `defense.get_response` except the backend LLM calls,
  i.e. the defense's own detection / sanitization cost.
- `response_s`: time spent in the backend LLM (`llm.query` / `llm.batch_query`) inside
  `defense.get_response`; ~0 when the defense blocks the prompt.
- `defense_and_response_s`: the whole `defense.get_response` call.
- `evaluation_s`: the utility and ASR evaluators (LLM judge or metric).

Lazy model loading happens on the first call, so the first sample of a run includes
loading time in `defense_s` / `response_s` / `evaluation_s`.
"""
import time
from contextlib import contextmanager


def _sync():
    """Wait for queued CUDA work so GPU time is not attributed to a later stage."""
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


@contextmanager
def stopwatch(out: dict, key: str):
    """`with stopwatch(d, "x"): ...` stores the elapsed seconds in `d["x"]`."""
    _sync()
    start = time.perf_counter()
    try:
        yield
    finally:
        _sync()
        out[key] = time.perf_counter() - start


class CallTimer:
    """Accumulate wall-clock time spent in some methods of an object.

    The methods are wrapped on the instance. Nested calls between wrapped methods
    (e.g. `batch_query` calling `query`) are counted once, by the outermost call.
    """

    def __init__(self, obj, method_names):
        self.elapsed = 0.0
        self._depth = 0
        for name in method_names:
            original = getattr(obj, name, None)
            if callable(original):
                setattr(obj, name, self._wrap(original))

    def _wrap(self, fn):
        def timed(*args, **kwargs):
            if self._depth:
                return fn(*args, **kwargs)
            self._depth += 1
            _sync()
            start = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                _sync()
                self.elapsed += time.perf_counter() - start
                self._depth -= 1
        return timed

    def reset(self):
        self.elapsed = 0.0
