# Adaptive Noise Canceller

An adaptive noise cancellation toolkit: NumPy reference implementations of
LMS, NLMS and RLS with a synthetic test bench, followed by a real-time-safe
C++17 core, an evaluation harness, an active noise control simulator and a
browser demo.

**Status:** Milestone 1 (Python reference and test bench) complete. See the
[Milestone 1 report](docs/milestone1.md) and [results table](docs/bench_results.md).

![Learning curves, case A](docs/figures/a_learning_curves.png)

## Quick start

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e "python[test,plot]"
pytest              # fast tests (also run in CI)
pytest -m slow      # full R = 100 bench runs
```

Linux / macOS: the same, but activate with `source .venv/bin/activate`.

## Usage

```python
from anc.reference import NLMS

f = NLMS(n_taps=32, mu=0.5, record_every=100)
e, y = f.process(d, x)     # d = primary (signal + noise), x = reference (noise)
w = f.weights              # current weights
hist = f.weight_history    # recorded weights, one row every 100 samples
```

## License

MIT. See [LICENSE](LICENSE).
