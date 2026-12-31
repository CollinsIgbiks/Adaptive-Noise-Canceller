# Adaptive Noise Canceller

An adaptive noise cancellation toolkit: NumPy reference implementations of
LMS, NLMS and RLS with a synthetic test bench, followed by a real-time-safe
C++17 core, an evaluation harness, an active noise control simulator and a
browser demo.

**Status:** Milestones 1 (Python reference), 2 (C++ core) and 3 (evaluation on real
speech and noise) complete. Reports: [Milestone 1](docs/milestone1.md),
[Milestone 2](docs/milestone2.md), [Milestone 3](docs/milestone3.md).

## Results

96 simulated recordings of real speech in car, washing room, cafeteria and street
noise, cleaned with 256-tap filters:

| | SNR gain | PESQ | STOI | CPU per sample |
|---|---|---|---|---|
| Unprocessed | - | 1.76 | 0.748 | - |
| LMS | 5.7 dB | 2.02 | 0.849 | 0.26 us |
| NLMS | 5.5 dB | 2.01 | 0.847 | 0.44 us |
| **RLS** | **8.9 dB** | **2.31** | **0.902** | 82 us |

![SNR gain by noise and room](docs/figures/comparison_by_noise.png)

What limits the filters, and when they fail: [Milestone 3 report](docs/milestone3.md).
Speech: LibriSpeech (CC BY 4.0). Noise: DEMAND (CC BY-SA 3.0). [Credits](docs/datasets.md).

## Quick start
Installing compiles the C++ core, so you need a C++17 compiler (see [C++ core](#c-core)).
Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e "python[test,plot,eval]"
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
The C++ filters have the same interface and are much faster for LMS and NLMS:

```python
from anc.cpp import NLMS

f = NLMS(n_taps=256, mu=0.5, dtype="float32")   # or "float64" (default)
e, y = f.process(d, x)
```

After changing C++ code, run `pip install -e "python[test,plot]"` again.
## C++ core

`cpp/` holds the C++17 library: `anc::LMS`, `anc::NLMS` and `anc::RLS` for
`float` and `double`, behind one streaming interface. Its output matches the
NumPy reference to about 1e-15, and the processing calls never allocate.
Details: [Milestone 2 report](docs/milestone2.md).

Build and test. Requires CMake 3.20 or newer and a C++17 compiler (on Windows,
the Visual Studio Build Tools with "Desktop development with C++"):

```powershell
cmake -S cpp -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

Usage:

```cpp
#include "anc/lms.hpp"

anc::NLMS<float> f(32, 0.5f);                 // 32 taps, mu = 0.5
// per audio block: d = primary, x = reference, e = cleaned signal
f.process(d.data(), x.data(), e.data(), nullptr, d.size());
const float* w = f.weights();                 // current weights (32 values)
```

## License

MIT. See [LICENSE](LICENSE).