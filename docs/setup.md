# Setup Guide

## Prerequisites

| Requirement   | Tested version  | Notes                                  |
| ------------- | --------------- | -------------------------------------- |
| Ubuntu        | 22.04 / 24.04   | Other Debian-based distros likely work |
| Python        | 3.12.3          | Must be ≥ 3.10                         |
| GCC / G++     | ≥ 11            | Required by NS-3                       |
| CMake         | ≥ 3.13          | Required by NS-3                       |
| Git           | any             |                                        |
| pip           | ≥ 23            |                                        |

---

## 1. System Dependencies

```bash
sudo apt update && sudo apt install -y \
    g++ cmake ninja-build ccache \
    python3-dev python3-pip \
    libgsl-dev libsqlite3-dev \
    libxml2-dev libgtk-3-dev \
    git
```

---

## 2. Clone the Repository

```bash
git clone <your-repo-url> project
cd project
```

---

## 3. NS-3 Setup

NS-3 is already cloned at `ns-3-dev/`. If you need to re-clone it:

```bash
git clone https://gitlab.com/nsnam/ns-3-dev.git ns-3-dev
```

### Copy custom simulation files into NS-3 scratch

```bash
mkdir -p ns-3-dev/scratch/wifi-spectrum
cp ns3-dev-backup/* ns-3-dev/scratch/wifi-spectrum/
```

### Configure and build NS-3

```bash
cd ns-3-dev
./ns3 configure --enable-examples --build-profile=optimized
./ns3 build
cd ..
```

> **Note**: The build takes 10–20 minutes on first run. Subsequent incremental builds are fast.

### Verify NS-3 is working

First run the full NS-3 module test suite to confirm all modules built correctly:

```bash
cd ns-3-dev
python3 test.py --no-build
cd ..
```

This runs all built-in NS-3 unit and system tests. A healthy output ends with a summary like:
```
800 of 800 tests passed (800 passed, 0 skipped, 0 failed, 0 crashed, 0 valgrind errors)
```

> **Note**: `--no-build` skips rebuilding since we already ran `./ns3 build`. Omit it if you want a combined build + test.

Then run the existing 802.11ax example to confirm the Wi-Fi HE modules specifically are healthy:

```bash
cd ns-3-dev
./ns3 run wifi-he-network
cd ..
```

You should see per-STA throughput printed to stdout with no errors.

---

## 4. Python Environment

### Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Install Python dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Verify key packages

```bash
python - <<'EOF'
import gymnasium, torch, tyro, tensorboard
print("Gymnasium:  ", gymnasium.__version__)
print("PyTorch:    ", torch.__version__)
print("tyro:       ", tyro.__version__)
print("CUDA:       ", torch.cuda.is_available())
EOF
```

Expected output (versions may differ):
```
Gymnasium:   0.29.1
PyTorch:     2.9.1
tyro:        0.9.0
CUDA:        False
```

---

## 5. Validate the Full Pipeline

Run the pytest suite to confirm all components are working:

```bash
source .venv/bin/activate
pytest tests/ -v
```

The suite covers the Gymnasium environment contract, reward calculation, and NS-3 communication. All tests should pass.

To run just the lightweight (no NS-3) tests:

```bash
pytest tests/test_reward.py tests/test_gymnasium_env.py -v
```

---

## 6. Generate Plots

After running evaluations (see `final_docs/experiments.md`), generate figures from saved results:

```bash
python3 scripts/make_plots.py
```

Outputs are written to `experiments/results/plots/`.

---

## 7. Syncing NS-3 Changes Back to Backup

After editing files in `ns-3-dev/scratch/wifi-spectrum/`, back them up before committing:

```bash
cp ns-3-dev/scratch/wifi-spectrum/*.cc ns3-dev-backup/
cp ns-3-dev/scratch/wifi-spectrum/*.h  ns3-dev-backup/
cp ns-3-dev/scratch/wifi-spectrum/CMakeLists.txt ns3-dev-backup/
git add ns3-dev-backup/
git commit -m "chore: sync ns3 scratch files"
```

---

## Directory Summary After Setup

```
project/
├── ns-3-dev/scratch/wifi-spectrum/   ← working C++ files (not in git)
├── ns3-dev-backup/                   ← git-tracked backup of above
├── python/                           ← Gymnasium env + RL agents
├── scripts/                          ← train, sweep, evaluate, make_plots
├── experiments/                      ← logs, models, results (generated)
├── final_docs/                       ← cleaned reference documentation
└── .venv/                            ← Python virtual environment (not in git)
```

---

## Troubleshooting

### NS-3 build fails: `error: 'auto' not allowed in function prototype`
Ensure GCC ≥ 11: `gcc --version`. Install with `sudo apt install g++-11`.

### `ModuleNotFoundError: No module named 'gymnasium'`
Activate the virtual environment first: `source .venv/bin/activate`.

### NS-3 subprocess hangs on `env.reset()`
The C++ binary is likely not flushing stdout. Ensure every `std::cout` output in `wifi-spectrum-env.cc` is followed by `std::cout << std::flush` or `std::endl`.

### `./ns3 run wifi-spectrum-env` reports "target not found"
The custom files may not have been copied. Re-run:
```bash
cp ns3-dev-backup/* ns-3-dev/scratch/wifi-spectrum/
cd ns-3-dev && ./ns3 build
```
