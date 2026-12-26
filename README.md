# FortsBot: Behavior-Tree Macro-Strategy AI

[![CI](https://github.com/ggarembroo/forts-bot/actions/workflows/ci.yml/badge.svg)](https://github.com/ggarembroo/forts-bot/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

An open-source, modular, hardcoded macro-strategy bot for the 2D physics-based game **Forts**.

Unlike machine learning models that require massive datasets and lack transparency, **FortsBot** is built as an **Expert System** driven by a **Behavior Tree (BT)**. This architecture ensures high determinism, real-time debugging, and precise strategic control, allowing developers to craft and fine-tune complex build-orders, defense protocols, and aiming algorithms.

> **Platform:** Windows only. Input simulation uses the Win32 API (`ctypes.windll.user32`) and `pydirectinput`; the global kill-switch uses `keyboard` (admin rights required). Everything was tuned for a 3072×1920 capture region — see [Limitations](#-limitations--known-gotchas).

---

## 👁️ System Architecture

FortsBot follows a classic robotic paradigm: **Sense ➔ Think ➔ Act**.

```
    +--------------------------------------------------+
    |                    PC SCREEN                     |
    +--------------------------------------------------+
                             |  (Screen Capture via mss)
                             v
    +--------------------------------------------------+
    |            PERCEPTION (state_reader)             |
    |  - ROIs for Metal & Energy readouts              |
    |  - Image preprocessing (Gray, Scale, Threshold)  |
    |  - OCR Engine (Tesseract via pytesseract)        |
    |  - Optional YOLO model (mine build sites)        |
    +--------------------------------------------------+
                             |  (Current Game State)
                             v
    +--------------------------------------------------+
    |               DECISION (brain)                   |
    |  - Custom, lightweight Behavior Tree (BT)        |
    |  - Composite Nodes (Sequence, Selector)          |
    |  - Conditions (Metal/Energy checks, etc.)        |
    |  - Strategy Actions (Build Mine, Upgrade, etc.)  |
    +--------------------------------------------------+
                             |  (Action Commands)
                             v
    +--------------------------------------------------+
    |              EXECUTION (builder)                 |
    |  - Win32 ctypes / pydirectinput simulation       |
    |  - Structure building (node coordinates, drags)  |
    |  - Safe coordinate scaling and global kill switch|
    +--------------------------------------------------+
```

### 1. Perception (`state_reader.py`)
Uses high-performance screen capture (`mss`) to extract regions of interest (ROIs) from the game HUD. It processes these images using **OpenCV** (grayscale, upscaling, Otsu thresholding, morphological cleaning) and feeds them to **Tesseract OCR** via **pytesseract** to track:
*   **Metal Storage & Income** (e.g., `125 / 1000 (+4.2)`)
*   **Energy Storage & Income** (e.g., `2400 / 9000 (+35)`)
*   **Game Time & Phase** (detecting build-phase vs. combat-phase)

The OCR runs in a dedicated `multiprocessing.Process` worker; only the latest frame is kept (LIFO / frame-dropping). Tesseract is configured to read digits only (`--psm 7`, whitelist `0-9`).

**Optional YOLO vision:** a YOLOv8n model (`yolo_test/best.pt`, class `mine_build_site`) locates mine build sites on the captured frame. It is loaded lazily; if `ultralytics` or the weight file is missing, the reader logs an error and continues in **OCR-only mode**.

### 2. Decision Making (`brain.py`)
Utilizes an elegant object-oriented **Behavior Tree** representing the macro-strategy:
*   **Selectors (Fallback)**: Evaluate children until one succeeds (e.g., "Check emergency defenses first; if no emergency, execute normal build order").
*   **Sequences**: Evaluate children in order until one fails (e.g., "Verify metal is high AND energy is high AND space is available THEN build weapon upgrade").
*   **Action & Condition Nodes**: Interface directly with the perceived state and translate choices into execution goals.

### 3. Execution (`builder.py`)
Translates high-level decisions (e.g., `BuildWindTurbine`) into direct keyboard and mouse controls:
*   **DirectInput Simulation**: Utilizing `pydirectinput` when installed, with a raw Win32 `ctypes` fallback.
*   **Spatial Mapping**: Controls building on structural nodes (clicking, drawing structural beams, placing weapons, and aligning upgrade vectors).
*   **Failsafe Mechanics**: Pause or stop if the human operator moves the mouse to the corner of the screen, holds the emergency halt key (`Q`), or sends `Ctrl+C`.

---

## 📂 Project Directory Structure

```text
forts-bot/
│
├── main.py                  # Bot entry point (initializes modules & runs the game loop)
├── state_reader.py          # Screen capture, ROI extraction, OCR + optional YOLO
├── brain.py                 # Behavior Tree framework & strategic logic nodes
├── builder.py               # Win32 mouse/keyboard simulation and DirectInput clicks
├── dataset_capture.py       # Standalone tool: right-click saves a PNG into dataset/зеленка/
├── forts_repair_bot.py      # Independent legacy Repair Bot utility (HSV masking + clicks)
├── yolo_test/
│   ├── best.pt              # Trained YOLOv8n weights (6.2 MB, committed to the repo)
│   ├── check.py             # Run the model on PNGs placed next to it
│   ├── run_models.py        # Batch inference on yolo_test/test_imaige/
│   └── analyze_models.py    # Inspect training metadata / confidence stats
├── tests/test_smoke.py      # Smoke tests (no Tesseract / no game needed)
├── requirements.txt         # Python dependencies (derived from real imports)
├── .github/workflows/ci.yml # GitHub Actions CI
├── LICENSE                  # MIT
└── README.md
```

---

## 🛠️ Setup & Installation

### Prerequisites
1.  **Windows 10/11** (64-bit).
2.  **Python 3.8+** (CI checks 3.10 and 3.12; 64-bit recommended).
3.  **Tesseract OCR** (required — `state_reader.py` imports `pytesseract` and fails to start without it):
    *   **Windows**: install Tesseract (e.g. the UB Mannheim build). `state_reader.py` currently hardcodes the executable path as
        `C:\Program Files\Tesseract-OCR\tesseract.exe` (line 47). If yours is installed elsewhere, edit that line (or add Tesseract to `PATH` and clear the hardcoded path).
    *   Tesseract's own language data ships with the installer; only digit recognition (`eng` / default) is used.

### Dependencies

There is no lock file from the original development environment. `requirements.txt` lists what the code actually imports, with conservative minimum versions:

| Package | Used by | Notes |
|---|---|---|
| `mss` | `state_reader.py`, `dataset_capture.py`, `forts_repair_bot.py` | screen capture |
| `numpy`, `opencv-python` | everywhere | frame preprocessing / HSV masks |
| `pytesseract` | `state_reader.py` | needs the Tesseract CLI installed separately |
| `pyautogui` | `forts_repair_bot.py` only | legacy repair bot |
| `pydirectinput` | `builder.py`, `forts_repair_bot.py` | optional but recommended; raw `ctypes` fallback exists |
| `keyboard` | `main.py`, `forts_repair_bot.py` | global kill-switch; needs admin rights on Windows |
| `ultralytics` | `state_reader.py`, `yolo_test/*.py` | YOLO inference; pulls `torch`, `opencv`, `numpy` (`analyze_models.py` imports `torch` directly) |

**EasyOCR is not used by the current code.** The README used to mention it as an alternative OCR engine, but there are no `easyocr` imports anywhere in the repository — only Tesseract/pytesseract.

### Installation

```bash
# Clone the repository
git clone https://github.com/ggarembroo/forts-bot.git
cd forts-bot

# Create and activate a virtual environment
python -m venv .venv
# Windows (cmd/PowerShell):
.venv\Scripts\activate

# Install required Python packages
pip install -r requirements.txt
```

> If you only need OCR mode and want a lighter install, install everything except `ultralytics` — `state_reader.py` will log "vision disabled; continuing in OCR-only mode".

### Models & weights

*   **`yolo_test/best.pt`** — the only model weight shipped in the repo (≈6.2 MB, YOLOv8n, 1 class: `mine_build_site`). Loaded via `YOLO_MODEL_PATH = "yolo_test/best.pt"`, a path relative to the working directory, so start the bot from the repository root. `ultralytics` may download its own auxiliary assets on first use (network needed once, or pre-populate its cache).
*   **Tesseract traineddata** — installed with Tesseract itself.
*   `yolo_test/test_imaige/` (test screenshots) and `yolo_test/best_test/` (inference output) are **not** in the repo (see `.gitignore`); drop your own PNGs there for `run_models.py` / `analyze_models.py`.

---

## 🚀 How to Run

1.  Start your **Forts** game in Windowed or Borderless Fullscreen mode.
2.  Launch the bot entry point from an **Administrator** terminal (needed for `keyboard` and `pydirectinput` to simulate hardware signals):
    ```bash
    python main.py
    ```
    Optional window arguments (defaults are a 3072×1920 region at the top-left corner):
    ```bash
    python main.py --window_left 0 --window_top 0 --window_width 3072 --window_height 1920
    ```
3.  **To Stop the Bot**: Hold down the **`Q`** key, slide the mouse cursor quickly to any corner of the screen, or press `Ctrl+C`.
4.  Runtime logs are written to `fortsbot_runtime.log`.

### Auxiliary tools

*   **Dataset capture** — `python dataset_capture.py [--top Y --left X --width W --height H]`. Right-click saves the captured region as a colour PNG into `dataset/зеленка/`; press `Q` to exit. Windows-only (uses `GetAsyncKeyState`).
*   **Legacy repair bot** — `python forts_repair_bot.py` (high-speed HSV masking + clicking; includes an interactive HSV tuner).
*   **YOLO checks** — put PNGs into `yolo_test/` and run `python yolo_test/check.py`, or into `yolo_test/test_imaige/` and run `python yolo_test/run_models.py` / `analyze_models.py`.

---

## ✅ Tests & CI

GitHub Actions (`.github/workflows/ci.yml`) runs on every push/PR to `main` (Python 3.10 and 3.12):

1. `python -m py_compile *.py yolo_test/*.py tests/*.py` — byte-compile check for every script.
2. `python -m unittest discover -s tests -v` — smoke tests for the behavior-tree primitives, `GameState` defaults and `preprocess_roi` (OpenCV only; no Tesseract, no game window, no GPU, no Windows APIs).

Run the same checks locally:

```bash
python -m py_compile *.py yolo_test/*.py tests/*.py
python -m unittest discover -s tests -v
```

There are **no automated end-to-end tests** for the real game loop: it needs Windows, Tesseract, a Forts window and synthetic input, which CI cannot provide. Treat changes to ROIs, coordinates and the behavior tree as manual-test-only.

---

## ⚠️ Limitations & known gotchas

*   **Windows only.** `builder.py` calls `ctypes.windll.user32` directly; `keyboard`/`pydirectinput` require elevated privileges for global hooks and DirectInput events.
*   **Hardcoded HUD geometry.** `GameStateReader` reads fixed pixel ROIs defined for a **3072×1920** capture region (`metal_value`, `metal_income`, `energy_value`, `energy_income`, `game_time` in `state_reader.py`). The `--window_*` arguments only move/resize the captured region; ROIs are not recalculated for other resolutions, so other setups need manual recalibration.
*   **Hardcoded Tesseract path** (`C:\Program Files\Tesseract-OCR\tesseract.exe`).
*   **OCR is digit-only** (`--psm 7`, whitelist `0-9`) and requires at least two successfully parsed fields for `GameState.is_valid = True`; income is parsed as integer digits (no decimals).
*   **YOLO is optional and single-class** (`mine_build_site`), throttled to one inference per 0.5 s. Without `ultralytics`/weights there is no mine-site detection.
*   **Research prototype quality:** macro logic and build coordinates are hardcoded for a specific layout; no lock file; no end-to-end tests. Use offline / sandbox matches only.

---

## 📝 Roadmap & Contribution

We are building a highly capable, modular, and fair-play offline/sandbox practice bot. Contributions are highly welcome!
- [ ] Add coordinate calibration tools for different screen resolutions (1080p, 1440p).
- [ ] Build a visual debugger overlay showing the active branch of the Behavior Tree.
- [ ] Create pre-configured macro templates (e.g., "Laser Rush", "Howitzer Spam", "Turtle Defense").
- [ ] Implement advanced structural building (physics validation, beam angles, armor layer drawing).

---

## ⚖️ License & Fair Play

This project is licensed under the **MIT License** — see [`LICENSE`](LICENSE). This software is built strictly for **educational purposes, offline sandbox testing, and AI research**. Do not use this tool in online matchmaking, as it violates the multiplayer terms of service of most platforms and games.
