# oh_behave_pypi

A dark-themed Python behavioral control and telemetry suite for head-fixed sensory detection and optogenetics experiments using a **Teensy 4.1** microcontroller and optional **Raspberry Pi Camera**.

> **Note:** This project is an **AI-assisted port of a MATLAB behavioral control application to Python** (PySide6 + PyQtGraph), redesigned and optimized for running on a Raspberry Pi (`aarch64` Linux) as well as desktop workstations.

---

## Features

- **Main Behavioral Controller GUI (`OhBehaveWindow`)**
  - **Data Tab**: Real-time 8-channel telemetry viewer (`Bar Code`, `Frames`, `Reward Valve`, `Remove Valve`, `Wheel`, `Opto`, `Piezo`, `Licks`) with min-max binned decimation optimized for high-rate (5–10 kHz) streaming on Raspberry Pi.
  - **Live Behavioral Feedback**: Semantic trial outcome indicators (`HIT`, `MISS`, `CW`, `FA`, `EL`), session KPI tiles (`Trials`, `Hit Rate`, `FA Rate`), horizontal performance bar chart, and live psychometric curve (`P(hit)` vs. stimulus amplitude).
  - **Session & Hardware Controls**: `Detect`, `Pair`, and `Live` run modes, manual reward pulse and solenoid valve open/close controls, session notes saved with each run, and a prominent **Configuration** card showing the currently loaded `.json` / `.toml` preset (or `Default parameters loaded`).
  - **Camera Tab**: Dual-stream Raspberry Pi Camera preview (`picamera2`) with zoom (`25%–200%` / `Fit`), recording resolution and FPS selectors, live recording/preview status indicator, and hardware H.264 capture.
- **Experiment Configuration & Preview GUI (`ConfigWindow`)**
  - Launched from the main GUI (**⚙ Configure Experiment...**) or standalone.
  - Exposes all parameters in `ExperimentConfig` and `TeensyParams` across 4 tabs (*Experiment & Trials*, *Waveforms*, *Teensy Params*, *Hardware & Display*).
  - **Live Interactive Visualizations**:
    - **Waveform Shapes (Piezo & Opto)**: Full trial pulse trains (across all stimulus amplitudes and opto offsets) or single-pulse overlays matching the Teensy firmware lookup tables, with toggleable response window (`tp.respLen`) overlay and an external legend.
    - **ITI Distribution**: Simulated per-trial ITI histogram with expected uniform overlay, optional FA/Error timeout markers, and estimated session duration.
    - **Condition ID Across Time**: Color-coded trial sequence timeline across estimated session time (minutes/seconds) or trial index, with hover inspection, `n_start_gomax` warm-up highlighting, repeat-limit warnings, and reseed controls.
  - **Preset Management**: Load and save configurations as `.json` or `.toml`.
- **Teensy 4.1 Firmware (`firmware/oh_behave_pypi/`)**
  - 10 kHz hardware timer interrupt state machine (`GO`, `NOGO`, `REWARD`, `REMOVEREWARD`, `TRIALEND`, `TRIGGER`, valve states).
  - Synchronized 4-channel 12-bit SPI DAC waveform generator supporting 6 pulse shapes (`0=Whale`, `1=Square`, `2=Ramp Up`, `3=Ramp Down`, `4=Pyramid`, `5=Gaussian`).
  - Hardware-entropy 32-bit synchronization barcode generator and 26-byte XOR-checksummed binary USB serial telemetry.

---

## Project Structure

```text
oh_behave_pypi/
├── main.py                              # Application entry point
├── pyproject.toml                       # Python project & dependency specification
├── read_data                            # Example NumPy reader for data_stream.bin
├── firmware/
│   └── oh_behave_pypi/
│       ├── oh_behave_pypi.ino           # Teensy 4.1 Arduino/Teensyduino sketch
│       └── waveTable.h                  # 50-sample asymCos (Whale) & Gaussian LUTs
└── src/oh_behave_pypi/
    ├── config.py                        # ExperimentConfig, TeensyParams, trial pool, TOML I/O
    ├── preview.py                       # Waveform generator, session simulator, validation, JSON I/O
    ├── teensy_io.py                     # Binary serial reader, binned traces, sync logging
    ├── camera_io.py                     # Pi Camera dual-stream H.264 recording & preview
    ├── task_runner.py                   # Trial state-machine loop & data logging thread
    ├── ui_window.py                     # Main PySide6/PyQtGraph GUI (Data & Camera tabs)
    └── config_window.py                 # Separate configuration editor & visualization GUI
```

---

## Installation

### Requirements
- **Python**: `>= 3.11` (compatible with Raspberry Pi OS Bookworm Python 3.11 and Trixie / desktop Python 3.13+)
- **Core dependencies** (managed in `pyproject.toml`): `PySide6`, `pyqtgraph`, `numpy`, `pyserial`
- **Optional (Raspberry Pi Camera)**: `python3-picamera2` and `python3-libcamera` installed via `apt` (if unavailable on macOS/desktop Linux, the app still runs normally with camera capture gracefully disabled).

### Setup on Raspberry Pi (with Pi Camera)
`picamera2` and `libcamera` are system `apt` packages compiled against `/usr/bin/python3`, so the virtual environment must use the system Python with `--system-site-packages`:

```bash
sudo apt update
sudo apt install -y python3-picamera2 python3-libcamera libxcb-cursor0

rm -rf .venv
uv venv --python /usr/bin/python3 --system-site-packages
uv sync
```

Verify the camera is visible inside `.venv` (and that `uv run` preserves it):
```bash
uv run python -c "from picamera2 import Picamera2; print(Picamera2.global_camera_info())"
```

### Setup on macOS / Desktop Linux (without Pi Camera)
```bash
uv sync
```

### Firmware Setup (Teensy 4.1)
Open `firmware/oh_behave_pypi/oh_behave_pypi.ino` in Arduino IDE / Teensyduino with the following libraries installed:
- `CircularBuffer`
- `SPI`
- `Entropy`

Upload to a Teensy 4.1 board.

---

## Usage

### Launch the Main Controller
```bash
uv run main.py
```

1. Select the Teensy serial port in the top bar and click **Connect**.
2. Choose an output directory with **Save Folder...**.
3. Click **⚙ Configure Experiment...** to inspect/edit parameters, preview waveforms/ITIs/trial sequences, or load a `.json` / `.toml` config file, then click **Apply & Close**.
4. Enter a **Run ID Prefix**, choose a **Run Type**, toggle **Record Pi Camera Video** if desired, and click **▶ Begin**:
   - **Detect**: Go/No-Go detection task (delivers reward on `Hit` trials).
   - **Pair**: Pairing/shaping task (delivers reward on all Go trials).
   - **Live**: Live telemetry streaming without saving files to disk.

### Launch the Configuration & Preview GUI Standalone
You can design protocols, preview waveforms/ITI/condition timelines, and save `.json` or `.toml` presets without connecting to hardware:
```bash
.venv/bin/python -m oh_behave_pypi.config_window
```

---

## Saved Session Files

For **Detect** and **Pair** runs, a timestamped folder `<Save Folder>/<RunID>_YYYY-MM-DD_THH-MM-SS/` is created containing:

| File | Description |
| :--- | :--- |
| `data_stream.bin` | Raw 26-byte little-endian binary telemetry frames streamed from the Teensy |
| `teensy_sync.csv` | `loopNum,boottime_ns` pairs mapping Teensy loop counts to host `CLOCK_BOOTTIME` |
| `data_notes.csv` | Run metadata, flattened configuration, per-trial timestamps/conditions/outcomes, and operator notes |
| `config.toml` | Exact `ExperimentConfig` + `[teensy]` parameters snapshot used for the run |
| `video.h264` | Hardware-encoded H.264 video stream *(when Pi Camera recording is enabled)* |
| `video_pts.txt` | Per-frame presentation timestamps *(when Pi Camera recording is enabled)* |
| `video_sync.csv` | First-frame and recording-start `CLOCK_BOOTTIME` timestamps for aligning video with `teensy_sync.csv` |

### Reading `data_stream.bin` in Python
```python
import numpy as np

dtype = np.dtype([
    ("sync0", "u1"), ("sync1", "u1"),       # 0xAA, 0x55
    ("loopNum", "<u4"), ("frameNum", "<u4"),
    ("stateNum", "<u2"), ("outcomeNum", "<u2"),
    ("val0", "<u2"), ("val1", "<u2"),       # 12-bit DAC outputs (0–4095)
    ("lick", "<i2"), ("wheel", "<u2"),
    ("v1State", "u1"), ("v2State", "u1"),
    ("barcode", "u1"), ("checksum", "u1"),  # XOR of payload bytes [2:-1]
])
data = np.fromfile("data_stream.bin", dtype=dtype)
```

---

## Teensy Serial Command Reference

Commands sent from host to Teensy are ASCII angle-bracketed packets:

- **Waveform setup**: `<W, channel, waveType, dur_ms, amp_12bit, ipi_ms, reps, baseline_ms>`
  - `waveType`: `0=Whale`, `1=Square`, `2=Ramp Up`, `3=Ramp Down`, `4=Pyramid`, `5=Gaussian`
- **Parameter update**: `<P, paramCode, value>` (synced automatically on connect and config apply)
- **State transition**: `<S, stateCode>`
  - `0=IDLE`, `1=RESET`, `2=GO`, `3=NOGO`, `5=VALVE1_OPEN`, `6=VALVE1_CLOSE`, `7=TRIGGER`, `8=REWARD`, `13=VALVE2_OPEN`, `14=VALVE2_CLOSE`
