from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
import json
import math
from pathlib import Path
import tomllib
from typing import Any
import numpy as np

@dataclass
class TeensyParams:
    enforceEarlyLick: int = 1
    lickMax: int = 1
    waitForNextFrame: int = 0
    contingentStim: int = 0
    trigLen: int = 200
    respLen: int = 700
    valveLen: int = 500
    consumeLen: int = 1000
    outLen: int = 1000
    removeLen: int = 3000


@dataclass
class ExperimentConfig:
    # Teensy comms & display
    baud_rate: int = 115200
    serial_port: str = ""
    teensy_fs: int = field(default_factory=lambda: 10000)
    n_sec_disp: int = 10
    max_plot_points: int = 2000 # this is for decimating down the data for display

    # DAC volts to bit conversions
    dac_volt_range: tuple[float,float] = (0.0,5.0) # voltage range that dac is currently capable of
    dac_bit_range: tuple[float,float] = (0.0,4095.0) # typically 12 bit dac 

    # Experiment structure
    baseln: float = 5.0
    n_trials: int = 300

    # Piezo waveform parameters
    piezo_chan: int = 0
    pulse_type: int = 0  # 0=whale, 1=square, 2=rampup, 3=rampdown, 4=pyramid, 5=gauss
    pulse_len: int = 10  # ms
    pulse_intrvl: int = 0  # ms
    pulse_reps: int = 10

    # Opto parameters
    opto_chan: int = 1
    opto_amp: float = 2.38 
    opto_pulse_type: int = 5 # gaussian
    opto_len: int = 50  # ms

    # Trial distribution & ITI
    iti_len: tuple[float, float] = (7.0, 14.0)
    prcnt_go_p_alone: float = 0.5
    prcnt_go_p_opto: float = 0.5
    prcnt_opto: float = 0.5
    sig_amps: list[float] = field(default_factory=lambda: [1.0,2.0])
    prcnt_amps: list[float] = field(default_factory=lambda: [0.5,0.5])
    opto_times: list[int] = field(default_factory=lambda: [-200, -75, -50, -25])

    n_start_gomax: int = 5
    limit_repeats: bool = False
    n_repeats: int = 3
    n_resets: float = float("inf")
    just_go_after_reset: bool = False

    # Timeouts
    error_timeout_len: tuple[float, float] = (0.0, 0.0)
    fa_timeout_len: tuple[float, float] = (0.0, 0.0)

    # Pi Camera
    cam_enabled: bool = True
    cam_fps: int = 60
    cam_res: tuple[int, int] = (640, 480)
    cam_lores_res: tuple[int, int] = (320, 240)
    cam_preview_hz: int = 15
    cam_bitrate: int = 5_000_000

    tp: TeensyParams = field(default_factory=TeensyParams)

    @property
    def disp_len(self) -> int:
        return self.teensy_fs * self.n_sec_disp

    @property
    def plot_step(self) -> int:
        return max(1, self.disp_len // self.max_plot_points)


PARAMETER_CODES: dict[str, int] = {
    "enforceEarlyLick": 1,
    "lickMax": 2,
    "waitForNextFrame": 3,
    "contingentStim": 4,
    "trigLen": 5,
    "respLen": 6,
    "valveLen": 7,
    "consumeLen": 8,
    "outLen": 10,
    "removeLen": 11,
}


def format_config_lines(cfg: ExperimentConfig) -> list[str]:
    lines: list[str] = []
    for k, v in asdict(cfg).items():
        if k != "tp":
            lines.append(f"\n{k}: {v}")
    for k, v in asdict(cfg.tp).items():
        lines.append(f"\n{k}: {v}")
    return lines


def map_jm(x: float, in_min: float, in_max: float, out_min: float, out_max: float) -> float:
    return (x - in_min) * (out_max - out_min) / (in_max - in_min) + out_min


def has_n_repeats(trls: list[int], n: int) -> bool:
    """Returns True if any consecutive run in trls has length >= n."""
    if not trls or n <= 1:
        return bool(trls)
    run_len = 1
    for i in range(1, len(trls)):
        if trls[i] == trls[i - 1]:
            run_len += 1
            if run_len >= n:
                return True
        else:
            run_len = 1
    return False


def build_trial_pool(cfg: ExperimentConfig) -> tuple[list[int], dict[int, str]]:
    trls: list[int] = []
    ttype_dict: dict[int, str] = {}

    n_opto_trials = int(np.ceil(cfg.n_trials * cfg.prcnt_opto))
    for i, opto_t in enumerate(cfg.opto_times, start=1):
        for j, amp in enumerate(cfg.sig_amps, start=1):
            code = (i * 10) + j
            ttype_dict[code] = f"o:{opto_t},p:{amp}"
            n_tmp = int(
                np.ceil(
                    ((n_opto_trials * cfg.prcnt_go_p_opto) * cfg.prcnt_amps[j - 1])
                    / len(cfg.opto_times)
                )
            )
            trls.extend([code] * n_tmp)

    ttype_dict[100] = "opto alone"
    n_opto_alone = int(np.ceil(cfg.n_trials * (1.0 - cfg.prcnt_go_p_opto) * cfg.prcnt_opto))
    trls.extend([100] * n_opto_alone)

    n_nopto_trls = int(np.ceil(cfg.n_trials * (1.0 - cfg.prcnt_opto)))
    for i, amp in enumerate(cfg.sig_amps, start=1):
        ttype_dict[i] = f"p alone:{amp}"
        n_tmp = int(np.ceil((n_nopto_trls * cfg.prcnt_go_p_alone) * cfg.prcnt_amps[i - 1]))
        trls.extend([i] * n_tmp)

    ttype_dict[0] = "full catch"
    n_catch = int(
        np.ceil(cfg.n_trials * (1.0 - cfg.prcnt_go_p_alone) * (1.0 - cfg.prcnt_opto))
    )
    trls.extend([0] * n_catch)

    return trls, ttype_dict


_EXPERIMENT_COMMENTS: dict[str, str] = {
    "pulse_type": "0=whale, 1=square, 2=rampup, 3=rampdown, 4=pyramid, 5=gauss",
    "pulse_len": "ms",
    "pulse_intrvl": "ms",
    "opto_pulse_type": "0=whale, 1=square, 2=rampup, 3=rampdown, 4=pyramid, 5=gauss",
    "opto_len": "ms",
    "iti_len": "[min_sec, max_sec]",
    "error_timeout_len": "[min_sec, max_sec]",
    "fa_timeout_len": "[min_sec, max_sec]",
    "cam_res": "[width, height] for hardware H.264 recording",
    "cam_lores_res": "[width, height] for GUI preview",
    "cam_preview_hz": "Hz",
    "cam_bitrate": "bits/sec",
}

_TEENSY_COMMENTS: dict[str, str] = {
    "trigLen": "ms",
    "respLen": "ms",
    "valveLen": "ms",
    "consumeLen": "ms",
    "outLen": "ms",
    "removeLen": "ms",
}

_TWO_FLOAT_TUPLES = {
    "dac_volt_range",
    "dac_bit_range",
    "iti_len",
    "error_timeout_len",
    "fa_timeout_len",
}


def _format_toml_value(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        if math.isnan(val):
            return "nan"
        if math.isinf(val):
            return "inf" if val > 0 else "-inf"
        return repr(val)
    if isinstance(val, str):
        return json.dumps(val)
    if isinstance(val, (list, tuple)):
        return "[" + ", ".join(_format_toml_value(x) for x in val) + "]"
    raise TypeError(f"Unsupported TOML value type: {type(val).__name__}")


def _append_toml_field(lines: list[str], key: str, val: Any, comment: str | None = None) -> None:
    line = f"{key} = {_format_toml_value(val)}"
    if comment:
        line += f"  # {comment}"
    lines.append(line)


def format_config_toml(cfg: ExperimentConfig) -> str:
    """Serialize an ExperimentConfig (including TeensyParams) to TOML text."""
    lines: list[str] = [
        "# oh_behave_pypi experiment configuration",
        "# Edit values below; loaded at the start of each run.",
        "",
    ]

    groups: list[tuple[str, list[str]]] = [
        ("Teensy comms & display", ["baud_rate", "serial_port", "teensy_fs", "n_sec_disp", "max_plot_points"]),
        ("DAC volts to bit conversions", ["dac_volt_range", "dac_bit_range"]),
        ("Experiment structure", ["baseln", "n_trials"]),
        ("Piezo waveform parameters", ["piezo_chan", "pulse_type", "pulse_len", "pulse_intrvl", "pulse_reps"]),
        ("Opto parameters", ["opto_chan", "opto_amp", "opto_pulse_type", "opto_len"]),
        (
            "Trial distribution & ITI",
            [
                "iti_len",
                "prcnt_go_p_alone",
                "prcnt_go_p_opto",
                "prcnt_opto",
                "sig_amps",
                "prcnt_amps",
                "opto_times",
                "n_start_gomax",
                "limit_repeats",
                "n_repeats",
                "n_resets",
                "just_go_after_reset",
            ],
        ),
        ("Timeouts", ["error_timeout_len", "fa_timeout_len"]),
        (
            "Pi Camera",
            [
                "cam_enabled",
                "cam_fps",
                "cam_res",
                "cam_lores_res",
                "cam_preview_hz",
                "cam_bitrate",
            ],
        ),
    ]

    cfg_dict = asdict(cfg)
    for title, keys in groups:
        lines.append(f"# {title}")
        for key in keys:
            _append_toml_field(lines, key, cfg_dict[key], _EXPERIMENT_COMMENTS.get(key))
        lines.append("")

    lines.append("[teensy]")
    for key, val in cfg_dict["tp"].items():
        _append_toml_field(lines, key, val, _TEENSY_COMMENTS.get(key))
    lines.append("")
    return "\n".join(lines)


def save_config_file(cfg: ExperimentConfig, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(format_config_toml(cfg), encoding="utf-8")
    return target


def save_default_config(path: str | Path) -> Path:
    """Create a TOML configuration file populated with default ExperimentConfig values."""
    return save_config_file(ExperimentConfig(), path)


def _as_int(name: str, val: Any) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"Parameter '{name}' must be an integer, got {type(val).__name__}.")
    return int(val)


def _as_float(name: str, val: Any) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Parameter '{name}' must be a number, got {type(val).__name__}.")
    return float(val)


def _as_bool(name: str, val: Any) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"Parameter '{name}' must be a boolean (true/false), got {type(val).__name__}.")
    return val


def _as_float_pair(name: str, val: Any) -> tuple[float, float]:
    if not isinstance(val, (list, tuple)) or len(val) != 2:
        raise ValueError(f"Parameter '{name}' must be a 2-element list, e.g. [0.0, 5.0].")
    return (_as_float(f"{name}[0]", val[0]), _as_float(f"{name}[1]", val[1]))


def _as_int_pair(name: str, val: Any) -> tuple[int, int]:
    if not isinstance(val, (list, tuple)) or len(val) != 2:
        raise ValueError(f"Parameter '{name}' must be a 2-element integer list, e.g. [640, 480].")
    return (_as_int(f"{name}[0]", val[0]), _as_int(f"{name}[1]", val[1]))


def load_config_file(path: str | Path) -> ExperimentConfig:
    """Load and validate an ExperimentConfig from a TOML text file."""
    cfg_path = Path(path)
    with cfg_path.open("rb") as fh:
        raw = tomllib.load(fh)

    if not isinstance(raw, dict):
        raise ValueError("Configuration root must be a TOML table.")

    valid_tp_keys = {f.name for f in fields(TeensyParams)}
    valid_exp_keys = {f.name for f in fields(ExperimentConfig) if f.name != "tp"}

    raw_tp = raw.get("teensy", {})
    if not isinstance(raw_tp, dict):
        raise ValueError("Section [teensy] must be a TOML table.")

    unknown_top = set(raw.keys()) - valid_exp_keys - {"teensy"}
    if unknown_top:
        raise ValueError(f"Unknown configuration parameter(s): {', '.join(sorted(unknown_top))}")

    unknown_tp = set(raw_tp.keys()) - valid_tp_keys
    if unknown_tp:
        raise ValueError(f"Unknown [teensy] parameter(s): {', '.join(sorted(unknown_tp))}")

    defaults = ExperimentConfig()
    tp_defaults = TeensyParams()

    tp_kwargs: dict[str, int] = {}
    for key in valid_tp_keys:
        val = raw_tp[key] if key in raw_tp else getattr(tp_defaults, key)
        tp_kwargs[key] = _as_int(f"teensy.{key}", val)

    int_fields = {
        "baud_rate",
        "teensy_fs",
        "n_sec_disp",
        "max_plot_points",
        "n_trials",
        "piezo_chan",
        "pulse_type",
        "pulse_len",
        "pulse_intrvl",
        "pulse_reps",
        "opto_chan",
        "opto_pulse_type",
        "opto_len",
        "n_start_gomax",
        "n_repeats",
        "cam_fps",
        "cam_preview_hz",
        "cam_bitrate",
    }
    float_fields = {
        "baseln",
        "opto_amp",
        "prcnt_go_p_alone",
        "prcnt_go_p_opto",
        "prcnt_opto",
        "n_resets",
    }
    bool_fields = {"limit_repeats", "just_go_after_reset", "cam_enabled"}

    exp_kwargs: dict[str, Any] = {}
    for key in valid_exp_keys:
        val = raw[key] if key in raw else getattr(defaults, key)
        if key == "serial_port":
            if not isinstance(val, str):
                raise ValueError("Parameter 'serial_port' must be a string.")
            exp_kwargs[key] = val
        elif key in int_fields:
            exp_kwargs[key] = _as_int(key, val)
        elif key in float_fields:
            exp_kwargs[key] = _as_float(key, val)
        elif key in bool_fields:
            exp_kwargs[key] = _as_bool(key, val)
        elif key in _TWO_FLOAT_TUPLES:
            exp_kwargs[key] = _as_float_pair(key, val)
        elif key in {"cam_res", "cam_lores_res"}:
            exp_kwargs[key] = _as_int_pair(key, val)
        elif key in {"sig_amps", "prcnt_amps"}:
            if not isinstance(val, list) or not val:
                raise ValueError(f"Parameter '{key}' must be a non-empty list of numbers.")
            exp_kwargs[key] = [_as_float(f"{key}[{i}]", x) for i, x in enumerate(val)]
        elif key == "opto_times":
            if not isinstance(val, list):
                raise ValueError("Parameter 'opto_times' must be a list of integers.")
            exp_kwargs[key] = [_as_int(f"opto_times[{i}]", x) for i, x in enumerate(val)]

    cfg = ExperimentConfig(**exp_kwargs, tp=TeensyParams(**tp_kwargs))

    if cfg.teensy_fs <= 0 or cfg.n_sec_disp <= 0 or cfg.max_plot_points <= 0:
        raise ValueError("teensy_fs, n_sec_disp, and max_plot_points must be positive.")
    if cfg.n_trials < 0:
        raise ValueError("n_trials must be non-negative.")
    if len(cfg.sig_amps) != len(cfg.prcnt_amps):
        raise ValueError("sig_amps and prcnt_amps must have the same length.")
    if cfg.prcnt_opto > 0 and len(cfg.opto_times) == 0:
        raise ValueError("opto_times must be non-empty when prcnt_opto > 0.")
    if cfg.dac_volt_range[1] == cfg.dac_volt_range[0]:
        raise ValueError("dac_volt_range min and max cannot be equal.")
    if cfg.cam_fps <= 0 or cfg.cam_preview_hz <= 0 or cfg.cam_bitrate <= 0:
        raise ValueError("cam_fps, cam_preview_hz, and cam_bitrate must be positive.")
    if min(cfg.cam_res) <= 0 or min(cfg.cam_lores_res) <= 0:
        raise ValueError("cam_res and cam_lores_res dimensions must be positive.")
    if cfg.cam_lores_res[0] > cfg.cam_res[0] or cfg.cam_lores_res[1] > cfg.cam_res[1]:
        raise ValueError("cam_lores_res cannot exceed cam_res.")

    return cfg