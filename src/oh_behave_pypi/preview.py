from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import random
from typing import Any

import numpy as np

from oh_behave_pypi.config import (
    ExperimentConfig,
    TeensyParams,
    build_trial_pool,
    has_n_repeats,
    map_jm,
)

# Exact 50-sample lookup tables from firmware/oh_behave_pypi/waveTable.h
ASYM_COS_TABLE = np.array(
    [
        0, 385, 839, 1411, 2044, 2678, 3250, 3703, 3995, 4095,
        4095, 4089, 4070, 4038, 3995, 3939, 3871, 3793, 3703, 3604,
        3494, 3376, 3250, 3116, 2975, 2829, 2678, 2523, 2365, 2205,
        2044, 1883, 1724, 1566, 1411, 1260, 1113, 973, 839, 713,
        594, 485, 385, 296, 217, 150, 94, 50, 19, 0,
    ],
    dtype=np.float64,
)

GAUSS_TABLE = np.array(
    [
        0, 12, 22, 39, 62, 96, 143, 208, 294, 406,
        548, 724, 937, 1186, 1472, 1788, 2128, 2481, 2834, 3171,
        3477, 3735, 3931, 4053, 4095, 4053, 3931, 3735, 3477, 3171,
        2834, 2481, 2128, 1788, 1472, 1186, 937, 724, 548, 406,
        294, 208, 143, 96, 62, 39, 22, 12, 5, 0,
    ],
    dtype=np.float64,
)

WAVE_TYPE_NAMES: dict[int, str] = {
    0: "Whale (Asym Cos)",
    1: "Square",
    2: "Ramp Up",
    3: "Ramp Down",
    4: "Pyramid",
    5: "Gaussian",
}


def generate_single_pulse(
    pulse_type: int,
    pulse_len_ms: int,
    amp_v: float,
    fs: int = 10000,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a single stimulus pulse matching Teensy waveWrite() shapes.

    Returns:
        (t_ms, y_volts) where t_ms spans [0, pulse_len_ms] in milliseconds.
    """
    if pulse_len_ms <= 0:
        return np.array([0.0], dtype=np.float64), np.array([0.0], dtype=np.float64)

    eff_fs = max(100, int(fs))
    n_samples = max(2, int(round((pulse_len_ms / 1000.0) * eff_fs)))
    # Cap visualization sample count for very long pulses while preserving shape detail
    if n_samples > 4000:
        n_samples = 4000

    t_ms = np.linspace(0.0, float(pulse_len_ms), n_samples, dtype=np.float64)

    if pulse_type == 0:  # Whale (asymCos lookup table)
        phase = np.linspace(0.0, len(ASYM_COS_TABLE) - 1, n_samples, dtype=np.float64)
        norm = np.interp(phase, np.arange(len(ASYM_COS_TABLE)), ASYM_COS_TABLE) / 4095.0
        y = norm * amp_v
    elif pulse_type == 1:  # Square
        y = np.full(n_samples, float(amp_v), dtype=np.float64)
    elif pulse_type == 2:  # Ramp up
        y = np.linspace(0.0, float(amp_v), n_samples, dtype=np.float64)
    elif pulse_type == 3:  # Ramp down
        y = np.linspace(float(amp_v), 0.0, n_samples, dtype=np.float64)
    elif pulse_type == 4:  # Pyramid
        half = n_samples // 2
        up = np.linspace(0.0, float(amp_v), max(1, half), dtype=np.float64)
        down = np.linspace(float(amp_v), 0.0, max(1, n_samples - half), dtype=np.float64)
        y = np.concatenate([up, down])
    elif pulse_type == 5:  # Gaussian lookup table
        phase = np.linspace(0.0, len(GAUSS_TABLE) - 1, n_samples, dtype=np.float64)
        norm = np.interp(phase, np.arange(len(GAUSS_TABLE)), GAUSS_TABLE) / 4095.0
        y = norm * amp_v
    else:
        y = np.zeros(n_samples, dtype=np.float64)

    return t_ms, y


def generate_pulse_train(
    pulse_type: int,
    pulse_len_ms: int,
    pulse_intrvl_ms: int,
    pulse_reps: int,
    amp_v: float,
    offset_ms: float = 0.0,
    fs: int = 10000,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a full multi-pulse stimulus train in milliseconds relative to t=0."""
    reps = max(0, int(pulse_reps))
    if reps == 0 or pulse_len_ms <= 0:
        return np.array([offset_ms], dtype=np.float64), np.array([0.0], dtype=np.float64)

    # Reduce per-pulse points when many reps are requested so plotting stays snappy
    max_pts_per_pulse = max(20, min(400, 8000 // max(1, reps)))
    eff_fs = min(max(100, int(fs)), int(round(max_pts_per_pulse * 1000.0 / max(1, pulse_len_ms))))
    t_single, y_single = generate_single_pulse(pulse_type, pulse_len_ms, amp_v, fs=eff_fs)

    t_parts: list[np.ndarray] = [np.array([offset_ms], dtype=np.float64)]
    y_parts: list[np.ndarray] = [np.array([0.0], dtype=np.float64)]

    cursor = float(offset_ms)
    ipi = max(0.0, float(pulse_intrvl_ms))
    for rep_idx in range(reps):
        t_parts.append(cursor + t_single)
        y_parts.append(y_single)
        cursor += float(pulse_len_ms)
        t_parts.append(np.array([cursor], dtype=np.float64))
        y_parts.append(np.array([0.0], dtype=np.float64))
        if rep_idx < reps - 1 and ipi > 0:
            cursor += ipi
            t_parts.append(np.array([cursor], dtype=np.float64))
            y_parts.append(np.array([0.0], dtype=np.float64))

    return np.concatenate(t_parts), np.concatenate(y_parts)


def compute_max_repeat_streak(trls: list[int]) -> int:
    if not trls:
        return 0
    best = 1
    cur = 1
    for i in range(1, len(trls)):
        if trls[i] == trls[i - 1]:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 1
    return best


@dataclass
class SessionSimulation:
    trial_codes: list[int]
    ttype_dict: dict[int, str]
    iti_seconds: np.ndarray
    trial_onset_times_s: np.ndarray
    estimated_duration_s: float
    pool_size: int
    n_start_gomax_applied: int
    repeat_limit_failed: bool = False
    max_repeat_streak: int = 0
    warnings: list[str] = field(default_factory=list)


def validate_config(cfg: ExperimentConfig) -> list[str]:
    """Return human-readable validation warnings for the current config."""
    warnings: list[str] = []

    if cfg.iti_len[0] > cfg.iti_len[1]:
        warnings.append(f"ITI min ({cfg.iti_len[0]}s) > max ({cfg.iti_len[1]}s).")
    if cfg.error_timeout_len[0] > cfg.error_timeout_len[1]:
        warnings.append(
            f"Error timeout min ({cfg.error_timeout_len[0]}s) > max ({cfg.error_timeout_len[1]}s)."
        )
    if cfg.fa_timeout_len[0] > cfg.fa_timeout_len[1]:
        warnings.append(
            f"FA timeout min ({cfg.fa_timeout_len[0]}s) > max ({cfg.fa_timeout_len[1]}s)."
        )
    if cfg.dac_volt_range[0] >= cfg.dac_volt_range[1]:
        warnings.append("DAC volt range min must be < max.")
    if cfg.dac_bit_range[0] >= cfg.dac_bit_range[1]:
        warnings.append("DAC bit range min must be < max.")

    if len(cfg.sig_amps) == 0:
        warnings.append("sig_amps is empty (no piezo amplitudes defined).")
    if len(cfg.sig_amps) != len(cfg.prcnt_amps):
        warnings.append(
            f"Length mismatch: sig_amps ({len(cfg.sig_amps)}) != prcnt_amps ({len(cfg.prcnt_amps)})."
        )
    elif cfg.prcnt_amps:
        amp_sum = sum(cfg.prcnt_amps)
        if not math.isclose(amp_sum, 1.0, abs_tol=1e-3):
            warnings.append(f"prcnt_amps sums to {amp_sum:.3f} (expected 1.0).")

    if len(cfg.sig_amps) >= 10:
        warnings.append("10+ sig_amps can collide with condition ID encoding (i*10 + j).")
    if len(cfg.opto_times) >= 10:
        warnings.append("10+ opto_times can collide with opto-alone condition ID (100).")

    vmin, vmax = cfg.dac_volt_range
    if vmin < vmax:
        for amp in cfg.sig_amps:
            if amp < vmin or amp > vmax:
                warnings.append(f"Piezo amp {amp} V is outside DAC volt range [{vmin}, {vmax}] V.")
                break
        if cfg.opto_amp < vmin or cfg.opto_amp > vmax:
            warnings.append(
                f"Opto amp {cfg.opto_amp} V is outside DAC volt range [{vmin}, {vmax}] V."
            )

    if cfg.opto_times and cfg.prcnt_opto > 0 and cfg.prcnt_go_p_opto > 0:
        min_opto = min(cfg.opto_times)
        min_iti_ms = min(cfg.iti_len) * 1000.0
        if min_iti_ms + min_opto < 0:
            warnings.append(
                f"Min ITI ({min_iti_ms:.0f} ms) + earliest opto_time ({min_opto} ms) < 0; "
                "opto onset will clamp to 0 ms."
            )

    if cfg.piezo_chan == cfg.opto_chan:
        warnings.append(f"piezo_chan and opto_chan are both set to channel {cfg.piezo_chan}.")

    if cfg.cam_lores_res[0] > cfg.cam_res[0] or cfg.cam_lores_res[1] > cfg.cam_res[1]:
        warnings.append(
            f"cam_lores_res {cfg.cam_lores_res} exceeds cam_res {cfg.cam_res}."
        )
    if cfg.cam_fps <= 0 or cfg.cam_preview_hz <= 0 or cfg.cam_bitrate <= 0:
        warnings.append("Camera FPS, preview Hz, and bitrate must be positive.")

    return warnings


def simulate_session(
    cfg: ExperimentConfig,
    seed: int | None = None,
    max_shuffle_attempts: int = 2000,
) -> SessionSimulation:
    """Simulate trial pool generation, shuffling, ITI sampling, and estimated timestamps."""
    warnings = validate_config(cfg)
    rng = random.Random(seed)

    if len(cfg.sig_amps) != len(cfg.prcnt_amps):
        return SessionSimulation(
            trial_codes=[],
            ttype_dict={},
            iti_seconds=np.array([], dtype=np.float64),
            trial_onset_times_s=np.array([], dtype=np.float64),
            estimated_duration_s=float(cfg.baseln),
            pool_size=0,
            n_start_gomax_applied=0,
            repeat_limit_failed=False,
            max_repeat_streak=0,
            warnings=warnings,
        )

    trls, ttype_dict = build_trial_pool(cfg)
    pool_size = len(trls)

    rng.shuffle(trls)
    repeat_limit_failed = False
    if cfg.limit_repeats and trls:
        if cfg.n_repeats <= 1:
            repeat_limit_failed = True
            warnings.append("limit_repeats with n_repeats <= 1 cannot be satisfied.")
        else:
            attempts = 0
            while has_n_repeats(trls, cfg.n_repeats):
                rng.shuffle(trls)
                attempts += 1
                if attempts >= max_shuffle_attempts:
                    repeat_limit_failed = True
                    warnings.append(
                        f"Could not satisfy limit_repeats (n_repeats={cfg.n_repeats}) "
                        f"in {max_shuffle_attempts} shuffles; TaskRunner may hang if run."
                    )
                    break

    n_gomax = 0
    if cfg.n_start_gomax > 0 and len(cfg.sig_amps) > 0:
        start_stim_id = len(cfg.sig_amps)
        trls = ([start_stim_id] * cfg.n_start_gomax) + trls
        n_gomax = cfg.n_start_gomax
        ttype_dict.setdefault(start_stim_id, f"p alone:{cfg.sig_amps[-1]}")

    n_exec = min(max(0, int(cfg.n_trials)), len(trls))
    trial_codes = trls[:n_exec]

    iti_lo, iti_hi = cfg.iti_len
    if iti_lo > iti_hi:
        iti_lo, iti_hi = iti_hi, iti_lo

    iti_list: list[float] = []
    for _ in range(n_exec):
        iti_ms = int(round(1000.0 * (iti_lo + (iti_hi - iti_lo) * rng.random())))
        iti_list.append(iti_ms / 1000.0)
    iti_seconds = np.asarray(iti_list, dtype=np.float64)

    # Estimate per-trial elapsed time matching Teensy state machine:
    # baseline -> each trial has ITI + respLen + outLen (plus ~50% reward window on Go trials)
    resp_s = max(0.0, cfg.tp.respLen / 1000.0)
    out_s = max(0.0, cfg.tp.outLen / 1000.0)
    reward_s = max(0.0, (cfg.tp.valveLen + cfg.tp.consumeLen + cfg.tp.removeLen) / 1000.0)

    onsets = np.zeros(n_exec, dtype=np.float64)
    cursor_s = max(0.0, float(cfg.baseln)) + max(0.0, cfg.tp.trigLen / 1000.0)
    for idx, code in enumerate(trial_codes):
        cursor_s += iti_seconds[idx]
        onsets[idx] = cursor_s
        is_go = (code != 0) and (code != 100)
        # Use nominal expected post-stimulus time (respLen + outLen + half reward cycle for Go)
        cursor_s += resp_s + out_s + (0.5 * reward_s if is_go else 0.0)

    return SessionSimulation(
        trial_codes=trial_codes,
        ttype_dict=ttype_dict,
        iti_seconds=iti_seconds,
        trial_onset_times_s=onsets,
        estimated_duration_s=cursor_s,
        pool_size=pool_size,
        n_start_gomax_applied=n_gomax,
        repeat_limit_failed=repeat_limit_failed,
        max_repeat_streak=compute_max_repeat_streak(trial_codes),
        warnings=warnings,
    )


def dac_bits_for_volt(cfg: ExperimentConfig, volts: float) -> int:
    vmin, vmax = cfg.dac_volt_range
    bmin, bmax = cfg.dac_bit_range
    if vmax == vmin:
        return int(round(bmin))
    return int(round(map_jm(volts, vmin, vmax, bmin, bmax)))


def config_to_dict(cfg: ExperimentConfig) -> dict[str, Any]:
    """Serialize ExperimentConfig to a JSON-safe dict."""
    data = asdict(cfg)
    if math.isinf(data["n_resets"]):
        data["n_resets"] = "inf"
    for key in (
        "dac_volt_range",
        "dac_bit_range",
        "iti_len",
        "error_timeout_len",
        "fa_timeout_len",
        "cam_res",
        "cam_lores_res",
    ):
        data[key] = list(data[key])
    return data


def config_from_dict(data: dict[str, Any]) -> ExperimentConfig:
    """Deserialize a dict (e.g. from JSON) into an ExperimentConfig."""
    base = ExperimentConfig()
    tp_raw = data.get("tp", {})
    tp_kwargs: dict[str, Any] = {}
    for k, default_v in asdict(base.tp).items():
        if k in tp_raw:
            tp_kwargs[k] = int(tp_raw[k])
        else:
            tp_kwargs[k] = default_v
    tp = TeensyParams(**tp_kwargs)

    tuple_fields = {
        "dac_volt_range",
        "dac_bit_range",
        "iti_len",
        "error_timeout_len",
        "fa_timeout_len",
    }
    int_pair_fields = {"cam_res", "cam_lores_res"}
    cfg_kwargs: dict[str, Any] = {"tp": tp}
    for k, default_v in asdict(base).items():
        if k == "tp":
            continue
        if k not in data:
            cfg_kwargs[k] = default_v
            continue
        val = data[k]
        if k == "n_resets":
            if val is None or (isinstance(val, str) and val.lower() in ("inf", "infinity")):
                cfg_kwargs[k] = float("inf")
            else:
                cfg_kwargs[k] = float(val)
        elif k in tuple_fields:
            cfg_kwargs[k] = (float(val[0]), float(val[1]))
        elif k in int_pair_fields:
            cfg_kwargs[k] = (int(val[0]), int(val[1]))
        elif k in ("sig_amps", "prcnt_amps"):
            cfg_kwargs[k] = [float(x) for x in val]
        elif k == "opto_times":
            cfg_kwargs[k] = [int(x) for x in val]
        elif isinstance(default_v, bool):
            cfg_kwargs[k] = bool(val)
        elif isinstance(default_v, int):
            cfg_kwargs[k] = int(val)
        elif isinstance(default_v, float):
            cfg_kwargs[k] = float(val)
        else:
            cfg_kwargs[k] = val

    return ExperimentConfig(**cfg_kwargs)


def copy_config_into(target: ExperimentConfig, source: ExperimentConfig) -> None:
    """Update target ExperimentConfig in-place from source so shared references stay valid."""
    target.baud_rate = source.baud_rate
    target.serial_port = source.serial_port
    target.teensy_fs = source.teensy_fs
    target.n_sec_disp = source.n_sec_disp
    target.max_plot_points = source.max_plot_points

    target.dac_volt_range = tuple(source.dac_volt_range)
    target.dac_bit_range = tuple(source.dac_bit_range)

    target.baseln = source.baseln
    target.n_trials = source.n_trials

    target.piezo_chan = source.piezo_chan
    target.pulse_type = source.pulse_type
    target.pulse_len = source.pulse_len
    target.pulse_intrvl = source.pulse_intrvl
    target.pulse_reps = source.pulse_reps

    target.opto_chan = source.opto_chan
    target.opto_amp = source.opto_amp
    target.opto_pulse_type = source.opto_pulse_type
    target.opto_len = source.opto_len

    target.iti_len = tuple(source.iti_len)
    target.prcnt_go_p_alone = source.prcnt_go_p_alone
    target.prcnt_go_p_opto = source.prcnt_go_p_opto
    target.prcnt_opto = source.prcnt_opto
    target.sig_amps = list(source.sig_amps)
    target.prcnt_amps = list(source.prcnt_amps)
    target.opto_times = list(source.opto_times)

    target.n_start_gomax = source.n_start_gomax
    target.limit_repeats = source.limit_repeats
    target.n_repeats = source.n_repeats
    target.n_resets = source.n_resets
    target.just_go_after_reset = source.just_go_after_reset

    target.error_timeout_len = tuple(source.error_timeout_len)
    target.fa_timeout_len = tuple(source.fa_timeout_len)

    target.cam_enabled = source.cam_enabled
    target.cam_fps = source.cam_fps
    target.cam_res = (int(source.cam_res[0]), int(source.cam_res[1]))
    target.cam_lores_res = (int(source.cam_lores_res[0]), int(source.cam_lores_res[1]))
    target.cam_preview_hz = source.cam_preview_hz
    target.cam_bitrate = source.cam_bitrate

    target.tp.enforceEarlyLick = source.tp.enforceEarlyLick
    target.tp.lickMax = source.tp.lickMax
    target.tp.waitForNextFrame = source.tp.waitForNextFrame
    target.tp.contingentStim = source.tp.contingentStim
    target.tp.trigLen = source.tp.trigLen
    target.tp.respLen = source.tp.respLen
    target.tp.valveLen = source.tp.valveLen
    target.tp.consumeLen = source.tp.consumeLen
    target.tp.outLen = source.tp.outLen
    target.tp.removeLen = source.tp.removeLen
