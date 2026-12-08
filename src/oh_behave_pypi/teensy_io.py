from __future__ import annotations

from dataclasses import asdict
import queue
import struct
import threading
import time
import numpy as np
import serial
import serial.tools.list_ports

from oh_behave_pypi.config import ExperimentConfig, PARAMETER_CODES

# Wire format (26 bytes, little-endian, matching BinaryTelemetryFrame):
# sync0 (B), sync1 (B), loopNum (I), frameNum (I), stateNum (H), outcomeNum (H),
# val0 (H), val1 (H), lick (h), wheel (H), v1State (B), v2State (B), barcode (B), checksum (B)
FRAME_SIZE = 26
FRAME_STRUCT = struct.Struct("<BBIIHHHHhHBBBB")
FRAME_DTYPE = np.dtype(
    [
        ("sync0", "u1"),
        ("sync1", "u1"),
        ("loopNum", "<u4"),
        ("frameNum", "<u4"),
        ("stateNum", "<u2"),
        ("outcomeNum", "<u2"),
        ("val0", "<u2"),
        ("val1", "<u2"),
        ("lick", "<i2"),
        ("wheel", "<u2"),
        ("v1State", "u1"),
        ("v2State", "u1"),
        ("barcode", "u1"),
        ("checksum", "u1"),
    ]
)
SYNC_0 = 0xAA
SYNC_1 = 0x55
_EMPTY_F64 = np.empty(0, dtype=np.float64)
_SYNC_CLOCK = getattr(time, "CLOCK_BOOTTIME", time.CLOCK_MONOTONIC)


class TeensyController:
    def __init__(self, cfg: ExperimentConfig) -> None:
        self.ser: serial.Serial | None = None
        self.write_lock = threading.Lock()
        self.data_lock = threading.Lock()

        self.app_stop_event = threading.Event()
        self.logging_active = threading.Event()

        self.reader_thread: threading.Thread | None = None
        self.stream_queue: queue.Queue[tuple[bytes, bytes]] = queue.Queue(maxsize=20_000)
        self.stream_file = None
        self.sync_file = None
        self.writer_thread = threading.Thread(target=self._writer_loop, daemon=True)
        self.writer_thread.start()

        self._init_trace_buffers(cfg)

        self.last_frame_num: int | None = None

        self.teensy_state: int = 0
        self.teensy_outcome: int = 0
        self.trial_end_entered = threading.Event()
        self.trial_end_exited = threading.Event()
        self.trial_end_exited.set()

        # Optional stream health counters (helpful at 5–10 kHz)
        self.valid_frames: int = 0
        self.bad_checksums: int = 0
        self.resync_skips: int = 0
        self.last_loop_num: int | None = None
        self.dropped_loops: int = 0

    def _init_trace_buffers(self, cfg: ExperimentConfig) -> None:
        self.cfg = cfg
        self.disp_len = cfg.disp_len
        self.bin_size = cfg.plot_step
        self.n_bins = max(1, self.disp_len // self.bin_size)
        self.x_axis = np.arange(self.disp_len, dtype=np.float64) / float(cfg.teensy_fs)

        bin_dt = self.bin_size / float(cfg.teensy_fs)
        x_bins = np.arange(self.n_bins, dtype=np.float64) * bin_dt
        if self.bin_size > 1:
            self._x_lines = np.empty(2 * self.n_bins, dtype=np.float64)
            self._x_lines[0::2] = x_bins
            self._x_lines[1::2] = x_bins + 0.5 * bin_dt
            self._x_licks = x_bins + 0.5 * bin_dt
        else:
            self._x_lines = x_bins
            self._x_licks = x_bins

        self._line_min = np.full((7, self.n_bins), np.nan, dtype=np.float64)
        self._line_max = np.full((7, self.n_bins), np.nan, dtype=np.float64)
        self._lick_bins = np.full(self.n_bins, np.nan, dtype=np.float64)
        self._write_idx = 0
        self._filled_bins = 0
        self._trace_seq = getattr(self, "_trace_seq", 0) + 1

        self._pending_min = np.full(7, np.inf, dtype=np.float64)
        self._pending_max = np.full(7, -np.inf, dtype=np.float64)
        self._pending_lick = np.nan
        self._pending_count = 0

    def apply_config(self, cfg: ExperimentConfig, sync_teensy: bool = True) -> None:
        with self.data_lock:
            layout_changed = (
                cfg.disp_len != self.disp_len
                or cfg.plot_step != self.bin_size
                or cfg.teensy_fs != self.cfg.teensy_fs
            )
            if layout_changed:
                self._init_trace_buffers(cfg)
            else:
                self.cfg = cfg
        if sync_teensy and self.is_connected:
            self.sync_parameters()

    @staticmethod
    def list_ports() -> list[str]:
        return [p.device for p in serial.tools.list_ports.comports()]

    @property
    def is_connected(self) -> bool:
        return self.ser is not None and self.ser.is_open

    def connect(self, port: str) -> None:
        ser = serial.Serial(port, self.cfg.baud_rate, timeout=0.05)
        time.sleep(0.5)
        ser.reset_input_buffer()
        self.ser = ser

        with self.data_lock:
            self.last_frame_num = None
            self.last_loop_num = None
            self.valid_frames = 0
            self.bad_checksums = 0
            self.resync_skips = 0
            self.dropped_loops = 0

        self.reader_thread = threading.Thread(target=self._reader_loop, daemon=True)
        self.reader_thread.start()
        self.sync_parameters()

    def disconnect(self) -> None:
        ser = self.ser
        self.ser = None
        if self.reader_thread and self.reader_thread.is_alive():
            self.reader_thread.join(timeout=0.5)
        if ser and ser.is_open:
            try:
                ser.write(b"<S,1><S,0>")
                ser.close()
            except serial.SerialException:
                pass

    def send(self, msg: str) -> None:
        ser = self.ser
        if ser is None or not ser.is_open:
            return
        with self.write_lock:
            try:
                ser.write(msg.encode("ascii"))
            except serial.SerialException:
                pass

    def sync_parameters(self) -> None:
        for name, val in asdict(self.cfg.tp).items():
            code = PARAMETER_CODES[name]
            self.send(f"<P,{code},{int(val)}>")
            time.sleep(0.02)

    def start_stream_logging(self, file_handle, sync_file_handle=None) -> None:
        """Pass binary file handle(s) opened with open(path, 'wb')."""
        self.stop_stream_logging()
        if sync_file_handle is not None:
            sync_file_handle.write(b"loopNum,boottime_ns\n")
        with self.data_lock:
            self.stream_file = file_handle
            self.sync_file = sync_file_handle
        self.logging_active.set()

    def stop_stream_logging(self) -> None:
        self.logging_active.clear()
        if self.writer_thread.is_alive():
            self.stream_queue.join()
        with self.data_lock:
            fh = self.stream_file
            sync_fh = self.sync_file
            self.stream_file = None
            self.sync_file = None
        for handle in (fh, sync_fh):
            if handle is not None and not handle.closed:
                try:
                    handle.flush()
                    handle.close()
                except OSError:
                    pass

    def get_trace_snapshots(self) -> list[np.ndarray]:
        """Return unrolled decimated traces for all 8 channels."""
        _, _, y_lines, _, _ = self.get_display_traces()
        with self.data_lock:
            filled = self._filled_bins
            w = self._write_idx
            if filled == 0:
                licks = _EMPTY_F64.copy()
            elif filled < self.n_bins:
                licks = self._lick_bins[:filled].copy()
            elif w == 0:
                licks = self._lick_bins.copy()
            else:
                licks = np.concatenate((self._lick_bins[w:], self._lick_bins[:w]))
        if y_lines.size == 0:
            return [_EMPTY_F64.copy() for _ in range(8)]
        return [y_lines[i] for i in range(7)] + [licks]

    def get_display_traces(
        self, last_seq: int = -1
    ) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        """Return (seq, x_lines, y_lines, x_licks, y_licks), or None if seq == last_seq."""
        with self.data_lock:
            seq = self._trace_seq
            if seq == last_seq:
                return None
            filled = self._filled_bins
            if filled == 0:
                return seq, _EMPTY_F64, np.empty((7, 0), dtype=np.float64), _EMPTY_F64, _EMPTY_F64
            w = self._write_idx
            if filled < self.n_bins:
                l_min = self._line_min[:, :filled].copy()
                l_max = self._line_max[:, :filled].copy()
                licks = self._lick_bins[:filled].copy()
            elif w == 0:
                l_min = self._line_min.copy()
                l_max = self._line_max.copy()
                licks = self._lick_bins.copy()
            else:
                l_min = np.concatenate((self._line_min[:, w:], self._line_min[:, :w]), axis=1)
                l_max = np.concatenate((self._line_max[:, w:], self._line_max[:, :w]), axis=1)
                licks = np.concatenate((self._lick_bins[w:], self._lick_bins[:w]))

        if self.bin_size > 1:
            y_lines = np.empty((7, 2 * filled), dtype=np.float64)
            y_lines[:, 0::2] = l_min
            y_lines[:, 1::2] = l_max
            x_lines = self._x_lines[-2 * filled :]
        else:
            y_lines = l_min
            x_lines = self._x_lines[-filled :]

        lick_mask = np.isfinite(licks)
        if np.any(lick_mask):
            x_lick_win = self._x_licks[-filled :]
            x_licks = x_lick_win[lick_mask]
            y_licks = licks[lick_mask]
        else:
            x_licks = _EMPTY_F64
            y_licks = _EMPTY_F64

        return seq, x_lines, y_lines, x_licks, y_licks

    def clear_traces(self) -> None:
        with self.data_lock:
            self._line_min.fill(np.nan)
            self._line_max.fill(np.nan)
            self._lick_bins.fill(np.nan)
            self._write_idx = 0
            self._filled_bins = 0
            self._trace_seq += 1
            self.last_frame_num = None
            self._reset_pending_bins()

    def get_stream_stats(self) -> dict[str, int]:
        with self.data_lock:
            return {
                "valid_frames": self.valid_frames,
                "bad_checksums": self.bad_checksums,
                "resync_skips": self.resync_skips,
                "dropped_loops": self.dropped_loops,
            }

    def shutdown(self) -> None:
        self.app_stop_event.set()
        self.stop_stream_logging()
        self.disconnect()
        if self.writer_thread.is_alive():
            self.writer_thread.join(timeout=0.5)

    @staticmethod
    def _verify_xor_checksum(frame_bytes: bytes | bytearray | memoryview) -> bool:
        # XOR payload bytes [2:-1] and compare against last byte [-1]
        xor_val = 0
        for b in frame_bytes[2:-1]:
            xor_val ^= b
        return xor_val == frame_bytes[-1]

    def _parse_buffer(
        self, buf: bytearray, capture_raw: bool
    ) -> tuple[np.ndarray | None, bytes, int, int, int]:
        n_buf = len(buf)
        if n_buf < FRAME_SIZE:
            return None, b"", 0, 0, 0

        # Fast path: buffer starts aligned on sync bytes and all whole frames pass XOR
        if buf[0] == SYNC_0 and buf[1] == SYNC_1:
            n_avail = n_buf // FRAME_SIZE
            consumed = n_avail * FRAME_SIZE
            byte_view = np.frombuffer(buf, dtype=np.uint8, count=consumed).reshape(
                n_avail, FRAME_SIZE
            )
            sync_ok = (byte_view[:, 0] == SYNC_0) & (byte_view[:, 1] == SYNC_1)
            xor_vals = np.bitwise_xor.reduce(byte_view[:, 2:-1], axis=1)
            if bool(np.all(sync_ok & (xor_vals == byte_view[:, -1]))):
                frames = np.frombuffer(buf, dtype=FRAME_DTYPE, count=n_avail).copy()
                raw_bytes = bytes(memoryview(buf)[:consumed]) if capture_raw else b""
                return frames, raw_bytes, consumed, 0, 0

        # Scalar resync fallback when stream is unaligned or contains corrupted bytes
        valid_chunks: list[bytes] = []
        bad_csum = 0
        skips = 0
        i = 0
        mv = memoryview(buf)
        try:
            while i + FRAME_SIZE <= n_buf:
                if buf[i] != SYNC_0 or buf[i + 1] != SYNC_1:
                    i += 1
                    skips += 1
                    continue

                frame_mv = mv[i : i + FRAME_SIZE]
                ok = self._verify_xor_checksum(frame_mv)
                if ok:
                    valid_chunks.append(bytes(frame_mv))
                frame_mv.release()

                if not ok:
                    bad_csum += 1
                    i += 1
                    continue

                i += FRAME_SIZE
        finally:
            mv.release()

        if not valid_chunks:
            return None, b"", i, bad_csum, skips

        joined = b"".join(valid_chunks)
        frames = np.frombuffer(joined, dtype=FRAME_DTYPE)
        raw_bytes = joined if capture_raw else b""
        return frames, raw_bytes, i, bad_csum, skips

    def _reset_pending_bins(self) -> None:
        self._pending_min.fill(np.inf)
        self._pending_max.fill(-np.inf)
        self._pending_lick = np.nan
        self._pending_count = 0

    def _accumulate_bins(
        self, line_mat: np.ndarray, licks_vals: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        n_new = line_mat.shape[1]
        bin_sz = self.bin_size
        if bin_sz <= 1:
            return line_mat, line_mat, licks_vals

        min_parts: list[np.ndarray] = []
        max_parts: list[np.ndarray] = []
        lick_parts: list[np.ndarray] = []
        offset = 0

        if self._pending_count > 0:
            take = min(n_new, bin_sz - self._pending_count)
            seg = line_mat[:, :take]
            np.minimum(self._pending_min, seg.min(axis=1), out=self._pending_min)
            np.maximum(self._pending_max, seg.max(axis=1), out=self._pending_max)
            seg_lick = licks_vals[:take]
            if np.any(np.isfinite(seg_lick)):
                self._pending_lick = float(np.fmax(self._pending_lick, np.fmax.reduce(seg_lick)))
            self._pending_count += take
            offset = take

            if self._pending_count == bin_sz:
                min_parts.append(self._pending_min[:, None].copy())
                max_parts.append(self._pending_max[:, None].copy())
                lick_parts.append(np.array([self._pending_lick], dtype=np.float64))
                self._reset_pending_bins()

        rem = n_new - offset
        full_bins = rem // bin_sz
        if full_bins > 0:
            end = offset + full_bins * bin_sz
            block = line_mat[:, offset:end].reshape(7, full_bins, bin_sz)
            min_parts.append(block.min(axis=2))
            max_parts.append(block.max(axis=2))
            lick_block = licks_vals[offset:end].reshape(full_bins, bin_sz)
            lick_parts.append(np.fmax.reduce(lick_block, axis=1))
            offset = end

        if offset < n_new:
            tail = line_mat[:, offset:]
            np.minimum(self._pending_min, tail.min(axis=1), out=self._pending_min)
            np.maximum(self._pending_max, tail.max(axis=1), out=self._pending_max)
            tail_lick = licks_vals[offset:]
            if np.any(np.isfinite(tail_lick)):
                self._pending_lick = float(np.fmax(self._pending_lick, np.fmax.reduce(tail_lick)))
            self._pending_count += n_new - offset

        if not min_parts:
            return None
        if len(min_parts) == 1:
            return min_parts[0], max_parts[0], lick_parts[0]
        return (
            np.concatenate(min_parts, axis=1),
            np.concatenate(max_parts, axis=1),
            np.concatenate(lick_parts),
        )

    def _push_bins_locked(
        self, b_min: np.ndarray, b_max: np.ndarray, b_lick: np.ndarray
    ) -> None:
        n_bins_new = b_min.shape[1]
        if n_bins_new >= self.n_bins:
            self._line_min[:, :] = b_min[:, -self.n_bins :]
            self._line_max[:, :] = b_max[:, -self.n_bins :]
            self._lick_bins[:] = b_lick[-self.n_bins :]
            self._write_idx = 0
            self._filled_bins = self.n_bins
        else:
            end = self._write_idx + n_bins_new
            if end <= self.n_bins:
                self._line_min[:, self._write_idx : end] = b_min
                self._line_max[:, self._write_idx : end] = b_max
                self._lick_bins[self._write_idx : end] = b_lick
            else:
                first = self.n_bins - self._write_idx
                second = n_bins_new - first
                self._line_min[:, self._write_idx :] = b_min[:, :first]
                self._line_min[:, :second] = b_min[:, first:]
                self._line_max[:, self._write_idx :] = b_max[:, :first]
                self._line_max[:, :second] = b_max[:, first:]
                self._lick_bins[self._write_idx :] = b_lick[:first]
                self._lick_bins[:second] = b_lick[first:]
            self._write_idx = end % self.n_bins
            self._filled_bins = min(self.n_bins, self._filled_bins + n_bins_new)
        self._trace_seq += 1

    def _reader_loop(self) -> None:
        print("[reader] entered _reader_loop", flush=True)
        buf = bytearray()
        with self.data_lock:
            self._reset_pending_bins()

        while not self.app_stop_event.is_set():
            ser = self.ser
            if ser is None or not ser.is_open:
                break
            try:
                waiting = ser.in_waiting
                if 0 < waiting < FRAME_SIZE * 20:
                    time.sleep(0.004)
                    if self.app_stop_event.is_set():
                        break
                    waiting = ser.in_waiting
                chunk = ser.read(waiting if waiting > 0 else 1)
            except serial.SerialException:
                break
            if not chunk:
                continue

            read_boottime_ns = time.clock_gettime_ns(_SYNC_CLOCK)
            buf.extend(chunk)
            capture_raw = self.logging_active.is_set()
            frames, raw_bytes, consumed, bad_csum, skips = self._parse_buffer(buf, capture_raw)
            if consumed > 0:
                del buf[:consumed]

            if frames is None and bad_csum == 0 and skips == 0:
                continue

            n_new = len(frames) if frames is not None else 0
            loop_nums = None
            frame_nums = None
            states = None
            outcomes = None
            licks_vals = None
            ch_static = None

            if frames is not None and n_new > 0:
                loop_nums = frames["loopNum"].astype(np.int64)
                frame_nums = frames["frameNum"].astype(np.int64)
                states = frames["stateNum"]
                outcomes = frames["outcomeNum"]

                if raw_bytes and capture_raw:
                    sync_line = f"{int(loop_nums[-1])},{read_boottime_ns}\n".encode("ascii")
                    try:
                        self.stream_queue.put_nowait((raw_bytes, sync_line))
                    except queue.Full:
                        pass

                ch_static = np.empty((6, n_new), dtype=np.float64)
                ch_static[0] = frames["barcode"]
                ch_static[1] = 5.0 + frames["v1State"]
                ch_static[2] = 7.0 + frames["v2State"]
                ch_static[3] = 9.0 + (frames["wheel"] / 1024.0)
                ch_static[4] = 11.0 + (frames["val1"] / 4095.0)
                ch_static[5] = 13.0 + 5.0 * (frames["val0"] / 4095.0)

                licks_raw = frames["lick"].astype(np.float64)
                licks_raw[licks_raw == 0] = np.nan
                licks_vals = 14.0 + licks_raw

            with self.data_lock:
                self.bad_checksums += bad_csum
                self.resync_skips += skips

                if n_new > 0 and loop_nums is not None and frame_nums is not None and ch_static is not None:
                    self.valid_frames += n_new
                    prev_f = self.last_frame_num if self.last_frame_num is not None else int(frame_nums[0])
                    frame_diffs = np.diff(frame_nums, prepend=prev_f)
                    self.last_frame_num = int(frame_nums[-1])

                    line_mat = np.empty((7, n_new), dtype=np.float64)
                    line_mat[0] = ch_static[0]
                    line_mat[1] = 3.0 + (frame_diffs > 0)
                    line_mat[2:] = ch_static[1:]

                    # Check loopNum continuity to detect any dropped samples
                    if self.last_loop_num is not None:
                        expected_first = self.last_loop_num + 1
                        if loop_nums[0] > expected_first:
                            self.dropped_loops += int(loop_nums[0] - expected_first)
                    if n_new > 1:
                        diffs_inside = np.diff(loop_nums)
                        gaps = diffs_inside[diffs_inside > 1] - 1
                        if len(gaps) > 0:
                            self.dropped_loops += int(np.sum(gaps))
                    self.last_loop_num = int(loop_nums[-1])

                    binned = self._accumulate_bins(line_mat, licks_vals)
                    if binned is not None:
                        self._push_bins_locked(*binned)

                    # State 12 = TRIALEND on Teensy; only loop when a transition occurs
                    if states is not None and outcomes is not None:
                        in_trial_end = self.teensy_state == 12
                        is_12 = states == 12
                        if (not in_trial_end and not np.any(is_12)) or (
                            in_trial_end and bool(np.all(is_12))
                        ):
                            self.teensy_state = int(states[-1])
                        else:
                            for st, outc in zip(states, outcomes):
                                prev_st = self.teensy_state
                                st_int = int(st)
                                self.teensy_state = st_int
                                if st_int == 12 and prev_st != 12:
                                    self.teensy_outcome = int(outc)
                                    self.trial_end_exited.clear()
                                    self.trial_end_entered.set()
                                elif st_int != 12 and prev_st == 12:
                                    self.trial_end_entered.clear()
                                    self.trial_end_exited.set()
        print(
            f"[reader] exited loop: stop={self.app_stop_event.is_set()}, ser={self.ser}",
            flush=True,
        )

    def _writer_loop(self) -> None:
        while not self.app_stop_event.is_set():
            try:
                raw_blob, sync_blob = self.stream_queue.get(timeout=0.05)
            except queue.Empty:
                continue
            try:
                with self.data_lock:
                    fh = self.stream_file
                    sync_fh = self.sync_file
                if fh is not None and not fh.closed:
                    fh.write(raw_blob)
                if sync_fh is not None and not sync_fh.closed and sync_blob:
                    sync_fh.write(sync_blob)
            finally:
                self.stream_queue.task_done()