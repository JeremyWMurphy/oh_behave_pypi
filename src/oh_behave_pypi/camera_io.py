from __future__ import annotations

from pathlib import Path
import threading
import time
import numpy as np

from oh_behave_pypi.config import ExperimentConfig

try:
    from picamera2 import Picamera2
    from picamera2.encoders import H264Encoder
    from picamera2.outputs import FileOutput
except ImportError as exc:  # pragma: no cover
    Picamera2 = None
    H264Encoder = None
    FileOutput = None
    _PICAMERA2_IMPORT_ERROR = str(exc)
else:
    _PICAMERA2_IMPORT_ERROR = ""


class CameraController:
    """Manages Pi Camera dual-stream capture (hardware H.264 recording + YUV420 lores preview)."""

    def __init__(self, cfg: ExperimentConfig) -> None:
        self.cfg = cfg
        self._lock = threading.Lock()
        self._hw_lock = threading.Lock()

        self._picam2 = None
        self._encoder = None
        self._sync_path: Path | None = None
        self._rec_start_boottime_ns: int | None = None
        self._lores_size: tuple[int, int] = cfg.cam_lores_res
        self._configured_stream: tuple[tuple[int, int], tuple[int, int], int] | None = None

        self._is_previewing: bool = False
        self._is_recording: bool = False
        self._preview_tab_visible: bool = False
        self._last_error: str = ""

        self._latest_frame: np.ndarray | None = None
        self._frame_seq: int = 0

        self._stop_event = threading.Event()
        self._grab_thread = threading.Thread(target=self._grab_loop, daemon=True)
        self._grab_thread.start()

    @staticmethod
    def is_library_available() -> bool:
        return Picamera2 is not None and H264Encoder is not None and FileOutput is not None

    @staticmethod
    def list_cameras() -> list[dict]:
        if Picamera2 is None:
            return []
        try:
            return list(Picamera2.global_camera_info())
        except Exception:
            return []

    def apply_config(self, cfg: ExperimentConfig) -> None:
        with self._hw_lock:
            was_previewing = self._is_previewing
            is_recording = self._is_recording
            self.cfg = cfg

            desired_stream = (cfg.cam_res, cfg.cam_lores_res, cfg.cam_fps)
            stream_changed = (
                self._configured_stream is not None and desired_stream != self._configured_stream
            )
            if stream_changed and not is_recording:
                self._close_camera_locked()
                if was_previewing:
                    self._start_preview_locked()

    def set_preview_tab_visible(self, visible: bool) -> None:
        with self._lock:
            self._preview_tab_visible = visible

    def get_status(self) -> dict[str, object]:
        with self._lock:
            return {
                "previewing": self._is_previewing,
                "recording": self._is_recording,
                "last_error": self._last_error,
                "frame_seq": self._frame_seq,
                "lores_size": self._lores_size,
            }

    def get_latest_frame(self, last_seq: int = -1) -> tuple[int, np.ndarray] | None:
        with self._lock:
            if self._frame_seq == last_seq or self._latest_frame is None:
                return None
            return self._frame_seq, self._latest_frame

    def _set_error(self, msg: str) -> None:
        with self._lock:
            self._last_error = msg

    def _ensure_started_locked(self) -> bool:
        if not self.is_library_available():
            self._set_error(f"picamera2 unavailable: {_PICAMERA2_IMPORT_ERROR}")
            return False

        if self._picam2 is not None and getattr(self._picam2, "started", False):
            return True

        try:
            if self._picam2 is None:
                self._picam2 = Picamera2()
            video_cfg = self._picam2.create_video_configuration(
                main={"size": self.cfg.cam_res, "format": "YUV420"},
                lores={"size": self.cfg.cam_lores_res, "format": "YUV420"},
                controls={"FrameRate": float(self.cfg.cam_fps)},
            )
            self._picam2.configure(video_cfg)
            actual_cfg = self._picam2.camera_configuration()
            if actual_cfg and actual_cfg.get("lores"):
                with self._lock:
                    self._lores_size = tuple(actual_cfg["lores"]["size"])
            self._picam2.start()
            self._configured_stream = (
                self.cfg.cam_res,
                self.cfg.cam_lores_res,
                self.cfg.cam_fps,
            )
            self._set_error("")
            return True
        except Exception as exc:
            self._set_error(str(exc))
            self._close_camera_locked()
            return False

    def _close_camera_locked(self) -> None:
        picam = self._picam2
        self._picam2 = None
        self._configured_stream = None
        if picam is not None:
            try:
                if getattr(picam, "started", False):
                    picam.stop()
            except Exception:
                pass
            try:
                picam.close()
            except Exception:
                pass

    def _start_preview_locked(self) -> tuple[bool, str]:
        if not self._ensure_started_locked():
            with self._lock:
                self._is_previewing = False
            return False, str(self.get_status()["last_error"])
        with self._lock:
            self._is_previewing = True
        return True, ""

    def start_preview(self) -> tuple[bool, str]:
        with self._hw_lock:
            return self._start_preview_locked()

    def stop_preview(self) -> None:
        with self._hw_lock:
            with self._lock:
                self._is_previewing = False
                self._latest_frame = None
                self._frame_seq += 1
            if not self._is_recording:
                self._close_camera_locked()

    def start_recording(
        self, video_path: Path, pts_path: Path, sync_path: Path | None = None
    ) -> tuple[bool, str]:
        with self._hw_lock:
            if self._is_recording:
                return True, ""
            if not self._ensure_started_locked():
                return False, str(self.get_status()["last_error"])
            try:
                video_path.parent.mkdir(parents=True, exist_ok=True)
                encoder = H264Encoder(
                    bitrate=self.cfg.cam_bitrate,
                    framerate=float(self.cfg.cam_fps),
                )
                output = FileOutput(str(video_path), pts=str(pts_path))
                self._rec_start_boottime_ns = time.clock_gettime_ns(
                    getattr(time, "CLOCK_BOOTTIME", time.CLOCK_MONOTONIC)
                )
                self._sync_path = sync_path
                self._picam2.start_encoder(encoder, output)
                self._encoder = encoder
                with self._lock:
                    self._is_recording = True
                self._set_error("")
                return True, ""
            except Exception as exc:
                self._set_error(str(exc))
                if self._encoder is not None and self._picam2 is not None:
                    try:
                        self._picam2.stop_encoder(self._encoder)
                    except Exception:
                        pass
                self._encoder = None
                self._sync_path = None
                self._rec_start_boottime_ns = None
                with self._lock:
                    self._is_recording = False
                if not self._is_previewing:
                    self._close_camera_locked()
                return False, str(exc)

    def stop_recording(self) -> None:
        with self._hw_lock:
            encoder = self._encoder
            sync_path = self._sync_path
            rec_start_ns = self._rec_start_boottime_ns
            if self._picam2 is not None and encoder is not None:
                try:
                    self._picam2.stop_encoder(encoder)
                except Exception as exc:
                    self._set_error(str(exc))
            if sync_path is not None and encoder is not None:
                first_us = getattr(encoder, "firsttimestamp", None)
                first_ns = (int(first_us) * 1000) if first_us is not None else ""
                first_us_str = str(int(first_us)) if first_us is not None else ""
                rec_start_str = str(rec_start_ns) if rec_start_ns is not None else ""
                try:
                    sync_path.write_text(
                        "first_frame_boottime_us,first_frame_boottime_ns,rec_start_boottime_ns\n"
                        f"{first_us_str},{first_ns},{rec_start_str}\n",
                        encoding="utf-8",
                    )
                except OSError as exc:
                    self._set_error(str(exc))
            self._encoder = None
            self._sync_path = None
            self._rec_start_boottime_ns = None
            with self._lock:
                self._is_recording = False
                keep_open = self._is_previewing
            if not keep_open:
                self._close_camera_locked()

    def _grab_loop(self) -> None:
        while not self._stop_event.is_set():
            with self._lock:
                should_grab = self._is_previewing and self._preview_tab_visible
                hz = max(1, self.cfg.cam_preview_hz)

            if not should_grab:
                time.sleep(0.05)
                continue

            frame = None
            with self._hw_lock:
                picam = self._picam2
                if picam is not None and getattr(picam, "started", False):
                    try:
                        raw = picam.capture_array("lores")
                        w, h = self._lores_size
                        if raw.ndim >= 2 and raw.shape[0] >= h and raw.shape[1] >= w:
                            frame = np.ascontiguousarray(raw[:h, :w])
                    except Exception as exc:
                        self._set_error(str(exc))

            if frame is not None:
                with self._lock:
                    self._latest_frame = frame
                    self._frame_seq += 1

            time.sleep(1.0 / float(hz))

    def shutdown(self) -> None:
        self._stop_event.set()
        if self._grab_thread.is_alive():
            self._grab_thread.join(timeout=1.0)
        self.stop_recording()
        self.stop_preview()
