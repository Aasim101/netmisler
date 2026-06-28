"""
Adaptive Temporal Sampler (ATS)
Optical-flow guided, anomaly-triggered keyframe selection.
3-pass algorithm: activity profile → peak detection → adaptive extraction.
"""

import cv2
import numpy as np
from typing import Optional


class AdaptiveTemporalSampler:

    def __init__(
        self,
        fps_quiet: float = 0.2,
        fps_active: float = 1.0,
        fps_critical: float = 10.0,
        peak_sigma: float = 2.0,
        window_sec: float = 3.0,
    ):
        self.fps_quiet = fps_quiet
        self.fps_active = fps_active
        self.fps_critical = fps_critical
        self.peak_sigma = peak_sigma
        self.window_sec = window_sec

    def sample(self, video_path: str) -> list[dict]:
        """
        Returns list of:
          {
            "timestamp": float,       # seconds
            "frame":     np.ndarray,  # BGR
            "tier":      str,         # "quiet" | "active" | "critical"
            "motion_energy": float,
          }
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {video_path}")

        video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / video_fps

        # Pass 1: build activity profile at 1 FPS
        activity = self._build_activity_profile(cap, video_fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        # Pass 2: detect peaks
        peaks = self._detect_peaks(activity)

        # Pass 3: extract adaptive keyframes
        keyframes = self._extract_adaptive(cap, video_fps, activity, peaks)

        cap.release()
        return keyframes

    # ── Pass 1 ────────────────────────────────────────────────────────

    def _build_activity_profile(
        self, cap: cv2.VideoCapture, video_fps: float
    ) -> list[dict]:
        profile = []
        prev_gray: Optional[np.ndarray] = None
        step = max(1, int(video_fps))  # 1 FPS
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % step == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                energy = 0.0
                if prev_gray is not None:
                    diff = cv2.absdiff(gray, prev_gray)
                    energy = float(np.mean(diff)) / 255.0
                profile.append({"timestamp": frame_idx / video_fps, "energy": energy})
                prev_gray = gray
            frame_idx += 1

        return profile

    # ── Pass 2 ────────────────────────────────────────────────────────

    def _detect_peaks(self, profile: list[dict]) -> list[float]:
        if not profile:
            return []
        energies = np.array([p["energy"] for p in profile])
        n = len(energies)
        win = min(10, n)

        rolling_mean = np.convolve(energies, np.ones(win) / win, mode="same")
        rolling_std  = np.array([
            np.std(energies[max(0, i - win // 2): min(n, i + win // 2)])
            for i in range(n)
        ])

        peaks: list[float] = []
        for i, p in enumerate(profile):
            std = rolling_std[i]
            z = (energies[i] - rolling_mean[i]) / (std + 1e-8)
            if z > self.peak_sigma:
                peaks.append(p["timestamp"])

        # Merge nearby peaks
        merged: list[float] = []
        for t in peaks:
            if not merged or t - merged[-1] > self.window_sec:
                merged.append(t)
        return merged

    # ── Pass 3 ────────────────────────────────────────────────────────

    def _extract_adaptive(
        self,
        cap: cv2.VideoCapture,
        video_fps: float,
        activity: list[dict],
        peaks: list[float],
    ) -> list[dict]:
        """
        Build a set of target timestamps, then seek-and-extract each frame.
        """
        energy_map = {round(p["timestamp"], 2): p["energy"] for p in activity}
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / video_fps

        target_times: dict[float, str] = {}  # timestamp → tier

        # Critical: ±window around peaks at fps_critical
        for peak_t in peaks:
            t = max(0.0, peak_t - self.window_sec)
            while t <= min(duration, peak_t + self.window_sec):
                target_times[round(t, 3)] = "critical"
                t += 1.0 / self.fps_critical

        # Active: 1 FPS for non-quiet moments (energy > 0.02)
        for entry in activity:
            t = entry["timestamp"]
            if entry["energy"] > 0.02 and round(t, 3) not in target_times:
                target_times[round(t, 3)] = "active"

        # Quiet: 1 frame per 5s for everything else
        t = 0.0
        while t < duration:
            key = round(t, 3)
            if key not in target_times:
                target_times[key] = "quiet"
            t += 1.0 / self.fps_quiet

        sorted_times = sorted(target_times.keys())
        keyframes = []

        for ts in sorted_times:
            frame_idx = int(ts * video_fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                continue
            energy = energy_map.get(round(ts, 2), 0.0)
            keyframes.append({
                "timestamp": ts,
                "frame": frame,
                "tier": target_times[ts],
                "motion_energy": energy,
            })

        return keyframes
