"""
Fast Track Perception
YOLOv11 detection + ByteTrack tracking + YOLOv11-pose + optical flow.
Target: <100ms per frame on RTX 4090.
"""

from __future__ import annotations
import cv2
import numpy as np
from typing import Optional


# COCO class map (subset)
COCO_CLASSES = {
    0: "person", 1: "bicycle", 2: "car", 3: "motorcycle",
    5: "bus", 7: "truck", 24: "backpack", 26: "handbag",
    39: "bottle", 67: "phone", 73: "book",
}

POSE_KP = {  # COCO keypoint indices
    "nose": 0, "l_shoulder": 5, "r_shoulder": 6,
    "l_hip": 11, "r_hip": 12, "l_ankle": 15, "r_ankle": 16,
}


class FastTrackPerception:

    def __init__(
        self,
        yolo_model: str = "yolo11x.pt",
        pose_model: str = "yolo11x-pose.pt",
        tracker: str = "bytetrack.yaml",
        confidence: float = 0.35,
        zones: Optional[dict] = None,
        screener=None,
    ):
        from ultralytics import YOLO  # imported lazily to allow demo mode without GPU
        self.detector = YOLO(yolo_model)
        self.pose_estimator = YOLO(pose_model)
        self.tracker_config = tracker
        self.conf = confidence
        self.zones = zones or {}
        self.screener = screener  # DistilledScreener | None

        self._prev_gray: Optional[np.ndarray] = None
        self._track_history: dict[str, list[tuple[float, float]]] = {}
        self._last_result: Optional[dict] = None  # for agent tool lookups

    # ── Public API ────────────────────────────────────────────────────

    def process(self, frame: np.ndarray, timestamp: float, tier: str = "active") -> dict:
        """Process one keyframe. Returns structured perception record.

        tier: "critical" | "active" | "quiet" — assigned upstream by
        AdaptiveTemporalSampler from motion-energy peaks. "critical" frames
        are never screened out: the sampler already spent a peak-detection
        pass deciding these matter, and the screener's own heuristic
        (edge density) has no visibility into *why* a frame was flagged,
        so it must not be allowed to veto that decision.
        """

        # Screener gate: skip expensive tracking if frame is clearly normal.
        # Never applied to "critical" frames — see docstring above.
        if self.screener is not None and tier != "critical":
            is_anomalous, screen_conf = self.screener.screen(frame)
            if not is_anomalous:
                result = self._minimal_result(timestamp, screen_conf)
                self._last_result = result
                return result

        entities = []
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Optical flow vs previous frame
        global_flow: Optional[np.ndarray] = None
        if self._prev_gray is not None and self._prev_gray.shape == gray.shape:
            global_flow = cv2.calcOpticalFlowFarneback(
                self._prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
            )
        self._prev_gray = gray

        # Detection + tracking
        det_results = self.detector.track(
            frame,
            persist=True,
            conf=self.conf,
            tracker=self.tracker_config,
            verbose=False,
            iou=0.5,
        )

        # Pose estimation
        pose_results = self.pose_estimator(frame, conf=self.conf, verbose=False)
        pose_map = self._build_pose_map(pose_results)

        if det_results and det_results[0].boxes is not None:
            boxes = det_results[0].boxes
            for box in boxes:
                if box.id is None:
                    continue
                track_id = int(box.id.item())
                cls_idx  = int(box.cls.item())
                conf_val = float(box.conf.item())
                bbox     = box.xyxy[0].cpu().numpy().tolist()
                cls_name = COCO_CLASSES.get(cls_idx, f"obj_{cls_idx}")
                entity_id = f"{cls_name}_{track_id}"

                cx = (bbox[0] + bbox[2]) / 2.0
                cy = (bbox[1] + bbox[3]) / 2.0
                velocity = self._compute_velocity(entity_id, cx, cy)
                pose     = self._nearest_pose(bbox, pose_map)
                zone     = self._get_zone(cx, cy)

                local_motion = 0.0
                if global_flow is not None:
                    x1, y1, x2, y2 = (int(v) for v in bbox)
                    h, w = global_flow.shape[:2]
                    region = global_flow[
                        max(0, y1):min(h, y2),
                        max(0, x1):min(w, x2),
                    ]
                    if region.size > 0:
                        local_motion = float(
                            np.mean(np.linalg.norm(region, axis=2))
                        )

                entities.append({
                    "id": entity_id,
                    "class": cls_name,
                    "bbox": [round(v, 1) for v in bbox],
                    "confidence": round(conf_val, 3),
                    "pose": pose,
                    "velocity": [round(v, 3) for v in velocity],
                    "zone": zone,
                    "local_motion_energy": round(local_motion, 4),
                })

        motion_energy = 0.0
        if global_flow is not None:
            motion_energy = float(np.mean(np.linalg.norm(global_flow, axis=2))) / 255.0

        result = {
            "timestamp": timestamp,
            "entities": entities,
            "motion_energy": round(motion_energy, 4),
            "zone_alerts": list({
                e["zone"] for e in entities
                if e["zone"] and "restricted" in e["zone"].lower()
            }),
            "n_persons": sum(1 for e in entities if e["class"] == "person"),
            "screened_out": False,
        }
        self._last_result = result
        return result

    def get_pose_at(self, timestamp: float) -> list[dict]:
        """Return pose info from the last processed frame (agent tool use)."""
        if self._last_result is None:
            return []
        return [
            {"entity_id": e["id"], "pose": e["pose"], "confidence": e["confidence"]}
            for e in self._last_result.get("entities", [])
            if e["class"] == "person"
        ]

    # ── Internals ─────────────────────────────────────────────────────

    def _minimal_result(self, timestamp: float, screen_conf: float) -> dict:
        return {
            "timestamp": timestamp,
            "entities": [],
            "motion_energy": 0.0,
            "zone_alerts": [],
            "n_persons": 0,
            "screened_out": True,
            "screen_confidence": round(screen_conf, 3),
        }

    def _compute_velocity(
        self, entity_id: str, cx: float, cy: float
    ) -> list[float]:
        hist = self._track_history.setdefault(entity_id, [])
        hist.append((cx, cy))
        if len(hist) > 10:
            hist.pop(0)
        if len(hist) < 2:
            return [0.0, 0.0]
        return [hist[-1][0] - hist[-2][0], hist[-1][1] - hist[-2][1]]

    def _build_pose_map(self, pose_results) -> dict[str, str]:
        pose_map: dict[str, str] = {}
        if not pose_results or pose_results[0].keypoints is None:
            return pose_map
        kp_data = pose_results[0].keypoints.xy.cpu().numpy()
        boxes   = pose_results[0].boxes.xyxy.cpu().numpy() if pose_results[0].boxes else []
        for i, kpts in enumerate(kp_data):
            if i >= len(boxes):
                break
            key = self._bbox_key(boxes[i].tolist())
            pose_map[key] = self._classify_pose_kpts(kpts)
        return pose_map

    def _classify_pose_kpts(self, kpts: np.ndarray) -> str:
        if kpts.shape[0] < 17:
            return "unknown"
        nose      = kpts[POSE_KP["nose"]]
        l_sh, r_sh = kpts[POSE_KP["l_shoulder"]], kpts[POSE_KP["r_shoulder"]]
        l_hip, r_hip = kpts[POSE_KP["l_hip"]], kpts[POSE_KP["r_hip"]]
        l_ank, r_ank = kpts[POSE_KP["l_ankle"]], kpts[POSE_KP["r_ankle"]]

        if any(k.sum() == 0 for k in [nose, l_sh, r_sh, l_hip, r_hip]):
            return "unknown"

        shoulder_y = (l_sh[1] + r_sh[1]) / 2.0
        hip_y      = (l_hip[1] + r_hip[1]) / 2.0
        ankle_y    = (l_ank[1] + r_ank[1]) / 2.0
        body_h     = abs(nose[1] - max(l_ank[1], r_ank[1]))
        body_w     = abs(l_sh[0] - r_sh[0])

        if body_h < body_w * 0.8:
            return "supine_motionless"
        if shoulder_y > hip_y:
            return "fallen"
        if hip_y < shoulder_y - 5 and nose[1] > shoulder_y - 10:
            return "crouching"
        speed_est = 0.0  # velocity check would need history
        return "standing"

    def _nearest_pose(self, bbox: list[float], pose_map: dict[str, str]) -> str:
        if not pose_map:
            return "unknown"
        cx = (bbox[0] + bbox[2]) / 2.0
        best_key, best_dist = None, float("inf")
        for key in pose_map:
            parts = key.split("_")
            if len(parts) < 4:
                continue
            try:
                kx = (float(parts[0]) + float(parts[2])) / 2.0
                d  = abs(kx - cx)
                if d < best_dist:
                    best_dist, best_key = d, key
            except ValueError:
                continue
        return pose_map.get(best_key, "unknown") if best_key else "unknown"

    def _get_zone(self, cx: float, cy: float) -> Optional[str]:
        for zone_name, polygon in self.zones.items():
            pts = np.array(polygon, dtype=np.float32)
            if cv2.pointPolygonTest(pts, (float(cx), float(cy)), False) >= 0:
                return zone_name
        return None

    def _bbox_key(self, bbox: list) -> str:
        return "_".join(str(int(v)) for v in bbox[:4])