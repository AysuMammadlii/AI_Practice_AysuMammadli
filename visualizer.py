# visualizer.py
from collections import defaultdict, deque
import cv2
import numpy as np


class Visualizer:
    def __init__(self, frame_shape, zone_polygon, trail_length=25):
        h, w = frame_shape[:2]
        self.zone_np = np.array(zone_polygon, dtype=np.int32)
        self.trails = defaultdict(lambda: deque(maxlen=trail_length))
        self.heatmap_acc = np.zeros((h, w), dtype=np.float32)

    def update_trail_and_heat(self, track_id, center):
        cx, cy = int(center[0]), int(center[1])
        self.trails[track_id].append((cx, cy))

        h, w = self.heatmap_acc.shape
        if 0 <= cx < w and 0 <= cy < h:
            self.heatmap_acc *= 0.992
            cv2.circle(self.heatmap_acc, (cx, cy), 22, 1.0, -1)

    def get_heatmap_colored(self):
        norm = cv2.normalize(self.heatmap_acc, None, 0, 255, cv2.NORM_MINMAX)
        heatmap_uint8 = norm.astype(np.uint8)
        return cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

    def draw_zone(self, frame):
        overlay = frame.copy()
        cv2.fillPoly(overlay, [self.zone_np], (0, 200, 255))
        cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
        cv2.polylines(frame, [self.zone_np], isClosed=True, color=(0, 220, 255), thickness=2)

    def draw_track(self, frame, track_id, box, info):
        x1, y1, x2, y2 = map(int, box)
        is_alert = info["alert"]
        in_zone = info["in_zone"]

        color = (0, 0, 255) if is_alert else ((0, 255, 120) if in_zone else (255, 180, 0))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        obj_type = info.get("label", "obj")
        label = f"{obj_type} #{track_id} | {info['dwell_time']:.1f}s"
        if is_alert:
            label += " | ALERT"
        cv2.putText(frame, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        pts = list(self.trails[track_id])
        for i in range(1, len(pts)):
            cv2.line(frame, pts[i - 1], pts[i], color, 2)

    def draw_hud(self, frame, active_count, summary_live):
        cv2.rectangle(frame, (12, 12), (295, 118), (20, 20, 20), -1)
        cv2.putText(frame, f"Active Objects: {active_count}", (22, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"Zone Entries: {summary_live['entries']}", (22, 66),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 230, 120), 2)
        cv2.putText(frame, f"Alerts: {summary_live['alerts']}", (22, 94),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 80, 255), 2)