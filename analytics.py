# analytics.py
import math
import cv2
import numpy as np


class ZoneAnalytics:
    def __init__(self, zone_polygon, loitering_threshold=5.0):
        self.zone_np = np.array(zone_polygon, dtype=np.int32)
        self.loitering_threshold = loitering_threshold
        self.tracks = {}
        self.completed_events = []

    def is_point_in_zone(self, center):
        x, y = center
        return cv2.pointPolygonTest(self.zone_np, (float(x), float(y)), False) >= 0

    def update(self, track_id, label, center, timestamp):
        cx, cy = center
        in_zone = self.is_point_in_zone(center)

        if track_id not in self.tracks:
            self.tracks[track_id] = {
                "label": label,
                "last_center": (cx, cy),
                "last_time": timestamp,
                "speed_px_s": 0.0,
                "in_zone": in_zone,
                "entry_time": timestamp if in_zone else None,
                "dwell_time": 0.0,
                "alert": False,
                "ever_entered": in_zone,
            }
            return self.tracks[track_id]

        info = self.tracks[track_id]
        info["label"] = label
        prev_x, prev_y = info["last_center"]
        dt = max(timestamp - info["last_time"], 1e-5)

        info["speed_px_s"] = math.hypot(cx - prev_x, cy - prev_y) / dt

        if in_zone:
            info["ever_entered"] = True
            if not info["in_zone"]:
                info["in_zone"] = True
                info["entry_time"] = timestamp
                info["dwell_time"] = 0.0
            elif info["entry_time"] is not None:
                info["dwell_time"] = timestamp - info["entry_time"]

            info["alert"] = info["dwell_time"] >= self.loitering_threshold
        else:
            if info["in_zone"] and info["entry_time"] is not None:
                final_dwell = timestamp - info["entry_time"]
                self.completed_events.append({
                    "track_id": track_id,
                    "object_type": info["label"],
                    "entry_time_sec": round(info["entry_time"], 2),
                    "exit_time_sec": round(timestamp, 2),
                    "dwell_time_sec": round(final_dwell, 2),
                    "loitering_alert": final_dwell >= self.loitering_threshold,
                    "last_speed_px_s": round(info["speed_px_s"], 1),
                })
            info["in_zone"] = False
            info["entry_time"] = None
            info["alert"] = False

        info["last_center"] = (cx, cy)
        info["last_time"] = timestamp
        return info

    def finalize_all(self, end_timestamp):
        for track_id, info in self.tracks.items():
            if info["in_zone"] and info["entry_time"] is not None:
                final_dwell = max(end_timestamp - info["entry_time"], 0.0)
                self.completed_events.append({
                    "track_id": track_id,
                    "object_type": info["label"],
                    "entry_time_sec": round(info["entry_time"], 2),
                    "exit_time_sec": round(end_timestamp, 2),
                    "dwell_time_sec": round(final_dwell, 2),
                    "loitering_alert": final_dwell >= self.loitering_threshold,
                    "last_speed_px_s": round(info["speed_px_s"], 1),
                })

        return {
            "total_tracked_objects": len(self.tracks),
            "total_zone_entries": sum(1 for v in self.tracks.values() if v["ever_entered"]),
            "total_loitering_alerts": sum(1 for e in self.completed_events if e["loitering_alert"]),
        }