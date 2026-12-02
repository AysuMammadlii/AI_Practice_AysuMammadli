# main.py
import cv2
import matplotlib.pyplot as plt
import pandas as pd
from ultralytics import YOLO

import config
from analytics import ZoneAnalytics
from visualizer import Visualizer

OUTPUT_VIDEO = "output_tracked.mp4"


def build_dashboard(df, last_frame, heatmap_colored, output_path):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    if not df.empty and "object_type" in df.columns:
        avg_by_type = df.groupby("object_type")["dwell_time_sec"].mean()
        axes[0].bar(avg_by_type.index, avg_by_type.values)
        axes[0].set_title("Avg Dwell Time by Type (sec)")
        axes[0].set_xlabel("Object Type")
        axes[0].set_ylabel("Seconds")
    else:
        axes[0].set_title("No Zone Events Recorded")

    if not df.empty:
        axes[1].hist(df["dwell_time_sec"], bins=8)
        axes[1].set_title("Dwell Time Distribution")
        axes[1].set_xlabel("Dwell Time (sec)")
        axes[1].set_ylabel("Count")
    else:
        axes[1].set_title("No Distribution Data")

    if last_frame is not None:
        blended = cv2.addWeighted(last_frame, 0.6, heatmap_colored, 0.4, 0)
        blended_rgb = cv2.cvtColor(blended, cv2.COLOR_BGR2RGB)
        axes[2].imshow(blended_rgb)
        axes[2].set_title("Final Heatmap Overlay")
        axes[2].axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def main():
    model = YOLO(config.MODEL_NAME)
    cap = cv2.VideoCapture(config.VIDEO_PATH)
    if not cap.isOpened():
        raise FileNotFoundError(f"Video açıla bilmədi: {config.VIDEO_PATH}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    ret, first_frame = cap.read()
    if not ret:
        raise RuntimeError("Videodan ilk kadr oxuna bilmədi.")

    h, w = first_frame.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (w, h))

    analytics = ZoneAnalytics(config.ZONE_POLYGON, loitering_threshold=config.LOITERING_SECONDS)
    visualizer = Visualizer(first_frame.shape, config.ZONE_POLYGON, trail_length=config.TRAIL_LENGTH)

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    frame_idx = 0
    last_frame = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        timestamp = frame_idx / fps
        results = model.track(
            frame,
            persist=True,
            classes=config.TARGET_CLASS_IDS,
            conf=config.CONFIDENCE_THRESHOLD,
            verbose=False,
        )

        visualizer.draw_zone(frame)
        active_count = 0

        if results and results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            ids = results[0].boxes.id.cpu().numpy().astype(int)
            cls_ids = results[0].boxes.cls.cpu().numpy().astype(int)

            for box, track_id, cls_id in zip(boxes, ids, cls_ids):
                active_count += 1
                label = model.names.get(int(cls_id), str(cls_id))
                x1, y1, x2, y2 = box
                center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

                info = analytics.update(track_id, label, center, timestamp)
                visualizer.update_trail_and_heat(track_id, center)
                visualizer.draw_track(frame, track_id, box, info)

        live_summary = {
            "entries": sum(1 for v in analytics.tracks.values() if v["ever_entered"]),
            "alerts": sum(1 for v in analytics.tracks.values() if v["alert"]),
        }
        visualizer.draw_hud(frame, active_count, live_summary)

        writer.write(frame)
        last_frame = frame.copy()
        cv2.imshow("Smart Zone Vision Analytics (Press Q to quit)", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        frame_idx += 1

    end_time = frame_idx / fps
    writer.release()
    cap.release()
    cv2.destroyAllWindows()

    final_stats = analytics.finalize_all(end_time)
    df = pd.DataFrame(analytics.completed_events)
    df.to_csv(config.OUTPUT_CSV, index=False)

    heatmap_colored = visualizer.get_heatmap_colored()
    build_dashboard(df, last_frame, heatmap_colored, config.OUTPUT_DASHBOARD)

    print("Yekun nəticələr:", final_stats)
    print(f"Analiz videosu yaradıldı: {OUTPUT_VIDEO}")
    print(f"CSV yaradıldı: {config.OUTPUT_CSV}")
    print(f"Dashboard yaradıldı: {config.OUTPUT_DASHBOARD}")


if __name__ == "__main__":
    main()