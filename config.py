# config.py

VIDEO_PATH = r"C:\Users\LENOVO\OneDrive\vision-zone-analytics\video_catdog.mov"
MODEL_NAME = "yolov8n.pt"
TARGET_CLASS_IDS = None      # None = bütün obyektləri (insan, maşın, heyvan, əşya və s.) tanı
CONFIDENCE_THRESHOLD = 0.50

LOITERING_SECONDS = 5.0
TRAIL_LENGTH = 25

ZONE_POLYGON = [
    (200, 150),
    (600, 150),
    (650, 450),
    (150, 450),
]

OUTPUT_CSV = "zone_events.csv"
OUTPUT_DASHBOARD = "dashboard.png"