# Real-Time Vision Monitoring System

A desktop application that monitors webcam, IP camera (RTSP) and video file streams in real time. It detects and tracks objects, recognizes human postures, watches user-defined zones and counting lines, and sends alerts.

The user interface is in Vietnamese.

## Features

- **Object detection** with YOLO26 (n / s / m) or a custom `.pt` model, with an adjustable confidence threshold
- **Object tracking** with ByteTrack
- **Pose estimation** with rule-based recognition of standing, sitting, bending and lying postures
- **Restricted zones and counting lines** drawn on the video, with in/out counts for people and vehicles
- **Alerts** with snapshots, sound and Telegram messages
- **Video playback** controls: pause, seek and playback speed
- **History** of alerts with date and type filters, snapshot preview and chart
- **CSV logging** of detections and alerts

## Tech Stack

Python, Ultralytics YOLO, OpenCV, ByteTrack, CustomTkinter, NumPy, Pillow, Telegram Bot API

## Project Structure

```
vision-monitoring-system/
├── src/
│   ├── MonitoringApplication.py   # Entry point and user interface
│   ├── vision_engine.py           # Video reading, inference, pose and logging
│   ├── zone.py                    # Zones, counting lines and intrusion logic
│   ├── notifier.py                # Telegram notifications
│   └── monitoring_history.py      # Alert history window
├── models/                        # YOLO weights (not tracked by Git)
├── docs/images/                   # Screenshots and demo GIFs
├── telegram.example.json          # Sample Telegram configuration
├── requirements.txt
├── LICENSE
└── README.md
```

The application creates `logs/`, `snapshots/`, `zones.json` and `telegram.json` in the project root. They are ignored by Git.

## Installation

Requires Python 3.10 or later.

```bash
git clone https://github.com/<your-username>/vision-monitoring-system.git
cd vision-monitoring-system
python -m venv .venv
```

Activate the environment:

```bash
# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

On Ubuntu, also install Tkinter: `sudo apt install python3-tk`.

Model weights are downloaded into `models/` automatically the first time they are needed, so an internet connection is required for the first run.

## Usage

```bash
python src/MonitoringApplication.py
```

1. Choose a source: webcam, IP camera or video file.
2. Select a model and set the confidence threshold.
3. Start monitoring.
4. Draw a zone or counting line on the video, or pick a preset.

## Telegram Alerts

1. Create a bot with [@BotFather](https://t.me/BotFather) and copy its token.
2. Send a message to the bot and get your chat ID.
3. Open the settings dialog (⚙) in the application, enter both values, enable alerts, send a test message and save.

The settings are saved in `telegram.json` in plain text. Never commit this file. See `telegram.example.json` for the format.

## Limitations

- Alert sounds are only available on Windows.
- Posture recognition is rule-based and depends on the camera angle.
- The models are pretrained; no custom training is included.

## Privacy

Snapshots and logs may contain personal data. Only monitor places where you have permission to do so.

## License

Licensed under [AGPL-3.0](LICENSE), in line with the Ultralytics YOLO license.
