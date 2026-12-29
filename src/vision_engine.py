from __future__ import annotations

import csv
import os
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from ultralytics import YOLO

from zone import ZoneMonitor

BASE_DIR = Path(__file__).resolve().parent.parent
SNAPSHOT_DIR = BASE_DIR / "snapshots"
GENERAL_MODELS = {"YOLO26n": "models/yolo26n.pt", "YOLO26s": "models/yolo26s.pt", "YOLO26m": "models/yolo26m.pt"}
POSE_MODEL = "models/yolo26s-pose.pt"
VEHICLES = {"bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat"}
LOG_DIR = BASE_DIR / "logs"
LOG_HEADER = ("thoi_gian", "nguon", "giay_video", "su_kien", "doi_tuong", "id", "do_tin_cay", "tu_the", "anh")
LOG_INTERVAL = 8.0
ALERT_COLOR = (38, 38, 220)

VI_NAMES = dict(item.split("=") for item in (
    "person=nguoi,vehicle=phuong tien,bicycle=xe dap,car=o to,motorcycle=xe may,airplane=may bay,bus=xe buyt,train=tau hoa,truck=xe tai,boat=thuyen,traffic light=den giao thong,fire hydrant=tru cuu hoa,stop sign=bien dung,parking meter=dong ho do xe,bench=ghe dai,bird=chim,cat=con meo,dog=con cho,horse=con ngua,sheep=con cuu,cow=con bo,elephant=con voi,bear=con gau,zebra=ngua van,giraffe=huou cao co,backpack=ba lo,umbrella=cai du,handbag=tui xach,tie=ca vat,suitcase=vali,frisbee=dia nem,skis=van truot tuyet doi,snowboard=van truot tuyet,sports ball=qua bong,kite=con dieu,baseball bat=gay bong chay,baseball glove=gang bong chay,skateboard=van truot,surfboard=van luot song,tennis racket=vot tennis,bottle=chai,wine glass=ly ruou,cup=coc,fork=nia,knife=dao,spoon=thia,bowl=cai bat,banana=chuoi,apple=tao,sandwich=banh sandwich,orange=qua cam,broccoli=bong cai xanh,carrot=ca rot,hot dog=banh mi xuc xich,pizza=banh pizza,donut=banh donut,cake=banh ngot,chair=ghe,couch=ghe sofa,potted plant=chau cay,bed=giuong,dining table=ban an,toilet=bon cau,tv=tivi,laptop=laptop,mouse=chuot may tinh,remote=dieu khien,keyboard=ban phim,cell phone=dien thoai,microwave=lo vi song,oven=lo nuong,toaster=may nuong banh mi,sink=bon rua,refrigerator=tu lanh,book=sach,clock=dong ho,vase=binh hoa,scissors=cai keo,teddy bear=gau bong,hair drier=may say toc,toothbrush=ban chai danh rang"
).split(","))
SKELETON = ((5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (11, 12), (5, 11), (6, 12),
            (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6))
KP_CONF = 0.4


def vi_name(label: str) -> str:
    return VI_NAMES.get(label, label)


def object_color(key: int) -> tuple:
    hue = int((key * 0.618033988749895 % 1.0) * 180)
    pixel = cv2.cvtColor(np.uint8([[[hue, 210, 225]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return tuple(int(v) for v in pixel)


def classify_posture(kpts, box) -> str:
    def mid(a, b):
        ok = [kpts[i, :2] for i in (a, b) if kpts[i, 2] >= KP_CONF]
        return np.mean(ok, axis=0) if ok else None

    def tilt(top, bottom):
        d = bottom - top
        return float(np.degrees(np.arctan2(abs(d[0]), d[1])))

    shoulder, hip, knee = mid(5, 6), mid(11, 12), mid(13, 14)
    wide = (box[2] - box[0]) > 1.2 * (box[3] - box[1])
    if shoulder is None or hip is None:
        return ""
    if tilt(shoulder, hip) > 55:
        if wide or (knee is not None and tilt(hip, knee) > 50):
            return "nam"
        return "cui nguoi"
    if knee is None:
        return ""
    torso = np.linalg.norm(hip - shoulder)
    if tilt(hip, knee) > 50 or knee[1] - hip[1] < 0.45 * torso:
        return "ngoi"
    return "dung"


def box_iou(a, b) -> float:
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / union if union > 0 else 0.0


def draw_skeleton(image, kpts, color):
    thick = max(2, image.shape[1] // 640)
    for a, b in SKELETON:
        if kpts[a, 2] >= KP_CONF and kpts[b, 2] >= KP_CONF:
            cv2.line(image, tuple(map(int, kpts[a, :2])), tuple(map(int, kpts[b, :2])), color, thick)
    for x, y, c in kpts:
        if c >= KP_CONF:
            cv2.circle(image, (int(x), int(y)), thick + 1, color, -1)


@dataclass(frozen=True)
class Settings:
    general_model: str
    conf: float = 0.35
    tracking: bool = True
    pose: bool = True
    alert: bool = True
    snapshots: bool = True
    line_alert: bool = False


@dataclass
class Detection:
    label: str
    conf: float
    box: tuple
    track_id: Optional[int] = None
    class_id: int = 0
    posture: str = ""


class LatestSlot:
    def __init__(self):
        self._queue = queue.Queue(maxsize=1)

    def put(self, item):
        while True:
            try:
                self._queue.put_nowait(item)
                return
            except queue.Full:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    pass

    def get(self, timeout: float = 0.0):
        return self._queue.get(timeout=timeout)


class VideoWorker(threading.Thread):

    def __init__(self, source, session: int, frames: LatestSlot, events: queue.Queue):
        super().__init__(daemon=True)
        self.source, self.session = source, session
        self.frames, self.events = frames, events
        self.is_file = isinstance(source, str) and os.path.isfile(source)
        self.stop_event = threading.Event()
        self.paused = threading.Event()
        self.speed = 1.0
        self.generation = 0
        self._seek_target = None
        self._lock = threading.Lock()

    def request_seek(self, seconds: float):
        with self._lock:
            self._seek_target = max(0.0, seconds)
            self.generation += 1

    def stop(self):
        self.stop_event.set()

    def _emit(self, kind, payload=None):
        self.events.put((kind, self.session, payload))

    def run(self):
        cap = cv2.VideoCapture(self.source)
        try:
            if not cap.isOpened():
                self._emit("error", "Không thể mở nguồn video. Hãy kiểm tra camera, URL hoặc tệp video.")
                return
            fps = cap.get(cv2.CAP_PROP_FPS)
            fps = fps if fps and 1 <= fps <= 120 else 25.0
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            self._emit("opened", {
                "duration": count / fps if self.is_file and count > 0 else 0.0,
                "is_file": self.is_file,
                "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            })

            next_time = time.monotonic()
            lost = False
            while not self.stop_event.is_set():
                with self._lock:
                    target, self._seek_target = self._seek_target, None
                    generation = self.generation
                if target is not None:
                    cap.set(cv2.CAP_PROP_POS_MSEC, target * 1000)
                    next_time = time.monotonic()
                elif self.is_file and self.paused.is_set():
                    self.stop_event.wait(0.03)
                    next_time = time.monotonic()
                    continue

                ok, frame = cap.read()
                if not ok:
                    if self.is_file:
                        self._emit("ended")
                        break
                    if not lost:
                        lost = True
                        self._emit("connection", False)
                    cap.release()
                    if self.stop_event.wait(3):
                        break
                    cap = cv2.VideoCapture(self.source)
                    continue
                if lost:
                    lost = False
                    self._emit("connection", True)
                position = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 if self.is_file else time.monotonic()
                self.frames.put((self.session, generation, frame, position))

                if self.is_file:
                    next_time += 1.0 / (fps * self.speed)
                    delay = next_time - time.monotonic()
                    if delay > 0:
                        self.stop_event.wait(delay)
                    else:
                        next_time = time.monotonic()
        finally:
            cap.release()


class Detector:

    def __init__(self):
        self.general = self.pose = None
        self._general_key = None
        self._postures: dict = {}

    def prepare(self, cfg: Settings):
        key = (cfg.general_model, cfg.tracking)
        if key != self._general_key:
            self.general = YOLO(cfg.general_model)
            self._general_key = key
        if cfg.pose and self.pose is None:
            self.pose = YOLO(str(BASE_DIR / POSE_MODEL))

    def reset(self):
        for tracker in getattr(getattr(self.general, "predictor", None), "trackers", []):
            tracker.reset()
        self._postures = {}

    @staticmethod
    def _parse(result) -> list[Detection]:
        boxes = result.boxes
        ids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(boxes)
        return [Detection(str(result.names[int(c)]).lower(), float(p), tuple(map(int, xyxy)), i, int(c))
                for xyxy, c, p, i in zip(boxes.xyxy.tolist(), boxes.cls.tolist(), boxes.conf.tolist(), ids)]

    def process(self, frame, cfg: Settings):
        if cfg.tracking:
            result = self.general.track(frame, persist=True, conf=cfg.conf,
                                        tracker="bytetrack.yaml", verbose=False)[0]
        else:
            result = self.general.predict(frame, conf=cfg.conf, verbose=False)[0]
        general = self._parse(result)

        annotated = frame.copy()
        if cfg.pose:
            self._apply_pose(frame, annotated, general, cfg)
        for det in general:
            draw_detection(annotated, det)
        return annotated, general

    def _apply_pose(self, frame, annotated, general, cfg):
        result = self.pose.predict(frame, conf=cfg.conf, verbose=False)[0]
        if result.keypoints is None or len(result.boxes) == 0:
            return
        people = [d for d in general if d.label == "person"]
        free = list(people)
        for box, score, kpts in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(),
                                    result.keypoints.data.cpu().numpy()):
            det = max(free, key=lambda d: box_iou(d.box, box), default=None)
            posture = classify_posture(kpts, box)
            if det is not None and box_iou(det.box, box) >= 0.5:
                free.remove(det)
                if det.track_id is not None:
                    history = self._postures.setdefault(det.track_id, deque(maxlen=5))
                    history.append(posture)
                    posture = max(set(history), key=history.count)
                det.posture = posture
            elif all(box_iou(d.box, box) < 0.3 for d in people):
                det = Detection("person", float(score), tuple(map(int, box)), posture=posture)
                general.append(det)
            else:
                continue
            draw_skeleton(annotated, kpts, object_color(
                det.track_id if det.track_id is not None else det.class_id))


def draw_detection(image, det: Detection):
    color = object_color(det.track_id if det.track_id is not None else det.class_id)
    scale = max(0.5, image.shape[1] / 1600)
    thick = max(2, round(scale * 2))
    x1, y1, x2, y2 = det.box
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thick)
    text = vi_name(det.label)
    if det.track_id is not None:
        text += f" #{det.track_id}"
    text += f" {det.conf:.2f}"
    if det.posture:
        text += f" | {det.posture}"
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    top = max(0, y1 - h - 8)
    cv2.rectangle(image, (x1, top), (x1 + w + 6, top + h + 8), color, -1)
    cv2.putText(image, text, (x1 + 3, top + h + 3), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick)


def mark_objects(frame, detections):
    image = frame.copy()
    thick = max(2, image.shape[1] // 480)
    for det in detections:
        cv2.rectangle(image, det.box[:2], det.box[2:], ALERT_COLOR, thick)
    return image


def save_snapshot(image, label: str) -> str:
    ok, buffer = cv2.imencode(".jpg", image)
    if not ok:
        return ""
    try:
        SNAPSHOT_DIR.mkdir(exist_ok=True)
        path = SNAPSHOT_DIR / f"{f'{datetime.now():%Y%m%d_%H%M%S_%f}'[:-3]}_{label}.jpg"
        path.write_bytes(buffer.tobytes())
        return path.name
    except OSError:
        return ""


class CsvLogger:

    def __init__(self):
        self.pending: list = []
        self.failed = False

    def write(self, rows=()) -> str:
        self.pending = (self.pending + list(rows))[-5000:]
        if not self.pending:
            return ""
        path = LOG_DIR / f"log_{datetime.now():%Y%m%d}.csv"
        try:
            LOG_DIR.mkdir(exist_ok=True)
            new_file = not path.exists() or path.stat().st_size == 0
            with path.open("a", newline="", encoding="utf-8-sig") as file:
                writer = csv.writer(file)
                if new_file:
                    writer.writerow(LOG_HEADER)
                writer.writerows(self.pending)
        except OSError as exc:
            if self.failed:
                return ""
            self.failed = True
            return f"Chưa ghi được {path.name} (hãy đóng tệp nếu đang mở): {exc}"
        self.pending, self.failed = [], False
        return ""


class InferenceThread(threading.Thread):

    def __init__(self, frames: LatestSlot, results: LatestSlot, events: queue.Queue, settings: Settings):
        super().__init__(daemon=True)
        self.frames, self.results, self.events = frames, results, events
        self.settings = settings
        self.stop_event = threading.Event()
        self._load_requests = queue.Queue()
        self.detector = Detector()
        self.logger = CsvLogger()
        self.zones = ZoneMonitor()
        self.notifier = None
        self._logged: dict = {}
        self._source_name, self._is_file = "", False
        self._session = self._generation = None

    def request_load(self, session: int, source_name: str, is_file: bool):
        self._load_requests.put((session, source_name, is_file))

    def stop(self):
        self.stop_event.set()

    def run(self):
        while not self.stop_event.is_set():
            session = self._session
            try:
                if not self._load_requests.empty():
                    session, source_name, is_file = self._load_requests.get()
                    self._start_session(session, source_name, is_file)
                    continue
                try:
                    item = self.frames.get(0.05)
                except queue.Empty:
                    continue
                if item[0] == self._session:
                    self._handle_frame(*item)
            except Exception as exc:
                self._session = None
                self.events.put(("error", session, f"Lỗi mô hình: {exc}"))

    def _start_session(self, session: int, source_name: str, is_file: bool):
        self.detector.prepare(self.settings)
        self.detector.reset()
        self._logged.clear()
        self.zones.reset()
        self._source_name, self._is_file = source_name, is_file
        self._session, self._generation = session, 0
        self.events.put(("ready", session, None))

    def _row(self, kind, label, position, conf, track_id=None, posture="", image=""):
        return (f"{datetime.now():%Y-%m-%d %H:%M:%S}", self._source_name,
                f"{position:.1f}" if self._is_file else "", kind, vi_name(label),
                "" if track_id is None else track_id, f"{conf:.2f}", posture, image)

    def _detection_rows(self, general, position, now):
        rows = []
        for det in general:
            key = (det.label, det.track_id)
            if det.track_id is not None:
                last = self._logged.get(key)
                if last is not None and (not det.posture or det.posture == last):
                    continue
                self._logged[key] = det.posture
            else:
                if now - self._logged.get(key, float("-inf")) < LOG_INTERVAL:
                    continue
                self._logged[key] = now
            rows.append(self._row("phat hien", det.label, position, det.conf, det.track_id, det.posture))
        return rows

    def _handle_frame(self, session, generation, frame, position):
        cfg = self.settings
        self.detector.prepare(cfg)
        if generation != self._generation:
            self._generation = generation
            self.detector.reset()
            self._logged.clear()
            self.zones.reset()

        start = time.perf_counter()
        annotated, general = self.detector.process(frame, cfg)
        now = time.monotonic()
        rows = self._detection_rows(general, position, now)

        arrivals = {}
        for det in general:
            group = "person" if det.label == "person" else "vehicle" if det.label in VEHICLES else ""
            if not group:
                continue
            direction = self.zones.count(det.track_id, group, det.box, frame.shape)
            if direction:
                rows.append(self._row(f"qua vach ({direction})", det.label, position,
                                      det.conf, det.track_id))
            entered = self.zones.entered(group, det.track_id, det.box, frame.shape, now)
            if entered or (cfg.line_alert and direction):
                arrivals.setdefault(group, []).append(det)
        active = sorted(self.zones.active(now))

        if active:
            text = "CANH BAO " + " / ".join(vi_name(n).upper() for n in active)
            scale = max(0.8, annotated.shape[1] / 900)
            cv2.putText(annotated, text, (15, int(40 * scale)), cv2.FONT_HERSHEY_DUPLEX,
                        scale, ALERT_COLOR, max(2, int(scale * 2)))
        for name, objects in arrivals.items():
            marked = mark_objects(frame, objects)
            saved = save_snapshot(marked, name) if cfg.snapshots else ""
            if self.notifier:
                ids = [d.track_id if d.track_id is not None else object() for d in objects]
                self.notifier.add(name, ids, marked, self._source_name)
            rows += [self._row("canh bao", name, position, d.conf, d.track_id, image=saved)
                     for d in objects]
            self.events.put(("alert", session, (name, max(d.conf for d in objects), saved)))

        warning = self.logger.write(rows)
        if warning:
            self.events.put(("warning", session, warning))
        self.results.put((session, generation, annotated, general, active, position,
                          (time.perf_counter() - start) * 1000))