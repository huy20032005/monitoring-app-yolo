import json
from pathlib import Path

import cv2
import numpy as np

MARGIN = 0.01
GRAB_PIXELS = 16
REARM_SEC, HOLD_SEC, CONFIRM_FRAMES, MOVE = 3.0, 1.5, 2, 0.03
STORE = Path(__file__).resolve().parent.parent / "zones.json"
COLOR_LINE, COLOR_ZONE = (0, 215, 255), (38, 38, 220)

def rect(x1, y1, x2, y2):
    return (x1, y1), (x2, y1), (x2, y2), (x1, y2)


ROI_PRESETS = {
    "Toàn khung": rect(0, 0, 1, 1),
    "Nửa dưới": rect(0, .5, 1, 1),
    "Nửa trái": rect(0, 0, .5, 1),
    "Nửa phải": rect(.5, 0, 1, 1),
    "Vùng giữa": rect(.2, .25, .8, .9),
    "Xóa vùng và vạch": (),
}


def anchor(box):
    return (box[0] + box[2]) / 2, float(box[3])


def cross(a, b, p):
    return float((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]))


def to_norm(event, widget, size, clamp=False):
    if not size:
        return None
    x = (event.x_root - widget.winfo_rootx() - (widget.winfo_width() - size[0]) / 2) / size[0]
    y = (event.y_root - widget.winfo_rooty() - (widget.winfo_height() - size[1]) / 2) / size[1]
    if clamp:
        return min(max(x, 0), 1), min(max(y, 0), 1)
    return (x, y) if 0 <= x <= 1 and 0 <= y <= 1 else None


def to_pixels(points, shape):
    height, width = shape[:2]
    return np.array([(x * width, y * height) for x, y in points], np.float32)


def read_store():
    try:
        return json.loads(STORE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


class ZoneMonitor:

    def __init__(self):
        self.mode = "zone"
        self.clear()

    def clear(self):
        self.zone, self.line = (), ()
        self.grab = None
        self.shape = None
        self.reset()

    def reset(self):
        self.trails = {}
        self.reset_counts()

    def reset_counts(self):
        self.last = {}
        self.contacts = {}
        self.counts = {"person": [0, 0], "vehicle": [0, 0]}

    def use_preset(self, name):
        self.zone = ROI_PRESETS[name]
        if not self.zone:
            self.line = ()
        self.reset_counts()

    def save(self, key):
        if not key:
            return
        data = read_store()
        if self.zone or self.line:
            data[key] = {"zone": self.zone, "line": self.line}
        else:
            data.pop(key, None)
        try:
            STORE.write_text(json.dumps(data), encoding="utf-8")
        except OSError:
            pass

    def load(self, key):
        saved = read_store().get(key)
        if saved:
            self.zone = tuple(map(tuple, saved.get("zone", ())))
            self.line = tuple(map(tuple, saved.get("line", ())))
            self.reset_counts()

    def press(self, point, size):
        for kind in (self.mode, "line" if self.mode == "zone" else "zone"):
            for index, (x, y) in enumerate(getattr(self, kind)):
                if np.hypot((x - point[0]) * size[0], (y - point[1]) * size[1]) < GRAB_PIXELS:
                    self.grab = (kind, index)
                    return
        self.grab = ("new", point)

    def drag(self, point):
        if not self.grab:
            return
        kind, value = self.grab
        if kind == "new":
            if self.mode == "line" and np.hypot(point[0] - value[0], point[1] - value[1]) >= .05:
                self.line = (value, point)
                self.reset_counts()
            elif self.mode == "zone" and min(abs(point[0] - value[0]), abs(point[1] - value[1])) >= .03:
                self.zone = rect(*value, *point)
                self.reset_counts()
            return
        points = list(getattr(self, kind))
        if value < len(points):
            points[value] = point
            setattr(self, kind, tuple(points))
            self.reset_counts()

    def auto_line(self):
        if not self.shape:
            return False
        height, width = self.shape[:2]
        moves = [(a, b) for a, b in list(self.trails.values())
                 if np.hypot(b[0] - a[0], b[1] - a[1]) > 0.1 * height]
        if len(moves) < 3:
            return False
        data = np.array(moves, np.float32) / (width, height)
        dx, dy = np.abs(data[:, 1] - data[:, 0]).sum(axis=0) * (width, height)
        x, y = map(float, np.median(data.mean(axis=1), axis=0))
        low, high = data.reshape(-1, 2).min(axis=0), data.reshape(-1, 2).max(axis=0)
        if dy >= dx:
            self.line = (float(low[0]), y), (float(high[0]), y)
        else:
            self.line = (x, float(high[1])), (x, float(low[1]))
        self.reset_counts()
        return True

    def entered(self, group, track_id, box, shape, now):
        zone = self.zone
        if len(zone) < 3:
            return False
        point = anchor(box)
        key = (group, track_id)
        first, hits, last, done = self.contacts.get(key, (point, 0, now, False))
        if now - last > REARM_SEC:
            hits, done = 0, False
        if cv2.pointPolygonTest(to_pixels(zone, shape), point, False) < 0:
            self.contacts[key] = (first, 0, last, done)
            return False
        moved = track_id is None or np.hypot(point[0] - first[0], point[1] - first[1]) > MOVE * shape[0]
        hits += 1
        ready = bool(not done and moved and hits >= CONFIRM_FRAMES)
        self.contacts[key] = (first, hits, now, done or ready)
        return ready

    def active(self, now):
        return {group for (group, _), (_, _, last, done) in list(self.contacts.items())
                if done and now - last < HOLD_SEC}

    def count(self, track_id, group, box, shape):
        if track_id is None:
            return ""
        point = anchor(box)
        seen = self.trails.get(track_id)
        self.trails[track_id] = (seen[0] if seen else point, point)
        self.shape = shape
        line = self.line
        if len(line) != 2:
            return ""
        a, b = to_pixels(line, shape)
        length = float(np.linalg.norm(b - a))
        if not length:
            return ""
        distance = cross(a, b, point) / length
        if abs(distance) < MARGIN * shape[0]:
            return ""
        old = self.last.get(track_id)
        self.last[track_id] = (point, distance > 0)
        if old is None or old[1] == (distance > 0):
            return ""
        if cross(old[0], point, a) * cross(old[0], point, b) > 0:
            return ""
        self.counts[group][0 if distance > 0 else 1] += 1
        return "vao" if distance > 0 else "ra"

    def draw(self, image):
        zone, line = self.zone, self.line
        thick = max(2, image.shape[1] // 480)
        scale = max(0.6, image.shape[1] / 1400)
        if len(zone) > 2:
            corners = to_pixels(zone, image.shape).astype(np.int32)
            shade = image.copy()
            cv2.fillPoly(shade, [corners], COLOR_ZONE)
            cv2.addWeighted(shade, 0.12, image, 0.88, 0, image)
            cv2.polylines(image, [corners], True, COLOR_ZONE, thick)
            for x, y in corners:
                cv2.circle(image, (int(x), int(y)), thick * 2, COLOR_ZONE, -1)
        if len(line) != 2:
            return image
        pixels = to_pixels(line, image.shape).astype(np.int32)
        cv2.polylines(image, [pixels], False, COLOR_LINE, thick)
        for x, y in pixels:
            cv2.circle(image, (int(x), int(y)), thick * 2, COLOR_LINE, -1)
        for row, (group, name) in enumerate((("vehicle", "Xe"), ("person", "Nguoi"))):
            entered, left = self.counts[group]
            position = (15, image.shape[0] - 15 - row * int(35 * scale))
            cv2.putText(image, f"{name}: vao {entered} | ra {left}", position,
                        cv2.FONT_HERSHEY_SIMPLEX, scale, COLOR_LINE, thick)
        return image