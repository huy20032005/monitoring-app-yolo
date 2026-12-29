import json
import os
import queue
import threading
import time
import uuid
from datetime import datetime
from http.client import HTTPException
from pathlib import Path
from urllib import error, request

import cv2

CONFIG = Path(__file__).resolve().parent.parent / "telegram.json"
NAMES = {"person": "người", "vehicle": "phương tiện"}


def load_config():
    data = {"enabled": False, "token": os.getenv("TELEGRAM_BOT_TOKEN", ""),
            "chat_id": os.getenv("TELEGRAM_CHAT_ID", ""), "interval": 60, "photo": True}
    try:
        data.update(json.loads(CONFIG.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        pass
    return data


def save_config(data):
    CONFIG.write_text(json.dumps(data), encoding="utf-8")


def send(config, text, photo=None):
    method, field = ("sendPhoto", "caption") if photo else ("sendMessage", "text")
    boundary = uuid.uuid4().hex
    body = b""
    for name, value in (("chat_id", config["chat_id"]), (field, text)):
        body += f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
    if photo:
        body += (f'--{boundary}\r\nContent-Disposition: form-data; name="photo"; filename="alert.jpg"\r\n'
                 "Content-Type: image/jpeg\r\n\r\n").encode() + photo + b"\r\n"
    body += f"--{boundary}--\r\n".encode()
    try:
        call = request.Request(f"https://api.telegram.org/bot{config['token']}/{method}", body,
                               {"Content-Type": f"multipart/form-data; boundary={boundary}"})
        with request.urlopen(call, timeout=20) as response:
            response.read()
        return "", 0
    except error.HTTPError as exc:
        try:
            info = json.load(exc)
        except ValueError:
            info = {}
        return (f"Telegram lỗi {exc.code}: {info.get('description', '')}",
                info.get("parameters", {}).get("retry_after", 0))
    except (OSError, ValueError, HTTPException) as exc:
        return f"Không gửi được Telegram ({type(exc).__name__})", 0


class Notifier(threading.Thread):

    def __init__(self, report):
        super().__init__(daemon=True)
        self.config = load_config()
        self.report = report
        self.inbox = queue.Queue(maxsize=200)
        self.pending = {}
        self.latest = None
        self.next_send = self.next_status = 0.0
        self.last_error = ""

    def _put(self, item):
        if self.config["enabled"]:
            try:
                self.inbox.put_nowait(item)
            except queue.Full:
                pass

    def add(self, group, ids, image, source):
        self._put((group, ids, image, source))

    def status(self, text):
        self._put((None, None, None, text))

    def run(self):
        while True:
            try:
                item = self.inbox.get(timeout=0.5)
                while True:
                    self._collect(*item)
                    item = self.inbox.get_nowait()
            except queue.Empty:
                pass
            if not self.config["enabled"]:
                self.pending.clear()
            elif self.pending and time.monotonic() >= self.next_send:
                self._flush()

    def _collect(self, group, ids, image, source):
        if group:
            self.pending.setdefault(group, set()).update(ids)
            self.latest = (image, source)
        elif time.monotonic() >= self.next_status:
            self.next_status = time.monotonic() + self.config["interval"]
            self._result(send(self.config, source)[0])

    def _flush(self):
        image, source = self.latest
        found = ", ".join(f"{len(ids)} {NAMES[group]}" for group, ids in self.pending.items())
        text = f"⚠ Cảnh báo giám sát\nNguồn: {source}\nLúc: {datetime.now():%H:%M:%S %d/%m}\nPhát hiện: {found}"
        photo = None
        if self.config["photo"]:
            ok, buffer = cv2.imencode(".jpg", image)
            photo = buffer.tobytes() if ok else None
        message, retry_after = send(self.config, text, photo)
        self.next_send = time.monotonic() + (retry_after or self.config["interval"])
        if not retry_after:
            self.pending.clear()
        self._result(message)

    def _result(self, message):
        if message and message != self.last_error:
            self.report(message)
        self.last_error = message