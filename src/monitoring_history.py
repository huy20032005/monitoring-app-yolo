import csv
import tkinter as tk
import webbrowser
from collections import Counter
from tkinter import ttk

import customtkinter as ctk
from PIL import Image

TYPES = {"Tất cả loại": "", "Người": "nguoi", "Phương tiện": "phuong tien"}
ALL_DATES = "Tất cả ngày"


def read_alerts(log_dir):
    alerts = {}
    for path in sorted(log_dir.glob("log_*.csv")):
        try:
            with path.open(encoding="utf-8-sig", newline="") as file:
                for row in csv.DictReader(file):
                    if row.get("su_kien") == "canh bao" and row.get("thoi_gian"):
                        key = (row.get("anh") or row["thoi_gian"], row.get("doi_tuong"))
                        alerts.setdefault(key, {**row, "count": 0})["count"] += 1
        except (OSError, csv.Error, UnicodeError):
            continue
    return sorted(alerts.values(), key=lambda item: item["thoi_gian"], reverse=True)


class HistoryWindow(ctk.CTkToplevel):

    def __init__(self, master, log_dir, snapshot_dir):
        super().__init__(master)
        self.title("Lịch sử cảnh báo")
        self.geometry("1040x660")
        self.log_dir, self.snapshot_dir = log_dir, snapshot_dir
        self.alerts, self.shown, self.path = [], [], None
        self.blank = ctk.CTkImage(Image.new("RGBA", (1, 1)), size=(1, 1))
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.grid(row=0, column=0, columnspan=2, sticky="ew", padx=14, pady=10)
        self.date_menu = ctk.CTkOptionMenu(bar, values=[ALL_DATES], command=lambda _v: self.apply())
        self.date_menu.pack(side="left")
        self.type_menu = ctk.CTkOptionMenu(bar, values=list(TYPES), command=lambda _v: self.apply())
        self.type_menu.pack(side="left", padx=10)
        ctk.CTkButton(bar, text="Làm mới", width=90, command=self.reload).pack(side="left")
        self.total = ctk.CTkLabel(bar, text="")
        self.total.pack(side="right")

        dark = ctk.get_appearance_mode() == "Dark"
        self.back, self.fore = ("#111B2E", "#E2E8F0") if dark else ("#FFFFFF", "#0F172A")
        ttk.Style(self).configure("History.Treeview", background=self.back, fieldbackground=self.back,
                                  foreground=self.fore, rowheight=26)
        self.table = ttk.Treeview(self, columns=("time", "type", "count", "source"), show="headings",
                                  style="History.Treeview")
        for name, title, width in (("time", "Thời gian", 150), ("type", "Loại", 100),
                                   ("count", "SL", 40), ("source", "Nguồn", 150)):
            self.table.heading(name, text=title)
            self.table.column(name, width=width)
        self.table.grid(row=1, column=0, sticky="nsew", padx=(14, 8))
        self.table.bind("<<TreeviewSelect>>", self.show_image)
        self.preview = ctk.CTkLabel(self, text="Chọn một cảnh báo để xem ảnh", width=480, height=300)
        self.preview.grid(row=1, column=1, padx=(0, 14))
        self.preview.bind("<Button-1>", lambda _e: self.path and webbrowser.open(self.path.as_uri()))

        self.chart = tk.Canvas(self, height=200, background=self.back, highlightthickness=0)
        self.chart.grid(row=2, column=0, columnspan=2, sticky="ew", padx=14, pady=12)
        self.chart.bind("<Configure>", lambda _e: self.draw_chart())
        self.reload()
        self.after(150, self.lift)

    def reload(self):
        self.alerts = read_alerts(self.log_dir)
        dates = sorted({item["thoi_gian"][:10] for item in self.alerts}, reverse=True)
        self.date_menu.configure(values=[ALL_DATES] + dates)
        self.apply()

    def apply(self):
        date, kind = self.date_menu.get(), TYPES[self.type_menu.get()]
        self.shown = [a for a in self.alerts
                      if (date == ALL_DATES or a["thoi_gian"].startswith(date))
                      and (not kind or a["doi_tuong"] == kind)]
        self.table.delete(*self.table.get_children())
        for index, a in enumerate(self.shown[:1000]):
            self.table.insert("", "end", iid=str(index),
                              values=(a["thoi_gian"], a["doi_tuong"], a["count"], a["nguon"]))
        self.total.configure(text=f"{sum(a['count'] for a in self.shown)} đối tượng cảnh báo")
        self.path = None
        self.preview.configure(image=self.blank, text="Chọn một cảnh báo để xem ảnh")
        self.draw_chart()

    def show_image(self, _event):
        selected = self.table.selection()
        if not selected:
            return
        name = self.shown[int(selected[0])].get("anh")
        path = self.snapshot_dir / name if name else None
        try:
            with Image.open(path) as source:
                image = source.copy()
        except (OSError, AttributeError):
            self.path = None
            self.preview.configure(image=self.blank, text="Không có ảnh cho cảnh báo này")
            return
        self.path = path
        image.thumbnail((480, 360))
        self.preview.configure(image=ctk.CTkImage(image, size=image.size), text="")

    def draw_chart(self):
        by_hour = self.date_menu.get() != ALL_DATES
        counts = Counter()
        for a in self.shown:
            counts[a["thoi_gian"][11:13] if by_hour else a["thoi_gian"][5:10]] += a["count"]
        labels = [f"{h:02d}" for h in range(24)] if by_hour else sorted(counts)[-14:]
        self.chart.delete("all")
        width = max(self.chart.winfo_width(), 300)
        self.chart.create_text(10, 12, anchor="w", fill=self.fore,
                               text="Số đối tượng cảnh báo theo " + ("giờ" if by_hour else "ngày"))
        step, top = (width - 20) / max(len(labels), 1), max(counts.values(), default=1)
        for index, label in enumerate(labels):
            x, value = 10 + index * step, counts[label]
            y = 175 - 135 * value / top
            self.chart.create_rectangle(x + step * 0.15, y, x + step * 0.85, 175, fill="#2563EB", width=0)
            self.chart.create_text(x + step / 2, 188, text=label, fill=self.fore)
            if value:
                self.chart.create_text(x + step / 2, y - 9, text=value, fill=self.fore)