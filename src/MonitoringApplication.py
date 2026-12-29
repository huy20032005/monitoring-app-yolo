from __future__ import annotations
import queue
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import customtkinter as ctk
import cv2
from PIL import Image
from tkinter import filedialog, messagebox

from vision_engine import (BASE_DIR, GENERAL_MODELS, VEHICLES, InferenceThread, LatestSlot, Settings,
                           VideoWorker)
from urllib.parse import urlparse
from monitoring_history import HistoryWindow
from notifier import Notifier, save_config, send
from vision_engine import LOG_DIR, SNAPSHOT_DIR
from zone import ROI_PRESETS, to_norm

try:
    import winsound
except ImportError:
    winsound = None


APP_TITLE = "SIMPLE MONITORING SYSTEM"
DEFAULT_SIZE = "1440x900"
MIN_SIZE = (1120, 720)
ACCENT = "#2563EB"
ACCENT_HOVER = "#1D4ED8"
SUCCESS = "#16A34A"
DANGER = "#DC2626"
EVENT_COLORS = {"person": ACCENT, "vehicle": "#D97706"}
ALERT_TITLES = {"person": "Phát hiện người", "vehicle": "Phát hiện phương tiện"}
ALERT_TONES = {"person": (1400, 250, 2), "vehicle": (800, 450, 1)}
MAX_EVENTS = 40


class VisionMonitor(ctk.CTk):
    def __init__(self):
        super().__init__()
        ctk.set_appearance_mode("Light")
        ctk.set_default_color_theme("blue")

        self.title(APP_TITLE)
        self.geometry(DEFAULT_SIZE)
        self.minsize(*MIN_SIZE)
        self.configure(fg_color=("#F5F7FB", "#0B1220"))

        self.frame_slot, self.result_slot = LatestSlot(), LatestSlot()
        self.events_queue = queue.Queue()
        self.worker: Optional[VideoWorker] = None
        self.session = 0
        self.running = False
        self.paused = False
        self.pending_source = None
        self.current_frame = None
        self.current_photo = None
        self.shown_size = None
        self.zone_key = ""
        self.last_sound = {}
        self.history = None
        self.line_alert_var = ctk.BooleanVar(value=False)
        self.source_kind = "Webcam"
        self.source_is_file = False
        self.video_duration = 0.0
        self.video_position = 0.0
        self.playback_speed = 1.0
        self.fps_value = 0.0
        self._fps_tick = time.time()
        self._fps_frames = 0
        self._slider_updating = False
        self.video_path = ""
        self.sound_lock = threading.Lock()
        self.general_custom_path = ""
        self.general_choice = "YOLO26n"
        self.snapshot_var = ctk.BooleanVar(value=True)
        self._blank_image = ctk.CTkImage(Image.new("RGBA", (1, 1), (0, 0, 0, 0)), size=(1, 1))
        self._build_ui()
        self.engine = InferenceThread(self.frame_slot, self.result_slot, self.events_queue,
                                      self._read_settings())
        self.notifier = Notifier(lambda text: self.events_queue.put(("notify", None, text)))
        self.notifier.start()
        self.engine.notifier = self.notifier
        self.engine.start()
        self._update_clock()
        self._poll_video_queue()
        self._update_runtime_stats()
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    def _build_ui(self):
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)

        self.sidebar = ctk.CTkFrame(self, width=270, corner_radius=0, fg_color=("#FFFFFF", "#111B2E"))
        self.sidebar.grid(row=0, column=0, rowspan=2, sticky="nsew")
        self.sidebar.grid_propagate(False)
        self.sidebar.grid_rowconfigure(20, weight=1)

        self.header = ctk.CTkFrame(self, height=68, corner_radius=0, fg_color=("#FFFFFF", "#111B2E"))
        self.header.grid(row=0, column=1, sticky="ew", padx=(1, 0))
        self.header.grid_propagate(False)
        self.header.grid_columnconfigure(0, weight=1)

        self.body = ctk.CTkFrame(self, corner_radius=0, fg_color=("#F5F7FB", "#0B1220"))
        self.body.grid(row=1, column=1, sticky="nsew", padx=18, pady=(14, 18))
        self.body.grid_columnconfigure(0, weight=1)
        self.body.grid_columnconfigure(1, weight=0, minsize=300)
        self.body.grid_rowconfigure(0, weight=1)

        self._build_sidebar()
        self._build_header()
        self._build_body()

    def _section_label(self, parent, text):
        return ctk.CTkLabel(parent, text=text.upper(), font=ctk.CTkFont(size=10, weight="bold"),
                            text_color=("#94A3B8", "#718096"), anchor="w")

    def _build_sidebar(self):
        brand = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        brand.pack(fill="x", padx=20, pady=(22, 24))
        logo = ctk.CTkFrame(brand, width=38, height=38, corner_radius=11, fg_color=ACCENT)
        logo.pack(side="left")
        logo.pack_propagate(False)
        ctk.CTkLabel(logo, text="◉", text_color="white", font=ctk.CTkFont(size=22, weight="bold")).pack(expand=True)
        titlebox = ctk.CTkFrame(brand, fg_color="transparent")
        titlebox.pack(side="left", padx=10)
        ctk.CTkLabel(titlebox, text="VISION", font=ctk.CTkFont(size=16, weight="bold"),
                     text_color=("#0F172A", "#F8FAFC")).pack(anchor="w")
        ctk.CTkLabel(titlebox, text="MONITORING SYSTEM", font=ctk.CTkFont(size=9, weight="bold"),
                     text_color=("#94A3B8", "#718096")).pack(anchor="w")

        self._section_label(self.sidebar, "Video source").pack(fill="x", padx=20, pady=(0, 8))
        self.source_menu = ctk.CTkOptionMenu(
            self.sidebar, values=["Webcam", "Camera IP", "Video File"],
            command=self._source_changed, height=36, corner_radius=8,
            fg_color=("#EFF4FF", "#1E293B"), button_color=ACCENT,
            button_hover_color=ACCENT_HOVER, text_color=("#1E40AF", "#DBEAFE"),
            dropdown_fg_color=("#FFFFFF", "#1E293B"))
        self.source_menu.pack(fill="x", padx=20)
        self.source_input = ctk.CTkEntry(self.sidebar, height=35, corner_radius=8,
                                         placeholder_text="Camera index (0)")
        self.source_input.insert(0, "0")
        self.source_input.pack(fill="x", padx=20, pady=(8, 7))
        self.browse_button = ctk.CTkButton(self.sidebar, text="Chọn tệp video", height=32,
                                           corner_radius=8, fg_color=("#E8EEF9", "#26344C"),
                                           hover_color=("#DCE7F8", "#33445F"),
                                           text_color=("#334155", "#E2E8F0"),
                                           command=self._browse_video)
        self.browse_button.pack(fill="x", padx=20, pady=(0, 10))
        self.browse_button.pack_forget()

        self._section_label(self.sidebar, "AI configuration").pack(fill="x", padx=20, pady=(10, 8))
        self.model_menu = ctk.CTkOptionMenu(self.sidebar, values=[*GENERAL_MODELS, "Custom model"],
                                            height=35, corner_radius=8, command=self._model_changed)
        self.model_menu.set(self.general_choice)
        self.model_menu.pack(fill="x", padx=20)
        ctk.CTkLabel(self.sidebar, text="Confidence threshold", anchor="w",
                     font=ctk.CTkFont(size=11), text_color=("#475569", "#CBD5E1")).pack(fill="x", padx=20, pady=(13, 2))
        self.confidence_var = ctk.DoubleVar(value=0.35)
        self.confidence_slider = ctk.CTkSlider(self.sidebar, from_=0.1, to=0.95, number_of_steps=17,
                                               variable=self.confidence_var, command=self._update_confidence)
        self.confidence_slider.pack(fill="x", padx=20)
        self.confidence_value = ctk.CTkLabel(self.sidebar, text="0.35", anchor="e",
                                             font=ctk.CTkFont(size=10), text_color=("#64748B", "#94A3B8"))
        self.confidence_value.pack(fill="x", padx=20, pady=(1, 6))

        self._section_label(self.sidebar, "Detection options").pack(fill="x", padx=20, pady=(14, 8))
        self.tracking_var = ctk.BooleanVar(value=True)
        self.alert_var = ctk.BooleanVar(value=True)
        self.pose_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(self.sidebar, text="Object tracking", variable=self.tracking_var, command=self._apply_settings,
                        font=ctk.CTkFont(size=12), checkbox_width=18, checkbox_height=18).pack(anchor="w", padx=20, pady=5)
        ctk.CTkCheckBox(self.sidebar, text="Âm báo", variable=self.alert_var, command=self._apply_settings,
                        font=ctk.CTkFont(size=12), checkbox_width=18, checkbox_height=18).pack(anchor="w", padx=20, pady=5)
        ctk.CTkCheckBox(self.sidebar, text="Pose estimation", variable=self.pose_var, command=self._apply_settings,
                        font=ctk.CTkFont(size=12), checkbox_width=18, checkbox_height=18).pack(anchor="w", padx=20, pady=5)


        self.sidebar_spacer = ctk.CTkFrame(self.sidebar, height=0, fg_color="transparent")
        self.sidebar_spacer.pack(fill="both", expand=True)

        self.start_button = ctk.CTkButton(self.sidebar, text="▶  BẮT ĐẦU GIÁM SÁT", height=42,
                                           corner_radius=9, fg_color=ACCENT, hover_color=ACCENT_HOVER,
                                           font=ctk.CTkFont(size=12, weight="bold"), command=self.start_monitoring)
        self.start_button.pack(fill="x", padx=20, pady=(8, 8))
        self.stop_button = ctk.CTkButton(self.sidebar, text="■  DỪNG GIÁM SÁT", height=38,
                                         corner_radius=9, fg_color=("#FEE2E2", "#3A2028"),
                                         hover_color=("#FECACA", "#512630"),
                                         text_color=("#B91C1C", "#FCA5A5"),
                                         font=ctk.CTkFont(size=12, weight="bold"),
                                         command=self.stop_monitoring, state="disabled")
        self.stop_button.pack(fill="x", padx=20, pady=(0, 9))

    def _build_header(self):
        left = ctk.CTkFrame(self.header, fg_color="transparent")
        left.grid(row=0, column=0, sticky="w", padx=22)
        ctk.CTkLabel(left, text="Tổng quan giám sát", font=ctk.CTkFont(size=18, weight="bold"),
                     text_color=("#0F172A", "#F8FAFC")).pack(anchor="w")
        ctk.CTkLabel(left, text="Theo dõi video và phân tích đối tượng theo thời gian thực",
                     font=ctk.CTkFont(size=10), text_color=("#64748B", "#94A3B8")).pack(anchor="w")
        right = ctk.CTkFrame(self.header, fg_color="transparent")
        right.grid(row=0, column=1, sticky="e", padx=18)
        self.header_status = ctk.CTkLabel(right, text="●  Chưa kết nối", text_color=("#64748B", "#94A3B8"),
                                          font=ctk.CTkFont(size=11, weight="bold"))
        self.header_status.pack(side="left", padx=(0, 18))
        self.theme_switch = ctk.CTkSwitch(right, text="Dark", width=45, command=self._toggle_theme,
                                          font=ctk.CTkFont(size=11))
        self.theme_switch.pack(side="left", padx=(0, 18))
        ctk.CTkButton(right, text="⚙", width=34, height=34, corner_radius=9,
                      fg_color=("#F1F5F9", "#26344C"), hover_color=("#E2E8F0", "#33445F"),
                      text_color=("#334155", "#E2E8F0"), command=self._show_settings).pack(side="left", padx=(0, 10))
        ctk.CTkButton(right, text="Lịch sử cảnh báo", width=130, height=34, corner_radius=9,
                      command=self._show_history).pack(side="left")

    def _build_body(self):
        self.video_column = ctk.CTkFrame(self.body, fg_color="transparent")
        self.video_column.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
        self.video_column.grid_columnconfigure(0, weight=1)
        self.video_column.grid_rowconfigure(1, weight=1)

        title_row = ctk.CTkFrame(self.video_column, fg_color="transparent")
        title_row.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        ctk.CTkLabel(title_row, text="Màn hình giám sát", font=ctk.CTkFont(size=15, weight="bold"),
                     text_color=("#0F172A", "#F8FAFC")).pack(side="left")
        self.live_badge = ctk.CTkLabel(title_row, text="●  STANDBY", corner_radius=6,
                                       fg_color=("#E2E8F0", "#26344C"), text_color=("#475569", "#CBD5E1"),
                                       font=ctk.CTkFont(size=9, weight="bold"), padx=9, pady=5)
        self.live_badge.pack(side="right")
        ctk.CTkButton(title_row, text="Tự đặt vạch", width=90, height=28,
                      command=self._auto_line).pack(side="right", padx=8)
        mode = ctk.CTkSegmentedButton(title_row, values=["Vẽ ROI", "Vẽ vạch"], height=28,
                                      command=self._set_mode)
        mode.set("Vẽ ROI")
        mode.pack(side="right")
        self.zone_menu = ctk.CTkOptionMenu(title_row, values=list(ROI_PRESETS), width=130, height=28,
                                           command=self._choose_preset)
        self.zone_menu.set("Mẫu vùng ROI")
        self.zone_menu.pack(side="right", padx=8)

        player = ctk.CTkFrame(self.video_column, corner_radius=13, fg_color=("#FFFFFF", "#111B2E"),
                              border_width=1, border_color=("#E2E8F0", "#26344C"))
        player.grid(row=1, column=0, sticky="nsew")
        player.grid_columnconfigure(0, weight=1)
        player.grid_rowconfigure(0, weight=1)
        player.grid_propagate(False)
        self.video_canvas = ctk.CTkLabel(player, text="", fg_color=("#111827", "#070D18"),
                                         corner_radius=9)
        self.video_canvas.grid(row=0, column=0, sticky="nsew", padx=10, pady=(10, 8))
        self.video_canvas.bind("<Configure>", lambda _e: self._render_current_frame())
        self.video_canvas.bind("<ButtonPress-1>", self._zone_press)
        self.video_canvas.bind("<B1-Motion>", self._zone_drag)
        self.video_canvas.bind("<ButtonRelease-1>", self._zone_release)
        self.placeholder = ctk.CTkFrame(self.video_canvas, fg_color="transparent")
        self.placeholder.place(relx=0.5, rely=0.5, anchor="center")
        ctk.CTkLabel(self.placeholder, text="◉", font=ctk.CTkFont(size=48),
                     text_color="#64748B").pack()
        ctk.CTkLabel(self.placeholder, text="Chưa có nguồn video", font=ctk.CTkFont(size=16, weight="bold"),
                     text_color="#E2E8F0").pack(pady=(8, 3))
        ctk.CTkLabel(self.placeholder, text="Chọn Webcam, Camera IP hoặc Video File ở thanh bên trái",
                     font=ctk.CTkFont(size=11), text_color="#94A3B8").pack()

        controls = ctk.CTkFrame(player, fg_color="transparent")
        controls.grid(row=1, column=0, sticky="ew", padx=14, pady=(0, 10))
        controls.grid_columnconfigure(1, weight=1)
        self.time_label = ctk.CTkLabel(controls, text="00:00 / 00:00", width=112,
                                       font=ctk.CTkFont(size=10), text_color=("#64748B", "#94A3B8"))
        self.time_label.grid(row=0, column=0, padx=(0, 8))
        self.seek_var = ctk.DoubleVar(value=0)
        self.seek_slider = ctk.CTkSlider(controls, from_=0, to=100, variable=self.seek_var,
                                         command=self._seek_changed, state="disabled",
                                         progress_color=ACCENT, button_color=ACCENT)
        self.seek_slider.grid(row=0, column=1, sticky="ew", padx=4)
        self.play_button = ctk.CTkButton(controls, text="▶", width=34, height=30, corner_radius=7,
                                         command=self.toggle_pause, state="disabled")
        self.play_button.grid(row=0, column=2, padx=(8, 4))
        self.back_button = ctk.CTkButton(controls, text="−10s", width=48, height=30, corner_radius=7,
                                         fg_color=("#E8EEF9", "#26344C"), text_color=("#334155", "#E2E8F0"),
                                         hover_color=("#DCE7F8", "#33445F"), command=lambda: self.seek_relative(-10),
                                         state="disabled")
        self.back_button.grid(row=0, column=3, padx=3)
        self.forward_button = ctk.CTkButton(controls, text="+10s", width=48, height=30, corner_radius=7,
                                            fg_color=("#E8EEF9", "#26344C"), text_color=("#334155", "#E2E8F0"),
                                            hover_color=("#DCE7F8", "#33445F"), command=lambda: self.seek_relative(10),
                                            state="disabled")
        self.forward_button.grid(row=0, column=4, padx=3)
        self.speed_menu = ctk.CTkOptionMenu(controls, values=["0.25x", "0.5x", "1x", "1.5x", "2x"],
                                            width=76, height=30, command=self._change_speed)
        self.speed_menu.set("1x")
        self.speed_menu.grid(row=0, column=5, padx=(7, 0))

        bottom = ctk.CTkFrame(self.video_column, fg_color="transparent")
        bottom.grid(row=2, column=0, sticky="ew", pady=(12, 0))
        self._metric_card(bottom, "FPS", "0.0", "Tốc độ khung hình", 0)
        self._metric_card(bottom, "RESOLUTION", "--", "Độ phân giải", 1)
        self._metric_card(bottom, "SOURCE", "None", "Nguồn đầu vào", 2)

        self.info_column = ctk.CTkFrame(self.body, width=300, corner_radius=12,
                                        fg_color=("#FFFFFF", "#111B2E"),
                                        border_width=1, border_color=("#E2E8F0", "#26344C"))
        self.info_column.grid(row=0, column=1, sticky="nsew")
        self.info_column.grid_propagate(False)
        self.info_column.grid_columnconfigure(0, weight=1)
        self.info_column.grid_rowconfigure(6, weight=1)

        ctk.CTkLabel(self.info_column, text="Thông tin hệ thống", font=ctk.CTkFont(size=15, weight="bold"),
                     text_color=("#0F172A", "#F8FAFC")).grid(row=0, column=0, sticky="w", padx=16, pady=(17, 12))
        clock_card = ctk.CTkFrame(self.info_column, corner_radius=10, fg_color=("#F1F5F9", "#1B2940"))
        clock_card.grid(row=1, column=0, sticky="ew", padx=14, pady=(0, 12))
        ctk.CTkLabel(clock_card, text="THỜI GIAN HỆ THỐNG", font=ctk.CTkFont(size=9, weight="bold"),
                     text_color=("#64748B", "#94A3B8")).pack(anchor="w", padx=12, pady=(10, 2))
        self.date_label = ctk.CTkLabel(clock_card, text="--/--/----", font=ctk.CTkFont(size=12, weight="bold"),
                                       text_color=("#334155", "#E2E8F0"))
        self.date_label.pack(anchor="w", padx=12)
        self.clock_label = ctk.CTkLabel(clock_card, text="--:--:--", font=ctk.CTkFont(size=23, weight="bold"),
                                        text_color=("#1D4ED8", "#60A5FA"))
        self.clock_label.pack(anchor="w", padx=12, pady=(0, 10))

        ctk.CTkLabel(self.info_column, text="Thống kê nhận diện", font=ctk.CTkFont(size=13, weight="bold"),
                     text_color=("#0F172A", "#F8FAFC")).grid(row=2, column=0, sticky="w", padx=16, pady=(2, 8))
        stats = ctk.CTkFrame(self.info_column, fg_color="transparent")
        stats.grid(row=3, column=0, sticky="ew", padx=14)
        stats.grid_columnconfigure((0, 1), weight=1, uniform="tile")
        self._stat_tile(stats, "TỔNG ĐỐI TƯỢNG", "00", "◉", 0, 0)
        self._stat_tile(stats, "PERSON", "00", "●", 0, 1)
        self._stat_tile(stats, "VEHICLE", "00", "◆", 1, 0)
        self._stat_tile(stats, "OTHER", "00", "■", 1, 1)

        ctk.CTkFrame(self.info_column, height=1, fg_color=("#E2E8F0", "#26344C")).grid(
            row=4, column=0, sticky="ew", padx=14, pady=13)
        events_header = ctk.CTkFrame(self.info_column, fg_color="transparent")
        events_header.grid(row=5, column=0, sticky="new", padx=16)
        ctk.CTkLabel(events_header, text="Sự kiện nhận diện", font=ctk.CTkFont(size=13, weight="bold"),
                     text_color=("#0F172A", "#F8FAFC")).pack(side="left")
        ctk.CTkLabel(events_header, text="TRỰC TIẾP", font=ctk.CTkFont(size=8, weight="bold"),
                     text_color=("#64748B", "#94A3B8")).pack(side="right")
        self.events_list = ctk.CTkScrollableFrame(self.info_column, fg_color="transparent",
                                                  scrollbar_button_color=("#CBD5E1", "#334155"))
        self.events_list.grid(row=6, column=0, sticky="nsew", padx=10, pady=(4, 8))

        footer = ctk.CTkFrame(self.info_column, fg_color="transparent")
        footer.grid(row=7, column=0, sticky="ew", padx=14, pady=(0, 13))
        self.connection_label = ctk.CTkLabel(footer, text="●  Nguồn: Chưa kết nối",
                                             font=ctk.CTkFont(size=10), text_color=("#64748B", "#94A3B8"))
        self.connection_label.pack(anchor="w")

    def _metric_card(self, parent, title, value, subtitle, col):
        parent.grid_columnconfigure(col, weight=1)
        card = ctk.CTkFrame(parent, corner_radius=10, fg_color=("#FFFFFF", "#111B2E"),
                            border_width=1, border_color=("#E2E8F0", "#26344C"))
        card.grid(row=0, column=col, sticky="ew", padx=(0 if col == 0 else 6, 6 if col < 2 else 0))
        ctk.CTkLabel(card, text=title, font=ctk.CTkFont(size=9, weight="bold"),
                     text_color=("#94A3B8", "#718096")).pack(anchor="w", padx=12, pady=(9, 1))
        label = ctk.CTkLabel(card, text=value, font=ctk.CTkFont(size=16, weight="bold"),
                             text_color=("#0F172A", "#F8FAFC"))
        label.pack(anchor="w", padx=12)
        ctk.CTkLabel(card, text=subtitle, font=ctk.CTkFont(size=9),
                     text_color=("#64748B", "#94A3B8")).pack(anchor="w", padx=12, pady=(0, 9))
        setattr(self, f"metric_{title.lower()}", label)

    def _stat_tile(self, parent, title, value, symbol, row, col):
        tile = ctk.CTkFrame(parent, corner_radius=9, fg_color=("#F8FAFC", "#1B2940"))
        tile.grid(row=row, column=col, sticky="ew", padx=3, pady=2)
        value_label = ctk.CTkLabel(tile, text=value, height=24, font=ctk.CTkFont(size=18, weight="bold"),
                                   text_color=("#0F172A", "#F8FAFC"))
        value_label.pack(anchor="w", padx=10, pady=(5, 0))
        ctk.CTkLabel(tile, text=f"{symbol}  {title}", height=16, font=ctk.CTkFont(size=9, weight="bold"),
                     text_color=("#64748B", "#94A3B8")).pack(
            anchor="w", padx=10, pady=(0, 5))
        setattr(self, f"stat_{title.lower().replace(' ', '_')}", value_label)

    def _add_event(self, name, confidence, color, detail):
        card = ctk.CTkFrame(self.events_list, corner_radius=9, fg_color=("#F8FAFC", "#1B2940"))
        older = self.events_list.winfo_children()[:-1]
        card.pack(fill="x", padx=3, pady=4, **({"before": older[-1]} if older else {}))
        for stale in older[:max(0, len(older) - MAX_EVENTS + 1)]:
            stale.destroy()
        row = ctk.CTkFrame(card, fg_color="transparent")
        row.pack(fill="x", padx=10, pady=(8, 2))
        ctk.CTkLabel(row, text="●", text_color=color, font=ctk.CTkFont(size=10)).pack(side="left")
        ctk.CTkLabel(row, text=name, font=ctk.CTkFont(size=11, weight="bold"),
                     text_color=("#1E293B", "#E2E8F0")).pack(side="left", padx=6)
        ctk.CTkLabel(row, text=confidence, font=ctk.CTkFont(size=10, weight="bold"),
                     text_color=("#475569", "#CBD5E1")).pack(side="right")
        ctk.CTkLabel(card, text=detail, font=ctk.CTkFont(size=9),
                     text_color=("#94A3B8", "#94A3B8")).pack(anchor="w", padx=26, pady=(0, 8))

    def _source_changed(self, choice):
        self.source_kind = choice
        self.video_path = ""
        if not self.running:
            self._reset_zones()
        self.source_input.configure(state="normal")
        if choice == "Webcam":
            self.source_input.configure(placeholder_text="Camera index (0)")
            self.source_input.delete(0, "end")
            self.source_input.insert(0, "0")
            self.browse_button.pack_forget()
        elif choice == "Camera IP":
            self.source_input.configure(placeholder_text="RTSP URL, ví dụ rtsp://...")
            self.source_input.delete(0, "end")
            self.browse_button.pack_forget()
        else:
            self.source_input.delete(0, "end")
            self.source_input.configure(placeholder_text="Chưa chọn tệp video")
            self.source_input.configure(state="readonly")
            self.browse_button.pack(after=self.source_input, fill="x", padx=20, pady=(0, 10))

    def _browse_video(self):
        path = filedialog.askopenfilename(
            title="Chọn video",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv *.wmv"), ("All files", "*.*")]
        )
        if path:
            self.video_path = path
            if not self.running:
                self._reset_zones()
            self.source_input.configure(state="normal")
            self.source_input.delete(0, "end")
            self.source_input.insert(0, Path(path).name)
            self.source_input.configure(state="readonly")

    def _get_source(self):
        if self.source_kind == "Video File":
            if not self.video_path:
                raise ValueError("Vui lòng chọn tệp video.")
            if not Path(self.video_path).is_file():
                raise ValueError("Không tìm thấy tệp video đã chọn.")
            return self.video_path
        value = self.source_input.get().strip()
        if self.source_kind == "Webcam":
            try:
                return int(value or "0")
            except ValueError:
                raise ValueError("Camera index phải là một số nguyên, ví dụ 0 hoặc 1.")
        if not value:
            raise ValueError("Vui lòng nhập URL Camera IP.")
        return value

    def _read_settings(self) -> Settings:
        if self.general_choice == "Custom model":
            general = self.general_custom_path
        else:
            general = str(BASE_DIR / GENERAL_MODELS[self.general_choice])
        return Settings(general_model=general, conf=round(self.confidence_var.get(), 2),
                        tracking=self.tracking_var.get(), pose=self.pose_var.get(),
                        alert=self.alert_var.get(), snapshots=self.snapshot_var.get(),
                        line_alert=self.line_alert_var.get())

    def _apply_settings(self):
        self.engine.settings = self._read_settings()

    def _model_changed(self, choice):
        if choice == "Custom model":
            path = filedialog.askopenfilename(title="Chọn mô hình", filetypes=[("YOLO weights", "*.pt")])
            if not path:
                self.model_menu.set(self.general_choice)
                return
            self.general_custom_path = path
        self.general_choice = choice
        self._apply_settings()

    def start_monitoring(self):
        if self.running:
            return
        try:
            source = self._get_source()
        except ValueError as exc:
            messagebox.showwarning("Thiếu thông tin nguồn", str(exc))
            return
        self._stop_worker_only()
        self.session += 1
        self.running, self.paused = True, False
        self.pending_source = source
        self.source_is_file = False
        self._apply_settings()
        self._load_zones(source)
        is_file = self.source_kind == "Video File"
        name = Path(source).name if is_file else f"Webcam {source}" if self.source_kind == "Webcam" else "Camera IP"
        self.engine.request_load(self.session, name, is_file)
        self.source_menu.configure(state="disabled")
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.header_status.configure(text="●  Đang tải mô hình", text_color=("#D97706", "#FBBF24"))
        self.live_badge.configure(text="●  LOADING", fg_color=("#FEF3C7", "#45351B"),
                                  text_color=("#92400E", "#FDE68A"))
        self.connection_label.configure(text=f"●  Nguồn: {self.source_kind}")
        self.metric_source.configure(text=self.source_kind)

    def stop_monitoring(self):
        self._stop_worker_only()
        self.session += 1
        self.running, self.paused = False, False
        self.source_menu.configure(state="normal")
        self.current_frame = None
        self.current_photo = None
        self.video_canvas.configure(image=self._blank_image, text="")
        self.placeholder.place(relx=0.5, rely=0.5, anchor="center")
        self.start_button.configure(state="normal")
        self.stop_button.configure(state="disabled")
        self.header_status.configure(text="●  Chưa kết nối", text_color=("#64748B", "#94A3B8"))
        self._set_badge("●  STANDBY", ("#E2E8F0", "#26344C"), ("#475569", "#CBD5E1"))
        self.connection_label.configure(text="●  Nguồn: Chưa kết nối")
        self._disable_playback()
        self.time_label.configure(text="00:00 / 00:00")
        self.seek_var.set(0)
        self.metric_fps.configure(text="0.0")
        self.metric_resolution.configure(text="--")
        self.metric_source.configure(text="None")
        self._update_stats([])

    def _disable_playback(self):
        self.play_button.configure(state="disabled", text="▶")
        for widget in (self.seek_slider, self.back_button, self.forward_button):
            widget.configure(state="disabled")

    def _stop_worker_only(self):
        if self.worker:
            self.worker.stop()
            self.worker.join(timeout=0.4)
        self.worker = None

    def _poll_video_queue(self):
        try:
            while not self.events_queue.empty():
                kind, session, payload = self.events_queue.get_nowait()
                if kind == "notify" or session == self.session:
                    self._handle_event(kind, payload)
            try:
                self._handle_result(*self.result_slot.get())
            except queue.Empty:
                pass
        finally:
            self.after(15, self._poll_video_queue)

    def _handle_event(self, kind, payload):
        if kind == "ready":
            self.worker = VideoWorker(self.pending_source, self.session, self.frame_slot, self.events_queue)
            self.worker.speed = self.playback_speed
            self.worker.start()
        elif kind == "opened":
            self._on_video_opened(payload)
        elif kind == "notify":
            self._add_event("Telegram", "", "#0EA5E9", payload)
        elif kind == "connection":
            text = "Đã kết nối lại camera" if payload else "Mất kết nối camera, đang thử lại"
            self.header_status.configure(text=f"●  {text}", text_color=SUCCESS if payload else DANGER)
            self._add_event(text, "", SUCCESS if payload else DANGER, f"{datetime.now():%H:%M:%S}")
            self.notifier.status(f"{text} ({datetime.now():%H:%M:%S})")
        elif kind == "warning":
            self._warn(payload)
        elif kind == "alert":
            self._on_alert(*payload)
        elif kind == "error":
            self.stop_monitoring()
            self.header_status.configure(text="●  Lỗi", text_color=DANGER)
            self.after(0, lambda: messagebox.showerror("Lỗi giám sát", payload))
        elif kind == "ended":
            self.running = False
            self.worker = None
            self.source_menu.configure(state="normal")
            self.start_button.configure(state="normal")
            self.stop_button.configure(state="disabled")
            self._disable_playback()
            self._set_badge("●  VIDEO ENDED", ("#E2E8F0", "#26344C"), ("#475569", "#CBD5E1"))

    def _handle_result(self, session, generation, frame, general, active, position, _ms):
        if session != self.session or not self.worker:
            return
        self._fps_frames += 1
        if self.paused and not self.source_is_file:
            return
        self.current_frame = frame
        if self.source_is_file and generation == self.worker.generation:
            self.video_position = position
            self._update_timeline()
        self._render_current_frame()
        self._update_stats(general)
        if active:
            label = " + ".join({"person": "NGƯỜI", "vehicle": "PHƯƠNG TIỆN"}[name] for name in active)
            self._set_badge(f"●  CẢNH BÁO {label}", DANGER, "white")
        else:
            self._set_badge("●  VIDEO" if self.source_is_file else "●  LIVE",
                            ("#DCFCE7", "#173B2B"), ("#166534", "#86EFAC"))

    def _set_badge(self, text, fg_color, text_color):
        self.live_badge.configure(text=text, fg_color=fg_color, text_color=text_color)

    def _update_stats(self, general):
        persons = sum(d.label == "person" for d in general)
        vehicles = sum(d.label in VEHICLES for d in general)
        for label, value in ((self.stat_tổng_đối_tượng, len(general)), (self.stat_person, persons),
                             (self.stat_vehicle, vehicles), (self.stat_other, len(general) - persons - vehicles)):
            label.configure(text=f"{value:02d}")

    def _event_time(self):
        if self.source_is_file:
            return f"{self.source_kind} · tại {self._format_time(self.video_position)}"
        return f"{self.source_kind} · {datetime.now():%H:%M:%S}"

    def _on_alert(self, name, conf, saved):
        detail = self._event_time() + (f"\nẢnh: {saved}" if saved else "")
        self._add_event(ALERT_TITLES[name], f"{conf:.1%}" if conf else "", EVENT_COLORS[name], detail)
        if self.alert_var.get() and time.monotonic() - self.last_sound.get(name, 0) >= 3:
            self.last_sound[name] = time.monotonic()
            self._play_alarm(name)

    def _play_alarm(self, name):
        if winsound is None:
            self.bell()
            return

        def beep():
            frequency, duration, repeat = ALERT_TONES[name]
            with self.sound_lock:
                try:
                    for _ in range(repeat):
                        winsound.Beep(frequency, duration)
                except RuntimeError:
                    pass

        threading.Thread(target=beep, daemon=True).start()

    def _warn(self, message):
        self._add_event("Cảnh báo ghi log", "", DANGER, "Xem chi tiết trong hộp thoại")
        self.after(0, lambda: messagebox.showwarning("Cảnh báo", message))

    def _on_video_opened(self, info):
        self.source_is_file = info["is_file"]
        self.video_duration = info["duration"]
        self.header_status.configure(text="●  Đã kết nối", text_color=SUCCESS)
        self._set_badge("●  VIDEO" if self.source_is_file else "●  LIVE",
                        ("#DCFCE7", "#173B2B"), ("#166534", "#86EFAC"))
        self.play_button.configure(state="normal", text="Ⅱ")
        seekable = "normal" if self.source_is_file and self.video_duration > 0 else "disabled"
        self.seek_slider.configure(state=seekable, from_=0, to=max(1, self.video_duration))
        self.back_button.configure(state=seekable)
        self.forward_button.configure(state=seekable)
        self.metric_resolution.configure(text=f"{info['width']}×{info['height']}")
        self.metric_source.configure(text=self.source_kind)
        self.time_label.configure(text=f"00:00 / {self._format_time(self.video_duration)}")
        self.connection_label.configure(text=f"●  Đã kết nối · {self.source_kind}")

    def toggle_pause(self):
        if not self.worker:
            return
        self.paused = not self.paused
        if self.source_is_file:
            (self.worker.paused.set if self.paused else self.worker.paused.clear)()
        self.play_button.configure(text="▶" if self.paused else "Ⅱ")
        if self.paused:
            self.header_status.configure(text="●  Tạm dừng hiển thị", text_color=("#D97706", "#FBBF24"))
        else:
            self.header_status.configure(text="●  Đang phát", text_color=SUCCESS)

    def seek_relative(self, seconds):
        if not self.source_is_file or not self.worker:
            return
        self._seek_to(min(max(0, self.video_position + seconds), self.video_duration))

    def _seek_changed(self, value):
        if not self._slider_updating and self.source_is_file:
            self._seek_to(float(value))

    def _seek_to(self, seconds):
        if not self.worker:
            return
        self.video_position = seconds
        self.worker.request_seek(seconds)
        self._update_timeline()

    def _update_timeline(self):
        if self.source_is_file:
            self._slider_updating = True
            self.seek_var.set(min(self.video_duration, max(0, self.video_position)))
            self._slider_updating = False
            self.time_label.configure(text=f"{self._format_time(self.video_position)} / {self._format_time(self.video_duration)}")

    def _change_speed(self, value):
        self.playback_speed = float(value.replace("x", ""))
        if self.worker:
            self.worker.speed = self.playback_speed

    @staticmethod
    def _format_time(seconds):
        seconds = max(0, int(seconds))
        return f"{seconds // 60:02d}:{seconds % 60:02d}"

    def _render_current_frame(self):
        if self.current_frame is None or not self.winfo_exists():
            return
        self.placeholder.place_forget()
        frame = cv2.cvtColor(self.engine.zones.draw(self.current_frame.copy()), cv2.COLOR_BGR2RGB)
        image = Image.fromarray(frame)
        scale = ctk.ScalingTracker.get_widget_scaling(self.video_canvas)
        width = max(100, self.video_canvas.winfo_width() - 16)
        height = max(100, self.video_canvas.winfo_height() - 16)
        image.thumbnail((width, height), Image.Resampling.BILINEAR)
        self.shown_size = image.size
        size = (image.width / scale, image.height / scale)
        self.current_photo = ctk.CTkImage(light_image=image, dark_image=image, size=size)
        self.video_canvas.configure(image=self.current_photo, text="")

    def _zone_press(self, event):
        if self.current_frame is None:
            return
        point = to_norm(event, self.video_canvas, self.shown_size)
        if point:
            self.engine.zones.press(point, self.shown_size)

    def _zone_drag(self, event):
        if self.current_frame is None or not self.engine.zones.grab:
            return
        self.engine.zones.drag(to_norm(event, self.video_canvas, self.shown_size, clamp=True))
        self._render_current_frame()

    def _zone_release(self, _event):
        if self.engine.zones.grab:
            self.engine.zones.grab = None
            self._zones_changed()

    def _choose_preset(self, name):
        self.engine.zones.use_preset(name)
        self._zones_changed()

    def _auto_line(self):
        if self.engine.zones.auto_line():
            self._zones_changed()
        else:
            messagebox.showinfo("Tự đặt vạch",
                                "Cần bật Object tracking và chờ ít nhất 3 đối tượng di chuyển qua khung hình.")

    def _zones_changed(self):
        self.engine.zones.save(self.zone_key)
        self._render_current_frame()

    def _reset_zones(self):
        self.engine.zones.clear()
        self.zone_key = ""
        self.zone_menu.set("Mẫu vùng ROI")
        self._render_current_frame()

    def _load_zones(self, source):
        if self.source_kind == "Video File":
            key = f"video:{Path(source).name}"
        elif self.source_kind == "Webcam":
            key = f"webcam:{source}"
        else:
            url = urlparse(source)
            key = f"ip:{url.hostname}{url.path}"
        zones = self.engine.zones
        if key != self.zone_key:
            if self.zone_key:
                zones.clear()
            self.zone_key = key
            if not (zones.zone or zones.line):
                zones.load(key)
        zones.save(key)
        if not zones.zone:
            self._add_event("Chưa có vùng ROI", "", "#D97706", "Chỉ cảnh báo sau khi vẽ vùng ROI")

    def _update_clock(self):
        now = datetime.now()
        self.date_label.configure(text=now.strftime("%d/%m/%Y"))
        self.clock_label.configure(text=now.strftime("%H:%M:%S"))
        self.after(250, self._update_clock)

    def _update_runtime_stats(self):
        now = time.time()
        elapsed = now - self._fps_tick
        if elapsed >= 1.0:
            self.fps_value = self._fps_frames / elapsed
            self.metric_fps.configure(text=f"{self.fps_value:.1f}")
            self._fps_frames = 0
            self._fps_tick = now
        self.after(1000, self._update_runtime_stats)

    def _update_confidence(self, value):
        self.confidence_value.configure(text=f"{value:.2f}")
        if hasattr(self, "engine"):
            self._apply_settings()

    def _toggle_theme(self):
        ctk.set_appearance_mode("Dark" if self.theme_switch.get() else "Light")

    def _show_settings(self):
        dialog = ctk.CTkToplevel(self)
        dialog.title("Cài đặt")
        dialog.geometry("460x500")
        dialog.resizable(False, False)
        dialog.transient(self)
        dialog.after(100, dialog.grab_set)
        config = self.notifier.config
        for text, variable in (("Lưu ảnh khi có cảnh báo", self.snapshot_var),
                               ("Cảnh báo cả khi đi qua vạch", self.line_alert_var)):
            ctk.CTkSwitch(dialog, text=text, variable=variable,
                          command=self._apply_settings).pack(anchor="w", padx=22, pady=(14, 0))
        enabled = ctk.BooleanVar(value=config["enabled"])
        photo = ctk.BooleanVar(value=config["photo"])
        ctk.CTkSwitch(dialog, text="Gửi cảnh báo qua Telegram", variable=enabled).pack(anchor="w", padx=22, pady=(20, 8))
        token = ctk.CTkEntry(dialog, placeholder_text="Bot token", show="*")
        chat = ctk.CTkEntry(dialog, placeholder_text="Chat ID")
        for entry, key in ((token, "token"), (chat, "chat_id")):
            if config[key]:
                entry.insert(0, config[key])
            entry.pack(fill="x", padx=22, pady=5)
        ctk.CTkLabel(dialog, text="Khoảng cách tối thiểu giữa hai tin (giây)").pack(anchor="w", padx=22)
        interval = ctk.CTkOptionMenu(dialog, values=["30", "60", "120", "300"])
        interval.set(str(config["interval"]))
        interval.pack(anchor="w", padx=22)
        ctk.CTkSwitch(dialog, text="Gửi kèm ảnh", variable=photo).pack(anchor="w", padx=22, pady=10)

        def read():
            return {"enabled": enabled.get(), "token": token.get().strip(), "chat_id": chat.get().strip(),
                    "interval": int(interval.get()), "photo": photo.get()}

        def save():
            self.notifier.config = read()
            try:
                save_config(self.notifier.config)
            except OSError as exc:
                messagebox.showwarning("Cài đặt", f"Không lưu được cấu hình: {exc}", parent=dialog)
                return
            dialog.destroy()

        def test():
            data = read()

            def work():
                message = send(data, "Tin thử từ ứng dụng giám sát")[0] or "Đã gửi tin thử"
                self.events_queue.put(("notify", None, message))

            threading.Thread(target=work, daemon=True).start()

        buttons = ctk.CTkFrame(dialog, fg_color="transparent")
        buttons.pack(fill="x", padx=22, pady=10)
        ctk.CTkButton(buttons, text="Gửi thử", width=110, command=test).pack(side="left")
        ctk.CTkButton(buttons, text="Lưu", width=110, command=save).pack(side="right")

    def _set_mode(self, value):
        self.engine.zones.mode = "zone" if value == "Vẽ ROI" else "line"

    def _show_history(self):
        if self.history and self.history.winfo_exists():
            self.history.reload()
            self.history.lift()
        else:
            self.history = HistoryWindow(self, LOG_DIR, SNAPSHOT_DIR)

    def on_close(self):
        self._stop_worker_only()
        self.engine.stop()
        self.engine.join(timeout=1.0)
        self.destroy()


if __name__ == "__main__":
    app = VisionMonitor()
    app.mainloop()