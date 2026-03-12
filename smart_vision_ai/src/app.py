import tkinter as tk
from tkinter import ttk, messagebox, font
import threading
import sys
import os
import cv2
from PIL import Image, ImageTk
import sqlite3
from datetime import datetime
import webbrowser

# DeepFace is imported lazily inside the thread to avoid slow startup
DEEPFACE_MODEL    = "Facenet"   # Options: VGG-Face, Facenet512, ArcFace, SFace
DEEPFACE_DIST     = "cosine"
FRAME_SKIP        = 8           # Run DeepFace every N frames for real-time perf

# --- Path Setup ---
# Ensure scripts run from the smart_vision_ai root directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, 'src'))

from db_manager import DatabaseManager

# =====================================================================
# COLOR PALETTE & THEME
# =====================================================================
BG_DARK       = "#0D0F1A"
BG_CARD       = "#13162B"
BG_CARD2      = "#1A1E35"
ACCENT_BLUE   = "#4A90E2"
ACCENT_GREEN  = "#2ECC71"
ACCENT_RED    = "#E74C3C"
ACCENT_PURPLE = "#8B5CF6"
ACCENT_GOLD   = "#F59E0B"
TEXT_PRIMARY  = "#E8EAF6"
TEXT_MUTED    = "#637089"
BORDER_COLOR  = "#1F2645"

class SmartVisionApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("SmartVision – AI Attendance System")
        self.geometry("1280x800")
        self.minsize(1100, 700)
        self.configure(bg=BG_DARK)
        self.resizable(True, True)

        self.db = DatabaseManager()
        self._camera_running = False
        self._camera_thread = None
        self._attendance_running = False
        self._enroll_running = False
        self._cap = None

        self._setup_fonts()
        self._build_ui()
        self._refresh_stats()
        self._refresh_table()

        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _setup_fonts(self):
        self.font_title   = font.Font(family="Segoe UI", size=22, weight="bold")
        self.font_header  = font.Font(family="Segoe UI", size=13, weight="bold")
        self.font_body    = font.Font(family="Segoe UI", size=11)
        self.font_small   = font.Font(family="Segoe UI", size=9)
        self.font_stat    = font.Font(family="Segoe UI", size=28, weight="bold")
        self.font_mono    = font.Font(family="Consolas", size=10)
        self.font_btn     = font.Font(family="Segoe UI", size=11, weight="bold")

    # =================================================================
    # UI CONSTRUCTION
    # =================================================================
    def _build_ui(self):
        # ---- TOP HEADER BAR ----
        header = tk.Frame(self, bg="#090B16", height=64)
        header.pack(fill=tk.X, side=tk.TOP)
        header.pack_propagate(False)

        logo_frame = tk.Frame(header, bg="#090B16")
        logo_frame.pack(side=tk.LEFT, padx=24, pady=10)
        tk.Label(logo_frame, text="◉", font=("Segoe UI", 22), fg=ACCENT_BLUE, bg="#090B16").pack(side=tk.LEFT)
        tk.Label(logo_frame, text=" SmartVision", font=("Segoe UI", 18, "bold"), fg=TEXT_PRIMARY, bg="#090B16").pack(side=tk.LEFT)
        tk.Label(logo_frame, text="  AI Attendance System", font=("Segoe UI", 10), fg=TEXT_MUTED, bg="#090B16").pack(side=tk.LEFT, pady=4)

        time_frame = tk.Frame(header, bg="#090B16")
        time_frame.pack(side=tk.RIGHT, padx=24)
        self.lbl_time = tk.Label(time_frame, text="", font=("Segoe UI", 12), fg=TEXT_MUTED, bg="#090B16")
        self.lbl_time.pack()
        self._tick()

        # ---- MAIN BODY (sidebar + content) ----
        body = tk.Frame(self, bg=BG_DARK)
        body.pack(fill=tk.BOTH, expand=True)

        # Left Sidebar
        sidebar = tk.Frame(body, bg="#090B16", width=220)
        sidebar.pack(fill=tk.Y, side=tk.LEFT)
        sidebar.pack_propagate(False)
        self._build_sidebar(sidebar)

        # Content area with notebook tabs
        content = tk.Frame(body, bg=BG_DARK)
        content.pack(fill=tk.BOTH, expand=True, padx=0)

        self.notebook = ttk.Notebook(content)
        self._style_notebook()
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=16, pady=16)

        # Tabs
        self.tab_dashboard = tk.Frame(self.notebook, bg=BG_DARK)
        self.tab_camera    = tk.Frame(self.notebook, bg=BG_DARK)
        self.tab_enroll    = tk.Frame(self.notebook, bg=BG_DARK)
        self.tab_report    = tk.Frame(self.notebook, bg=BG_DARK)
        self.tab_students  = tk.Frame(self.notebook, bg=BG_DARK)

        self.notebook.add(self.tab_dashboard, text="  📊  Dashboard  ")
        self.notebook.add(self.tab_camera,    text="  📷  Live Attendance  ")
        self.notebook.add(self.tab_enroll,    text="  ➕  Enroll Student  ")
        self.notebook.add(self.tab_report,    text="  📋  Reports  ")
        self.notebook.add(self.tab_students,  text="  👥  Students  ")

        self._build_dashboard_tab()
        self._build_camera_tab()
        self._build_enroll_tab()
        self._build_report_tab()
        self._build_students_tab()

    def _style_notebook(self):
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('TNotebook', background=BG_DARK, borderwidth=0)
        style.configure('TNotebook.Tab',
                        background=BG_CARD2, foreground=TEXT_MUTED,
                        padding=[14, 8], font=("Segoe UI", 10, "bold"),
                        borderwidth=0)
        style.map('TNotebook.Tab',
                  background=[('selected', BG_CARD), ('active', '#1F2645')],
                  foreground=[('selected', TEXT_PRIMARY), ('active', TEXT_PRIMARY)])

    def _build_sidebar(self, parent):
        tk.Frame(parent, bg=BORDER_COLOR, height=1).pack(fill=tk.X)
        spacer = tk.Frame(parent, bg="#090B16", height=20)
        spacer.pack(fill=tk.X)

        nav_items = [
            ("📊  Dashboard",        0),
            ("📷  Live Attendance",  1),
            ("➕  Enroll Student",   2),
            ("📋  Reports",          3),
            ("👥  Students",         4),
        ]

        for label, tab_id in nav_items:
            btn = tk.Button(parent, text=label,
                            font=("Segoe UI", 11, "bold"),
                            fg=TEXT_MUTED, bg="#090B16",
                            activeforeground=TEXT_PRIMARY, activebackground=BORDER_COLOR,
                            relief=tk.FLAT, anchor='w', padx=24, pady=12, cursor='hand2',
                            command=lambda t=tab_id: self.notebook.select(t))
            btn.pack(fill=tk.X)

        tk.Frame(parent, bg=BORDER_COLOR, height=1).pack(fill=tk.X, pady=12)

        # Status indicator
        self.lbl_status_dot = tk.Label(parent, text="● System Ready", font=("Segoe UI", 10),
                                        fg=ACCENT_GREEN, bg="#090B16")
        self.lbl_status_dot.pack(pady=6)

        # Copyright
        lbl_cpy = tk.Label(parent, bg="#090B16")
        lbl_cpy.pack(side=tk.TOP, pady=12)
        tk.Label(lbl_cpy, text="© Copyright 2026 by Vishal Reddy.", font=("Segoe UI", 8), fg=TEXT_MUTED, bg="#090B16").pack()
        tk.Label(lbl_cpy, text="All Rights Reserved.", font=("Segoe UI", 8), fg=TEXT_MUTED, bg="#090B16").pack()

    # =================================================================
    # DASHBOARD TAB
    # =================================================================
    def _build_dashboard_tab(self):
        tab = self.tab_dashboard
        tk.Label(tab, text="System Overview", font=self.font_header,
                 fg=TEXT_PRIMARY, bg=BG_DARK).pack(anchor='w', pady=(4, 12))

        # Stats row
        stats_frame = tk.Frame(tab, bg=BG_DARK)
        stats_frame.pack(fill=tk.X)

        self.stat_cards = {}
        stats = [
            ("Total Students",   "0", ACCENT_BLUE,   "👥"),
            ("Today's Present",  "0", ACCENT_GREEN,  "✅"),
            ("Total Records",    "0", ACCENT_PURPLE, "📌"),
            ("Absent Today",     "0", ACCENT_RED,    "❌"),
        ]
        for title, val, color, icon in stats:
            card = self._make_stat_card(stats_frame, title, val, color, icon)
            card.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=6)

        # Recent Activity
        tk.Label(tab, text="Recent Attendance Activity", font=self.font_header,
                 fg=TEXT_PRIMARY, bg=BG_DARK).pack(anchor='w', pady=(20, 6))

        table_frame = tk.Frame(tab, bg=BG_CARD, bd=0, relief=tk.FLAT)
        table_frame.pack(fill=tk.BOTH, expand=True)

        cols = ("Name", "Student ID", "Date", "Time")
        style = ttk.Style()
        style.configure("Dark.Treeview",
                        background=BG_CARD2, foreground=TEXT_PRIMARY,
                        rowheight=30, fieldbackground=BG_CARD2,
                        font=("Segoe UI", 10))
        style.configure("Dark.Treeview.Heading",
                        background=BORDER_COLOR, foreground=ACCENT_BLUE,
                        font=("Segoe UI", 10, "bold"), relief="flat")
        style.map("Dark.Treeview",
                  background=[('selected', ACCENT_BLUE)],
                  foreground=[('selected', 'white')])

        self.dash_tree = ttk.Treeview(table_frame, columns=cols, show='headings',
                                       style="Dark.Treeview", height=12)
        for col in cols:
            self.dash_tree.heading(col, text=col)
            self.dash_tree.column(col, anchor='center', width=160)

        sb = ttk.Scrollbar(table_frame, orient='vertical', command=self.dash_tree.yview)
        self.dash_tree.configure(yscroll=sb.set)
        self.dash_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)

    def _make_stat_card(self, parent, title, value, color, icon):
        card = tk.Frame(parent, bg=BG_CARD, bd=0, relief=tk.FLAT, padx=18, pady=16)
        tk.Label(card, text=icon + "  " + title, font=("Segoe UI", 10, "bold"),
                 fg=TEXT_MUTED, bg=BG_CARD).pack(anchor='w')
        lbl = tk.Label(card, text=value, font=("Segoe UI", 32, "bold"),
                       fg=color, bg=BG_CARD)
        lbl.pack(anchor='w', pady=(4, 0))
        # Color accent bar at bottom
        tk.Frame(card, bg=color, height=3).pack(fill=tk.X, side=tk.BOTTOM)

        self.stat_cards[title] = lbl
        return card

    # =================================================================
    # CAMERA TAB
    # =================================================================
    def _build_camera_tab(self):
        tab = self.tab_camera
        left = tk.Frame(tab, bg=BG_DARK)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        right = tk.Frame(tab, bg=BG_DARK, width=280)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=(8, 0))
        right.pack_propagate(False)

        # Controls (Moved above the camera feed)
        ctrl = tk.Frame(left, bg=BG_DARK)
        ctrl.pack(fill=tk.X, pady=(0, 8))

        self.btn_start_cam = self._make_button(ctrl, "▶  Start Attendance", ACCENT_GREEN, self._start_attendance)
        self.btn_start_cam.pack(side=tk.LEFT, padx=(4, 6))
        self.btn_stop_cam = self._make_button(ctrl, "■  Stop", ACCENT_RED, self._stop_attendance, state=tk.DISABLED)
        self.btn_stop_cam.pack(side=tk.LEFT, padx=6)

        # Camera feed display
        self.cam_label = tk.Label(left, bg="#000000", text="📷 Camera feed will appear here\n\nClick 'Start Attendance' above",
                                  fg=TEXT_MUTED, font=("Segoe UI", 13))
        self.cam_label.pack(fill=tk.BOTH, expand=True, padx=4, pady=(0, 4))

        # Live log on the right
        tk.Label(right, text="Live Log", font=self.font_header, fg=TEXT_PRIMARY, bg=BG_DARK).pack(anchor='w', pady=(0, 6))
        log_frame = tk.Frame(right, bg=BG_CARD)
        log_frame.pack(fill=tk.BOTH, expand=True)
        self.live_log = tk.Text(log_frame, bg=BG_CARD2, fg=ACCENT_GREEN, font=self.font_mono,
                                 relief=tk.FLAT, wrap=tk.WORD, state=tk.DISABLED, padx=8, pady=8)
        self.live_log.pack(fill=tk.BOTH, expand=True)
        tk.Button(right, text="Clear Log", font=("Segoe UI", 9), fg=TEXT_MUTED, bg=BG_CARD2,
                  activeforeground=TEXT_PRIMARY, activebackground=BORDER_COLOR,
                  relief=tk.FLAT, command=self._clear_log, cursor='hand2').pack(fill=tk.X, pady=(4, 0))

    # =================================================================
    # ENROLL TAB
    # =================================================================
    def _build_enroll_tab(self):
        tab = self.tab_enroll

        # Form Card
        form_card = tk.Frame(tab, bg=BG_CARD, padx=32, pady=28)
        form_card.pack(fill=tk.X, pady=(0, 16))

        tk.Label(form_card, text="Enroll a New Student", font=("Segoe UI", 15, "bold"),
                 fg=TEXT_PRIMARY, bg=BG_CARD).grid(row=0, column=0, columnspan=2, sticky='w', pady=(0, 18))

        fields = [
            ("Full Name:", "e.g. Vishal Reddy"),
            ("Student ID (Numeric):", "e.g. 101"),
        ]
        self.enroll_entries = []
        for i, (lbl_text, placeholder) in enumerate(fields):
            tk.Label(form_card, text=lbl_text, font=self.font_body, fg=TEXT_MUTED,
                     bg=BG_CARD).grid(row=i+1, column=0, sticky='w', pady=8, padx=(0, 16))
            entry = tk.Entry(form_card, font=self.font_body, bg=BG_CARD2, fg=TEXT_PRIMARY,
                             insertbackground=TEXT_PRIMARY, relief=tk.FLAT,
                             width=36, bd=0)
            entry.insert(0, placeholder)
            entry.bind("<FocusIn>",  lambda e, ph=placeholder, en=entry: self._clear_placeholder(e, ph, en))
            entry.bind("<FocusOut>", lambda e, ph=placeholder, en=entry: self._set_placeholder(e, ph, en))
            entry.config(fg=TEXT_MUTED)
            entry.grid(row=i+1, column=1, sticky='ew', pady=8, ipady=8, padx=4)
            self.enroll_entries.append(entry)

        form_card.grid_columnconfigure(1, weight=1)

        # Enroll button
        self.btn_enroll = self._make_button(form_card, "📸  Start Enrollment", ACCENT_BLUE, self._start_enrollment)
        self.btn_enroll.grid(row=len(fields)+1, column=0, columnspan=2, pady=(16, 0), sticky='w')

        # Progress & status
        prog_card = tk.Frame(tab, bg=BG_CARD, padx=32, pady=16)
        prog_card.pack(fill=tk.X, pady=(0, 16))

        tk.Label(prog_card, text="Enrollment Progress", font=self.font_body, fg=TEXT_MUTED, bg=BG_CARD).pack(anchor='w')
        self.prog_bar = ttk.Progressbar(prog_card, length=600, maximum=30, mode='determinate')
        self.prog_bar.pack(fill=tk.X, pady=8)
        self.lbl_prog = tk.Label(prog_card, text="Ready to enroll.", font=self.font_body,
                                  fg=TEXT_MUTED, bg=BG_CARD)
        self.lbl_prog.pack(anchor='w')



    def _clear_placeholder(self, event, placeholder, entry):
        if entry.get() == placeholder:
            entry.delete(0, tk.END)
            entry.config(fg=TEXT_PRIMARY)

    def _set_placeholder(self, event, placeholder, entry):
        if not entry.get():
            entry.insert(0, placeholder)
            entry.config(fg=TEXT_MUTED)

    # =================================================================
    # REPORT TAB
    # =================================================================
    def _build_report_tab(self):
        tab = self.tab_report

        top = tk.Frame(tab, bg=BG_DARK)
        top.pack(fill=tk.X, pady=(0, 12))
        tk.Label(top, text="Attendance Reports", font=self.font_header, fg=TEXT_PRIMARY, bg=BG_DARK).pack(side=tk.LEFT)
        self._make_button(top, "🔄 Refresh", ACCENT_BLUE, self._refresh_report_table).pack(side=tk.RIGHT, padx=4)
        self._make_button(top, "💾 Export CSV", ACCENT_GREEN, self._export_csv).pack(side=tk.RIGHT, padx=4)

        # Filter bar
        filter_bar = tk.Frame(tab, bg=BG_CARD, padx=12, pady=10)
        filter_bar.pack(fill=tk.X, pady=(0, 8))
        tk.Label(filter_bar, text="Filter by Date:", font=self.font_body, fg=TEXT_MUTED, bg=BG_CARD).pack(side=tk.LEFT)
        self.filter_entry = tk.Entry(filter_bar, font=self.font_body, bg=BG_CARD2, fg=TEXT_PRIMARY,
                                      insertbackground=TEXT_PRIMARY, relief=tk.FLAT, width=16, bd=0)
        self.filter_entry.insert(0, datetime.now().strftime("%Y-%m-%d"))
        self.filter_entry.pack(side=tk.LEFT, padx=8, ipady=6)
        self._make_button(filter_bar, "Filter", ACCENT_PURPLE, self._apply_filter).pack(side=tk.LEFT)

        # Report table
        report_frame = tk.Frame(tab, bg=BG_CARD)
        report_frame.pack(fill=tk.BOTH, expand=True)

        rcols = ("Name", "Student ID", "Date", "Time")
        self.report_tree = ttk.Treeview(report_frame, columns=rcols, show='headings',
                                         style="Dark.Treeview")
        for col in rcols:
            self.report_tree.heading(col, text=col, command=lambda c=col: self._sort_tree(c))
            self.report_tree.column(col, anchor='center', width=200)

        sb2 = ttk.Scrollbar(report_frame, orient='vertical', command=self.report_tree.yview)
        self.report_tree.configure(yscroll=sb2.set)
        self.report_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb2.pack(side=tk.RIGHT, fill=tk.Y)

        self._refresh_report_table()

    def _apply_filter(self):
        date = self.filter_entry.get().strip()
        records = self.db.get_all_attendance()
        filtered = [r for r in records if r[2] == date]
        self._populate_tree(self.report_tree, filtered)

    def _sort_tree(self, col):
        records = [(self.report_tree.set(k, col), k) for k in self.report_tree.get_children('')]
        records.sort()
        for idx, (val, k) in enumerate(records):
            self.report_tree.move(k, '', idx)

    # =================================================================
    # STUDENTS TAB
    # =================================================================
    def _build_students_tab(self):
        tab = self.tab_students

        top = tk.Frame(tab, bg=BG_DARK)
        top.pack(fill=tk.X, pady=(0, 12))
        tk.Label(top, text="Enrolled Students Database", font=self.font_header, fg=TEXT_PRIMARY, bg=BG_DARK).pack(side=tk.LEFT)
        self._make_button(top, "🔄 Refresh", ACCENT_BLUE, self._refresh_enroll_table).pack(side=tk.RIGHT, padx=4)

        etable_frame = tk.Frame(tab, bg=BG_CARD)
        etable_frame.pack(fill=tk.BOTH, expand=True)

        ecols = ("ID", "Name", "Student ID")
        self.enroll_tree = ttk.Treeview(etable_frame, columns=ecols, show='headings',
                                         style="Dark.Treeview")
        for col in ecols:
            self.enroll_tree.heading(col, text=col)
            self.enroll_tree.column(col, anchor='center', width=300)

        sb_enroll = ttk.Scrollbar(etable_frame, orient='vertical', command=self.enroll_tree.yview)
        self.enroll_tree.configure(yscroll=sb_enroll.set)

        self.enroll_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb_enroll.pack(side=tk.RIGHT, fill=tk.Y)

        self._refresh_enroll_table()

    # =================================================================
    # BUTTON HELPER
    # =================================================================
    def _make_button(self, parent, text, color, command, state=tk.NORMAL):
        btn = tk.Button(parent, text=text, font=self.font_btn,
                        fg="white", bg=color, activeforeground="white",
                        activebackground=color, relief=tk.FLAT,
                        padx=18, pady=8, cursor='hand2',
                        command=command, state=state, bd=0)
        btn.bind("<Enter>", lambda e: btn.config(bg=self._lighten(color)))
        btn.bind("<Leave>", lambda e: btn.config(bg=color))
        return btn

    def _lighten(self, hex_color):
        r = min(255, int(hex_color[1:3], 16) + 30)
        g = min(255, int(hex_color[3:5], 16) + 30)
        b = min(255, int(hex_color[5:7], 16) + 30)
        return f"#{r:02x}{g:02x}{b:02x}"

    # =================================================================
    # LIVE ATTENDANCE LOGIC
    # =================================================================
    def _start_attendance(self):
        if self._attendance_running:
            return
        db_path = os.path.join(BASE_DIR, 'data', 'known_faces')
        if not os.path.exists(db_path) or not any(
                os.path.isdir(os.path.join(db_path, d)) for d in os.listdir(db_path)
                if os.path.isdir(os.path.join(db_path, d))):
            messagebox.showerror("No Students Enrolled",
                "No enrolled students found.\nPlease enroll at least one student first.")
            return

        self._attendance_running = True
        self.btn_start_cam.config(state=tk.DISABLED)
        self.btn_stop_cam.config(state=tk.NORMAL)
        self.lbl_status_dot.config(text="● Running", fg=ACCENT_GREEN)
        self._attendance_thread = threading.Thread(target=self._attendance_loop, daemon=True)
        self._attendance_thread.start()

    def _stop_attendance(self):
        self._attendance_running = False
        self.btn_start_cam.config(state=tk.NORMAL)
        self.btn_stop_cam.config(state=tk.DISABLED)
        self.lbl_status_dot.config(text="● System Ready", fg=ACCENT_GREEN)
        if self._cap:
            self._cap.release()
            self._cap = None
        self.cam_label.config(image='', text="📷 Camera stopped.\n\nClick 'Start Attendance' to resume.",
                               fg=TEXT_MUTED, font=("Segoe UI", 13))
        self._refresh_stats()
        self._refresh_table()

    def _attendance_loop(self):
        from deepface import DeepFace

        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        face_cascade = cv2.CascadeClassifier(cascade_path)
        db_path      = os.path.join(BASE_DIR, 'data', 'known_faces')

        self._cap = cv2.VideoCapture(0)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        frame_count = 0
        rec_state   = {"label": "Scanning...", "color": (200,200,200), "busy": False}

        def _resolve_identity(result_df_list):
            try:
                if not result_df_list or result_df_list[0].empty:
                    return None, None
                img_path = result_df_list[0].iloc[0]["identity"]
                folder   = os.path.basename(os.path.dirname(img_path))
                sid      = folder.split("_")[0]
                name     = self.db.get_student_name(str(sid))
                return sid, name
            except Exception:
                return None, None

        def _recognize_async(face_img):
            rec_state["busy"] = True
            try:
                results = DeepFace.find(
                    img_path          = face_img,
                    db_path           = db_path,
                    model_name        = DEEPFACE_MODEL,
                    detector_backend  = "skip",
                    distance_metric   = DEEPFACE_DIST,
                    enforce_detection = False,
                    silent            = True
                )
                sid, name = _resolve_identity(results)
                if sid and name:
                    marked, time_str = self.db.mark_attendance(sid)
                    if marked:
                        msg = f"✔ {name} ({sid}) marked at {time_str}"
                        self._log(msg)
                        self.after(0, self._refresh_stats)
                        self.after(0, self._refresh_table)
                        rec_state["label"] = f"{name} ✓ {time_str}"
                    else:
                        rec_state["label"] = f"{name} (Already Marked)"
                    rec_state["color"] = (0, 220, 80)
                else:
                    rec_state["label"] = "Unknown Face"
                    rec_state["color"] = (0, 60, 230)
            except Exception:
                rec_state["label"] = "Scanning..."
                rec_state["color"] = (200, 200, 200)
            finally:
                rec_state["busy"] = False

        while self._attendance_running:
            ret, frame = self._cap.read()
            if not ret:
                break

            frame_count += 1
            gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.2, 5, minSize=(80, 80))

            for (x, y, w, h) in faces:
                color = rec_state["color"]
                label = rec_state["label"]

                if frame_count % FRAME_SKIP == 0 and not rec_state["busy"]:
                    face_crop = frame[y:y+h, x:x+w].copy()
                    t = threading.Thread(target=_recognize_async,
                                        args=(face_crop,), daemon=True)
                    t.start()

                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.rectangle(frame, (x, y-36), (x+w, y), color, -1)
                cv2.putText(frame, label, (x+4, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

            # HUD watermark
            cv2.putText(frame, f"SmartVision | DeepFace/{DEEPFACE_MODEL}",
                        (8, frame.shape[0]-8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120,120,120), 1)

            # Push to Tkinter canvas
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img   = Image.fromarray(rgb)
            imgtk = ImageTk.PhotoImage(image=img)
            self.cam_label.config(image=imgtk, text='')
            self.cam_label.image = imgtk

        if self._cap:
            self._cap.release()

    # =================================================================
    # ENROLLMENT LOGIC
    # =================================================================
    def _start_enrollment(self):
        if self._enroll_running:
            return

        name_ph = "e.g. Vishal Reddy"
        id_ph   = "e.g. 101"
        name    = self.enroll_entries[0].get().strip()
        sid     = self.enroll_entries[1].get().strip()

        if not name or name == name_ph:
            messagebox.showwarning("Input Required", "Please enter the student's full name.")
            return
        if not sid or sid == id_ph:
            messagebox.showwarning("Input Required", "Please enter a numeric Student ID.")
            return
        if not sid.isdigit():
            messagebox.showerror("Invalid ID", "Student ID must be a number (e.g. 101).")
            return

        if not self.db.add_student(name, sid):
            messagebox.showerror("Duplicate ID", f"Student ID {sid} already exists.")
            return

        self._enroll_running  = True
        self.btn_enroll.config(state=tk.DISABLED)
        self.prog_bar['value'] = 0
        self.lbl_prog.config(text="Starting camera...", fg=ACCENT_BLUE)
        t = threading.Thread(target=self._enroll_loop, args=(name, sid), daemon=True)
        t.start()

    def _enroll_loop(self, name, sid):
        save_path    = os.path.join(BASE_DIR, 'data', 'known_faces', sid)
        os.makedirs(save_path, exist_ok=True)
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        face_detector = cv2.CascadeClassifier(cascade_path)

        cap   = cv2.VideoCapture(0)
        count = 0

        while count < 30:
            ret, frame = cap.read()
            if not ret:
                break
            gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_detector.detectMultiScale(gray, 1.3, 5)

            for (x, y, w, h) in faces:
                count += 1
                face_img = gray[y:y+h, x:x+w]
                cv2.imwrite(os.path.join(save_path, f"{sid}.{count}.jpg"), face_img)

                cv2.rectangle(frame, (x,y), (x+w, y+h), (255, 200, 0), 2)
                cv2.putText(frame, f"Capturing: {count}/30", (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 200, 0), 2)

                self.after(0, lambda c=count: self._update_progress(c))

            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img   = Image.fromarray(rgb)
            # Show on camera tab if open – for now skip; just show via window
            cv2.imshow("Enrollment - Look at Camera (ESC to cancel)", frame)
            if cv2.waitKey(100) & 0xff == 27:
                break

        cap.release()
        cv2.destroyAllWindows()

        # Clear DeepFace pkl cache so it rescans the new student on next run
        for pkl in [
            os.path.join(BASE_DIR, 'data', 'known_faces', f'representations_{DEEPFACE_MODEL.lower()}.pkl'),
            os.path.join(BASE_DIR, 'data', 'known_faces', 'representations_facenet.pkl'),
        ]:
            if os.path.exists(pkl):
                os.remove(pkl)
        self.after(0, self._enroll_done, name, sid)

    def _update_progress(self, count):
        self.prog_bar['value'] = count
        self.lbl_prog.config(text=f"Capturing face sample {count}/30 for enrollment...", fg=ACCENT_BLUE)

    def _enroll_done(self, name, sid):
        self._enroll_running = False
        self.btn_enroll.config(state=tk.NORMAL)
        self.prog_bar['value'] = 30
        self.lbl_prog.config(
            text=f"✅ {name} (ID: {sid}) enrolled! DeepFace will index on next run.",
            fg=ACCENT_GREEN)
        messagebox.showinfo("Enrollment Complete",
            f"✅ {name} enrolled successfully!\n"
            f"DeepFace ({DEEPFACE_MODEL}) will build face index automatically.")
        self._refresh_enroll_table()

    # _train_model() removed — DeepFace handles embeddings automatically.
    # No LBPH training required.

    # =================================================================
    # DATA REFRESH
    # =================================================================
    def _refresh_stats(self):
        conn    = sqlite3.connect(os.path.join(BASE_DIR, 'data', 'attendance.db'))
        cursor  = conn.cursor()
        today   = datetime.now().strftime("%Y-%m-%d")

        cursor.execute("SELECT COUNT(*) FROM students")
        total_students = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(DISTINCT student_id) FROM attendance WHERE date=?", (today,))
        today_present = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM attendance")
        total_records = cursor.fetchone()[0]

        absent = total_students - today_present
        conn.close()

        updates = {
            "Total Students": str(total_students),
            "Today's Present": str(today_present),
            "Total Records": str(total_records),
            "Absent Today": str(max(0, absent)),
        }
        for k, v in updates.items():
            if k in self.stat_cards:
                self.stat_cards[k].config(text=v)

    def _refresh_table(self):
        records = self.db.get_all_attendance()
        records.sort(key=lambda r: (r[2], r[3]), reverse=True)
        self._populate_tree(self.dash_tree, records[:50])

    def _refresh_report_table(self):
        records = self.db.get_all_attendance()
        self._populate_tree(self.report_tree, records)

    def _populate_tree(self, tree, records):
        for item in tree.get_children():
            tree.delete(item)
        for i, row in enumerate(records):
            tag = 'even' if i % 2 == 0 else 'odd'
            tree.insert('', tk.END, values=row, tags=(tag,))
        tree.tag_configure('even', background=BG_CARD2)
        tree.tag_configure('odd',  background=BG_CARD)

    def _refresh_enroll_table(self):
        conn   = sqlite3.connect(os.path.join(BASE_DIR, 'data', 'attendance.db'))
        cursor = conn.cursor()
        cursor.execute("SELECT id, name, student_id FROM students")
        rows   = cursor.fetchall()
        conn.close()
        for item in self.enroll_tree.get_children():
            self.enroll_tree.delete(item)
        for row in rows:
            self.enroll_tree.insert('', tk.END, values=row)

    def _refresh_report_table(self):
        records = self.db.get_all_attendance()
        self._populate_tree(self.report_tree, records)

    def _export_csv(self):
        records = self.db.get_all_attendance()
        if not records:
            messagebox.showinfo("No Data", "No attendance records to export.")
            return
        import pandas as pd
        df = __import__('pandas').DataFrame(records, columns=['Name', 'Student ID', 'Date', 'Time'])
        out_path = os.path.join(BASE_DIR, 'data', 'attendance_report.csv')
        df.to_csv(out_path, index=False)
        messagebox.showinfo("Exported!", f"✅ Report exported to:\n{out_path}")

    # =================================================================
    # LIVE LOG
    # =================================================================
    def _log(self, msg):
        def _do():
            self.live_log.config(state=tk.NORMAL)
            ts = datetime.now().strftime("%H:%M:%S")
            self.live_log.insert(tk.END, f"[{ts}] {msg}\n")
            self.live_log.see(tk.END)
            self.live_log.config(state=tk.DISABLED)
        self.after(0, _do)

    def _clear_log(self):
        self.live_log.config(state=tk.NORMAL)
        self.live_log.delete('1.0', tk.END)
        self.live_log.config(state=tk.DISABLED)

    # =================================================================
    # CLOCK
    # =================================================================
    def _tick(self):
        now = datetime.now().strftime("%A, %d %B %Y  |  %I:%M:%S %p")
        self.lbl_time.config(text=now)
        self.after(1000, self._tick)

    # =================================================================
    # CLOSE
    # =================================================================
    def _on_close(self):
        self._attendance_running = False
        self._enroll_running = False
        if self._cap:
            self._cap.release()
        cv2.destroyAllWindows()
        self.destroy()


if __name__ == "__main__":
    app = SmartVisionApp()
    app.mainloop()
