"""
Attendance Dashboard
--------------------
Reads attendance.csv and displays a dark-themed GUI dashboard
with filtering, search, and live auto-refresh.

Usage:
  python attendance_dashboard.py
  python attendance_dashboard.py --csv attendance.csv
"""

import argparse
import csv
import os
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
import tkinter as tk
from tkinter import ttk, messagebox

# ── Theme ─────────────────────────────────────────────────────────────────────

BG_DARK    = "#0f1117"
BG_CARD    = "#1a1d27"
BG_HEADER  = "#12151f"
ACCENT     = "#00e676"
ACCENT2    = "#2979ff"
TEXT_MAIN  = "#e8eaf6"
TEXT_MUTED = "#78909c"
RED        = "#ef5350"
YELLOW     = "#ffd740"

FONT_TITLE = ("Consolas", 22, "bold")
FONT_HEAD  = ("Consolas", 11, "bold")
FONT_BODY  = ("Consolas", 10)
FONT_SMALL = ("Consolas", 9)
CSV_HEADERS = ["Name", "Date", "Time", "Status"]


# ── Data Helpers ──────────────────────────────────────────────────────────────

def load_csv(path: str):
    """Read all records from the attendance CSV file."""
    records = []
    if not os.path.exists(path):
        return records

    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames or []

        # Handle headerless CSV files by treating every row as data.
        if set(headers) != set(CSV_HEADERS):
            f.seek(0)
            raw_rows = list(csv.reader(f))
            # If first row looks like data, use the default headers.
            if raw_rows and raw_rows[0] != CSV_HEADERS:
                for row in raw_rows:
                    if len(row) == len(CSV_HEADERS):
                        records.append(dict(zip(CSV_HEADERS, row)))
                return records

            # Otherwise fallback to the standard DictReader output.
            f.seek(0)
            reader = csv.DictReader(f)

        for row in reader:
            if not row:
                continue
            if not all(key in row for key in CSV_HEADERS):
                continue
            records.append({key: row[key] for key in CSV_HEADERS})

    return records


def get_stats(records):
    """Compute summary statistics from the loaded records."""
    today = datetime.now().strftime("%Y-%m-%d")
    valid = [r for r in records if r.get("Name") and r.get("Date")]

    today_present = set(r["Name"] for r in valid if r["Date"] == today)
    all_names     = set(r["Name"] for r in valid)
    dates_seen    = sorted(set(r["Date"] for r in valid), reverse=True)
    person_count  = defaultdict(int)
    for r in valid:
        person_count[r["Name"]] += 1

    return {
        "today_present": today_present,
        "all_names":     all_names,
        "total_records": len(valid),
        "dates_seen":    dates_seen,
        "person_count":  dict(person_count),
        "today":         today,
    }


# ── Dashboard Class ───────────────────────────────────────────────────────────

class AttendanceDashboard:
    def __init__(self, root, csv_path):
        self.root       = root
        self.csv_path   = csv_path
        self.records    = []
        self.filter_var = tk.StringVar(value="All Dates")
        self.search_var = tk.StringVar()

        root.title("Attendance Dashboard")
        root.configure(bg=BG_DARK)
        root.geometry("1000x680")
        root.minsize(800, 550)

        self._build_ui()
        self.refresh()
        self._auto_refresh()   # start the 10-second refresh cycle

    # ── UI Construction ───────────────────────────────────────────────────────

    def _build_ui(self):
        # Title bar
        title_frame = tk.Frame(self.root, bg=BG_HEADER, pady=14)
        title_frame.pack(fill=tk.X)

        tk.Label(title_frame, text="◉  ATTENDANCE DASHBOARD",
                 font=FONT_TITLE, bg=BG_HEADER, fg=ACCENT).pack(side=tk.LEFT, padx=20)

        self.clock_lbl = tk.Label(title_frame, text="",
                                   font=FONT_BODY, bg=BG_HEADER, fg=TEXT_MUTED)
        self.clock_lbl.pack(side=tk.RIGHT, padx=20)
        self._tick_clock()

        # Stats row (populated in _build_stat_cards)
        self.stats_frame = tk.Frame(self.root, bg=BG_DARK, pady=8)
        self.stats_frame.pack(fill=tk.X, padx=16)

        # Controls bar
        ctrl = tk.Frame(self.root, bg=BG_DARK, pady=6)
        ctrl.pack(fill=tk.X, padx=16)

        tk.Label(ctrl, text="Filter by Date:", font=FONT_SMALL,
                 bg=BG_DARK, fg=TEXT_MUTED).pack(side=tk.LEFT)

        self.date_combo = ttk.Combobox(ctrl, textvariable=self.filter_var,
                                        state="readonly", width=16, font=FONT_BODY)
        self.date_combo.pack(side=tk.LEFT, padx=(4, 16))
        self.date_combo.bind("<<ComboboxSelected>>", lambda e: self.apply_filter())

        tk.Label(ctrl, text="Search Name:", font=FONT_SMALL,
                 bg=BG_DARK, fg=TEXT_MUTED).pack(side=tk.LEFT)

        tk.Entry(ctrl, textvariable=self.search_var,
                 font=FONT_BODY, bg=BG_CARD, fg=TEXT_MAIN,
                 insertbackground=ACCENT, bd=0, width=18).pack(side=tk.LEFT, padx=(4, 12))
        self.search_var.trace_add("write", lambda *_: self.apply_filter())

        tk.Button(ctrl, text="↻  Refresh", command=self.refresh,
                  font=FONT_SMALL, bg=ACCENT2, fg="white",
                  relief=tk.FLAT, padx=10, pady=3,
                  cursor="hand2").pack(side=tk.LEFT, padx=4)

        tk.Button(ctrl, text="📂  Open CSV Folder", command=self._open_folder,
                  font=FONT_SMALL, bg=BG_CARD, fg=TEXT_MUTED,
                  relief=tk.FLAT, padx=10, pady=3,
                  cursor="hand2").pack(side=tk.LEFT, padx=4)

        tk.Button(ctrl, text="🗑  Clear Today", command=self._clear_today,
                  font=FONT_SMALL, bg="#3a1a1a", fg=RED,
                  relief=tk.FLAT, padx=10, pady=3,
                  cursor="hand2").pack(side=tk.RIGHT, padx=4)

        # Attendance table
        table_frame = tk.Frame(self.root, bg=BG_DARK)
        table_frame.pack(fill=tk.BOTH, expand=True, padx=16, pady=(0, 8))

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Dark.Treeview",
                         background=BG_CARD, fieldbackground=BG_CARD,
                         foreground=TEXT_MAIN, rowheight=28,
                         font=FONT_BODY, borderwidth=0)
        style.configure("Dark.Treeview.Heading",
                         background=BG_HEADER, foreground=ACCENT,
                         font=FONT_HEAD, relief="flat")
        style.map("Dark.Treeview",
                  background=[("selected", ACCENT2)],
                  foreground=[("selected", "white")])

        columns = ("Name", "Date", "Time", "Status")
        self.tree = ttk.Treeview(table_frame, columns=columns,
                                  show="headings", style="Dark.Treeview")

        widths = {"Name": 200, "Date": 130, "Time": 110, "Status": 100}
        for col in columns:
            self.tree.heading(col, text=col,
                              command=lambda c=col: self._sort_by(c))
            self.tree.column(col, width=widths[col], anchor=tk.CENTER)

        scrollbar = ttk.Scrollbar(table_frame, orient=tk.VERTICAL,
                                   command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # Row color tags
        self.tree.tag_configure("odd",   background=BG_CARD)
        self.tree.tag_configure("even",  background="#1e2130")
        self.tree.tag_configure("today", foreground=ACCENT)

        # Bottom status bar
        self.status_lbl = tk.Label(self.root, text="", font=FONT_SMALL,
                                    bg=BG_HEADER, fg=TEXT_MUTED, pady=5)
        self.status_lbl.pack(fill=tk.X, side=tk.BOTTOM)

    # ── Stat Cards ────────────────────────────────────────────────────────────

    def _build_stat_cards(self, stats):
        """Rebuild the top stat cards with latest data."""
        for widget in self.stats_frame.winfo_children():
            widget.destroy()

        cards = [
            ("Today Present", str(len(stats["today_present"])), ACCENT),
            ("Total People",  str(len(stats["all_names"])),     ACCENT2),
            ("Total Records", str(stats["total_records"]),      YELLOW),
            ("Days Tracked",  str(len(stats["dates_seen"])),    "#ff7043"),
        ]

        for label, value, color in cards:
            card = tk.Frame(self.stats_frame, bg=BG_CARD, padx=20, pady=10)
            card.pack(side=tk.LEFT, padx=(0, 10))
            tk.Label(card, text=value,
                     font=("Consolas", 26, "bold"), bg=BG_CARD, fg=color).pack()
            tk.Label(card, text=label,
                     font=FONT_SMALL, bg=BG_CARD, fg=TEXT_MUTED).pack()

        # Show today's present list inline
        if stats["today_present"]:
            names_str = "  |  ".join(sorted(stats["today_present"]))
            tk.Label(self.stats_frame, text=f"Today: {names_str}",
                     font=FONT_SMALL, bg=BG_DARK, fg=ACCENT).pack(side=tk.LEFT, padx=16)

    # ── Data & Filtering ──────────────────────────────────────────────────────

    def refresh(self):
        """Reload CSV data and rebuild the entire view."""
        self.records = load_csv(self.csv_path)
        stats = get_stats(self.records)
        self._build_stat_cards(stats)

        dates = ["All Dates"] + stats["dates_seen"]
        self.date_combo["values"] = dates
        if self.filter_var.get() not in dates:
            self.filter_var.set("All Dates")

        self.apply_filter()
        self.status_lbl.config(
            text=f"  CSV: {os.path.abspath(self.csv_path)}   |   "
                 f"Last refreshed: {datetime.now().strftime('%H:%M:%S')}")

    def apply_filter(self):
        """Filter table rows by selected date and/or name search term."""
        selected_date = self.filter_var.get()
        search        = self.search_var.get().strip().lower()

        filtered = self.records
        if selected_date != "All Dates":
            filtered = [r for r in filtered if r["Date"] == selected_date]
        if search:
            filtered = [r for r in filtered if search in r["Name"].lower()]

        self._populate_table(filtered)

    def _populate_table(self, records):
        """Clear and re-insert rows into the Treeview."""
        self.tree.delete(*self.tree.get_children())
        today = datetime.now().strftime("%Y-%m-%d")
        for i, r in enumerate(records):
            is_today = r["Date"] == today
            is_odd   = i % 2 == 0
            tags = ("today", "odd") if is_today and is_odd  else \
                   ("today", "even") if is_today             else \
                   ("odd",)          if is_odd               else \
                   ("even",)
            self.tree.insert("", tk.END,
                             values=(r["Name"], r["Date"], r["Time"], r["Status"]),
                             tags=tags)
        self.status_lbl.config(
            text=f"  Showing {len(records)} record(s)   |   "
                 f"CSV: {os.path.abspath(self.csv_path)}   |   "
                 f"Last refreshed: {datetime.now().strftime('%H:%M:%S')}")

    # ── Sorting ───────────────────────────────────────────────────────────────

    def _sort_by(self, col):
        """Sort table rows by the clicked column header."""
        data = [(self.tree.set(k, col), k) for k in self.tree.get_children("")]
        data.sort()
        for i, (_, k) in enumerate(data):
            self.tree.move(k, "", i)

    # ── Action Buttons ────────────────────────────────────────────────────────

    def _open_folder(self):
        """Open the folder containing the CSV file in Explorer / file manager."""
        folder = os.path.dirname(os.path.abspath(self.csv_path))
        if sys.platform == "win32":
            subprocess.Popen(f'explorer "{folder}"')
        else:
            subprocess.Popen(["xdg-open", folder])

    def _clear_today(self):
        """Delete all attendance records for today after user confirmation."""
        today  = datetime.now().strftime("%Y-%m-%d")
        answer = messagebox.askyesno(
            "Confirm", f"Delete all entries for today ({today})?")
        if not answer:
            return
        remaining = [r for r in self.records if r["Date"] != today]
        with open(self.csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["Name", "Date", "Time", "Status"])
            writer.writeheader()
            writer.writerows(remaining)
        deleted = len(self.records) - len(remaining)
        self.refresh()
        messagebox.showinfo("Done", f"{deleted} record(s) deleted for today.")

    # ── Clock & Auto-refresh ──────────────────────────────────────────────────

    def _tick_clock(self):
        """Update the live clock label every second."""
        now = datetime.now().strftime("%A, %d %b %Y  |  %H:%M:%S")
        self.clock_lbl.config(text=now)
        self.root.after(1000, self._tick_clock)

    def _auto_refresh(self):
        """Reload data from CSV every 10 seconds automatically."""
        self.refresh()
        self.root.after(10_000, self._auto_refresh)


# ── Entry Point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Attendance Dashboard")
    parser.add_argument("--csv", default="attendance.csv", help="Path to attendance CSV file")
    args = parser.parse_args()

    root = tk.Tk()
    root.configure(bg=BG_DARK)
    AttendanceDashboard(root, args.csv)
    root.mainloop()


if __name__ == "__main__":
    main()
