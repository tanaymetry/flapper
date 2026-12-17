"""Technical Tkinter control panel for the existing Flapper CLI."""

from __future__ import annotations

import subprocess
import sys
import time
import tkinter as tk


class FlapperGui:
    """A dense control panel that launches the existing Flapper process."""

    BG = "#0d1117"
    PANEL = "#161b22"
    PANEL_ALT = "#21262d"
    BORDER = "#30363d"
    TEXT = "#e6edf3"
    MUTED = "#8b949e"
    GREEN = "#3fb950"
    AMBER = "#d29922"
    RED = "#f85149"
    MONO = ("Consolas", 9)

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.process: subprocess.Popen[bytes] | None = None
        self._started_at: float | None = None

        root.title("FLAPPER // CONTROL")
        root.geometry("610x520")
        root.minsize(610, 520)
        root.resizable(False, False)
        root.configure(bg=self.BG)

        self.debug_var = tk.BooleanVar(value=True)
        self.tune_var = tk.BooleanVar(value=False)
        self.fps_var = tk.StringVar(value="60")
        self.status_var = tk.StringVar(value="READY")
        self.pid_var = tk.StringVar(value="--")
        self.uptime_var = tk.StringVar(value="00:00")
        self.exit_var = tk.StringVar(value="--")
        self.command_var = tk.StringVar(value="")

        self._build()
        self._bind_updates()
        self._update_command()
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(250, self.refresh_status)

    def _build(self) -> None:
        header = tk.Frame(self.root, bg=self.BG)
        header.pack(fill=tk.X, padx=24, pady=(20, 14))
        tk.Label(
            header,
            text="FLAPPER",
            bg=self.BG,
            fg=self.TEXT,
            font=("Segoe UI", 18, "bold"),
        ).pack(side=tk.LEFT)
        tk.Label(
            header,
            text="// CONTROL",
            bg=self.BG,
            fg=self.MUTED,
            font=("Consolas", 11),
        ).pack(side=tk.LEFT, padx=(8, 0), pady=(5, 0))
        tk.Label(
            header,
            textvariable=self.status_var,
            bg=self.PANEL_ALT,
            fg=self.GREEN,
            font=("Consolas", 9, "bold"),
            padx=10,
            pady=5,
        ).pack(side=tk.RIGHT)

        body = tk.Frame(self.root, bg=self.BG)
        body.pack(fill=tk.BOTH, expand=True, padx=24)

        left = tk.Frame(body, bg=self.BG)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 7))
        right = tk.Frame(body, bg=self.BG)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(7, 0))

        self._section(left, "PROCESS")
        self._metric_grid(left, (
            ("PID", self.pid_var),
            ("UPTIME", self.uptime_var),
            ("EXIT", self.exit_var),
            ("MODE", tk.StringVar(value="REAL BROWSER")),
        ))

        self._section(left, "RUN CONFIG")
        self._toggle(left, "VISION WINDOW", self.debug_var)
        self._toggle(left, "LIVE TUNER", self.tune_var)
        fps_row = tk.Frame(left, bg=self.PANEL)
        fps_row.pack(fill=tk.X, pady=(0, 8))
        tk.Label(
            fps_row,
            text="TARGET FPS",
            bg=self.PANEL,
            fg=self.MUTED,
            font=self.MONO,
            padx=12,
            pady=9,
        ).pack(side=tk.LEFT)
        fps_entry = tk.Entry(
            fps_row,
            textvariable=self.fps_var,
            bg=self.PANEL_ALT,
            fg=self.TEXT,
            insertbackground=self.TEXT,
            relief=tk.FLAT,
            font=self.MONO,
            width=8,
            justify=tk.RIGHT,
        )
        fps_entry.pack(side=tk.RIGHT, padx=10, pady=7)

        self._section(right, "COMMAND")
        command = tk.Label(
            right,
            textvariable=self.command_var,
            bg=self.PANEL,
            fg=self.TEXT,
            font=self.MONO,
            anchor=tk.NW,
            justify=tk.LEFT,
            padx=12,
            pady=12,
            wraplength=250,
            height=5,
        )
        command.pack(fill=tk.X, pady=(0, 8))

        self._section(right, "EXECUTION")
        self._metric_grid(right, (
            ("ENGINE", tk.StringVar(value="PLAYWRIGHT")),
            ("CAPTURE", tk.StringVar(value="MSS / CDP")),
            ("VISION", tk.StringVar(value="OPENCV")),
            ("TARGET", tk.StringVar(value="FLAPPYBIRD.IO")),
        ))

        footer = tk.Frame(self.root, bg=self.BG)
        footer.pack(fill=tk.X, padx=24, pady=(14, 22))
        self.start_button = self._button(footer, "START", self.start, self.GREEN)
        self.start_button.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5))
        self.stop_button = self._button(
            footer,
            "STOP",
            self.stop,
            self.RED,
            disabled=True,
        )
        self.stop_button.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(5, 0))

    def _section(self, parent: tk.Widget, title: str) -> None:
        tk.Label(
            parent,
            text=title,
            bg=self.BG,
            fg=self.MUTED,
            font=("Consolas", 9, "bold"),
            anchor=tk.W,
        ).pack(fill=tk.X, pady=(8, 6))

    def _metric_grid(
        self,
        parent: tk.Widget,
        values: tuple[tuple[str, tk.StringVar], ...],
    ) -> None:
        grid = tk.Frame(parent, bg=self.PANEL)
        grid.pack(fill=tk.X, pady=(0, 8))
        for index, (label, var) in enumerate(values):
            row = index // 2
            column = index % 2
            cell = tk.Frame(grid, bg=self.PANEL_ALT)
            cell.grid(
                row=row,
                column=column,
                sticky="nsew",
                padx=(0 if column == 0 else 1, 1 if column == 0 else 0),
                pady=(0 if row == 0 else 1, 1 if row == 0 else 0),
            )
            grid.grid_columnconfigure(column, weight=1)
            tk.Label(
                cell,
                text=label,
                bg=self.PANEL_ALT,
                fg=self.MUTED,
                font=("Consolas", 8),
                anchor=tk.W,
                padx=10,
                pady=7,
            ).pack(fill=tk.X)
            tk.Label(
                cell,
                textvariable=var,
                bg=self.PANEL_ALT,
                fg=self.TEXT,
                font=("Consolas", 10, "bold"),
                anchor=tk.W,
                padx=10,
                pady=7,
            ).pack(fill=tk.X)

    def _toggle(self, parent: tk.Widget, label: str, var: tk.BooleanVar) -> None:
        tk.Checkbutton(
            parent,
            text=label,
            variable=var,
            bg=self.PANEL,
            fg=self.TEXT,
            activebackground=self.PANEL,
            activeforeground=self.TEXT,
            selectcolor=self.PANEL_ALT,
            disabledforeground=self.MUTED,
            relief=tk.FLAT,
            bd=0,
            highlightthickness=0,
            font=self.MONO,
            anchor=tk.W,
            padx=10,
            pady=8,
        ).pack(fill=tk.X, pady=(0, 4))

    def _button(
        self,
        parent: tk.Widget,
        text: str,
        command,
        color: str,
        disabled: bool = False,
    ) -> tk.Button:
        button = tk.Button(
            parent,
            text=text,
            command=command,
            bg=self.PANEL_ALT if disabled else color,
            fg=self.MUTED if disabled else self.BG,
            activebackground=color,
            activeforeground=self.BG,
            disabledforeground=self.MUTED,
            relief=tk.FLAT,
            bd=0,
            font=("Consolas", 10, "bold"),
            padx=12,
            pady=10,
            state=tk.DISABLED if disabled else tk.NORMAL,
        )
        return button

    def _bind_updates(self) -> None:
        self.fps_var.trace_add("write", lambda *_: self._update_command())
        self.debug_var.trace_add("write", lambda *_: self._update_command())
        self.tune_var.trace_add("write", lambda *_: self._update_command())

    def _build_args(self) -> list[str]:
        args = [sys.executable, "-m", "flapper.main"]
        try:
            fps = int(self.fps_var.get())
            if fps <= 0:
                raise ValueError
        except ValueError:
            fps = 60
        args.extend(("--fps", str(fps)))
        if not self.debug_var.get():
            args.append("--no-debug")
        if self.tune_var.get():
            args.append("--tune")
        return args

    def _update_command(self) -> None:
        self.command_var.set(" ".join(self._build_args()))

    def start(self) -> None:
        """Start the existing CLI with the selected GUI options."""
        if self.process is not None and self.process.poll() is None:
            return

        try:
            fps = int(self.fps_var.get())
            if fps <= 0:
                raise ValueError
        except ValueError:
            self.status_var.set("INVALID FPS")
            return

        args = self._build_args()
        try:
            self.process = subprocess.Popen(args)
        except OSError as exc:
            self.status_var.set("START ERROR")
            self.exit_var.set(str(exc))
            return

        self._started_at = time.monotonic()
        self.status_var.set("RUNNING")
        self.pid_var.set(str(self.process.pid))
        self.exit_var.set("--")
        self.start_button.configure(
            bg=self.PANEL_ALT,
            fg=self.MUTED,
            state=tk.DISABLED,
        )
        self.stop_button.configure(
            bg=self.RED,
            fg=self.BG,
            state=tk.NORMAL,
        )

    def stop(self) -> None:
        """Stop the running Flapper process."""
        if self.process is None or self.process.poll() is not None:
            self._reset_controls()
            return

        try:
            self.process.terminate()
        except OSError as exc:
            self.status_var.set("STOP ERROR")
            self.exit_var.set(str(exc))
            return

        self.process = None
        self._started_at = None
        self.status_var.set("STOPPED")
        self._reset_controls()

    def refresh_status(self) -> None:
        """Update process metrics and controls after the child exits."""
        if self.process is not None:
            return_code = self.process.poll()
            if return_code is not None:
                self.process = None
                self._started_at = None
                self.status_var.set("EXITED")
                self.exit_var.set(str(return_code))
                self._reset_controls()
            elif self._started_at is not None:
                elapsed = int(time.monotonic() - self._started_at)
                minutes, seconds = divmod(elapsed, 60)
                self.uptime_var.set(f"{minutes:02d}:{seconds:02d}")
        self.root.after(250, self.refresh_status)

    def _reset_controls(self) -> None:
        self.start_button.configure(
            bg=self.GREEN,
            fg=self.BG,
            state=tk.NORMAL,
        )
        self.stop_button.configure(
            bg=self.PANEL_ALT,
            fg=self.MUTED,
            state=tk.DISABLED,
        )

    def close(self) -> None:
        """Stop the child process before closing the GUI."""
        self.stop()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    FlapperGui(root)
    root.mainloop()


if __name__ == "__main__":
    main()
