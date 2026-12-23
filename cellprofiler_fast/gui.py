"""Zero-CLI desktop launcher (`cp4-fast-gui` / `cp4-fast gui`) using Python's built-in Tkinter.

Designed for biologists and core-facility users on Windows, macOS, or Linux who want
to pick an Images folder, choose either the bundled JUMP Cell Painting pipeline or a
custom `.cppipe`, pick an Output folder, and click Run without touching a terminal.
"""
from __future__ import annotations

import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
from typing import List, Optional, Sequence

from . import __version__

_PROGRESS_RE = re.compile(r"\[cp_accel\]\s+(\d+)/(\d+)\s+FOVs\s+\(([0-9.]+)%\)")


def build_plate_command(
    *,
    input_dir: str,
    output_dir: str,
    use_custom_pipeline: bool = False,
    analysis_cppipe: str = "",
    illum_cppipe: str = "",
    workers: str = "auto",
    write_parquet: bool = True,
    stock: bool = False,
    python_executable: Optional[str] = None,
) -> List[str]:
    """Validate GUI fields and construct the `cellprofiler_fast.cli plate` command."""
    in_str = input_dir.strip()
    out_str = output_dir.strip()
    if not in_str:
        raise ValueError("Please select an Images folder.")
    in_path = Path(in_str)
    if not in_path.is_dir():
        raise ValueError(f"Images folder does not exist: {in_path}")
    if not out_str:
        raise ValueError("Please select an Output folder.")

    w_str = (workers or "auto").strip()
    if w_str.lower() != "auto":
        try:
            w_val = int(w_str)
            if w_val < 1:
                raise ValueError
        except ValueError as exc:
            raise ValueError(f"Workers must be 'auto' or a positive integer (got {workers!r}).") from exc

    py_exe = python_executable or sys.executable
    cmd: List[str] = [
        py_exe,
        "-u",
        "-m",
        "cellprofiler_fast.cli",
        "plate",
        "--input-dir",
        str(in_path),
        "--output-dir",
        str(Path(out_str)),
        "--workers",
        w_str,
    ]
    if use_custom_pipeline:
        ana_str = analysis_cppipe.strip()
        if not ana_str:
            raise ValueError("Please select an analysis .cppipe file (or switch back to Bundled JUMP).")
        ana_path = Path(ana_str)
        if not ana_path.is_file():
            raise ValueError(f"Analysis pipeline file does not exist: {ana_path}")
        cmd.extend(["--analysis-cppipe", str(ana_path)])
        ill_str = illum_cppipe.strip()
        if ill_str:
            ill_path = Path(ill_str)
            if not ill_path.is_file():
                raise ValueError(f"Illumination pipeline file does not exist: {ill_path}")
            cmd.extend(["--illum-cppipe", str(ill_path)])

    if not write_parquet:
        cmd.append("--no-parquet")
    if stock:
        cmd.append("--stock")
    return cmd


def open_folder_in_explorer(folder: Path) -> None:
    """Open `folder` in the native OS file manager."""
    target = str(Path(folder).resolve())
    if sys.platform == "win32":
        os.startfile(target)  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", target])
    else:
        subprocess.Popen(["xdg-open", target])


def launch_gui() -> int:
    """Open the Tkinter desktop launcher window."""
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox, scrolledtext, ttk
    except Exception as exc:
        print(
            f"[cp4-fast-gui] Tkinter is unavailable in this Python installation ({exc}). "
            "Use the CLI (`cp4-fast plate --help`) instead.",
            file=sys.stderr,
        )
        return 1

    root = tk.Tk()
    root.title(f"cellprofiler-fast {__version__}")
    root.geometry("760x560")
    root.minsize(660, 480)

    style = ttk.Style(root)
    for theme in ("vista", "xpnative", "aqua", "clam"):
        if theme in style.theme_names():
            style.theme_use(theme)
            break

    pad = {"padx": 10, "pady": 6}
    main_frame = ttk.Frame(root, padding=14)
    main_frame.pack(fill="both", expand=True)
    main_frame.columnconfigure(1, weight=1)

    header = ttk.Label(
        main_frame,
        text="cellprofiler-fast",
        font=("Segoe UI" if sys.platform == "win32" else "Helvetica", 16, "bold"),
    )
    header.grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 2))
    subtitle = ttk.Label(
        main_frame,
        text="Pick your plate Images folder, choose a pipeline, pick an Output folder, and click Run.",
    )
    subtitle.grid(row=1, column=0, columnspan=3, sticky="w", pady=(0, 12))

    input_var = tk.StringVar()
    output_var = tk.StringVar()
    pipe_mode_var = tk.StringVar(value="jump")
    analysis_var = tk.StringVar()
    illum_var = tk.StringVar()
    workers_var = tk.StringVar(value="auto")
    parquet_var = tk.BooleanVar(value=True)
    stock_var = tk.BooleanVar(value=False)
    status_var = tk.StringVar(value="Ready.")

    def _browse_images() -> None:
        chosen = filedialog.askdirectory(title="Select Plate Images Folder")
        if chosen:
            input_var.set(chosen)
            if not output_var.get().strip():
                output_var.set(str(Path(chosen).parent / "cellprofiler_fast_output"))

    def _browse_output() -> None:
        chosen = filedialog.askdirectory(title="Select Output Folder")
        if chosen:
            output_var.set(chosen)

    def _browse_analysis() -> None:
        chosen = filedialog.askopenfilename(
            title="Select Analysis Pipeline (.cppipe)",
            filetypes=[("CellProfiler pipeline", "*.cppipe"), ("All files", "*.*")],
        )
        if chosen:
            analysis_var.set(chosen)

    def _browse_illum() -> None:
        chosen = filedialog.askopenfilename(
            title="Select Illumination Pipeline (.cppipe, optional)",
            filetypes=[("CellProfiler pipeline", "*.cppipe"), ("All files", "*.*")],
        )
        if chosen:
            illum_var.set(chosen)

    # Row 2: Images folder
    ttk.Label(main_frame, text="Images folder:").grid(row=2, column=0, sticky="w", pady=5)
    ttk.Entry(main_frame, textvariable=input_var).grid(row=2, column=1, sticky="ew", padx=8, pady=5)
    ttk.Button(main_frame, text="Browse...", command=_browse_images).grid(row=2, column=2, sticky="e", pady=5)

    # Row 3: Pipeline mode
    ttk.Label(main_frame, text="Pipeline:").grid(row=3, column=0, sticky="w", pady=5)
    mode_box = ttk.Frame(main_frame)
    mode_box.grid(row=3, column=1, columnspan=2, sticky="w", padx=8, pady=5)
    ttk.Radiobutton(
        mode_box, text="Default JUMP Cell Painting (5-ch)", variable=pipe_mode_var, value="jump"
    ).pack(side="left", padx=(0, 14))
    ttk.Radiobutton(
        mode_box, text="Custom .cppipe file", variable=pipe_mode_var, value="custom"
    ).pack(side="left")

    # Row 4-5: Custom pipeline pickers (disabled unless custom selected)
    ttk.Label(main_frame, text="Analysis .cppipe:").grid(row=4, column=0, sticky="w", pady=4)
    ana_entry = ttk.Entry(main_frame, textvariable=analysis_var)
    ana_entry.grid(row=4, column=1, sticky="ew", padx=8, pady=4)
    ana_btn = ttk.Button(main_frame, text="Browse...", command=_browse_analysis)
    ana_btn.grid(row=4, column=2, sticky="e", pady=4)

    ttk.Label(main_frame, text="Illum .cppipe (opt.):").grid(row=5, column=0, sticky="w", pady=4)
    ill_entry = ttk.Entry(main_frame, textvariable=illum_var)
    ill_entry.grid(row=5, column=1, sticky="ew", padx=8, pady=4)
    ill_btn = ttk.Button(main_frame, text="Browse...", command=_browse_illum)
    ill_btn.grid(row=5, column=2, sticky="e", pady=4)

    def _sync_custom_state(*_args: object) -> None:
        state = "normal" if pipe_mode_var.get() == "custom" else "disabled"
        for w in (ana_entry, ana_btn, ill_entry, ill_btn):
            w.configure(state=state)

    pipe_mode_var.trace_add("write", _sync_custom_state)
    _sync_custom_state()

    # Row 6: Output folder
    ttk.Label(main_frame, text="Output folder:").grid(row=6, column=0, sticky="w", pady=5)
    ttk.Entry(main_frame, textvariable=output_var).grid(row=6, column=1, sticky="ew", padx=8, pady=5)
    ttk.Button(main_frame, text="Browse...", command=_browse_output).grid(row=6, column=2, sticky="e", pady=5)

    # Row 7: Options
    opt_box = ttk.Frame(main_frame)
    opt_box.grid(row=7, column=0, columnspan=3, sticky="w", pady=(6, 8))
    ttk.Label(opt_box, text="Workers:").pack(side="left")
    ttk.Entry(opt_box, textvariable=workers_var, width=8).pack(side="left", padx=(6, 16))
    ttk.Checkbutton(opt_box, text="Also save Parquet files", variable=parquet_var).pack(side="left", padx=(0, 16))
    ttk.Checkbutton(opt_box, text="Stock CellProfiler mode (--stock)", variable=stock_var).pack(side="left")

    # Row 8: Action buttons
    btn_box = ttk.Frame(main_frame)
    btn_box.grid(row=8, column=0, columnspan=3, sticky="ew", pady=(4, 8))
    run_btn = ttk.Button(btn_box, text="Run Plate")
    run_btn.pack(side="left", padx=(0, 8))
    cancel_btn = ttk.Button(btn_box, text="Cancel", state="disabled")
    cancel_btn.pack(side="left", padx=(0, 8))
    open_btn = ttk.Button(btn_box, text="Open Output Folder", state="disabled")
    open_btn.pack(side="left")

    # Row 9: Progress bar & status
    prog_bar = ttk.Progressbar(main_frame, mode="indeterminate", maximum=100.0)
    prog_bar.grid(row=9, column=0, columnspan=3, sticky="ew", pady=(2, 4))
    ttk.Label(main_frame, textvariable=status_var).grid(row=10, column=0, columnspan=3, sticky="w", pady=(0, 6))

    # Row 11: Live log box
    log_box = scrolledtext.ScrolledText(main_frame, height=13, wrap="word", state="disabled")
    log_box.grid(row=11, column=0, columnspan=3, sticky="nsew", pady=(2, 0))
    main_frame.rowconfigure(11, weight=1)

    log_q: "queue.Queue[tuple[str, object]]" = queue.Queue()
    proc_holder: List[Optional[subprocess.Popen]] = [None]
    cancel_flag = [False]

    def _append_log(text: str) -> None:
        log_box.configure(state="normal")
        log_box.insert("end", text)
        log_box.see("end")
        log_box.configure(state="disabled")

    def _worker_run(cmd: List[str]) -> None:
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=creationflags,
            )
            proc_holder[0] = proc
            assert proc.stdout is not None
            for line in proc.stdout:
                log_q.put(("line", line))
            rc = proc.wait()
            log_q.put(("done", rc))
        except Exception as exc:
            log_q.put(("error", str(exc)))
        finally:
            proc_holder[0] = None

    def _on_run() -> None:
        try:
            cmd = build_plate_command(
                input_dir=input_var.get(),
                output_dir=output_var.get(),
                use_custom_pipeline=(pipe_mode_var.get() == "custom"),
                analysis_cppipe=analysis_var.get(),
                illum_cppipe=illum_var.get(),
                workers=workers_var.get(),
                write_parquet=bool(parquet_var.get()),
                stock=bool(stock_var.get()),
            )
        except ValueError as exc:
            messagebox.showerror("Missing or Invalid Input", str(exc))
            return

        cancel_flag[0] = False
        log_box.configure(state="normal")
        log_box.delete("1.0", "end")
        log_box.configure(state="disabled")
        _append_log(f"Running: {' '.join(cmd)}\n\n")
        run_btn.configure(state="disabled")
        cancel_btn.configure(state="normal")
        open_btn.configure(state="disabled")
        prog_bar.configure(mode="indeterminate", value=0.0)
        prog_bar.start(15)
        status_var.set("Starting plate analysis...")
        threading.Thread(target=_worker_run, args=(cmd,), daemon=True).start()

    def _on_cancel() -> None:
        cancel_flag[0] = True
        p = proc_holder[0]
        if p is not None and p.poll() is None:
            status_var.set("Cancelling...")
            try:
                p.terminate()
            except Exception:
                pass

    def _on_open() -> None:
        out_str = output_var.get().strip()
        if out_str and Path(out_str).is_dir():
            open_folder_in_explorer(Path(out_str))

    run_btn.configure(command=_on_run)
    cancel_btn.configure(command=_on_cancel)
    open_btn.configure(command=_on_open)

    def _poll_queue() -> None:
        try:
            while True:
                kind, payload = log_q.get_nowait()
                if kind == "line":
                    ln = str(payload)
                    _append_log(ln)
                    m = _PROGRESS_RE.search(ln)
                    if m:
                        done_n, total_n, pct_s = m.group(1), m.group(2), m.group(3)
                        if str(prog_bar["mode"]) != "determinate":
                            prog_bar.stop()
                            prog_bar.configure(mode="determinate")
                        prog_bar["value"] = float(pct_s)
                        status_var.set(f"Processing: {done_n}/{total_n} FOVs ({pct_s}%)")
                elif kind == "done":
                    rc = int(payload)
                    prog_bar.stop()
                    run_btn.configure(state="normal")
                    cancel_btn.configure(state="disabled")
                    if cancel_flag[0]:
                        prog_bar.configure(mode="determinate", value=0.0)
                        status_var.set("Cancelled.")
                    elif rc == 0:
                        prog_bar.configure(mode="determinate", value=100.0)
                        status_var.set("Finished! Results written to output folder.")
                        open_btn.configure(state="normal")
                    else:
                        prog_bar.configure(mode="determinate", value=0.0)
                        status_var.set(f"Failed (exit code {rc}). See log above.")
                elif kind == "error":
                    prog_bar.stop()
                    run_btn.configure(state="normal")
                    cancel_btn.configure(state="disabled")
                    status_var.set("Error launching run.")
                    _append_log(f"\nERROR: {payload}\n")
        except queue.Empty:
            pass
        root.after(100, _poll_queue)

    root.after(100, _poll_queue)
    root.mainloop()
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    _ = argv
    return launch_gui()


if __name__ == "__main__":
    raise SystemExit(main())
