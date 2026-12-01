"""
VLC STAR-RIS Meta-DRL — desktop application.

Runs the integration test pipeline and generates the paper figures from a GUI.
Results are written to a user-chosen output folder (default: Documents/VLC_STAR_RIS_Results).

    python app.py              # launch the GUI
    python app.py --selftest   # headless smoke test (used by the Windows build)
"""

import os
import sys
import queue
import threading
import traceback
import subprocess
from pathlib import Path

os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
# Keep project modules importable after the app chdirs into the output folder
sys.path.insert(0, str(Path(getattr(sys, '_MEIPASS', Path(__file__).resolve().parent))))

APP_NAME = "VLC STAR-RIS Meta-DRL"
APP_VERSION = "1.0.0"


def default_output_dir():
    docs = Path.home() / "Documents"
    return (docs if docs.is_dir() else Path.home()) / "VLC_STAR_RIS_Results"


def open_path(path):
    path = str(path)
    if sys.platform.startswith('win'):
        os.startfile(path)
    elif sys.platform == 'darwin':
        subprocess.Popen(['open', path])
    else:
        subprocess.Popen(['xdg-open', path])


class QueueWriter:
    """File-like object that forwards writes to a queue (thread-safe log capture)."""

    def __init__(self, q):
        self.q = q

    def write(self, text):
        if text:
            self.q.put(('log', text))

    def flush(self):
        pass


def run_selftest():
    """Import everything, run a tiny pipeline and plot pass in a temp dir. Exit code 0 = OK."""
    import tempfile
    out = Path(tempfile.mkdtemp(prefix="vlc_selftest_"))
    log_file = out / "selftest.log"
    with open(log_file, 'w', encoding='utf-8') as fh:
        sys.stdout = sys.stderr = fh
        try:
            os.chdir(out)
            import run_integration_test as rit
            import generate_plots as gp
            passed, failed = rit.run_pipeline(num_meta_episodes=2, num_tasks=2, inner_updates=1)
            generated, plot_failed = gp.generate_all()
            ok = failed == 0 and plot_failed == 0 and generated == 11
            print(f"SELFTEST {'PASSED' if ok else 'FAILED'}: steps {passed} ok/{failed} failed, "
                  f"figures {generated} ok/{plot_failed} failed")
        except Exception:
            traceback.print_exc()
            ok = False
    sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
    if sys.__stdout__ is not None:
        print(log_file.read_text(encoding='utf-8'))
    return 0 if ok else 1


class App:
    PRESET_LABELS = {
        'quick': "Quick  (10 meta-episodes, ~1 min)",
        'standard': "Standard  (40 meta-episodes, ~2-5 min)",
        'full': "Full / paper  (200 meta-episodes, 30-90 min)",
    }

    def __init__(self, root):
        import tkinter as tk
        from tkinter import ttk

        self.tk, self.ttk = tk, ttk
        self.root = root
        self.queue = queue.Queue()
        self.worker = None
        self.stop_requested = False
        self.preview_image = None
        self.code_dir = Path(getattr(sys, '_MEIPASS', Path(__file__).resolve().parent))

        root.title(f"{APP_NAME}  v{APP_VERSION}")
        root.geometry("1100x760")
        root.minsize(900, 600)
        icon = self.code_dir / "assets" / "app.png"
        if icon.exists():
            try:
                self._icon = tk.PhotoImage(file=str(icon))
                root.iconphoto(True, self._icon)
            except tk.TclError:
                pass

        style = ttk.Style()
        if 'vista' in style.theme_names():
            style.theme_use('vista')
        elif 'clam' in style.theme_names():
            style.theme_use('clam')
        style.configure('Title.TLabel', font=('Segoe UI', 15, 'bold'))
        style.configure('Sub.TLabel', foreground='#555555')
        style.configure('Accent.TButton', font=('Segoe UI', 10, 'bold'))

        header = ttk.Frame(root, padding=(16, 12, 16, 4))
        header.pack(fill='x')
        ttk.Label(header, text=APP_NAME, style='Title.TLabel').pack(anchor='w')
        ttk.Label(header, style='Sub.TLabel',
                  text="Meta-learning SAC for STAR-RIS-aided visible light communication, "
                       "positioning and illumination").pack(anchor='w')

        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill='both', expand=True, padx=12, pady=8)
        self._build_run_tab()
        self._build_figures_tab()
        self._build_about_tab()

        self.status = tk.StringVar(value="Ready.")
        ttk.Label(root, textvariable=self.status, relief='sunken', anchor='w',
                  padding=(8, 3)).pack(fill='x', side='bottom')

        root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._refresh_figures()
        self.root.after(100, self._poll_queue)

    # ------------------------------------------------------------------ Run tab
    def _build_run_tab(self):
        tk, ttk = self.tk, self.ttk
        tab = ttk.Frame(self.notebook, padding=12)
        self.notebook.add(tab, text="  Run  ")

        settings = ttk.LabelFrame(tab, text="Settings", padding=10)
        settings.pack(fill='x')

        ttk.Label(settings, text="Output folder:").grid(row=0, column=0, sticky='w')
        self.out_dir = tk.StringVar(value=str(default_output_dir()))
        ttk.Entry(settings, textvariable=self.out_dir).grid(row=0, column=1, sticky='ew', padx=6)
        ttk.Button(settings, text="Browse...", command=self._browse).grid(row=0, column=2)
        ttk.Button(settings, text="Open", command=lambda: self._open_dir('')).grid(row=0, column=3, padx=(6, 0))

        ttk.Label(settings, text="Training length:").grid(row=1, column=0, sticky='nw', pady=(10, 0))
        self.preset = tk.StringVar(value='standard')
        presets = ttk.Frame(settings)
        presets.grid(row=1, column=1, columnspan=3, sticky='w', pady=(10, 0))
        for key, label in self.PRESET_LABELS.items():
            ttk.Radiobutton(presets, text=label, value=key, variable=self.preset).pack(anchor='w')
        settings.columnconfigure(1, weight=1)

        buttons = ttk.Frame(tab, padding=(0, 10))
        buttons.pack(fill='x')
        self.btn_all = ttk.Button(buttons, text="Run simulation + generate figures",
                                  style='Accent.TButton', command=lambda: self._start('all'))
        self.btn_all.pack(side='left')
        self.btn_plots = ttk.Button(buttons, text="Regenerate figures only",
                                    command=lambda: self._start('plots'))
        self.btn_plots.pack(side='left', padx=8)
        self.btn_stop = ttk.Button(buttons, text="Stop", command=self._request_stop, state='disabled')
        self.btn_stop.pack(side='left')

        self.progress = ttk.Progressbar(tab, mode='determinate', maximum=12)
        self.progress.pack(fill='x')
        self.step_label = ttk.Label(tab, text="", style='Sub.TLabel')
        self.step_label.pack(anchor='w', pady=(2, 6))

        log_frame = ttk.LabelFrame(tab, text="Log", padding=4)
        log_frame.pack(fill='both', expand=True)
        self.log = tk.Text(log_frame, wrap='none', font=('Consolas', 9), height=20,
                           background='#1e1e1e', foreground='#d4d4d4', insertbackground='white')
        ys = ttk.Scrollbar(log_frame, orient='vertical', command=self.log.yview)
        xs = ttk.Scrollbar(log_frame, orient='horizontal', command=self.log.xview)
        self.log.configure(yscrollcommand=ys.set, xscrollcommand=xs.set, state='disabled')
        self.log.grid(row=0, column=0, sticky='nsew')
        ys.grid(row=0, column=1, sticky='ns')
        xs.grid(row=1, column=0, sticky='ew')
        log_frame.rowconfigure(0, weight=1)
        log_frame.columnconfigure(0, weight=1)
        self.log.tag_configure('fail', foreground='#f48771')
        self.log.tag_configure('ok', foreground='#89d185')

    # -------------------------------------------------------------- Figures tab
    def _build_figures_tab(self):
        tk, ttk = self.tk, self.ttk
        tab = ttk.Frame(self.notebook, padding=12)
        self.notebook.add(tab, text="  Figures  ")

        left = ttk.Frame(tab)
        left.pack(side='left', fill='y')
        ttk.Label(left, text="Generated figures").pack(anchor='w')
        self.fig_list = tk.Listbox(left, width=34, activestyle='dotbox', exportselection=False)
        self.fig_list.pack(fill='y', expand=True, pady=4)
        self.fig_list.bind('<<ListboxSelect>>', lambda e: self._show_selected())
        ttk.Button(left, text="Open PDF (for paper)", command=lambda: self._open_selected('.pdf')).pack(fill='x')
        ttk.Button(left, text="Open PNG", command=lambda: self._open_selected('.png')).pack(fill='x', pady=4)
        ttk.Button(left, text="Open figures folder", command=lambda: self._open_dir('plots')).pack(fill='x')
        ttk.Button(left, text="Refresh list", command=self._refresh_figures).pack(fill='x', pady=4)

        self.canvas = tk.Canvas(tab, background='white', highlightthickness=1,
                                highlightbackground='#cccccc')
        self.canvas.pack(side='left', fill='both', expand=True, padx=(12, 0))
        self.canvas.bind('<Configure>', lambda e: self._show_selected())

    # ---------------------------------------------------------------- About tab
    def _build_about_tab(self):
        ttk = self.ttk
        tab = ttk.Frame(self.notebook, padding=16)
        self.notebook.add(tab, text="  About  ")
        text = (
            f"{APP_NAME}  —  version {APP_VERSION}\n\n"
            "What it does\n"
            "  1. Validates the VLC physics model (Lambertian channels, IM/DD capacity, noise,\n"
            "     RSS positioning, illumination).\n"
            "  2. Meta-trains a Soft Actor-Critic agent with first-order MAML across randomly\n"
            "     generated rooms, then tests few-shot adaptation on easy/medium/hard rooms.\n"
            "  3. Compares against Random, No-RIS and Fixed-RIS baselines, sweeps the\n"
            "     rate-vs-positioning trade-off, and collects illumination / CDF / RIS data.\n"
            "  4. Writes 11 IEEE-style figures (PDF for LaTeX/Word, PNG for preview).\n\n"
            "Output folder layout\n"
            "  results/   raw numerical data (.npz, readable with numpy.load)\n"
            "  plots/     figures: fig1 ... fig10 and fig_paper_summary\n"
            "  tmp/       saved neural-network checkpoints\n\n"
            "Tips\n"
            "  • Use 'Full / paper' for publication results; 'Quick' just checks everything works.\n"
            "  • Use the PDF versions in your paper — they are vector graphics.\n"
            "  • Runs on CPU; no graphics card needed.\n"
        )
        ttk.Label(tab, text=text, justify='left', font=('Segoe UI', 10)).pack(anchor='nw')

    # --------------------------------------------------------------- Actions
    def _browse(self):
        from tkinter import filedialog
        d = filedialog.askdirectory(initialdir=self.out_dir.get() or str(Path.home()))
        if d:
            self.out_dir.set(d)
            self._refresh_figures()

    def _open_dir(self, sub):
        p = Path(self.out_dir.get()) / sub
        p.mkdir(parents=True, exist_ok=True)
        open_path(p)

    def _start(self, mode):
        from tkinter import messagebox
        if self.worker and self.worker.is_alive():
            return
        out = Path(self.out_dir.get()).expanduser()
        try:
            out.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            messagebox.showerror(APP_NAME, f"Cannot create output folder:\n{e}")
            return
        if mode == 'plots' and not (out / 'results').is_dir():
            messagebox.showinfo(APP_NAME, "No results found in this folder yet.\n"
                                          "Run the simulation first.")
            return

        self.stop_requested = False
        self._set_running(True)
        self._clear_log()
        self.progress.configure(value=0)
        self.worker = threading.Thread(target=self._work, args=(mode, out, self.preset.get()), daemon=True)
        self.worker.start()

    def _work(self, mode, out, preset):
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout = sys.stderr = QueueWriter(self.queue)
        try:
            os.chdir(out)
            import run_integration_test as rit
            import generate_plots as gp
            failed = 0
            if mode == 'all':
                def on_step(i, total, name):
                    self.queue.put(('step', (i, name)))
                _, failed = rit.run_pipeline(**rit.PRESETS[preset], on_step=on_step,
                                             should_stop=lambda: self.stop_requested)
            self.queue.put(('step', (11, 'Generating figures')))
            _, plot_failed = gp.generate_all()
            self.queue.put(('done', (failed + plot_failed, None)))
        except Exception as e:
            cancelled = type(e).__name__ == 'PipelineCancelled'
            if not cancelled:
                traceback.print_exc()
            self.queue.put(('done', (None, 'Stopped by user.' if cancelled else str(e))))
        finally:
            sys.stdout, sys.stderr = old_out, old_err

    def _request_stop(self):
        self.stop_requested = True
        self.btn_stop.configure(state='disabled')
        self.status.set("Stopping after the current step finishes...")

    def _poll_queue(self):
        try:
            while True:
                kind, payload = self.queue.get_nowait()
                if kind == 'log':
                    self._append_log(payload)
                elif kind == 'step':
                    i, name = payload
                    self.progress.configure(value=i)
                    self.step_label.configure(text=f"Step {i + 1}/12: {name}...")
                    self.status.set(f"Running: {name}")
                elif kind == 'done':
                    self._finish(*payload)
        except queue.Empty:
            pass
        self.root.after(100, self._poll_queue)

    def _finish(self, n_failed, error):
        from tkinter import messagebox
        self._set_running(False)
        self._refresh_figures()
        if error:
            self.step_label.configure(text=error)
            self.status.set(error)
            if error != 'Stopped by user.':
                messagebox.showerror(APP_NAME, f"The run failed:\n{error}\n\nSee the log for details.")
            return
        self.progress.configure(value=12)
        msg = "Finished — all steps passed." if n_failed == 0 else f"Finished with {n_failed} failed step(s); see log."
        self.step_label.configure(text=msg)
        self.status.set(msg)
        if self.fig_list.size():
            self.notebook.select(1)
            self.fig_list.selection_clear(0, 'end')
            self.fig_list.selection_set(0)
            self._show_selected()

    def _set_running(self, running):
        state = 'disabled' if running else 'normal'
        self.btn_all.configure(state=state)
        self.btn_plots.configure(state=state)
        self.btn_stop.configure(state='normal' if running else 'disabled')

    def _clear_log(self):
        self.log.configure(state='normal')
        self.log.delete('1.0', 'end')
        self.log.configure(state='disabled')

    def _append_log(self, text):
        self.log.configure(state='normal')
        tag = 'fail' if '[FAIL]' in text or 'Traceback' in text else ('ok' if '[OK]' in text else None)
        self.log.insert('end', text, tag)
        self.log.see('end')
        self.log.configure(state='disabled')

    # ---------------------------------------------------------- Figure viewer
    def _figure_paths(self):
        plots = Path(self.out_dir.get()) / 'plots'
        if not plots.is_dir():
            return []

        def order(p):
            stem = p.stem
            if stem == 'fig_paper_summary':
                return (0, 0)
            num = stem[3:].split('_')[0]
            return (1, int(num) if num.isdigit() else 99)
        return sorted(plots.glob('*.png'), key=order)

    def _refresh_figures(self):
        self.figures = self._figure_paths()
        self.fig_list.delete(0, 'end')
        for p in self.figures:
            self.fig_list.insert('end', p.stem.replace('_', ' '))
        if not self.figures:
            self.canvas.delete('all')
            self.canvas.create_text(20, 20, anchor='nw', fill='#888888',
                                    text="No figures yet. Go to the Run tab and start a simulation.")

    def _selected_figure(self):
        sel = self.fig_list.curselection()
        return self.figures[sel[0]] if sel and sel[0] < len(self.figures) else None

    def _show_selected(self):
        from PIL import Image, ImageTk
        path = self._selected_figure()
        if path is None or not path.exists():
            return
        cw, ch = max(self.canvas.winfo_width(), 50), max(self.canvas.winfo_height(), 50)
        with Image.open(path) as img:
            img = img.convert('RGB')
            img.thumbnail((cw - 20, ch - 20), Image.LANCZOS)
            self.preview_image = ImageTk.PhotoImage(img)
        self.canvas.delete('all')
        self.canvas.create_image(cw // 2, ch // 2, image=self.preview_image, anchor='center')

    def _open_selected(self, ext):
        from tkinter import messagebox
        path = self._selected_figure()
        if path is None:
            messagebox.showinfo(APP_NAME, "Select a figure in the list first.")
            return
        target = path.with_suffix(ext)
        if target.exists():
            open_path(target)

    def _on_close(self):
        from tkinter import messagebox
        if self.worker and self.worker.is_alive():
            if not messagebox.askyesno(APP_NAME, "A run is still in progress. Quit anyway?"):
                return
        self.root.destroy()


def main():
    if '--selftest' in sys.argv:
        sys.exit(run_selftest())
    import tkinter as tk
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == '__main__':
    main()
