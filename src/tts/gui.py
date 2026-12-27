"""Kokoro TTS Studio as a native desktop window.

The speech engine runs inside this process, so no server or browser is needed.
Start it with ``uv run tts-gui``, or build the .exe with ``build_app.bat``.

Look and feel: ttk's "clam" theme recoloured from the palettes in THEMES, Segoe UI
text, and every pixel size passed through ``px()`` so the window is drawn sharp at
the screen's real resolution instead of being stretched by Windows.
"""

from __future__ import annotations

import ctypes
import json
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
import traceback
from pathlib import Path
from tkinter import filedialog, font, messagebox, ttk

from tts.icon import ensure_icon
from tts.polish import find_ffmpeg

try:
    import winsound
except ImportError:  # not on Windows
    winsound = None

APP_NAME = "Kokoro TTS Studio"
FROZEN = getattr(sys, "frozen", False)  # running from the PyInstaller .exe
PROJECT_ROOT = Path(__file__).resolve().parents[2]
APP_DIR = Path(sys.executable).parent if FROZEN else PROJECT_ROOT
CONFIG_DIR = Path(os.environ.get("APPDATA") or Path.home()) / APP_NAME
SETTINGS_FILE = CONFIG_DIR / "settings.json"
LOG_FILE = CONFIG_DIR / "app.log"
LEGACY_STATE_FILE = PROJECT_ROOT / "outputs" / ".gui_state.json"
POLL_MS = 200
EDIT_DELAY_MS = 250
# Spoken English runs at roughly this many words per minute at speed 1.0.
WORDS_PER_MINUTE = 150
TEXT_SIZES = (90, 100, 110, 125, 150, 175)
DEVICES = {"auto": "Automatic (NVIDIA GPU if there is one)", "cuda": "NVIDIA GPU (CUDA)", "cpu": "CPU only"}


def default_output_dir() -> Path:
    if not FROZEN:
        return PROJECT_ROOT / "outputs"
    # The build puts the app in <project>/dist/<app>/; keep using the project's outputs if it's there.
    project_outputs = APP_DIR.parent.parent / "outputs"
    if project_outputs.is_dir():
        return project_outputs
    return Path.home() / "Documents" / APP_NAME


DEFAULT_SETTINGS = {
    # App settings (the Settings window)
    "theme": "system",
    "text_size": 100,
    "device": "auto",
    "output_dir": "",
    "block_words": 300,
    "keep_parts": False,
    "keep_wav": True,
    "sub_model": "turbo",
    "sub_keep_raw": False,
    "polish_speed": 1.10,
    "polish_pause": 0.25,
    "polish_denoise": 10,
    "polish_sharp": 1.2,
    "polish_chest": 1.5,
    "polish_keep_original": False,
    "open_folder_when_done": False,
    "sound_when_done": True,
    # Session: restored on the next start
    "blocks": [""],
    "current": 0,
    "name": "",
    "voice": None,
    "speed": 1.0,
    "pause": 0.5,
    "mp3": True,
    "subtitles": True,
    "polish": True,
    "geometry": None,
    "zoomed": False,
}

THEMES = {
    "dark": {
        "bg": "#17171c", "surface": "#202027", "surface2": "#2b2b34", "hover": "#363641",
        "border": "#383842", "field": "#131317", "text": "#ececf1", "muted": "#a0a0ad",
        "faint": "#686874", "accent": "#7b74f5", "accent_hover": "#8f89ff", "accent_text": "#ffffff",
        "select": "#34306b", "ok": "#4cc38a", "warn": "#f0b252", "err": "#ff6b72",
    },
    "light": {
        "bg": "#f3f3f6", "surface": "#ffffff", "surface2": "#e9e9ef", "hover": "#dedee7",
        "border": "#d4d4dd", "field": "#ffffff", "text": "#1b1b22", "muted": "#5f5f6b",
        "faint": "#a3a3ad", "accent": "#5b55e0", "accent_hover": "#4a44cc", "accent_text": "#ffffff",
        "select": "#dedcfd", "ok": "#18794e", "warn": "#a35c00", "err": "#c62a2f",
    },
}

# Font sizes in points at 100% text size. Points already follow the screen's DPI.
FONT_SIZES = {"small": 9, "body": 10, "strong": 10, "stat": 11, "heading": 12, "title": 16, "editor": 12}

STATUS_TEXT = {
    "queued": "Waiting to start…",
    "running": "Generating…",
    "encoding": "Saving MP3…",
    "subtitles": "Making subtitles from the audio…",
    "polishing": "Polishing the voice…",
    "done": "Done",
    "cancelled": "Stopped. The audio made so far was kept.",
    "error": "Error",
}

SHORTCUTS = (("Ctrl+Enter", "Generate speech"), ("Ctrl+N", "Add a block"), ("Ctrl+O", "Import a .txt file"),
             ("Ctrl+,", "Settings"), ("Delete", "Remove the selected block"), ("F1", "About"))


def fmt_time(seconds: float | None) -> str:
    if seconds is None:
        return "–"
    h, rem = divmod(int(round(seconds)), 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def plural(n: int, word: str) -> str:
    return f"{n:,} {word}{'' if n == 1 else 's'}"


def read_text_file(path: str) -> str:
    raw = Path(path).read_bytes()
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            pass
    return raw.decode("utf-8", errors="replace")


def show_in_folder(path: Path) -> None:
    subprocess.Popen(f'explorer /select,"{path}"')


def system_theme() -> str:
    """'dark' or 'light', following the Windows app colour setting."""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                            r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize") as key:
            return "light" if winreg.QueryValueEx(key, "AppsUseLightTheme")[0] else "dark"
    except (ImportError, OSError):
        return "light"


def set_title_bar(window: tk.Misc, dark: bool) -> None:
    """Match the Windows title bar to the theme (Windows 10 20H1 and later)."""
    try:
        window.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(window.winfo_id())
        value = ctypes.c_int(1 if dark else 0)
        ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(value), ctypes.sizeof(value))
    except (AttributeError, OSError):
        pass


def flash_taskbar(root: tk.Tk) -> None:
    """Flash the taskbar button until the window is brought to the front (only if it isn't already)."""
    try:
        hwnd = ctypes.windll.user32.GetParent(root.winfo_id())
        if ctypes.windll.user32.GetForegroundWindow() == hwnd:
            return

        class FLASHWINFO(ctypes.Structure):
            _fields_ = [("cbSize", ctypes.c_uint), ("hwnd", ctypes.c_void_p), ("dwFlags", ctypes.c_uint),
                        ("uCount", ctypes.c_uint), ("dwTimeout", ctypes.c_uint)]

        info = FLASHWINFO(ctypes.sizeof(FLASHWINFO), hwnd, 0x3 | 0xC, 0, 0)  # all, until foreground
        ctypes.windll.user32.FlashWindowEx(ctypes.byref(info))
    except (AttributeError, OSError):
        pass


def fmt_size(size: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit in ("B", "KB") else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def app_version() -> str:
    try:
        from importlib.metadata import version
        return version("tts")
    except Exception:
        return "0.1.0"


# ---------------------------------------------------------------- theme

class Theme:
    """Builds every ttk style from one palette, so the whole app switches at once."""

    def __init__(self, root: tk.Tk, scale: float) -> None:
        self.root = root
        self.scale = scale
        self.style = ttk.Style(root)
        self.style.theme_use("clam")
        families = set(font.families(root))
        self.family = next((f for f in ("Segoe UI Variable Text", "Segoe UI") if f in families), "TkDefaultFont")
        self.fonts = {name: font.Font(root, name=f"App{name.title()}", family=self.family)
                      for name in FONT_SIZES}
        self.name = "dark"
        self.c = THEMES["dark"]
        self.text_size = 100
        self._listeners: list = []

    def px(self, size: float) -> int:
        return round(size * self.scale)

    def on_change(self, callback) -> None:
        """Call ``callback(colors)`` now and whenever the theme changes (for plain tk widgets)."""
        self._listeners.append(callback)
        callback(self.c)

    def apply(self, name: str, text_size: int) -> None:
        self.name = system_theme() if name == "system" else name
        self.c = THEMES[self.name]
        self.text_size = text_size
        self._fonts()
        self._styles()
        self.root.configure(background=self.c["bg"])
        set_title_bar(self.root, self.name == "dark")
        for callback in self._listeners:
            callback(self.c)

    def _fonts(self) -> None:
        k = self.text_size / 100
        bold = {"strong", "stat", "heading", "title"}
        for name, size in FONT_SIZES.items():
            self.fonts[name].configure(size=max(7, round(size * k)), weight="bold" if name in bold else "normal")
        for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont", "TkCaptionFont"):
            font.nametofont(name).configure(family=self.family, size=max(7, round(FONT_SIZES["body"] * k)))

    def _styles(self) -> None:
        c, s, px = self.c, self.style, self.px
        k = self.text_size / 100
        s.configure(".", background=c["bg"], foreground=c["text"], bordercolor=c["border"],
                    darkcolor=c["bg"], lightcolor=c["bg"], troughcolor=c["surface2"],
                    fieldbackground=c["field"], selectbackground=c["select"], selectforeground=c["text"],
                    insertcolor=c["text"], focuscolor=c["accent"], arrowcolor=c["muted"], font="AppBody")
        s.map(".", foreground=[("disabled", c["faint"])], background=[], selectbackground=[], selectforeground=[])

        # Frames and labels. "Card." variants sit on the lighter card surface.
        s.configure("TFrame", background=c["bg"])
        s.configure("Card.TFrame", background=c["surface"], bordercolor=c["border"],
                    lightcolor=c["border"], darkcolor=c["border"], relief="solid", borderwidth=1)
        s.configure("Plain.Card.TFrame", relief="flat", borderwidth=0)
        labels = {"TLabel": {}, "Muted.TLabel": {"foreground": c["muted"]},
                  "Small.TLabel": {"foreground": c["muted"], "font": "AppSmall"},
                  "Strong.TLabel": {"font": "AppStrong"}, "Heading.TLabel": {"font": "AppHeading"},
                  "Title.TLabel": {"font": "AppTitle"}, "Stat.TLabel": {"font": "AppStat"},
                  "Ok.TLabel": {"foreground": c["ok"]}, "Warn.TLabel": {"foreground": c["warn"]},
                  "Accent.TLabel": {"foreground": c["accent"]},
                  "Err.TLabel": {"foreground": c["err"]}}
        for name, opts in labels.items():
            s.configure(name, background=c["bg"], **opts)
            s.configure(f"Card.{name}", background=c["surface"], **opts)

        # Buttons
        button = dict(background=c["surface2"], foreground=c["text"], bordercolor=c["border"],
                      lightcolor=c["surface2"], darkcolor=c["surface2"], focuscolor=c["surface2"],
                      padding=(px(14), px(7)), relief="flat", anchor="center")
        s.configure("TButton", **button)
        s.map("TButton",
              background=[("disabled", c["surface"]), ("pressed", c["border"]), ("active", c["hover"])],
              lightcolor=[("disabled", c["surface"]), ("pressed", c["border"]), ("active", c["hover"])],
              darkcolor=[("disabled", c["surface"]), ("pressed", c["border"]), ("active", c["hover"])],
              bordercolor=[("focus", c["accent"])], focuscolor=[("active", c["hover"])],
              foreground=[("disabled", c["faint"])])
        s.configure("Accent.TButton", background=c["accent"], foreground=c["accent_text"], bordercolor=c["accent"],
                    lightcolor=c["accent"], darkcolor=c["accent"], focuscolor=c["accent"])
        accent_states = [("disabled", c["surface2"]), ("pressed", c["accent"]), ("active", c["accent_hover"])]
        s.map("Accent.TButton", background=accent_states, lightcolor=accent_states, darkcolor=accent_states,
              bordercolor=[("disabled", c["surface2"]), ("focus", c["text"]), ("active", c["accent_hover"])],
              foreground=[("disabled", c["faint"])], focuscolor=[("active", c["accent_hover"])])
        s.configure("Big.Accent.TButton", font="AppStrong", padding=(px(16), px(11)))
        s.configure("Big.TButton", font="AppStrong", padding=(px(16), px(11)))
        s.configure("Danger.TButton", foreground=c["err"])
        s.configure("Tool.TButton", padding=(px(10), px(5)))

        # Text fields
        for name in ("TEntry", "TCombobox", "TSpinbox"):
            s.configure(name, fieldbackground=c["field"], foreground=c["text"], bordercolor=c["border"],
                        lightcolor=c["field"], darkcolor=c["field"], background=c["surface2"],
                        insertcolor=c["text"], arrowcolor=c["muted"], arrowsize=px(13),
                        padding=(px(8), px(6)))
            s.map(name, bordercolor=[("focus", c["accent"])], lightcolor=[("focus", c["field"])],
                  fieldbackground=[("disabled", c["surface"]), ("readonly", c["field"])],
                  foreground=[("disabled", c["faint"])], background=[("active", c["hover"])],
                  selectbackground=[("readonly", c["field"])], selectforeground=[("readonly", c["text"])])
        self.root.option_add("*TCombobox*Listbox.background", c["field"])
        self.root.option_add("*TCombobox*Listbox.foreground", c["text"])
        self.root.option_add("*TCombobox*Listbox.selectBackground", c["accent"])
        self.root.option_add("*TCombobox*Listbox.selectForeground", c["accent_text"])
        self.root.option_add("*TCombobox*Listbox.font", "AppBody")
        self.root.option_add("*TCombobox*Listbox.borderWidth", 0)

        # Lists
        s.configure("Treeview", background=c["field"], fieldbackground=c["field"], foreground=c["text"],
                    bordercolor=c["border"], lightcolor=c["field"], darkcolor=c["field"],
                    rowheight=px(28 * k), font="AppBody")
        s.map("Treeview", background=[("selected", c["select"])], foreground=[("selected", c["text"])])
        s.configure("Treeview.Heading", background=c["surface2"], foreground=c["muted"], font="AppSmall",
                    bordercolor=c["border"], lightcolor=c["surface2"], darkcolor=c["surface2"],
                    relief="flat", padding=(px(8), px(6)))
        s.map("Treeview.Heading", background=[("active", c["hover"])])

        # Tabs: the selected tab joins the page below it.
        s.configure("TNotebook", background=c["bg"], bordercolor=c["border"], lightcolor=c["bg"],
                    darkcolor=c["bg"], tabmargins=(0, 0, 0, 0), borderwidth=1)
        s.configure("TNotebook.Tab", background=c["surface2"], foreground=c["muted"], font="AppStrong",
                    bordercolor=c["border"], lightcolor=c["surface2"], darkcolor=c["surface2"],
                    padding=(px(20), px(8)))
        # clam gives the selected tab smaller padding, which makes it look shrunken; keep them equal.
        s.map("TNotebook.Tab", background=[("selected", c["bg"]), ("active", c["hover"])],
              lightcolor=[("selected", c["accent"])], foreground=[("selected", c["text"])],
              darkcolor=[("selected", c["bg"])], padding=[("selected", (px(20), px(8)))])

        # Bars and sliders
        for orient in ("Vertical", "Horizontal"):
            s.configure(f"{orient}.TScrollbar", background=c["surface2"], troughcolor=c["bg"],
                        bordercolor=c["bg"], lightcolor=c["surface2"], darkcolor=c["surface2"],
                        arrowcolor=c["muted"], gripcount=0, arrowsize=px(14))
            s.map(f"{orient}.TScrollbar", background=[("active", c["hover"])],
                  lightcolor=[("active", c["hover"])], darkcolor=[("active", c["hover"])])
        s.configure("Horizontal.TProgressbar", troughcolor=c["surface2"], background=c["accent"],
                    bordercolor=c["surface2"], lightcolor=c["accent"], darkcolor=c["accent"], thickness=px(8))

        # Check boxes and radio buttons
        for name in ("TCheckbutton", "TRadiobutton"):
            opts = dict(foreground=c["text"], indicatorbackground=c["field"], indicatorforeground=c["accent_text"],
                        upperbordercolor=c["border"], lowerbordercolor=c["border"],
                        indicatormargin=(0, 0, px(8), 0), padding=(0, px(3)), focuscolor=c["bg"])
            s.configure(name, background=c["bg"], **opts)
            s.configure(f"Card.{name}", background=c["surface"], **dict(opts, focuscolor=c["surface"]))
            for variant, base in ((name, c["bg"]), (f"Card.{name}", c["surface"])):
                s.map(variant, background=[("active", base)],
                      indicatorbackground=[("selected", c["accent"]), ("active", c["hover"])],
                      upperbordercolor=[("selected", c["accent"])], lowerbordercolor=[("selected", c["accent"])])

        s.configure("TPanedwindow", background=c["bg"])
        s.configure("Sash", sashthickness=px(10), gripcount=0, background=c["bg"],
                    lightcolor=c["bg"], darkcolor=c["bg"], bordercolor=c["bg"])
        s.configure("TSeparator", background=c["border"])


class ScrollArea(ttk.Frame):
    """Content that scrolls vertically, with a scrollbar only when it doesn't fit (small screens, big text)."""

    def __init__(self, parent: tk.Misc, theme: Theme) -> None:
        super().__init__(parent)
        self.canvas = tk.Canvas(self, highlightthickness=0, borderwidth=0)
        self.bar = ttk.Scrollbar(self, orient=tk.VERTICAL, command=self.canvas.yview)
        self.inner = ttk.Frame(self.canvas)
        self.canvas.create_window(0, 0, window=self.inner, anchor="nw")
        self.canvas.configure(yscrollcommand=self.bar.set)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.inner.bind("<Configure>", self._fit)
        self.canvas.bind("<Configure>", self._fit)
        self.bind_all("<MouseWheel>", self._wheel, add="+")
        theme.on_change(lambda c: self.canvas.configure(background=c["bg"]))

    def _fit(self, _event: tk.Event | None = None) -> None:
        w, h = self.inner.winfo_reqwidth(), self.inner.winfo_reqheight()
        self.canvas.configure(width=w, scrollregion=(0, 0, w, h))
        overflow = h > self.canvas.winfo_height() > 1
        if overflow and not self.bar.winfo_ismapped():
            self.bar.pack(side=tk.RIGHT, fill=tk.Y, padx=(4, 0), before=self.canvas)
        elif not overflow and self.bar.winfo_ismapped():
            self.bar.pack_forget()
            self.canvas.yview_moveto(0)

    def _wheel(self, event: tk.Event) -> None:
        if self.bar.winfo_ismapped() and str(event.widget).startswith(str(self)):
            self.canvas.yview_scroll(int(-event.delta / 120), "units")


# ---------------------------------------------------------------- playback

class Player:
    """Plays WAV files with Windows' built-in sound player; other files open externally."""

    def __init__(self) -> None:
        self.name: str | None = None
        self._ends = 0.0

    def play(self, path: Path, name: str, duration: float) -> None:
        self.stop()
        if winsound is None or path.suffix.lower() != ".wav":
            os.startfile(path)
            return
        try:
            winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
        except RuntimeError:  # very large files: let the default player handle them
            os.startfile(path)
            return
        self.name = name
        self._ends = time.monotonic() + duration

    def stop(self) -> None:
        if winsound is not None:
            winsound.PlaySound(None, 0)
        self.name = None

    @property
    def playing(self) -> bool:
        if self.name and time.monotonic() >= self._ends:
            self.name = None
        return self.name is not None


# ---------------------------------------------------------------- dialogs

class Dialog(tk.Toplevel):
    """A themed modal window centred on the main window."""

    def __init__(self, studio: Studio, title: str) -> None:
        super().__init__(studio.root)
        self.studio = studio
        self.withdraw()
        self.title(title)
        self.transient(studio.root)
        self.resizable(False, False)
        self.configure(background=studio.theme.c["bg"])
        self.body = ttk.Frame(self, padding=studio.px(24))
        self.body.pack(fill=tk.BOTH, expand=True)
        self.bind("<Escape>", lambda e: self.destroy())

    def buttons(self, *specs: tuple[str, object, str]) -> ttk.Frame:
        """Right-aligned buttons, given as (text, command, style), the first one rightmost."""
        row = ttk.Frame(self.body)
        row.pack(fill=tk.X, pady=(self.studio.px(24), 0))
        for text, command, style in specs:
            ttk.Button(row, text=text, command=command, style=style).pack(
                side=tk.RIGHT, padx=(self.studio.px(8), 0))
        return row

    def show(self) -> None:
        self.update_idletasks()
        root = self.studio.root
        x = root.winfo_rootx() + (root.winfo_width() - self.winfo_reqwidth()) // 2
        y = root.winfo_rooty() + (root.winfo_height() - self.winfo_reqheight()) // 3
        self.geometry(f"+{max(0, x)}+{max(0, y)}")
        self.deiconify()
        set_title_bar(self, self.studio.theme.name == "dark")
        self.grab_set()
        self.focus_set()
        self.studio.root.wait_window(self)


class SplitDialog(Dialog):
    """Asks how to cut a text into blocks, showing how many blocks each choice makes."""

    def __init__(self, studio: Studio, text: str, title: str, append_option: bool) -> None:
        super().__init__(studio, title)
        self.text = text
        self.result: tuple[list[str], bool] | None = None
        px, body = studio.px, self.body
        self._paragraphs = studio.backend.split_into_blocks(text)
        words = len(text.split())

        ttk.Label(body, text=title, style="Heading.TLabel").pack(anchor=tk.W)
        ttk.Label(body, text=f"{plural(words, 'word')}  ·  {plural(len(self._paragraphs), 'paragraph')}  ·  "
                             f"about {fmt_time(words / WORDS_PER_MINUTE * 60)} of audio",
                  style="Muted.TLabel").pack(anchor=tk.W, pady=(px(2), px(18)))

        ttk.Label(body, text="Split into blocks", style="Strong.TLabel").pack(anchor=tk.W, pady=(0, px(6)))
        block_words = studio.settings["block_words"]
        self.mode = tk.StringVar(value="words" if words > block_words else "paragraphs")
        self.size = tk.IntVar(value=block_words)
        self.counts: dict[str, ttk.Label] = {}

        row = ttk.Frame(body)
        row.pack(fill=tk.X, pady=px(3))
        ttk.Radiobutton(row, text="About", value="words", variable=self.mode, command=self._update).pack(side=tk.LEFT)
        spin = ttk.Spinbox(row, from_=50, to=3000, increment=50, width=6, textvariable=self.size,
                           command=self._update)
        spin.pack(side=tk.LEFT, padx=px(8))
        spin.bind("<KeyRelease>", lambda e: self._update())
        ttk.Label(row, text="words per block").pack(side=tk.LEFT)
        self.counts["words"] = ttk.Label(row, style="Muted.TLabel")
        self.counts["words"].pack(side=tk.RIGHT, padx=(px(32), 0))

        for value, label in (("paragraphs", "One block per paragraph"), ("one", "Everything in one block")):
            row = ttk.Frame(body)
            row.pack(fill=tk.X, pady=px(3))
            ttk.Radiobutton(row, text=label, value=value, variable=self.mode, command=self._update).pack(side=tk.LEFT)
            self.counts[value] = ttk.Label(row, style="Muted.TLabel")
            self.counts[value].pack(side=tk.RIGHT, padx=(px(32), 0))

        ttk.Label(body, text="Smaller blocks show progress more often and can be played as soon as each "
                             "one finishes. Blocks never cut a sentence in half.",
                  style="Small.TLabel", wraplength=px(460), justify=tk.LEFT).pack(anchor=tk.W, pady=(px(14), 0))

        self.append = tk.BooleanVar(value=False)
        if append_option:
            ttk.Checkbutton(body, text="Keep my current blocks and add these after them",
                            variable=self.append).pack(anchor=tk.W, pady=(px(14), 0))

        row = self.buttons(("Import", self._accept, "Accent.TButton"), ("Cancel", self.destroy, "TButton"))
        self.ok = row.winfo_children()[0]
        self.bind("<Return>", lambda e: self._accept())
        self._update()

    def _size(self) -> int | None:
        try:
            return max(20, int(self.size.get()))
        except (tk.TclError, ValueError):
            return None

    def _blocks(self) -> list[str]:
        mode = self.mode.get()
        if mode == "one":
            return [self.text.strip()]
        if mode == "paragraphs":
            return self._paragraphs
        return self.studio.backend.split_into_blocks(self.text, self._size() or self.studio.settings["block_words"])

    def _update(self) -> None:
        size = self._size()
        by_words = len(self.studio.backend.split_into_blocks(self.text, size)) if size else None
        self.counts["words"].configure(text=plural(by_words, "block") if by_words else "")
        self.counts["paragraphs"].configure(text=plural(len(self._paragraphs), "block"))
        self.counts["one"].configure(text="1 block")
        self.ok.configure(text=f"Import {plural(len(self._blocks()), 'block')}")

    def _accept(self) -> None:
        self.result = (self._blocks(), self.append.get())
        self.destroy()


class SettingsDialog(Dialog):
    """App settings, in tabs so the window stays short enough for a laptop screen."""

    def __init__(self, studio: Studio) -> None:
        super().__init__(studio, "Settings")
        from tts.subtitles import MODELS
        px, body, s = studio.px, self.body, studio.settings
        self.models = MODELS
        ttk.Label(body, text="Settings", style="Heading.TLabel").pack(anchor=tk.W, pady=(0, px(12)))
        tabs = ttk.Notebook(body)
        tabs.pack(fill=tk.BOTH, expand=True)

        def tab(title: str) -> ttk.Frame:
            frame = ttk.Frame(tabs, padding=(px(20), px(18)))
            frame.columnconfigure(1, weight=1)
            tabs.add(frame, text=title)
            return frame

        def label(frame: ttk.Frame, row: int, text: str) -> None:
            ttk.Label(frame, text=text).grid(row=row, column=0, sticky=tk.W, padx=(0, px(18)), pady=px(5))

        def note(frame: ttk.Frame, row: int, text: str) -> None:
            ttk.Label(frame, text=text, style="Small.TLabel", wraplength=px(500), justify=tk.LEFT).grid(
                row=row, column=0, columnspan=3, sticky=tk.W, pady=(0, px(8)))

        def combo(frame: ttk.Frame, row: int, var: tk.StringVar, values, width: int = 24) -> None:
            ttk.Combobox(frame, textvariable=var, values=list(values), state="readonly", width=width).grid(
                row=row, column=1, columnspan=2, sticky=tk.W, pady=px(5))

        self.checks: dict[str, tk.BooleanVar] = {}

        def check(frame: ttk.Frame, row: int, key: str, text: str) -> None:
            self.checks[key] = tk.BooleanVar(value=s[key])
            ttk.Checkbutton(frame, text=text, variable=self.checks[key]).grid(
                row=row, column=0, columnspan=3, sticky=tk.W, pady=px(3))

        # General
        page = tab("General")
        self.theme_names = {"system": "Same as Windows", "dark": "Dark", "light": "Light"}
        self.theme_var = tk.StringVar(value=self.theme_names[s["theme"]])
        self.size_var = tk.StringVar(value=f"{s['text_size']}%")
        label(page, 0, "Theme")
        combo(page, 0, self.theme_var, self.theme_names.values())
        label(page, 1, "Text size")
        combo(page, 1, self.size_var, [f"{n}%" for n in TEXT_SIZES])
        ttk.Separator(page).grid(row=2, column=0, columnspan=3, sticky=tk.EW, pady=px(12))
        check(page, 3, "sound_when_done", "Play a sound when audio is ready")
        check(page, 4, "open_folder_when_done", "Open the folder when audio is ready")

        # Speech
        page = tab("Speech")
        self.device_var = tk.StringVar(value=DEVICES[s["device"]])
        label(page, 0, "Run speech on")
        combo(page, 0, self.device_var, DEVICES.values(), width=36)
        engine = studio.backend.engine if studio.backend else None
        if engine is None:
            found = "Checking for a GPU…"
        elif engine.device == "cuda" or self._has_cuda():
            import torch
            found = f"Found {torch.cuda.get_device_name(0)}: about 20× faster than the CPU."
        else:
            found = "No NVIDIA GPU found, so speech is made on the CPU."
        note(page, 1, f"{found} A change takes effect the next time the app starts.")
        label(page, 2, "Import block size")
        sizes = ttk.Frame(page)
        sizes.grid(row=2, column=1, columnspan=2, sticky=tk.W)
        self.words_var = tk.IntVar(value=s["block_words"])
        ttk.Spinbox(sizes, from_=50, to=3000, increment=50, width=7, textvariable=self.words_var).pack(side=tk.LEFT)
        ttk.Label(sizes, text="words, suggested when you import a file", style="Muted.TLabel").pack(
            side=tk.LEFT, padx=(px(8), 0))

        # Voice polish
        page = tab("Voice polish")
        self.polish_vars: dict[str, tk.DoubleVar] = {}
        rows = (("speed", "Speed", 0.8, 1.5, 0.01, "Recap sweet spot is 1.05–1.15. Multiplies the voice speed."),
                ("pause", "Longest pause (s)", 0.05, 1.5, 0.05, "Longer silences are shortened to this. Recaps: 0.2–0.4."),
                ("denoise", "Denoise", 0, 30, 1, "0 = off, 6 = light, 10 = medium, 15 = strong."),
                ("sharp", "Sharpness", 0, 3, 0.1, "Brightness and air: 0.5 subtle, 1.2 normal, 2.5 bright."),
                ("chest", "Chest warmth (dB)", 0, 4, 0.1, "Low, deep-voice warmth: 0 off, 1.5 normal, 3 heavy."))
        for row, (key, text, lo, hi, step, hint) in enumerate(rows):
            label(page, row, text)
            self.polish_vars[key] = tk.DoubleVar(value=s[f"polish_{key}"])
            cell = ttk.Frame(page)
            cell.grid(row=row, column=1, columnspan=2, sticky=tk.W, pady=px(3))
            ttk.Spinbox(cell, from_=lo, to=hi, increment=step, width=7,
                        textvariable=self.polish_vars[key]).pack(side=tk.LEFT)
            ttk.Label(cell, text=hint, style="Small.TLabel").pack(side=tk.LEFT, padx=(px(10), 0))
        check(page, len(rows), "polish_keep_original", "Also keep the unpolished audio (name.original.wav)")
        ffmpeg = find_ffmpeg()
        note(page, len(rows) + 1, "Speed, pause trimming, denoise, EQ, compression, de-esser, loudness −14 LUFS "
                                  "and limiter, as 48 kHz 24-bit audio. Subtitles are timed from the polished "
                                  "audio. " + (f"Using {ffmpeg}" if ffmpeg else
                                               "ffmpeg was not found: install it to use voice polish."))

        # Subtitles
        page = tab("Subtitles")
        self.model_var = tk.StringVar(value=MODELS[s["sub_model"]])
        label(page, 0, "Model")
        combo(page, 0, self.model_var, MODELS.values(), width=40)
        note(page, 1, "Runs on the GPU. The first use downloads the model once "
                      "(about 1.6 GB for turbo, 3 GB for large-v3).")
        note(page, 2, "How it works: Whisper listens to the final (polished) audio in batches and times "
                      "every word from it. The words are then corrected against your text, so names, "
                      "numbers and spelling come out exactly as you wrote them. About 1.5 minutes for "
                      "1.5 hours of audio on an RTX 5070.")
        check(page, 3, "sub_keep_raw", "Also save Whisper's own uncorrected transcript (name.whisper.srt)")

        # Files
        page = tab("Files")
        label(page, 0, "Audio folder")
        self.dir_var = tk.StringVar(value=str(studio.output_dir))
        folder = ttk.Entry(page, textvariable=self.dir_var, width=40)
        folder.grid(row=0, column=1, sticky=tk.EW, pady=px(5))
        browse = ttk.Button(page, text="Browse…", command=self._browse, style="Tool.TButton")
        browse.grid(row=0, column=2, padx=(px(8), 0))
        if studio.job_active():
            folder.state(["disabled"])
            browse.state(["disabled"])
            note(page, 1, "The folder can be changed once the current job is finished.")
        note(page, 2, "Each recording gets its own folder with the WAV, MP3, subtitles (SRT) and your text.")
        check(page, 3, "keep_wav", "Keep the WAV (best for video editing). Off = MP3 only, about 8× smaller")
        check(page, 4, "keep_parts", "Also keep each block as its own file (part_01.wav, …, before voice polish)")
        note(page, 5, "Part files repeat the whole recording, so they double the space it uses. "
                      "History → Free up space removes them from older recordings.")

        self.buttons(("Save", self._save, "Accent.TButton"), ("Cancel", self.destroy, "TButton"),
                     ("Reset to defaults", self._reset, "TButton"))
        self.bind("<Return>", lambda e: self._save())

    def _has_cuda(self) -> bool:
        import torch
        return torch.cuda.is_available()

    def _browse(self) -> None:
        path = filedialog.askdirectory(parent=self, title="Save audio in", initialdir=self.dir_var.get())
        if path:
            self.dir_var.set(str(Path(path)))

    def _reset(self) -> None:
        d = DEFAULT_SETTINGS
        self.theme_var.set(self.theme_names[d["theme"]])
        self.device_var.set(DEVICES[d["device"]])
        self.size_var.set(f"{d['text_size']}%")
        self.dir_var.set(str(default_output_dir()))
        self.words_var.set(d["block_words"])
        self.model_var.set(self.models[d["sub_model"]])
        for key, var in self.polish_vars.items():
            var.set(d[f"polish_{key}"])
        for key, var in self.checks.items():
            var.set(d[key])

    def _save(self) -> None:
        try:
            words = max(20, int(self.words_var.get()))
        except (tk.TclError, ValueError):
            messagebox.showwarning(APP_NAME, "Block size must be a number of words.", parent=self)
            return
        folder = Path(self.dir_var.get().strip() or default_output_dir())
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            messagebox.showwarning(APP_NAME, f"That folder can't be used:\n\n{e}", parent=self)
            return

        try:
            polish = {f"polish_{key}": float(var.get()) for key, var in self.polish_vars.items()}
        except (tk.TclError, ValueError):
            messagebox.showwarning(APP_NAME, "Voice polish values must be numbers.", parent=self)
            return

        def key_of(mapping: dict, label: str) -> str:
            return next(k for k, v in mapping.items() if v == label)

        self.studio.apply_settings({
            "theme": key_of(self.theme_names, self.theme_var.get()),
            "device": key_of(DEVICES, self.device_var.get()),
            "text_size": int(self.size_var.get().rstrip("%")),
            "output_dir": str(folder),
            "block_words": words,
            "sub_model": key_of(self.models, self.model_var.get()),
            **polish,
            **{key: var.get() for key, var in self.checks.items()},
        })
        self.destroy()


class AboutDialog(Dialog):
    def __init__(self, studio: Studio) -> None:
        super().__init__(studio, f"About {APP_NAME}")
        px, body = studio.px, self.body
        ttk.Label(body, text=APP_NAME, style="Title.TLabel").pack(anchor=tk.W)
        ttk.Label(body, text=f"Version {app_version()}  ·  Turn any text into natural speech, on your own PC",
                  style="Muted.TLabel").pack(anchor=tk.W, pady=(0, px(16)))

        backend = studio.backend
        engine = backend.engine if backend else None
        device = engine.device_name if engine else "loading…"
        rows = (("Speech model", "Kokoro-82M by hexgrad (Apache 2.0)"),
                ("Subtitles", "OpenAI Whisper (large-v3-turbo / large-v3), batched on the GPU, timed from the audio"),
                ("Voice polish", f"ffmpeg ({find_ffmpeg() or 'not found'})"),
                ("Runs on", device),
                ("Voices", f"{len(backend.VOICES)} English voices" if backend else "loading…"),
                ("Audio folder", str(studio.output_dir)),
                ("Settings file", str(SETTINGS_FILE)),
                ("Log file", str(LOG_FILE)))
        card = ttk.Frame(body, style="Card.TFrame", padding=px(16))
        card.pack(fill=tk.X)
        for i, (key, value) in enumerate(rows):
            ttk.Label(card, text=key, style="Card.Muted.TLabel").grid(row=i, column=0, sticky=tk.NW,
                                                                     padx=(0, px(20)), pady=px(3))
            ttk.Label(card, text=value, style="Card.TLabel", wraplength=px(420)).grid(
                row=i, column=1, sticky=tk.W, pady=px(3))

        ttk.Label(body, text="Keyboard shortcuts", style="Strong.TLabel").pack(anchor=tk.W, pady=(px(18), px(6)))
        keys = ttk.Frame(body)
        keys.pack(fill=tk.X)
        for i, (key, action) in enumerate(SHORTCUTS):
            ttk.Label(keys, text=key, style="Strong.TLabel").grid(row=i, column=0, sticky=tk.W,
                                                                 padx=(0, px(20)), pady=px(1))
            ttk.Label(keys, text=action, style="Muted.TLabel").grid(row=i, column=1, sticky=tk.W)

        self.buttons(("Close", self.destroy, "Accent.TButton"),
                     ("Open log", lambda: LOG_FILE.exists() and os.startfile(LOG_FILE), "TButton"),
                     ("Open settings folder", lambda: os.startfile(CONFIG_DIR), "TButton"))
        self.bind("<Return>", lambda e: self.destroy())


# ---------------------------------------------------------------- main window

class Studio:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.backend = None  # the tts.app module, once it has loaded
        self.settings = self._load_settings()
        self.output_dir = Path(self.settings["output_dir"] or default_output_dir())
        self.texts: list[str] = [""]
        self.counts: list[int] = [0]
        self.current = 0
        self.job_id: str | None = None
        self.job_rows: list[int] = []  # block index for each block of the running job
        self.row_status: dict[int, str] = {}
        self.result_files: dict[str, Path] = {}
        self.result_duration = 0.0
        self.history: dict[str, dict] = {}
        self.voice_ids: list[str] = []
        self.voice_names: dict[str, str] = {}
        self.player = Player()
        self.calls: queue.Queue = queue.Queue()  # work for the UI thread, from background threads
        self.closing = False
        self._save_after: str | None = None
        self._edit_after: str | None = None
        self._engine_text = ""
        self._last_info: dict | None = None
        self._error_shown = False

        # Every pixel size is written for a 100% display and multiplied by the screen scaling.
        self.theme = Theme(root, root.winfo_fpixels("1i") / 96)
        self.px = self.theme.px
        self.theme.apply(self.settings["theme"], self.settings["text_size"])
        self._build()
        self._restore_session()
        root.protocol("WM_DELETE_WINDOW", self.close)
        for keys, action in (("<Control-Return>", self.generate), ("<Control-n>", self.add_block),
                             ("<Control-o>", self.import_text), ("<Control-s>", self.save_settings),
                             ("<Control-comma>", self.open_settings), ("<F1>", self.open_about)):
            handler = lambda e, action=action: (action(), "break")[1]
            root.bind(keys, handler)
            # Also on the editor, so its own Ctrl+O / Ctrl+Enter key actions don't run as well.
            self.editor.bind(keys, handler)
        threading.Thread(target=self._load_backend, daemon=True).start()
        self._tick()

    # ------------------------------------------------------------ settings

    def _load_settings(self) -> dict:
        settings = dict(DEFAULT_SETTINGS)
        for path in (SETTINGS_FILE, LEGACY_STATE_FILE):
            try:
                settings.update(json.loads(path.read_text(encoding="utf-8-sig")))
                break
            except (OSError, ValueError):
                continue
        if settings["theme"] not in ("system", "dark", "light"):
            settings["theme"] = "system"
        if settings["text_size"] not in TEXT_SIZES:
            settings["text_size"] = 100
        if settings["device"] not in DEVICES:
            settings["device"] = "auto"
        if settings["sub_model"] not in ("turbo", "large-v3"):
            settings["sub_model"] = "turbo"
        return settings

    def save_settings(self) -> None:
        if self._save_after:
            self.root.after_cancel(self._save_after)
        self._save_after = None
        self._commit_editor()
        zoomed = self.root.state() == "zoomed"
        self.settings.update({
            "blocks": self.texts,
            "current": self.current,
            "name": self.name_var.get(),
            "voice": self.voice_id() if self.backend else self.settings["voice"],
            "speed": self.speed_var.get(),
            "pause": self.pause_var.get(),
            "mp3": self.mp3_var.get(),
            "subtitles": self.srt_var.get(),
            "polish": self.polish_var.get(),
            "zoomed": zoomed,
            "output_dir": str(self.output_dir),
        })
        if not zoomed:
            self.settings["geometry"] = self.root.geometry()
        try:
            CONFIG_DIR.mkdir(parents=True, exist_ok=True)
            SETTINGS_FILE.write_text(json.dumps(self.settings, indent=2), encoding="utf-8")
        except OSError as e:
            print(f"Could not save settings: {e}", file=sys.stderr)

    def schedule_save(self) -> None:
        self._update_counts()
        if self._save_after:
            self.root.after_cancel(self._save_after)
        self._save_after = self.root.after(1500, self.save_settings)

    def apply_settings(self, changes: dict) -> None:
        old = dict(self.settings)
        self.settings.update(changes)
        self._show_speed()
        if (old["theme"], old["text_size"]) != (self.settings["theme"], self.settings["text_size"]):
            self.theme.apply(self.settings["theme"], self.settings["text_size"])
        folder = Path(self.settings["output_dir"])
        if folder != self.output_dir:
            self.output_dir = folder
            if self.backend:
                self.backend.set_output_dir(folder)
                self.refresh_history()
        self.save_settings()

    def open_settings(self) -> None:
        SettingsDialog(self).show()

    def open_about(self) -> None:
        AboutDialog(self).show()

    def _restore_session(self) -> None:
        s = self.settings
        # The file name is not carried over from last time: an old name would label every new
        # recording the same. Empty means "use the date and time".
        self.speed_var.set(s["speed"])
        self.pause_var.set(s["pause"])
        self.mp3_var.set(s["mp3"])
        self.srt_var.set(s["subtitles"])
        self.polish_var.set(s["polish"])
        self.set_blocks(s["blocks"] or [""], s["current"])
        self.root.geometry(s["geometry"] or self._default_geometry())
        if s["zoomed"]:
            self.root.state("zoomed")

    def _default_geometry(self) -> str:
        """A window that fits on screen, centred."""
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        w, h = min(self.px(1320), int(sw * 0.9)), min(self.px(860), int(sh * 0.85))
        return f"{w}x{h}+{(sw - w) // 2}+{max(0, (sh - h) // 3)}"

    # ------------------------------------------------------------ layout

    def _card(self, parent: tk.Misc, title: str) -> ttk.Frame:
        card = ttk.Frame(parent, style="Card.TFrame", padding=self.px(14))
        ttk.Label(card, text=title, style="Card.Strong.TLabel").pack(anchor=tk.W, pady=(0, self.px(8)))
        return card

    def _build(self) -> None:
        root, px = self.root, self.px
        root.minsize(min(px(1060), int(root.winfo_screenwidth() * 0.9)),
                     min(px(680), int(root.winfo_screenheight() * 0.8)))

        header = ttk.Frame(root, padding=(px(22), px(16), px(22), px(12)))
        header.pack(fill=tk.X)
        ttk.Label(header, text=APP_NAME, style="Title.TLabel").pack(side=tk.LEFT)
        ttk.Label(header, text="Turn any text into natural speech", style="Muted.TLabel").pack(
            side=tk.LEFT, padx=px(14), pady=(px(8), 0))
        ttk.Button(header, text="About", command=self.open_about, style="Tool.TButton").pack(side=tk.RIGHT)
        ttk.Button(header, text="⚙  Settings", command=self.open_settings, style="Tool.TButton").pack(
            side=tk.RIGHT, padx=(0, px(8)))
        self.engine_label = ttk.Label(header, text="●  Starting…", style="Warn.TLabel")
        self.engine_label.pack(side=tk.RIGHT, padx=(0, px(18)))

        footer = ttk.Frame(root, padding=(px(22), px(8), px(22), px(10)))
        footer.pack(side=tk.BOTTOM, fill=tk.X)
        ttk.Button(footer, text="Open audio folder", command=self.open_output_folder,
                   style="Tool.TButton").pack(side=tk.RIGHT)
        self.totals_label = ttk.Label(footer, style="Muted.TLabel")
        self.totals_label.pack(side=tk.LEFT)
        self.playing_label = ttk.Label(footer, style="Muted.TLabel")
        self.playing_label.pack(side=tk.LEFT, padx=(px(24), 0))
        self.stop_play_button = ttk.Button(footer, text="■  Stop playback", command=self.player.stop,
                                           style="Tool.TButton")

        body = ttk.Frame(root, padding=(px(22), 0, px(22), px(4)))
        body.pack(fill=tk.BOTH, expand=True)
        body.columnconfigure(0, weight=1)
        body.rowconfigure(0, weight=1)
        self.tabs = ttk.Notebook(body)
        self.tabs.grid(row=0, column=0, sticky=tk.NSEW)
        self.tabs.add(self._build_text_tab(self.tabs), text="Text")
        self.tabs.add(self._build_history_tab(self.tabs), text="History")
        # History is read from disk each time it is opened, so it is never stale.
        self.tabs.bind("<<NotebookTabChanged>>",
                       lambda e: self.refresh_history() if self.tabs.index("current") == 1 else None)
        self.side = ScrollArea(body, self.theme)
        self.side.grid(row=0, column=1, sticky=tk.NS, padx=(px(18), 0))
        self._build_sidebar(self.side.inner).pack(fill=tk.BOTH, expand=True)

    def _build_text_tab(self, parent: tk.Misc) -> ttk.Frame:
        px = self.px
        tab = ttk.Frame(parent, padding=px(14))
        bar = ttk.Frame(tab)
        bar.pack(fill=tk.X, pady=(0, px(12)))
        self.structure_buttons = []
        for label, command in (("＋  Add block", self.add_block), ("Import .txt…", self.import_text),
                               ("Split into blocks…", self.resplit), ("Clear all", self.clear_all)):
            b = ttk.Button(bar, text=label, command=command, style="Tool.TButton")
            b.pack(side=tk.LEFT, padx=(0, px(8)))
            self.structure_buttons.append(b)
        # Actions on the selected block.
        for label, command in (("Remove", self.remove_block), ("↓", lambda: self.move_block(1)),
                               ("↑", lambda: self.move_block(-1))):
            b = ttk.Button(bar, text=label, command=command, style="Tool.TButton", width=3 if len(label) == 1 else 0)
            b.pack(side=tk.RIGHT, padx=(px(8), 0))
            self.structure_buttons.append(b)

        panes = ttk.PanedWindow(tab, orient=tk.HORIZONTAL)
        panes.pack(fill=tk.BOTH, expand=True)

        # Left: every block in a list. Right: the selected block's text.
        left = ttk.Frame(panes)
        # Text goes last so it is the column that gets cut short when the list is narrow.
        cols = {"num": ("#", 44, tk.CENTER), "status": ("Status", 96, tk.W), "text": ("Text", 200, tk.W)}
        self.block_list = ttk.Treeview(left, columns=list(cols), show="headings", selectmode="browse")
        for key, (title, width, anchor) in cols.items():
            self.block_list.heading(key, text=title, anchor=anchor)
            self.block_list.column(key, width=px(width), minwidth=px(width if key != "text" else 80),
                                   anchor=anchor, stretch=key == "text")
        list_bar = ttk.Scrollbar(left, command=self.block_list.yview)
        self.block_list.configure(yscrollcommand=list_bar.set)
        list_bar.pack(side=tk.RIGHT, fill=tk.Y)
        self.block_list.pack(fill=tk.BOTH, expand=True)
        self.block_list.bind("<<TreeviewSelect>>", self._on_select)
        self.block_list.bind("<Delete>", lambda e: self.remove_block())
        self.theme.on_change(lambda c: (
            self.block_list.tag_configure("running", foreground=c["accent"]),
            self.block_list.tag_configure("done", foreground=c["ok"]),
            self.block_list.tag_configure("error", foreground=c["err"])))
        panes.add(left, weight=2)

        right = ttk.Frame(panes, padding=(px(14), 0, 0, 0))
        head = ttk.Frame(right)
        head.pack(fill=tk.X, pady=(0, px(8)))
        self.block_title = ttk.Label(head, style="Strong.TLabel")
        self.block_title.pack(side=tk.LEFT)
        self.block_words = ttk.Label(head, style="Muted.TLabel")
        self.block_words.pack(side=tk.LEFT, padx=px(10))

        frame = tk.Frame(right, padx=1, pady=1)
        frame.pack(fill=tk.BOTH, expand=True)
        self.editor = tk.Text(frame, wrap=tk.WORD, undo=True, autoseparators=True, font="AppEditor",
                              relief=tk.FLAT, borderwidth=0, padx=px(18), pady=px(14),
                              spacing1=px(2), spacing3=px(8), highlightthickness=0)
        editor_bar = ttk.Scrollbar(frame, command=self.editor.yview)
        self.editor.configure(yscrollcommand=editor_bar.set)
        editor_bar.pack(side=tk.RIGHT, fill=tk.Y)
        self.editor.pack(fill=tk.BOTH, expand=True)
        self.editor.bind("<<Modified>>", self._on_edit)
        self.editor.bind("<FocusIn>", lambda e: frame.configure(background=self.theme.c["accent"]))
        self.editor.bind("<FocusOut>", lambda e: frame.configure(background=self.theme.c["border"]))
        self.theme.on_change(lambda c: (
            frame.configure(background=c["border"]),
            self.editor.configure(background=c["field"], foreground=c["text"], insertbackground=c["text"],
                                  selectbackground=c["select"], selectforeground=c["text"],
                                  inactiveselectbackground=c["select"])))
        panes.add(right, weight=5)
        return tab

    def _build_history_tab(self, parent: tk.Misc) -> ttk.Frame:
        px = self.px
        tab = ttk.Frame(parent, padding=px(14))
        bar = ttk.Frame(tab)
        bar.pack(fill=tk.X, pady=(0, px(12)))
        for label, command in (("▶  Play", self.play_history), ("Open", self.open_history),
                               ("Subtitles", self.open_history_srt), ("Make subtitles", self.make_history_srt),
                               ("Folder", self.reveal_history), ("Delete", self.delete_history)):
            ttk.Button(bar, text=label, command=command, style="Tool.TButton").pack(side=tk.LEFT, padx=(0, px(8)))
        ttk.Button(bar, text="Free up space…", command=self.free_up_space, style="Tool.TButton").pack(side=tk.RIGHT)

        columns = {"name": ("Name", 200), "created": ("Created", 140), "duration": ("Length", 72),
                   "voice": ("Voice", 80), "srt": ("Subtitles", 84), "size": ("Size", 76), "status": ("Status", 92),
                   "preview": ("Text", 260)}
        body = ttk.Frame(tab)
        body.pack(fill=tk.BOTH, expand=True)
        self.tree = ttk.Treeview(body, columns=list(columns), show="headings", selectmode="extended")
        for key, (title, width) in columns.items():
            self.tree.heading(key, text=title, anchor=tk.W)
            self.tree.column(key, width=px(width), minwidth=px(60), stretch=key in ("name", "preview"))
        bar = ttk.Scrollbar(body, command=self.tree.yview)
        self.tree.configure(yscrollcommand=bar.set)
        bar.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.tree.bind("<Double-1>", lambda e: self.play_history())
        self.tree.bind("<Return>", lambda e: self.play_history())
        self.tree.bind("<Delete>", lambda e: self.delete_history())
        self.tree.bind("<Button-3>", self._history_menu)
        self.history_menu = tk.Menu(self.root, tearoff=False)
        for label, command in (("▶  Play", self.play_history), ("Open audio", self.open_history),
                               ("Open subtitles", self.open_history_srt), ("Make subtitles", self.make_history_srt),
                               ("Show in folder", self.reveal_history), (None, None), ("Delete", self.delete_history)):
            if label:
                self.history_menu.add_command(label=label, command=command)
            else:
                self.history_menu.add_separator()
        self.theme.on_change(lambda c: self.history_menu.configure(
            background=c["surface"], foreground=c["text"], activebackground=c["accent"],
            activeforeground=c["accent_text"], font="AppBody", borderwidth=0))
        return tab

    def _build_sidebar(self, parent: tk.Misc) -> ttk.Frame:
        """Settings for this run, the Generate button, then progress and the result.

        Kept compact: on a 1280x800 (200%) laptop screen everything must fit without scrolling.
        """
        px = self.px
        side = ttk.Frame(parent)
        wrap = px(290)

        card = self._card(side, "Voice")
        card.pack(fill=tk.X)
        box = ttk.Frame(card, style="Plain.Card.TFrame")
        box.pack(fill=tk.X)
        box.columnconfigure(0, weight=1)
        self.voice_var = tk.StringVar(value="Loading voices…")
        self.voice_box = ttk.Combobox(box, textvariable=self.voice_var, state="disabled", height=20, width=24)
        self.voice_box.grid(row=0, column=0, sticky=tk.EW, pady=(0, px(10)))
        self.voice_box.bind("<<ComboboxSelected>>", lambda e: self.schedule_save())

        def recolor_dropdown(c: dict) -> None:
            # The drop-down list is a plain tk Listbox that ttk styles don't reach once it exists.
            popdown = self.root.tk.call("ttk::combobox::PopdownWindow", self.voice_box)
            self.root.tk.call(f"{popdown}.f.l", "configure", "-background", c["field"], "-foreground", c["text"],
                              "-selectbackground", c["accent"], "-selectforeground", c["accent_text"])

        self.theme.on_change(recolor_dropdown)
        self.preview_button = ttk.Button(box, text="▶", width=3, command=self.preview_voice,
                                         state=tk.DISABLED, style="Tool.TButton")
        self.preview_button.grid(row=0, column=1, sticky=tk.NS, padx=(px(8), 0), pady=(0, px(10)))

        self.speed_var = tk.DoubleVar(value=1.0)
        self.pause_var = tk.DoubleVar(value=0.5)
        self.value_labels: dict[str, ttk.Label] = {}
        for row, (label, var, lo, hi, step, fmt) in enumerate((
                ("Speed", self.speed_var, 0.5, 2.0, 0.05, "{:.2f}×"),
                ("Pause between blocks", self.pause_var, 0.0, 3.0, 0.1, "{:.1f} s"))):
            r = 1 + row * 2
            ttk.Label(box, text=label, style="Card.TLabel").grid(row=r, column=0, sticky=tk.W)
            value = ttk.Label(box, text=fmt.format(var.get()), style="Card.Muted.TLabel")
            value.grid(row=r, column=1, sticky=tk.E)
            self.value_labels[label] = value

            # A classic tk slider: clam's ttk slider can't be drawn without an outline around its track.
            slider = tk.Scale(box, from_=lo, to=hi, resolution=step, variable=var, orient=tk.HORIZONTAL,
                              showvalue=False, borderwidth=0, highlightthickness=0, sliderrelief=tk.FLAT,
                              width=px(8), sliderlength=px(16), command=lambda _v: self.schedule_save())
            slider.grid(row=r + 1, column=0, columnspan=2, sticky=tk.EW, pady=(px(6), px(12)))
            self.theme.on_change(lambda c, slider=slider: slider.configure(
                background=c["accent"], activebackground=c["accent_hover"], troughcolor=c["surface2"]))
            var.trace_add("write", lambda *_, var=var, value=value, fmt=fmt: value.configure(
                text=fmt.format(var.get())))

        ttk.Label(box, text="File name (optional)", style="Card.TLabel").grid(row=5, column=0, sticky=tk.W)
        self.name_var = tk.StringVar()
        ttk.Entry(box, textvariable=self.name_var).grid(row=6, column=0, columnspan=2, sticky=tk.EW, pady=(px(4), 0))
        self.mp3_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(box, text="Also save an MP3 (much smaller)", variable=self.mp3_var,
                        style="Card.TCheckbutton", command=self.schedule_save).grid(
            row=7, column=0, columnspan=2, sticky=tk.W, pady=(px(8), 0))
        self.polish_var = tk.BooleanVar(value=True)
        self.polish_var.trace_add("write", lambda *_: self._show_speed())
        self.speed_var.trace_add("write", lambda *_: self.root.after_idle(self._show_speed))
        ttk.Checkbutton(box, text="Polish the voice (recap style)", variable=self.polish_var,
                        style="Card.TCheckbutton", command=self.schedule_save).grid(
            row=8, column=0, columnspan=2, sticky=tk.W)
        self.srt_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(box, text="Make subtitles (SRT) from the final audio", variable=self.srt_var,
                        style="Card.TCheckbutton", command=self.schedule_save).grid(
            row=9, column=0, columnspan=2, sticky=tk.W)

        actions = ttk.Frame(side)
        actions.pack(fill=tk.X, pady=(px(12), 0))
        self.generate_button = ttk.Button(actions, text="Generate speech", style="Big.Accent.TButton",
                                          command=self.generate)
        self.generate_button.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.stop_button = ttk.Button(actions, text="Stop", style="Big.TButton", command=self.stop_job)

        card = self._card(side, "Progress")
        card.pack(fill=tk.X, pady=(px(12), 0))
        # Speech › Polish › MP3 › Subtitles, each marked done (✓), running (●) or waiting.
        self.steps_row = ttk.Frame(card, style="Plain.Card.TFrame")
        self.steps_row.pack(anchor=tk.W, pady=(0, px(6)))
        self._steps_shown: tuple = ()
        self.status_label = ttk.Label(card, text="Nothing generated yet", wraplength=wrap, style="Card.Muted.TLabel")
        self.status_label.pack(anchor=tk.W)
        self.progress = ttk.Progressbar(card, maximum=1000)
        self.progress.pack(fill=tk.X, pady=px(8))
        grid = ttk.Frame(card, style="Plain.Card.TFrame")
        grid.pack(fill=tk.X)
        grid.columnconfigure((0, 1, 2, 3), weight=1)
        self.stats: dict[str, ttk.Label] = {}
        for i, (key, label) in enumerate((("audio", "Audio"), ("elapsed", "Elapsed"),
                                          ("eta", "Left"), ("speed", "Speed"))):
            cell = ttk.Frame(grid, style="Plain.Card.TFrame")
            cell.grid(row=0, column=i, sticky=tk.W)
            ttk.Label(cell, text=label, style="Card.Small.TLabel").pack(anchor=tk.W)
            self.stats[key] = ttk.Label(cell, text="–", style="Card.Stat.TLabel")
            self.stats[key].pack(anchor=tk.W)
        self.now_label = ttk.Label(card, style="Card.Small.TLabel", wraplength=wrap, justify=tk.LEFT)

        # Shown inside the progress card once audio is ready.
        self.result_box = ttk.Frame(card, style="Plain.Card.TFrame")
        ttk.Separator(self.result_box).pack(fill=tk.X, pady=(0, px(10)))
        self.result_name = ttk.Label(self.result_box, wraplength=wrap, style="Card.Strong.TLabel")
        self.result_name.pack(anchor=tk.W)
        self.result_meta = ttk.Label(self.result_box, style="Card.Muted.TLabel")
        self.result_meta.pack(anchor=tk.W)
        self.result_note = ttk.Label(self.result_box, style="Card.Warn.TLabel", wraplength=wrap)
        buttons = ttk.Frame(self.result_box, style="Plain.Card.TFrame")
        buttons.pack(fill=tk.X, pady=(px(8), 0))
        ttk.Button(buttons, text="▶  Play", style="Accent.TButton", command=self.play_result).pack(side=tk.LEFT)
        self.result_srt_button = ttk.Button(buttons, text="Subtitles", command=self.open_result_srt,
                                            style="Tool.TButton")
        self.result_srt_button.pack(side=tk.LEFT, padx=px(6))
        ttk.Button(buttons, text="Show in folder", command=lambda: self.open_result(reveal=True),
                   style="Tool.TButton").pack(side=tk.LEFT)
        return side

    # ------------------------------------------------------------ backend

    def _load_backend(self) -> None:
        """Import the engine off the UI thread; torch and Kokoro take a few seconds."""
        try:
            from tts import app as backend
            backend.set_output_dir(self.output_dir)
            backend.start_background(self.settings["voice"] or "", self.settings["device"])
        except Exception:
            error = traceback.format_exc()
            print(error, file=sys.stderr)
            self.calls.put(lambda: self._backend_failed(error))
        else:
            self.calls.put(lambda: self._backend_loaded(backend))

    def _backend_loaded(self, backend) -> None:
        self.backend = backend
        self.voice_ids = [v["id"] for v in backend.VOICES]
        self.voice_names = {v["id"]: v["name"] for v in backend.VOICES}
        labels = [f"{v['name']}  ·  {v['accent']} {v['gender'].lower()}" for v in backend.VOICES]
        self.voice_box.configure(values=labels, state="readonly")
        saved = self.settings["voice"]
        voice = saved if saved in self.voice_ids else backend.DEFAULT_VOICE
        self.voice_box.current(self.voice_ids.index(voice))
        self.preview_button.configure(state=tk.NORMAL)
        self.refresh_history()

    def _backend_failed(self, error: str) -> None:
        self.engine_label.configure(text="●  Engine failed to load", style="Err.TLabel")
        messagebox.showerror(APP_NAME, f"The speech engine could not be loaded.\n\n{error[-1500:]}",
                             parent=self.root)

    def _tick(self) -> None:
        try:
            while True:
                try:
                    self.calls.get_nowait()()
                except queue.Empty:
                    break
            self._update_job()  # first, so the header below shows the same stage as the progress card
            self._update_engine()
            self._update_playback()
        finally:
            self._tick_after = self.root.after(POLL_MS, self._tick)

    def _set_engine_label(self, text: str, style: str) -> None:
        if text != self._engine_text:
            self._engine_text = text
            self.engine_label.configure(text=text, style=style)

    def _update_engine(self) -> None:
        if self.backend is None:
            self._set_engine_label("●  Starting the speech engine…", "Warn.TLabel")
            return
        engine = self.backend.engine
        where = engine.device_name
        info = self._last_info if self.job_active() else None
        if engine.error:
            self._set_engine_label("●  Model failed to load", "Err.TLabel")
            if not self._error_shown:
                self._error_shown = True
                messagebox.showerror(APP_NAME, f"The voice model could not be loaded:\n\n{engine.error}",
                                     parent=self.root)
        elif info and info["status"] == "polishing":
            self._set_engine_label("●  Polishing the voice (ffmpeg)", "Accent.TLabel")
        elif info and info["status"] == "subtitles":
            self._set_engine_label(f"●  Making subtitles on {where.split(' · ')[0]}", "Accent.TLabel")
        elif info and info["status"] == "running" and engine.ready:
            speed = f"  ·  {info['speed']:.0f}× real time" if info["speed"] else ""
            self._set_engine_label(f"●  Generating on {where}{speed}", "Accent.TLabel")
        elif engine.ready:
            self._set_engine_label(f"●  Ready  ·  {where}", "Ok.TLabel")
        elif engine.phase == "warming":
            seconds = int(time.time() - engine.phase_since)
            self._set_engine_label(f"●  Warming up {where} (first run only)…  {seconds} s", "Warn.TLabel")
        else:
            self._set_engine_label(f"●  Loading the voice model  ·  {where}…", "Warn.TLabel")

    def voice_id(self) -> str:
        index = self.voice_box.current()
        return self.voice_ids[index] if index >= 0 else self.backend.DEFAULT_VOICE

    # ------------------------------------------------------------ blocks

    def _preview(self, text: str) -> str:
        return " ".join(text.split())[:120] or "(empty)"

    def _commit_editor(self) -> None:
        """Copy the editor's text into the current block."""
        if self._edit_after:
            self.root.after_cancel(self._edit_after)
            self._edit_after = None
        text = self.editor.get("1.0", "end-1c")
        if text == self.texts[self.current]:
            return
        self.texts[self.current] = text
        self.counts[self.current] = len(text.split())
        self._refresh_row(self.current)
        self._update_counts()
        self.schedule_save()

    def _on_edit(self, _event: tk.Event) -> None:
        if not self.editor.edit_modified():
            return
        self.editor.edit_modified(False)
        # Counting words on every key press is wasted work; wait for a pause in typing.
        if self._edit_after:
            self.root.after_cancel(self._edit_after)
        self._edit_after = self.root.after(EDIT_DELAY_MS, self._commit_editor)

    def _load_editor(self) -> None:
        self.editor.configure(state=tk.NORMAL)
        self.editor.delete("1.0", tk.END)
        self.editor.insert("1.0", self.texts[self.current])
        self.editor.edit_reset()
        self.editor.edit_modified(False)
        self.editor.mark_set(tk.INSERT, "1.0")
        self.editor.see("1.0")
        if self.job_active():
            self.editor.configure(state=tk.DISABLED)
        self._update_counts()

    def _refresh_row(self, i: int) -> None:
        status = self.row_status.get(i, "")
        tag = ("running" if status.startswith("●") else "done" if status.startswith("✓")
               else "error" if status in ("Failed", "Stopped") else "")
        self.block_list.item(str(i), values=(i + 1, status, self._preview(self.texts[i])),
                             tags=(tag,))

    def _rebuild_list(self) -> None:
        """Redraw the block list and load the current block. The editor's old text is discarded."""
        if self._edit_after:
            self.root.after_cancel(self._edit_after)
            self._edit_after = None
        self.block_list.delete(*self.block_list.get_children())
        for i in range(len(self.texts)):
            self.block_list.insert("", tk.END, iid=str(i))
            self._refresh_row(i)
        self.select(min(self.current, len(self.texts) - 1), force=True, commit=False)

    def select(self, i: int, force: bool = False, commit: bool = True) -> None:
        if not force and i == self.current:
            return
        if commit:
            self._commit_editor()
        self.current = i
        self.block_list.selection_set(str(i))
        self.block_list.focus(str(i))
        self.block_list.see(str(i))
        self._load_editor()

    def _on_select(self, _event: tk.Event) -> None:
        sel = self.block_list.selection()
        if sel and int(sel[0]) != self.current:
            self.select(int(sel[0]))

    def _update_counts(self) -> None:
        i = self.current
        self.block_title.configure(text=f"Block {i + 1} of {len(self.texts)}")
        self.block_words.configure(text=plural(self.counts[i], "word"))
        words = sum(self.counts)
        text = f"{plural(len(self.texts), 'block')}  ·  {plural(words, 'word')}"
        if words:
            minutes = words / WORDS_PER_MINUTE / max(self.speed_var.get(), 0.5)
            text += f"  ·  about {fmt_time(minutes * 60)} of audio"
        self.totals_label.configure(text=text)

    def set_blocks(self, texts: list[str], current: int = 0) -> None:
        self.texts = list(texts) or [""]
        self.counts = [len(t.split()) for t in self.texts]
        self.row_status = {}
        self.current = max(0, min(current, len(self.texts) - 1))
        self._rebuild_list()

    def add_block(self) -> None:
        if self.job_active():
            return
        self._commit_editor()
        at = self.current + 1
        self.texts.insert(at, "")
        self.counts.insert(at, 0)
        self.current = at
        self._rebuild_list()
        self.tabs.select(0)
        self.editor.focus_set()
        self.schedule_save()

    def remove_block(self) -> None:
        if self.job_active():
            return
        self._commit_editor()
        i = self.current
        if self.counts[i] > 20 and not messagebox.askyesno(
                APP_NAME, f"Remove block {i + 1} and its text?", parent=self.root):
            return
        if len(self.texts) == 1:
            self.set_blocks([""])
        else:
            del self.texts[i], self.counts[i]
            self.current = min(i, len(self.texts) - 1)
            self._rebuild_list()
        self.schedule_save()

    def move_block(self, step: int) -> None:
        if self.job_active():
            return
        self._commit_editor()
        i, j = self.current, self.current + step
        if not 0 <= j < len(self.texts):
            return
        self.texts[i], self.texts[j] = self.texts[j], self.texts[i]
        self.counts[i], self.counts[j] = self.counts[j], self.counts[i]
        self.current = j
        self._refresh_row(i)
        self._refresh_row(j)
        self.block_list.selection_set(str(j))
        self.block_list.see(str(j))
        self._update_counts()
        self.schedule_save()

    def _ask_split(self, text: str, title: str, append_option: bool) -> tuple[list[str], bool] | None:
        if self.backend is None:
            messagebox.showinfo(APP_NAME, "The app is still starting. Try again in a moment.", parent=self.root)
            return None
        dialog = SplitDialog(self, text, title, append_option)
        dialog.show()
        return dialog.result

    def import_text(self) -> None:
        if self.job_active():
            return
        path = filedialog.askopenfilename(parent=self.root, title="Import text file",
                                          filetypes=[("Text files", "*.txt"), ("All files", "*.*")])
        if not path:
            return
        text = read_text_file(path)
        if not text.strip():
            messagebox.showinfo(APP_NAME, "That file has no text in it.", parent=self.root)
            return
        self._commit_editor()
        has_text = any(t.strip() for t in self.texts)
        answer = self._ask_split(text, f"Import “{Path(path).name}”", has_text)
        if not answer:
            return
        blocks, append = answer
        if append:
            self.set_blocks([t for t in self.texts if t.strip()] + blocks, len(self.texts))
        else:
            self.set_blocks(blocks)
        self.name_var.set(Path(path).stem)  # the recording is named after the imported file
        self.tabs.select(0)
        self.schedule_save()

    def resplit(self) -> None:
        """Re-cut all current text into blocks, e.g. after pasting a long text into one block."""
        if self.job_active():
            return
        self._commit_editor()
        text = "\n\n".join(t.strip() for t in self.texts if t.strip())
        if not text:
            messagebox.showinfo(APP_NAME, "There is no text to split yet.", parent=self.root)
            return
        answer = self._ask_split(text, "Split all text into blocks", False)
        if answer:
            self.set_blocks(answer[0])
            self.schedule_save()

    def clear_all(self) -> None:
        if self.job_active():
            return
        self._commit_editor()
        if any(t.strip() for t in self.texts) and not messagebox.askyesno(
                APP_NAME, "Remove all blocks and their text?", parent=self.root):
            return
        self.set_blocks([""])
        self.schedule_save()

    # ------------------------------------------------------------ generating

    def job_active(self) -> bool:
        job = self.backend.jobs.get(self.job_id) if self.backend and self.job_id else None
        return bool(job) and job["status"] in self.backend.ACTIVE

    def _set_running(self, running: bool) -> None:
        state = tk.DISABLED if running else tk.NORMAL
        for b in self.structure_buttons:
            b.configure(state=state)
        self.editor.configure(state=state)
        self.generate_button.configure(state=state, text="Generating…" if running else "Generate speech")
        if running:
            self.stop_button.configure(state=tk.NORMAL)
            self.stop_button.pack(side=tk.LEFT, padx=(self.px(8), 0))
        else:
            self.stop_button.pack_forget()

    def generate(self) -> None:
        if self.backend is None:
            messagebox.showinfo(APP_NAME, "The speech engine is still starting. Try again in a moment.",
                                parent=self.root)
            return
        if self.job_active():
            return
        self._commit_editor()
        try:
            job = self.backend.create_job(self.texts, self.voice_id(), self.speed_var.get(),
                                          self.pause_var.get(), self.mp3_var.get(), self.name_var.get(),
                                          keep_parts=self.settings["keep_parts"],
                                          subtitles=self._subtitle_options() if self.srt_var.get() else None,
                                          polish=self._polish_options() if self.polish_var.get() else None,
                                          keep_wav=self.settings["keep_wav"])
        except self.backend.JobError as e:
            messagebox.showwarning(APP_NAME, str(e), parent=self.root)
            return
        self.job_id = job["id"]
        # The job skips empty blocks, so remember which list row each job block belongs to.
        self.job_rows = [i for i, t in enumerate(self.texts) if self.backend.split_text(t)]
        self.row_status = {i: "Waiting" for i in self.job_rows}
        for i in range(len(self.texts)):
            self._refresh_row(i)
        self.result_box.pack_forget()
        self._set_running(True)
        self.save_settings()

    def _show_speed(self) -> None:
        """Speed reads e.g. "1.00× · 1.10× after polish": voice polish speeds the voice up again."""
        speed = self.speed_var.get()
        text = f"{speed:.2f}×"
        if self.polish_var.get():
            text += f"  ·  {speed * self.settings['polish_speed']:.2f}× after polish"
        self.value_labels["Speed"].configure(text=text)

    def _polish_options(self) -> dict:
        s = self.settings
        options = {key: s[f"polish_{key}"] for key in ("speed", "pause", "denoise", "sharp", "chest")}
        return dict(options, keep_original=s["polish_keep_original"])

    def _subtitle_options(self) -> dict:
        s = self.settings
        return {"model": s["sub_model"], "keep_raw": s["sub_keep_raw"]}

    def stop_job(self) -> None:
        if self.job_active():
            self.backend.jobs[self.job_id]["cancel"] = True
            self.stop_button.configure(state=tk.DISABLED)
            self.status_label.configure(text="Stopping after the current chunk…")

    STAGES = (("running", "Speech"), ("polishing", "Polish"), ("encoding", "MP3"), ("subtitles", "Subtitles"))

    def _render_steps(self, job: dict, status: str) -> None:
        if job.get("kind") == "subtitles":
            wanted = {"subtitles"}
        else:
            wanted = {"running"} | {k for k, on in (("polishing", job["polish"] is not None),
                                                    ("encoding", job["mp3"]),
                                                    ("subtitles", job["subtitles"] is not None)) if on}
        stages = [(key, name) for key, name in self.STAGES if key in wanted]
        keys = [key for key, _ in stages]
        current = keys.index(status) if status in keys else (len(keys) if status == "done" else -1)
        shown = tuple((name, (i > current) - (i < current)) for i, (_, name) in enumerate(stages))
        if status not in ("queued", "done") and current < 0:
            shown = tuple((name, 1) for _, name in stages)
        if shown == self._steps_shown:
            return
        self._steps_shown = shown
        for w in self.steps_row.winfo_children():
            w.destroy()
        for i, (name, state) in enumerate(shown):
            if i:
                ttk.Label(self.steps_row, text="›", style="Card.Small.TLabel").pack(side=tk.LEFT, padx=self.px(5))
            text, style = {-1: (f"✓ {name}", "Card.Ok.TLabel"), 0: (f"● {name}", "Card.Accent.TLabel"),
                           1: (name, "Card.Small.TLabel")}[state]
            ttk.Label(self.steps_row, text=text, style=style).pack(side=tk.LEFT)

    def _update_job(self) -> None:
        if self.backend is None or self.job_id is None:
            return
        job = self.backend.jobs.get(self.job_id)
        if job is None:
            return
        info = self.backend.public_job(job)
        status = info["status"]
        self._last_info = info
        self._render_steps(job, status)
        if job["cancel"] and status in self.backend.ACTIVE:
            text = "Stopping after the current chunk…"
        elif status == "queued" and not self.backend.engine.ready:
            text = "Waiting for the speech engine to warm up…"
        elif status == "running":
            # Number blocks as the list does (the job itself skips empty blocks).
            running = [row for row, b in zip(self.job_rows, info["blocks"]) if b["status"] == "running"]
            chunk = min(info["done_chunks"] + 1, info["total_chunks"])
            text = (f"Reading block {(running[0] if running else self.job_rows[0]) + 1} of {len(self.texts)}  ·  "
                    f"chunk {chunk} of {info['total_chunks']}")
        elif status == "polishing":
            text = f"Polishing the voice…  {int((info['polish_progress'] or 0) * 100)}%"
        elif status == "subtitles":
            if info["sub_phase"] == "loading":
                text = "Loading Whisper for subtitles (the first time downloads it)…"
            else:
                text = f"Making subtitles from the audio…  {int((info['sub_progress'] or 0) * 100)}%"
        elif status == "error":
            text = f"Error: {info['error']}"
        else:
            text = STATUS_TEXT[status]
        self.status_label.configure(text=text)
        fraction = {"subtitles": info["sub_progress"], "polishing": info["polish_progress"]}.get(
            status, info["progress"]) or 0
        self.progress.configure(value=fraction * 1000)
        self.stats["speed"].configure(text=f"{info['speed']:.0f}×" if info["speed"] else "–")
        self.stats["audio"].configure(text=fmt_time(info["audio_seconds"]))
        self.stats["elapsed"].configure(text=fmt_time(info["elapsed"]))
        self.stats["eta"].configure(text=fmt_time(info["eta"]) if status == "running" and info["eta"] else "–")
        reading = info["current_text"]
        if reading:
            short = reading if len(reading) <= 140 else reading[:140].rsplit(" ", 1)[0] + "…"
            self.now_label.configure(text=f"Now reading:  “{short}”")
            if not self.now_label.winfo_ismapped():
                self.now_label.pack(anchor=tk.W, fill=tk.X, pady=(self.px(10), 0))  # result is hidden meanwhile
        elif self.now_label.winfo_ismapped():
            self.now_label.pack_forget()
        # Progress in the window title, so it shows on the taskbar too.
        active = status in self.backend.ACTIVE
        stage = {"subtitles": "Subtitles ", "polishing": "Polishing "}.get(status, "")
        self.root.title(f"{stage}{int(fraction * 100)}%  ·  {APP_NAME}" if active else APP_NAME)

        for row, b in zip(self.job_rows, info["blocks"]):
            label = {"pending": "Waiting", "done": "✓ Done", "error": "Failed", "cancelled": "Stopped",
                     "running": f"● {b['done_chunks']}/{b['total_chunks']}"}.get(b["status"], "")
            if self.row_status.get(row) != label:
                self.row_status[row] = label
                self._refresh_row(row)
                if b["status"] == "running":
                    self.block_list.see(str(row))

        if status in self.backend.ACTIVE:
            return
        # Finished, stopped or failed.
        self.job_id = None
        self._set_running(False)
        self.refresh_history()
        if self.closing:
            self._quit()
            return
        if info["files"]:
            out = self.backend.OUTPUT_DIR
            self.result_files = {kind: out / rel for kind, rel in info["files"].items()}
            self.result_duration = info["audio_seconds"]
            self.result_name.configure(text=job["name"])
            kinds = " + ".join(k.upper() for k in ("wav", "mp3", "srt") if k in info["files"])
            self.result_meta.configure(text=f"{fmt_time(info['audio_seconds'])}  ·  {kinds}  ·  "
                                            f"done in {fmt_time(info['elapsed'])}")
            self.result_srt_button.configure(state=tk.NORMAL if "srt" in info["files"] else tk.DISABLED)
            problems = [e for e in (info["polish_error"], info["sub_error"]) if e]
            if problems:
                self.result_note.configure(text="\n".join(problems))
                self.result_note.pack(anchor=tk.W, pady=(self.px(4), 0), after=self.result_meta)
            else:
                self.result_note.pack_forget()
            self.result_box.pack(fill=tk.X, pady=(self.px(10), 0))
            self.root.after(100, lambda: self.side.canvas.yview_moveto(1.0))  # scroll the result into view
            if self.settings["sound_when_done"] and winsound is not None:
                winsound.MessageBeep(winsound.MB_OK)
            flash_taskbar(self.root)
            if self.settings["open_folder_when_done"]:
                self.open_result(reveal=True)
        if status == "error":
            messagebox.showerror(APP_NAME, f"Generation failed:\n\n{info['error']}", parent=self.root)

    # ------------------------------------------------------------ playback and files

    def _update_playback(self) -> None:
        if self.player.playing:
            if not self.stop_play_button.winfo_ismapped():
                self.playing_label.configure(text=f"♪  Playing: {self.player.name}")
                self.stop_play_button.pack(side=tk.LEFT, padx=self.px(10), after=self.playing_label)
        elif self.stop_play_button.winfo_ismapped():
            self.playing_label.configure(text="")
            self.stop_play_button.pack_forget()

    def play(self, path: Path, name: str, duration: float) -> None:
        if not path.exists():
            messagebox.showwarning(APP_NAME, f"The file is missing:\n{path}", parent=self.root)
            return
        self.player.play(path, name, duration)

    def play_result(self) -> None:
        path = self.result_files.get("wav") or self.result_files.get("mp3")
        if path:
            self.play(path, path.stem, self.result_duration)

    def open_result_srt(self) -> None:
        path = self.result_files.get("srt")
        if path and path.exists():
            os.startfile(path)
        else:
            messagebox.showinfo(APP_NAME, "This recording has no subtitles.", parent=self.root)

    def open_result(self, reveal: bool = False) -> None:
        path = self.result_files.get("mp3") or self.result_files.get("wav")
        if path:
            show_in_folder(path) if reveal else os.startfile(path)

    def preview_voice(self) -> None:
        voice = self.voice_id()
        self.preview_button.configure(state=tk.DISABLED, text="…")

        def work() -> None:
            try:
                path = self.backend.preview_file(voice)
            except Exception as e:
                message = f"Preview failed: {e}"
                self.calls.put(lambda: messagebox.showerror(APP_NAME, message, parent=self.root))
            else:
                name = f"{self.voice_names[voice]} (preview)"
                self.calls.put(lambda: self.play(path, name, 6))
            self.calls.put(lambda: self.preview_button.configure(state=tk.NORMAL, text="▶"))

        threading.Thread(target=work, daemon=True).start()

    def open_output_folder(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        os.startfile(self.output_dir)

    # ------------------------------------------------------------ history

    def refresh_history(self) -> None:
        if self.backend is None:
            return
        self.tree.delete(*self.tree.get_children())
        self.history = {}
        for item in self.backend.list_history():
            self.history[item["id"]] = item
            created = item.get("created", "").replace("T", "  ")[:17]
            preview = " ".join(item.get("preview", "").split())
            self.tree.insert("", tk.END, iid=item["id"], values=(
                item.get("name", ""), created, fmt_time(item.get("duration")),
                self.voice_names.get(item.get("voice"), ""), "✓ SRT" if item.get("files", {}).get("srt") else "",
                fmt_size(item.get("size", 0)), self._history_status(item), preview))
        total = sum(item.get("size", 0) for item in self.history.values())
        self.tabs.tab(1, text=f"History ({len(self.history)} · {fmt_size(total)})")

    def _history_status(self, item: dict) -> str:
        """The job status, or a warning when its audio files are no longer in the folder."""
        files = item.get("files", {})
        audio = [files[k] for k in ("wav", "mp3") if files.get(k)]
        if audio and not any((self.backend.OUTPUT_DIR / rel).exists() for rel in audio):
            return "audio missing"
        return {"cancelled": "partial"}.get(item.get("status", ""), item.get("status", ""))

    def _selected(self) -> list[dict]:
        return [self.history[i] for i in self.tree.selection() if i in self.history]

    def _history_file(self, item: dict, prefer: str = "wav") -> Path | None:
        files = item.get("files", {})
        rel = files.get(prefer) or files.get("wav") or files.get("mp3")  # audio only, never the .srt/.txt
        return self.backend.OUTPUT_DIR / rel if rel else None

    def play_history(self) -> None:
        for item in self._selected()[:1]:
            path = self._history_file(item)
            if path:
                self.play(path, item.get("name", path.stem), item.get("duration") or 0)

    def open_history(self) -> None:
        for item in self._selected()[:1]:
            path = self._history_file(item, "mp3")
            if path and path.exists():
                os.startfile(path)

    def open_history_srt(self) -> None:
        for item in self._selected()[:1]:
            rel = item.get("files", {}).get("srt")
            if rel and (self.backend.OUTPUT_DIR / rel).exists():
                os.startfile(self.backend.OUTPUT_DIR / rel)
            else:
                messagebox.showinfo(APP_NAME, "This recording has no subtitles yet. "
                                              "Use “Make subtitles” to create them.", parent=self.root)

    def make_history_srt(self) -> None:
        """Make (or remake) subtitles for the selected recording."""
        items = self._selected()[:1]
        if not items or self.backend is None:
            return
        if self.job_active():
            messagebox.showinfo(APP_NAME, "Wait for the current job to finish first.", parent=self.root)
            return
        item = items[0]
        if item.get("files", {}).get("srt") and not messagebox.askyesno(
                APP_NAME, f"“{item.get('name')}” already has subtitles. Make them again?", parent=self.root):
            return
        try:
            job = self.backend.create_subtitle_job(item["id"], self._subtitle_options())
        except self.backend.JobError as e:
            messagebox.showwarning(APP_NAME, str(e), parent=self.root)
            return
        self.job_id = job["id"]
        self.job_rows = []
        self.result_box.pack_forget()
        self._set_running(True)

    def _history_menu(self, event: tk.Event) -> None:
        row = self.tree.identify_row(event.y)
        if row:
            if row not in self.tree.selection():
                self.tree.selection_set(row)
            self.history_menu.tk_popup(event.x_root, event.y_root)

    def free_up_space(self) -> None:
        if self.backend is None:
            return
        extra = sum(f.stat().st_size for f in self.backend.extra_files())
        if not extra:
            messagebox.showinfo(APP_NAME, "Nothing to clean up: there are no part files or unpolished "
                                          "originals.", parent=self.root)
            return
        if not messagebox.askyesno(
                APP_NAME, f"Delete the per-block part files and unpolished originals ({fmt_size(extra)})?\n\n"
                          "They only repeat audio that is already in each recording's main file. "
                          "The recordings, MP3s, subtitles and texts stay.", parent=self.root):
            return
        self.player.stop()
        freed = self.backend.free_space()
        self.refresh_history()
        messagebox.showinfo(APP_NAME, f"Freed {fmt_size(freed)}.", parent=self.root)

    def reveal_history(self) -> None:
        for item in self._selected()[:1]:
            path = self._history_file(item)
            if path:
                show_in_folder(path)

    def delete_history(self) -> None:
        items = self._selected()
        if not items:
            return
        what = f"“{items[0].get('name')}”" if len(items) == 1 else f"these {len(items)} recordings"
        if not messagebox.askyesno(APP_NAME, f"Delete {what}? The audio files will be removed.",
                                   parent=self.root):
            return
        self.player.stop()
        for item in items:
            try:
                self.backend.delete_job(item["id"])
            except self.backend.JobError as e:
                messagebox.showwarning(APP_NAME, str(e), parent=self.root)
        self.refresh_history()

    # ------------------------------------------------------------ closing

    def close(self) -> None:
        if self.job_active():
            if not messagebox.askyesno(
                    APP_NAME, "Speech is still being generated.\n\n"
                              "Stop and quit? The audio made so far is kept.", parent=self.root):
                return
            self.closing = True
            self.stop_job()
            self.root.after(30000, self._quit)  # don't hang if the current chunk is slow
            return
        self._quit()

    def _quit(self) -> None:
        if getattr(self, "_quit_done", False):
            return
        self._quit_done = True
        self.root.after_cancel(self._tick_after)
        self.save_settings()
        self.player.stop()
        self.root.destroy()


# ---------------------------------------------------------------- start up

def install_shortcut(exe: Path | None = None) -> list[str]:
    """Create desktop and Start menu icons. They open ``exe``, or this code with no console window."""
    if exe:
        target, args, workdir = exe.resolve(), "", exe.resolve().parent
    else:
        target, args, workdir = Path(sys.executable).with_name("pythonw.exe"), "-m tts.gui", PROJECT_ROOT
    env = dict(os.environ, TTS_NAME=APP_NAME, TTS_TARGET=str(target), TTS_ARGS=args,
               TTS_ROOT=str(workdir), TTS_ICON=str(ensure_icon()))
    script = r"""
$shell = New-Object -ComObject WScript.Shell
foreach ($dir in [Environment]::GetFolderPath('Desktop'), [Environment]::GetFolderPath('Programs')) {
    $path = Join-Path $dir "$env:TTS_NAME.lnk"
    $link = $shell.CreateShortcut($path)
    $link.TargetPath = $env:TTS_TARGET
    $link.Arguments = $env:TTS_ARGS
    $link.WorkingDirectory = $env:TTS_ROOT
    $link.IconLocation = "$env:TTS_ICON,0"
    $link.Description = 'Turn text into natural speech'
    $link.Save()
    Write-Output $path
}
"""
    result = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script],
                            env=env, capture_output=True, text=True, check=True)
    return result.stdout.split("\n")


_instance_lock = None  # held for the life of the process


def already_running() -> bool:
    """True if the app is already open; that window is brought to the front instead.

    Only one copy may run: two copies would each load the model onto the GPU and compete for it.
    """
    global _instance_lock
    if sys.platform != "win32":
        return False
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _instance_lock = kernel32.CreateMutexW(None, False, "Kokoro.TTSStudio.SingleInstance")
    if ctypes.get_last_error() != 183:  # ERROR_ALREADY_EXISTS
        return False
    user32 = ctypes.windll.user32
    found = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    def check(hwnd, _):
        title = ctypes.create_unicode_buffer(256)
        user32.GetWindowTextW(hwnd, title, 256)
        # While generating, the title starts with the progress ("32%  ·  Kokoro TTS Studio").
        if user32.IsWindowVisible(hwnd) and title.value.endswith(APP_NAME):
            found.append(hwnd)
            return False
        return True

    user32.EnumWindows(check, None)
    if found:
        user32.ShowWindow(found[0], 9)  # SW_RESTORE, in case it is minimised
        user32.SetForegroundWindow(found[0])
    return True


def main() -> None:
    if "--install-shortcut" in sys.argv:
        rest = sys.argv[sys.argv.index("--install-shortcut") + 1:]
        for line in install_shortcut(Path(rest[0]) if rest else None):
            if line.strip():
                print(f"Created {line.strip()}")
        return

    if already_running():
        return

    # Started from an icon there is no console; keep output (e.g. model downloads) in a log.
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    if sys.stdout is None or sys.stderr is None:
        log = open(LOG_FILE, "a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stdout or log
        sys.stderr = sys.stderr or log
    os.chdir(APP_DIR)

    if sys.platform == "win32":
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)  # sharp text on high-DPI screens
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Kokoro.TTSStudio")
        except (AttributeError, OSError):
            pass

    root = tk.Tk()
    root.withdraw()  # show the window once it is fully built, without flicker
    root.title(APP_NAME)
    try:
        root.iconbitmap(default=str(ensure_icon()))
    except tk.TclError:
        pass

    def report(exc, value, tb) -> None:
        text = "".join(traceback.format_exception(exc, value, tb))
        print(text, file=sys.stderr)
        messagebox.showerror(APP_NAME, f"Something went wrong:\n\n{value}", parent=root)

    root.report_callback_exception = report
    studio = Studio(root)
    root.deiconify()
    set_title_bar(root, studio.theme.name == "dark")
    root.mainloop()


if __name__ == "__main__":
    main()
