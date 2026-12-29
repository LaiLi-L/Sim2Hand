"""Small native desktop window for Micrave. Tk is optional and loaded on demand."""

from collections import deque
import sys
import time


BASE = "#12151a"
EDGE = "#2b3139"
INK = "#f3f6fa"
MUTED = "#a5b1c1"
MINT = "#65e0c0"
LANES = (
    ("CPU", "cpu_percent", "#82b4ff", "#1b2b41"),
    ("GPU", "gpu_percent", MINT, "#16332f"),
    ("VRAM", "vram_percent", "#ffbc79", "#36291f"),
)
SPAN = 60


def _segments(history, key, now, interval):
    """Keep missing readings and sampling gaps out of the plotted lines."""
    points = []
    last = None
    for stamp, reading in history:
        if stamp < now - SPAN:
            continue
        value = reading[key]
        if points and (
            value is None or stamp - last > reading.get("interval", interval) * 2.5
        ):
            yield points
            points = []
        if value is not None:
            points.append((1 - (now - stamp) / SPAN, value / 100))
        last = stamp
    if points:
        yield points


def _dark_caption(root):
    if sys.platform != "win32":
        return
    import ctypes as ct

    try:
        handle = ct.c_void_p(int(root.frame(), 0))
        dark = ct.c_int(1)
        ct.windll.dwmapi.DwmSetWindowAttribute(
            handle, 20, ct.byref(dark), ct.sizeof(dark)
        )
    except (OSError, AttributeError, ValueError):
        pass  # Older desktops retain their native title bar.


class Window:
    def __init__(self, tk, root, sampler, *, interval, scale, pin):
        from tkinter.font import Font

        self.tk, self.root, self.sampler = tk, root, sampler
        self.interval = interval
        self.history = deque(maxlen=1 + SPAN * 4)
        self.lanes = LANES if sampler.count else LANES[:1]
        self.height = 42 + 65 * len(self.lanes)
        self.family = {"win32": "Segoe UI", "darwin": "Helvetica Neue"}.get(
            sys.platform, "DejaVu Sans"
        )
        self.fonts = {
            key: Font(
                root=root,
                family=self.family,
                size=-key[0],
                weight="bold" if key[1] else "normal",
            )
            for key in ((12, True), (13, True), (13, False), (15, True), (20, True))
        }
        self.last_scale = self.bar = 0
        self.layout = None
        root.title("Micrave")
        root.configure(background=BASE)
        self.canvas = tk.Canvas(root, highlightthickness=0, background=BASE)
        self.canvas.pack(expand=True, fill="both")
        self._icon()
        self.zoom(scale)
        root.minsize(302, round(self.height * 0.8))
        self.pinned = False
        self.toggle_pin(pin)
        self.drag = None
        self.buttons = []
        self.menu = tk.Menu(root, tearoff=False)
        root.bind("<Key-p>", lambda e: self.toggle_pin(not self.pinned))
        root.bind("<Key-i>", lambda e: self.options("interval"))
        root.bind("<Key-d>", lambda e: self.options("device"))
        root.bind("<Key-plus>", lambda e: self.zoom(self.scale * 1.1))
        root.bind("<Key-minus>", lambda e: self.zoom(self.scale / 1.1))
        root.bind("<Key-0>", lambda e: self.zoom(1))
        root.bind("<Escape>", lambda e: root.destroy())
        self.canvas.bind("<Configure>", self.draw)
        self.canvas.bind("<ButtonPress-1>", self.press)
        self.canvas.bind("<B1-Motion>", self.move)
        self.canvas.bind("<Motion>", self.hover)
        root.bind("<Map>", lambda e: self.draw() if e.widget == root else None)
        self.timer = None
        root.bind("<Destroy>", self.stop, add="+")
        self.sample(warmup=True)

    def stop(self, event):
        if event.widget == self.root and self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None

    def _icon(self):
        image = self.tk.PhotoImage(master=self.root, width=32, height=32)
        image.put(BASE, to=(0, 0, 32, 32))
        for i, height in enumerate([8, 16, 24, 10, 18]):
            x = 4 + 5 * i
            image.put(MINT, to=(x, 16 - height // 2, x + 3, 16 + height // 2))
        self.root.iconphoto(True, image)

    def zoom(self, scale):
        self.scale = min(2.5, max(0.8, scale))
        self.root.geometry(
            f"{round(380 * self.scale)}x{round(self.height * self.scale)}"
        )

    def toggle_pin(self, pin):
        try:
            self.root.attributes("-topmost", pin)
            self.pinned = pin
        except self.tk.TclError:
            self.pinned = None
        self.draw()

    def sample(self, warmup=False):
        data = self.sampler.read()
        data["interval"] = self.interval
        now = time.monotonic()
        self.history.append((now, data))
        while self.history[0][0] < now - SPAN:
            self.history.popleft()
        self.draw()
        self.timer = self.root.after(
            200 if warmup else round(self.interval * 1000), self.sample
        )

    def select(self, key, value):
        if key == "device":
            self.sampler.select(value)
            self.history.clear()
        else:
            self.interval = value
        self.root.after_cancel(self.timer)
        self.sample()

    def options(self, key):
        menu = self.menu
        menu.delete(0, "end")
        if key == "device":
            if not self.sampler.count:
                return
            entries = [
                (
                    f"GPU {i}"
                    + (
                        f"   {self.sampler.name}"
                        if i == self.sampler.index and self.sampler.name
                        else ""
                    ),
                    i,
                )
                for i in range(self.sampler.count)
            ]
        else:
            entries = [
                (f"{v:g} s", v) for v in sorted({0.25, 0.5, 1, 2, 5, 10, self.interval})
            ]
        for label, value in entries:
            menu.add_command(label=label, command=lambda v=value: self.select(key, v))
        x = next((left for name, left, right in self.buttons if name == key), 0)
        try:
            menu.tk_popup(
                self.canvas.winfo_rootx() + round(x),
                self.canvas.winfo_rooty() + round(self.bar),
            )
        finally:
            menu.grab_release()

    def button(self, event):
        if 0 <= event.y < self.bar:
            return next(
                (key for key, x0, x1 in self.buttons if x0 <= event.x < x1), None
            )

    def hover(self, event):
        cursor = "hand2" if self.button(event) else ""
        if self.canvas["cursor"] != cursor:
            self.canvas.configure(cursor=cursor)

    def press(self, event):
        key = self.button(event)
        self.drag = None
        if key == "pin":
            self.toggle_pin(not self.pinned)
        elif key:
            self.options(key)
        else:
            self.drag = (
                event.x_root - self.root.winfo_x(),
                event.y_root - self.root.winfo_y(),
            )

    def move(self, event):
        if self.drag:
            x, y = event.x_root - self.drag[0], event.y_root - self.drag[1]
            self.root.geometry(f"+{x}+{y}")

    def draw(self, event=None):
        canvas = self.canvas
        if not self.history or not canvas.winfo_ismapped():
            return
        width, height = canvas.winfo_width(), canvas.winfo_height()
        u = self.scale = min(width / 380, height / self.height, 2.5)
        if self.last_scale != u:
            self.last_scale = u
            for (size, bold), font in self.fonts.items():
                font.configure(size=-max(10, round(size * u)))
        self.bar = 42 * u
        now, data = self.history[-1]
        key = (
            width,
            height,
            self.interval,
            self.pinned,
            data["device_index"],
            data["gpu_name"],
        )
        if key != self.layout:
            canvas.delete("all")
            self._layout(width, height, u, data)
            self.layout = key
        canvas.delete("plot")
        for label, key, color, shade in self.lanes:
            title, value_id, left, right, high, low = self.labels[key]
            value = data[key]
            amount = "—" if value is None else f"{value:g}%"
            if key == "vram_percent":
                canvas.itemconfigure(
                    title, text=f"VRAM   {amount}" if value is not None else label
                )
                if value is not None:
                    used = data["vram_used_mib"] / 1024
                    total = data["vram_total_mib"] / 1024
                    digits = 1 if total < 100 else 0
                    amount = f"{used:.{digits}f} / {total:.{digits}f} GiB"
            canvas.itemconfigure(value_id, text=amount)
            self._plot(key, now, left, right, high, low, color, shade)

    def _layout(self, width, height, u, data):
        """Keep text, grids and the menu in place between samples."""
        canvas = self.canvas
        self.labels = {}

        def text(x, y, label, size, color=INK, bold=False, anchor="w"):
            return canvas.create_text(
                x,
                y,
                text=label,
                anchor=anchor,
                fill=color,
                font=self.fonts[size, bold],
            )

        cy = self.bar / 2
        self.buttons = []

        def dropdown(key, x, label, color):
            item = text(x, cy, label, 13, color, key == "device")
            end = canvas.bbox(item)[2] + 9 * u
            canvas.create_line(
                end - 4 * u,
                cy - 2 * u,
                end,
                cy + 2 * u,
                end + 4 * u,
                cy - 2 * u,
                fill=MUTED,
                width=max(1, 1.5 * u),
            )
            self.buttons.append((key, x - 8 * u, end + 12 * u))

        if self.sampler.count:
            model = (
                (data["gpu_name"] or "")
                .removeprefix("NVIDIA ")
                .removeprefix("GeForce ")
                .removesuffix(" Laptop GPU")
            )
            prefix = f"GPU {data['device_index']}"
            font = self.fonts[13, True]
            while model and font.measure(f"{prefix}  ·  {model}") > width - 202 * u:
                model = model.rstrip("…")[:-1] + "…"
                if model == "…":
                    model = ""
            dropdown(
                "device", 16 * u, f"{prefix}  ·  {model}" if model else prefix, INK
            )
        else:
            label = (
                "CPU only"
                if self.sampler.problem == "GPU monitoring disabled"
                else "NVIDIA unavailable"
            )
            text(16 * u, cy, label, 13, MUTED, True)
        dropdown("interval", width - 152 * u, f"{self.interval:.3g} s", MUTED)
        if self.pinned is not None:
            color = MINT if self.pinned else MUTED
            x = width - 73 * u
            canvas.create_polygon(
                *[
                    coord
                    for dx, dy in [
                        (-4, -6),
                        (4, -6),
                        (3, -5),
                        (3, -1),
                        (5, 2),
                        (-5, 2),
                        (-3, -1),
                        (-3, -5),
                    ]
                    for coord in (x + dx * u, cy + dy * u)
                ],
                fill=color if self.pinned else "",
                outline=color,
            )
            canvas.create_line(
                x, cy + 2 * u, x, cy + 7 * u, fill=color, width=max(1, u)
            )
            text(x + 11 * u, cy, "Pinned" if self.pinned else "Pin", 13, color, True)
            self.buttons.append(("pin", x - 9 * u, width))

        row = (height - self.bar) / len(self.lanes)
        for i, (label, key, color, shade) in enumerate(self.lanes):
            top = self.bar + i * row
            mid = top + row / 2
            canvas.create_line(0, top, width, top, fill=EDGE)
            title = text(16 * u, mid - 12 * u, label, 12, color, True)
            number = text(
                16 * u, mid + 9 * u, "", 15 if key == "vram_percent" else 20, INK, True
            )
            left, right = 144 * u, width - 17 * u
            high, low = top + 12 * u, top + row - 12 * u
            for y in (high, mid, low):
                canvas.create_line(left, y, right, y, fill=EDGE, dash=(2, 4))
            self.labels[key] = title, number, left, right, high, low

    def _plot(self, key, now, left, right, high, low, color, shade):
        canvas, u = self.canvas, self.scale
        for segment in _segments(self.history, key, now, self.interval):
            path = [
                coord
                for t, v in segment
                for coord in (left + (right - left) * t, low - (low - high) * v)
            ]
            if len(path) >= 4:
                canvas.create_polygon(
                    path[0], low, *path, path[-2], low, fill=shade, tags="plot"
                )
                canvas.create_line(
                    *path,
                    fill=color,
                    width=max(1, 1.7 * u),
                    joinstyle="round",
                    tags="plot",
                )
            x, y = path[-2:]
            if x == right or len(path) == 2:
                r = 3 * u
                canvas.create_oval(
                    x - r, y - r, x + r, y + r, fill=color, outline="", tags="plot"
                )


def show(sampler, **options):
    try:
        import tkinter as tk
    except ImportError as exc:
        raise RuntimeError("Install Tk for this Python or run micrave --once") from exc
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise RuntimeError(
            "No Tk desktop available. Run micrave --once or --json"
        ) from exc
    Window(tk, root, sampler, **options)
    root.update_idletasks()
    _dark_caption(root)
    root.mainloop()
