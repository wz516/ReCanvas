"""Visual system and layout for the local restoration workspace."""
from restore_i18n import tr
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageDraw, ImageTk

COLORS = {
    "background": "#F2F5F5", "surface": "#FFFFFF", "ink": "#202E35",
    "muted": "#596B73", "border": "#DCE4E5", "accent": "#176B59",
    "accent_hover": "#105645", "tint": "#E6F3EE", "canvas": "#F7F9F9",
}
FONT = "Microsoft YaHei UI"


def slider_keys(widget, variable, low, high):
    step = 0.05 if high <= 1 else 1
    def move(delta):
        variable.set(min(high, max(low, round(float(variable.get())+delta, 2))))
        return "break"
    for key in ("<Right>", "<Up>"):
        widget.bind(key, lambda event: move(step))
    for key in ("<Left>", "<Down>"):
        widget.bind(key, lambda event: move(-step))


class ProgressLine(tk.Canvas):
    """A thin determinate progress indicator using the existing value interface."""
    def __init__(self, parent):
        super().__init__(parent, height=4, highlightthickness=0, bg="#E2EAE7")
        self.value = 0
        self.bind("<Configure>", lambda event: self.redraw())

    def __setitem__(self, key, value):
        if key == "value":
            self.value = min(100, max(0, float(value)))
            self.redraw()
        else:
            super().__setitem__(key, value)

    def redraw(self):
        self.delete("all")
        self.create_rectangle(0, 0, self.winfo_width()*self.value/100, 4,
                              fill=COLORS["accent"], outline="")


def setup_theme(app):
    style = ttk.Style(app.root)
    style.theme_use("clam")
    c = COLORS
    app.theme_images = []

    def rounded(name, fill, hover, selected=None, border=None):
        images = []
        for color, edge in [(fill, border or fill), (hover, border or hover),
                            (selected or fill, c["accent"] if selected else border or fill),
                            ("#EDF1F1", "#E3E8E8"), (fill, c["accent"])]:
            art = Image.new("RGBA", (96, 96))
            draw = ImageDraw.Draw(art)
            draw.rounded_rectangle((2, 2, 93, 93), radius=25, fill=color, outline=edge, width=3)
            photo = ImageTk.PhotoImage(art.resize((24, 24), Image.Resampling.LANCZOS), master=app.root)
            app.theme_images.append(photo)
            images.append(photo)
        style.element_create(name, "image", images[0], ("disabled", images[3]),
                             ("focus", images[4]), ("selected", images[2]),
                             ("active", images[1]), border=8, sticky="nsew")

    rounded("Lens.Primary", c["accent"], c["accent_hover"])
    rounded("Lens.Secondary", "#F0F4F3", "#E3ECE9")
    rounded("Lens.Quiet", c["surface"], "#F1F5F4", border=c["border"])
    rounded("Lens.Segment", "#F0F4F3", "#E8EFEC", c["surface"])
    rounded("Lens.Mode", c["surface"], "#F3F8F5", c["tint"], c["border"])
    for name, element, foreground in [
        ("Primary.TButton", "Lens.Primary", "white"),
        ("TButton", "Lens.Secondary", c["ink"]),
        ("Quiet.TButton", "Lens.Quiet", c["ink"]),
        ("Segment.TRadiobutton", "Lens.Segment", c["muted"]),
        ("Mode.TRadiobutton", "Lens.Mode", c["ink"]),
    ]:
        style.layout(name, [(element, {"sticky": "nsew", "children": [
            ("Button.padding", {"sticky": "nsew", "children": [("Button.label", {"sticky": "nsew"})]})]})])
        style.configure(name, font=(FONT, -14), foreground=foreground, background=c["surface"],
                        padding=(9, 5), anchor="center", borderwidth=0)
        style.map(name, foreground=[("disabled", "#8D9C9F"), ("selected", c["accent"])])
    style.configure("Mode.TRadiobutton", anchor="w", padding=(9, 7), font=(FONT, -15))
    style.configure("Segment.TRadiobutton", padding=(7, 2), font=(FONT, -13))
    style.configure("TFrame", background=c["surface"])
    style.configure("TLabel", background=c["surface"], foreground=c["ink"], font=(FONT, -14))
    style.configure("TCombobox", fieldbackground=c["surface"], background=c["surface"],
                    foreground=c["ink"], bordercolor=c["border"], lightcolor=c["border"],
                    darkcolor=c["border"], arrowcolor=c["muted"], arrowsize=14, padding=8)
    style.map("TCombobox", fieldbackground=[("readonly", c["surface"]), ("disabled", "#F1F4F4")],
              foreground=[("readonly", c["ink"]), ("disabled", "#8D9C9F")],
              selectbackground=[("readonly", c["surface"])], selectforeground=[("readonly", c["ink"])])
    style.configure("Horizontal.TScale", background=c["surface"], troughcolor="#E1EBE7",
                    borderwidth=0, sliderlength=18, sliderrelief="flat")
    thumbs = []
    for fill in [c["accent"], "#9DABA7"]:
        art = Image.new("RGBA", (80, 80))
        draw = ImageDraw.Draw(art)
        draw.ellipse((6, 6, 73, 73), fill=fill)
        draw.ellipse((28, 28, 51, 51), fill="white")
        thumbs.append(ImageTk.PhotoImage(art.resize((20, 20), Image.Resampling.LANCZOS), master=app.root))
    app.theme_images.extend(thumbs)
    track = Image.new("RGBA", (12, 20))
    ImageDraw.Draw(track).rounded_rectangle((0, 8, 11, 11), radius=2, fill="#D9E7E1")
    track_photo = ImageTk.PhotoImage(track, master=app.root)
    app.theme_images.append(track_photo)
    style.element_create("Lens.Horizontal.Scale.trough", "image", track_photo, border=4, sticky="we")
    style.element_create("Lens.Horizontal.Scale.slider", "image", thumbs[0], ("disabled", thumbs[1]))
    style.layout("Horizontal.TScale", [("Lens.Horizontal.Scale.trough", {"sticky": "nswe", "children": [
        ("Lens.Horizontal.Scale.slider", {"side": "left", "sticky": ""})]})])
    style.configure("Horizontal.TProgressbar", troughcolor="#E2EAE7", background=c["accent"],
                    lightcolor=c["accent"], darkcolor=c["accent"], borderwidth=0, thickness=4)
    style.configure("Vertical.TScrollbar", background="#C7D5D0", troughcolor=c["background"],
                    borderwidth=0, arrowsize=9)
    app.root.option_add("*TCombobox*Listbox.font", (FONT, -14))
    app.root.option_add("*TCombobox*Listbox.background", c["surface"])
    app.root.option_add("*TCombobox*Listbox.foreground", c["ink"])
    app.root.option_add("*TCombobox*Listbox.selectBackground", c["tint"])
    app.root.option_add("*TCombobox*Listbox.selectForeground", c["accent"])


def label(parent, text=None, size=14, color=None, bold=False, **kwargs):
    return tk.Label(parent, text=text, font=(FONT, -size, "bold" if bold else "normal"),
                    fg=color or COLORS["ink"], bg=parent.cget("bg"), bd=0, anchor="w", **kwargs)


def build_workspace(app):
    c, root = COLORS, app.root
    setup_theme(app)
    root.configure(bg=c["background"])
    app.preview_info = tk.StringVar()
    app.zoom_info = tk.StringVar(value="—")
    app.stage_info = tk.StringVar(value=tr("准备就绪"))

    def action(parent, text, command, primary=False, quiet=False, fill=True, width=None):
        widget = ttk.Button(parent, text=text, command=command,
                            style="Primary.TButton" if primary else "Quiet.TButton" if quiet else "TButton")
        if width:
            widget.configure(width=width)
        if fill:
            widget.pack(fill="x", pady=(6, 0))
        app.controls.append(widget)
        return widget

    def segment(parent, variable, choices):
        row = tk.Frame(parent, bg="#F0F4F3", padx=3, pady=3)
        row.pack(fill="x", pady=(8, 0))
        for i, (text, value) in enumerate(choices):
            row.columnconfigure(i, weight=1, uniform="segments")
            button = ttk.Radiobutton(row, text=text, variable=variable, value=value, style="Segment.TRadiobutton")
            button.grid(row=0, column=i, sticky="ew", padx=1)
            app.controls.append(button)
        return row

    def card(parent, number, title, subtitle=None):
        edge = tk.Frame(parent, bg=c["border"], padx=1, pady=1)
        edge.pack(fill="x", pady=(0, 12))
        inner = tk.Frame(edge, bg=c["surface"], padx=18, pady=16)
        inner.pack(fill="x")
        head = tk.Frame(inner, bg=c["surface"])
        head.pack(fill="x", pady=(0, 12))
        label(head, number, size=12, color=c["accent"], bold=True).pack(side="left", padx=(0, 9))
        label(head, title, size=16, bold=True).pack(side="left")
        if subtitle:
            label(inner, subtitle, size=12, color=c["muted"], wraplength=260, justify="left").pack(fill="x", pady=(0, 10))
        return inner

    # A quiet header keeps file actions separate from editing parameters.
    header = tk.Frame(root, bg=c["surface"], padx=24, pady=16)
    header.pack(fill="x")
    mark = tk.Canvas(header, width=38, height=38, bg=c["surface"], highlightthickness=0)
    mark.pack(side="left", padx=(0, 12))
    mark.create_oval(3, 3, 31, 31, outline=c["accent"], width=3)
    mark.create_oval(13, 13, 34, 34, outline="#77B69D", width=2)
    brand = tk.Frame(header, bg=c["surface"])
    brand.pack(side="left")
    label(brand, "拾绘 ReCanvas", size=22, bold=True).pack(anchor="w")
    label(brand, "插画与漫画修复工作台", size=12, color=c["muted"]).pack(anchor="w", pady=(1, 0))
    app.language_button = action(header, "", app.switch_language, quiet=True, fill=False)
    app.language_button.pack(side="right", padx=(18, 0))
    app.save_button = action(header, "导出当前页", app.save, quiet=True, fill=False)
    app.save_button.pack(side="right", padx=(8, 0))
    action(header, "＋ 导入图片 / 漫画", app.open_image, primary=True, fill=False).pack(side="right", padx=(8, 0))
    action(header, "打开文件夹", app.open_folder, quiet=True, fill=False).pack(side="right")
    tk.Frame(root, bg=c["border"], height=1).pack(fill="x")

    # Fixed task footer: a long page must never hide stop or progress controls.
    bottom = tk.Frame(root, bg=c["surface"], padx=24, pady=12)
    bottom.pack(side="bottom", fill="x")
    app.stop_button = ttk.Button(bottom, text="完成当前页后停止", command=app.stop_batch, style="Quiet.TButton")
    app.stop_button.pack(side="right", padx=(22, 0))
    app.stage_label = label(bottom, textvariable=app.stage_info, size=12, color=c["accent"], bold=True)
    app.stage_label.pack(anchor="w")
    app.status_label = label(bottom, textvariable=app.status, size=12, color=c["muted"], wraplength=800, justify="left")
    app.status_label.pack(fill="x", pady=(3, 7))
    app.progress = ProgressLine(bottom)
    app.progress.pack(fill="x")
    tk.Frame(root, bg=c["border"], height=1).pack(side="bottom", fill="x")

    body = tk.Frame(root, bg=c["background"])
    body.pack(fill="both", expand=True, padx=22, pady=20)
    body.columnconfigure(1, weight=1)
    body.rowconfigure(0, weight=1)
    rail = tk.Frame(body, bg=c["background"], width=326)
    rail.grid(row=0, column=0, sticky="ns", padx=(0, 20))
    rail.grid_propagate(False)
    rail.rowconfigure(0, weight=1)
    rail.columnconfigure(0, weight=1)
    app.rail_canvas = tk.Canvas(rail, width=314, bg=c["background"], highlightthickness=0)
    app.rail_canvas.grid(row=0, column=0, sticky="nsew")
    scrollbar = ttk.Scrollbar(rail, orient="vertical", command=app.rail_canvas.yview)
    scrollbar.grid(row=0, column=1, sticky="ns", padx=(4, 0))
    app.rail_canvas.configure(yscrollcommand=scrollbar.set)
    sidebar = tk.Frame(app.rail_canvas, bg=c["background"])
    window = app.rail_canvas.create_window((0, 0), window=sidebar, anchor="nw", width=310)
    app.rail_canvas.bind("<Configure>", lambda e: app.rail_canvas.itemconfigure(window, width=e.width))
    sidebar.bind("<Configure>", lambda e: app.rail_canvas.configure(scrollregion=app.rail_canvas.bbox("all")))

    mode = card(sidebar, "01", "选择修复方式")
    for name, detail in [("黑块／色条", "仅修复黑条，不自动增强整图"), ("马赛克", "仅修复马赛克，不自动增强整图")]:
        option = ttk.Radiobutton(mode, text=f"{name}\n{detail}", variable=app.mode, value=name, style="Mode.TRadiobutton")
        option.pack(fill="x", pady=(0, 8))
        app.controls.append(option)
    bar_options = tk.Frame(mode, bg=mode.cget("bg"))
    mosaic_options = tk.Frame(mode, bg=mode.cget("bg"))
    label(mosaic_options, "马赛克还原质量", size=13, bold=True).pack(anchor="w", pady=(8, 0))
    app.combo(mosaic_options, app.quality, ["高清重建", "忠实还原", "原版恢复"])
    label(mosaic_options, "忠实还原保留码块原色。高清重建额外使用动漫超分，细节可能与原图不同。", size=12, color=c["muted"], wraplength=262, justify="left").pack(anchor="w", pady=(6,8))
    label(bar_options, "黑条补全模型", size=13, bold=True).pack(anchor="w", pady=(8, 0))
    app.combo(bar_options, app.inpaint_model, ["LaMa 动漫补全", "原版补全"])
    label(bar_options, "LaMa 使用 512 像素输入，可切换原版对比。", size=12, color=c["muted"], wraplength=262, justify="left").pack(anchor="w", pady=(6, 8))
    strategy = label(mode, "检测策略", size=13, bold=True)
    strategy.pack(anchor="w", pady=(8, 0))
    def show_options(*args):
        bar_options.pack_forget()
        mosaic_options.pack_forget()
        options = bar_options if app.mode.get()=="黑块／色条" else mosaic_options
        options.pack(fill="x", before=strategy)
    app.mode.trace_add("write", show_options)
    show_options()
    app.quality.trace_add("write", lambda *args: app.refresh_actions())
    segment(mode, app.level, [("标准", "标准"), ("严格", "严格")])
    label(mode, "严格模式更谨慎，可能略过部分区域。", size=12, color=c["muted"], wraplength=262).pack(anchor="w", pady=(8, 0))
    label(mode, "检测范围", size=13, bold=True).pack(anchor="w", pady=(14, 0))
    segment(mode, app.detail, [("整图快速", "整图快速"), ("小区域加强", "小区域加强")])
    label(mode, "加强最多局部复检 8 处。规则黑条和方格可能误判；严格模式仅将其标为待检查。", size=12, color=c["muted"], wraplength=262, justify="left").pack(anchor="w", pady=(8, 0))
    app.enhance_options = card(sidebar, "02", "画质与颜色 · 当前页", "修复后可单独调整；也可直接增强普通模糊图片。重复预览不会叠加处理。")
    label(app.enhance_options, "调整范围", size=13, bold=True).pack(anchor="w", pady=(10, 0))
    segment(app.enhance_options, app.adjust_scope, [("整图", "整图"), ("仅修复区域", "仅修复区域")])
    label(app.enhance_options, "输出尺寸", size=13, bold=True).pack(anchor="w", pady=(16, 0))
    segment(app.enhance_options, app.scale, [("原尺寸", "1"), ("2×", "2"), ("4×", "4")])
    value_row = tk.Frame(app.enhance_options, bg=c["surface"])
    value_row.pack(fill="x", pady=(16, 3))
    label(value_row, "清晰度增强", size=13, bold=True).pack(side="left")
    app.strength_info = tk.StringVar(value="35%")
    label(value_row, textvariable=app.strength_info, size=13, color=c["accent"]).pack(side="right")
    slider = ttk.Scale(app.enhance_options, variable=app.strength, from_=0, to=1)
    slider_keys(slider, app.strength, 0, 1)
    slider.pack(fill="x", pady=(4, 8))
    app.controls.append(slider)
    for title, variable, low, high in [("亮度", app.brightness, 0.5, 1.5), ("对比度", app.contrast, 0.5, 1.5), ("饱和度", app.saturation, 0, 2), ("冷暖 · 左冷右暖", app.warmth, -1, 1)]:
        label(app.enhance_options, title, size=13).pack(anchor="w", pady=(10, 2))
        app.slider(app.enhance_options, variable, low, high)
    app.adjust_button = action(app.enhance_options, "预览清晰度与颜色", app.enhance, primary=True)
    app.reset_adjust_button = action(app.enhance_options, "还原画质调整", app.reset_adjustments, quiet=True)
    action(app.enhance_options, "撤销上一步", app.undo, quiet=True)
    trial_footer = tk.Frame(rail, bg=c["background"], pady=8)
    trial_footer.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(8, 0))
    app.preview_button = action(trial_footer, "自动修复 · 试修当前页", app.auto_repair, primary=True)
    label(trial_footer, "先检查一页效果，再处理整部漫画。", size=12, color=c["muted"], wraplength=300).pack(anchor="center", pady=(10, 0))

    batch = card(sidebar, "03", "整部漫画", "逐页独立修复；不包含当前页画质与颜色调整。")
    label(batch, "图片文件夹  ＋  CBZ 漫画包", size=13, color=c["accent"]).pack(anchor="w", pady=(0, 4))
    app.batch_button = action(batch, "处理全部并导出", app.start_batch)
    app.retry_button = action(batch, "继续 / 重试失败页", app.retry_batch, quiet=True)
    app.report_button = action(batch, "查看问题与结果清单", app.show_report, quiet=True)

    auxiliary = card(sidebar, "04", "辅助调整", "仅在漏检或误检时使用。")
    app.aux_toggle = action(auxiliary, "展开调整工具  ＋", app.toggle_aux, quiet=True)
    app.aux = tk.Frame(auxiliary, bg=c["surface"])
    segment(app.aux, app.tool, [("平移", "平移"), ("画笔", "画笔"), ("橡皮", "橡皮")])
    label(app.aux, "笔刷直径 · 原图像素", size=12, color=c["muted"]).pack(anchor="w", pady=(12, 4))
    app.slider(app.aux, app.brush, 2, 180)
    action(app.aux, "扩大选区 2 像素", app.expand)
    action(app.aux, "清空选区", app.clear, quiet=True)
    action(app.aux, "撤销调整 / 修复", app.undo, quiet=True)
    action(app.aux, "按当前选区重新修复", app.repair, primary=True)
    label(app.aux, "暗区预选 · 需要人工检查", size=12, color=c["muted"]).pack(anchor="w", pady=(16, 4))
    app.slider(app.aux, app.threshold, 0, 80)
    action(app.aux, "按颜色预选暗区", app.detect, quiet=True)

    # Preview surface with file context, a compact toolbar and clear empty state.
    stage = tk.Frame(body, bg=c["surface"], highlightbackground=c["border"], highlightthickness=1)
    stage.grid(row=0, column=1, sticky="nsew")
    context = tk.Frame(stage, bg=c["surface"], padx=22, pady=18)
    context.pack(fill="x")
    label(context, "预览工作区", size=19, bold=True).pack(anchor="w")
    label(context, textvariable=app.preview_info, size=12, color=c["muted"]).pack(anchor="w", pady=(5, 0))
    app.page_row = tk.Frame(stage, bg=c["surface"], padx=22)
    app.page_row.pack(fill="x")
    app.page_list = ttk.Combobox(app.page_row, state="readonly", font=(FONT, -13))
    app.page_list.pack(fill="x", pady=(0, 14))
    app.page_list.bind("<<ComboboxSelected>>", app.select_page)
    app.controls.append(app.page_list)
    toolbar = tk.Frame(stage, bg=c["surface"], padx=22, pady=8)
    toolbar.pack(fill="x")
    views = tk.Frame(toolbar, bg=c["surface"])
    views.pack(side="left")
    for text, value in [("原图", "原图"), ("检测区域", "选区"), ("修复结果", "工作图")]:
        ttk.Radiobutton(views, text=text, value=value, variable=app.view, command=app.draw,
                        style="Segment.TRadiobutton").pack(side="left", padx=(0, 3))
    ttk.Button(toolbar, text="适应画布", command=app.fit, style="Quiet.TButton").pack(side="right")
    label(toolbar, textvariable=app.zoom_info, size=12, color=c["muted"]).pack(side="right", padx=12)
    canvas_border = tk.Frame(stage, bg=c["border"], padx=1, pady=1)
    canvas_border.pack(fill="both", expand=True, padx=22, pady=(10, 0))
    app.canvas = tk.Canvas(canvas_border, bg=c["canvas"], highlightthickness=0, cursor="crosshair")
    app.canvas.pack(fill="both", expand=True)
    app.empty_import = action(app.canvas, "＋ 导入图片或漫画包", app.open_image, primary=True, fill=False)
    app.canvas.bind("<Configure>", lambda event: app.draw())
    app.canvas.bind("<ButtonPress-1>", app.press)
    app.canvas.bind("<B1-Motion>", app.drag)
    app.canvas.bind("<ButtonRelease-1>", lambda event: setattr(app, "last", None))
    app.canvas.bind("<MouseWheel>", app.wheel)
    legend = tk.Frame(stage, bg=c["surface"], padx=22, pady=14)
    legend.pack(side="bottom", fill="x", before=canvas_border)
    label(legend, "● 修复区域", size=12, color="#7255AC").pack(side="left", padx=(0, 16))
    label(legend, "● 待检查", size=12, color="#9B681C").pack(side="left")
    label(legend, "滚轮缩放 · 平移工具拖动画面", size=12, color=c["muted"]).pack(side="right")

    def wheel_sidebar(event):
        # Scroll only this panel; sliders and the image canvas keep their own behavior.
        widget = event.widget
        while widget is not None:
            if widget == rail:
                app.rail_canvas.yview_scroll(-3 if event.delta > 0 else 3, "units")
                return "break"
            widget = getattr(widget, "master", None)
    root.bind("<MouseWheel>", wheel_sidebar, add="+")
    root.bind("<Control-o>", lambda e: app.open_image())
    root.bind("<Control-s>", lambda e: app.save())
    app.mode.trace_add("write", lambda *args: app.sync_mode())
    app.inpaint_model.trace_add("write", lambda *args: app.refresh_actions())
    app.strength.trace_add("write", lambda *args: (app.strength_info.set(f"{app.strength.get():.0%}"), app.refresh_actions()))
    app.level.trace_add("write", lambda *args: app.refresh_actions())
    app.detail.trace_add("write", lambda *args: app.refresh_actions())
    app.scale.trace_add("write", lambda *args: app.refresh_actions())
    # Keep the original labels so language changes need no widget rebuilds.
    app.labels = []
    def remember(parent):
        for widget in parent.winfo_children():
            if isinstance(widget, (tk.Label, ttk.Button, ttk.Radiobutton)) and not widget.cget("textvariable"):
                key = widget.cget("text")
                if key:
                    app.labels.append((widget, key))
            remember(widget)
    remember(root)
    app.sync_mode()


def draw_empty(app):
    canvas, c = app.canvas, COLORS
    canvas.configure(bg=c["canvas"])
    w, h = canvas.winfo_width(), canvas.winfo_height()
    x, y = w/2, h/2
    compact = h < 390
    if not compact:
        # Small editorial illustration: offset sheets, horizon and restored detail.
        canvas.create_oval(x-92, y-172, x+92, y+12, fill="#E6F0EB", outline="")
        canvas.create_rectangle(x-43, y-154, x+65, y-24, fill="#D6E4DF", outline="#BED5CA")
        canvas.create_rectangle(x-64, y-140, x+44, y-10, fill="white", outline="#B8CEC3", width=2)
        canvas.create_oval(x+3, y-120, x+23, y-100, fill="#B6D6C5", outline="")
        canvas.create_polygon(x-53, y-40, x-17, y-92, x+32, y-40, fill="#76A58F", outline="")
        canvas.create_line(x-52, y-28, x+29, y-28, fill="#D7E4DD", width=3)
        canvas.create_line(x+59, y-110, x+59, y-86, fill=c["accent"], width=2)
        canvas.create_line(x+47, y-98, x+71, y-98, fill=c["accent"], width=2)
    title_y = y-58 if compact else y+30
    canvas.create_text(x, title_y, text=tr("让每一页，重新清晰"), font=(FONT, -24, "bold"), fill=c["ink"])
    canvas.create_text(x, title_y+43, text=tr("自动识别遮挡与马赛克，从一张试修开始。"), font=(FONT, -14), fill=c["muted"])
    canvas.create_window(x, title_y+98, window=app.empty_import, width=230, height=44)
    canvas.create_text(x, title_y+142, text="PNG · JPG · WEBP    /    ZIP · CBZ · RAR · 7Z", font=(FONT, -12), fill=c["muted"])
