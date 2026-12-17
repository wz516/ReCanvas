"""ReCanvas desktop restoration workspace."""
from restore_i18n import tr
import restore_i18n as i18n
import queue
import sys
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
import numpy as np
from PIL import Image, ImageTk, ImageDraw
from restore_engine import (RestorationEngine, load_image, dark_candidates,
                            expand_mask, save_png, RestoreSettings)
from restore_collection import scan_input, BatchJob
from restore_ui import build_workspace, draw_empty, slider_keys


class RestoreApp:
    def __init__(self, root):
        self.root = root
        i18n.language = i18n.preferred_language()
        self.choices = []
        root.geometry(f"{min(1420, root.winfo_screenwidth()-80)}x{min(920, root.winfo_screenheight()-100)}")
        root.minsize(1040, 700)
        root.configure(bg="#101522")
        self.engine = RestorationEngine()
        self.original = self.working = self.mask = None
        self.adjustment_base = None
        self.path = None
        self.history = []
        self.collection = None
        self.job = None
        self.current_page = None
        self.cached = None
        self.review_mask = None
        self.completion = None
        self.closing = False
        self.busy = False
        self.dirty = False
        self.events = queue.Queue()
        self.tool = tk.StringVar(value="平移")
        self.mode = tk.StringVar(value="黑块／色条")
        self.quality = tk.StringVar(value="高清重建")
        self.inpaint_model = tk.StringVar(value="LaMa 动漫补全")
        self.level = tk.StringVar(value="标准")
        self.detail = tk.StringVar(value="小区域加强")
        self.view = tk.StringVar(value="选区")
        self.brush = tk.IntVar(value=24)
        self.threshold = tk.IntVar(value=24)
        self.scale = tk.StringVar(value="1")
        self.strength = tk.DoubleVar(value=0.35)
        self.brightness = tk.DoubleVar(value=1)
        self.contrast = tk.DoubleVar(value=1)
        self.saturation = tk.DoubleVar(value=1)
        self.warmth = tk.DoubleVar(value=0)
        self.adjust_scope = tk.StringVar(value="整图")
        self.status = tk.StringVar(value=tr("打开一张图片，开始修复。所有处理都在本机完成。"))
        self.zoom = 1.0
        self.offset = (0, 0)
        self.last = None
        self.controls = []
        build_workspace(self)
        self.translate_workspace()
        root.bind("<Control-z>", lambda event: self.undo())
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(100, self.poll)

    def sync_mode(self):
        self.refresh_actions()

    def refresh_actions(self):
        if not hasattr(self, "preview_button"):
            return
        available = self.working is not None and not self.busy
        for widget in [self.preview_button, self.save_button, self.adjust_button, self.reset_adjust_button]:
            widget.configure(state="normal" if available else "disabled")
        batch_ready = available and self.collection is not None and self.cached is not None and self.cached[1] == self.settings()
        self.batch_button.configure(state="normal" if batch_ready else "disabled")
        self.retry_button.configure(state="normal" if self.job is not None and not self.busy else "disabled")
        self.report_button.configure(state="normal" if self.collection is not None and not self.busy else "disabled")
        self.stop_button.configure(state="normal" if self.busy and self.job is not None else "disabled")
        if hasattr(self, "page_list"):
            self.page_list.configure(state="readonly" if self.collection and self.collection.pages and not self.busy else "disabled")

    def update_context(self):
        if self.original is None:
            self.preview_info.set(tr("导入后，在这里检查每一处细节"))
        else:
            name = self.path.name
            if len(name) > 40:
                name = name[:23] + "…" + name[-12:]
            self.preview_info.set(f"{name}    ·    {self.original.width} × {self.original.height} px")
        self.refresh_actions()

    def translate_workspace(self):
        self.root.title(tr("拾绘 ReCanvas · 插画修复工作台"))
        self.language_button.configure(text="English" if i18n.language == "zh" else "简体中文")
        for widget, key in self.labels:
            widget.configure(text="\n".join(tr(part) for part in key.split("\n")))
        for combo, variable, values in self.choices:
            combo.configure(values=[tr(v) for v in values])
            combo.current(values.index(variable.get()))
        self.aux_toggle.configure(text=tr("收起调整工具  −") if self.aux.winfo_manager() else tr("展开调整工具  ＋"))
        if self.collection and self.collection.pages:
            self.refresh_pages()
        else:
            self.page_list.set(tr("等待导入 · 单图 / 漫画文件夹 / 压缩包"))
        self.update_context()
        self.draw()

    def switch_language(self):
        if self.busy:
            return
        i18n.language = "en" if i18n.language == "zh" else "zh"
        self.translate_workspace()
        self.stage_info.set(tr("准备就绪"))
        self.status.set(tr("已切换语言，当前页面和设置已保留。") if self.collection else tr("打开一张图片，开始修复。所有处理都在本机完成。"))
        try:
            i18n.PREFERENCE.parent.mkdir(parents=True, exist_ok=True)
            i18n.PREFERENCE.write_text(i18n.language, encoding="utf-8")
        except OSError:
            self.status.set(tr("无法保存语言偏好，下次启动将重新选择。"))

    def combo(self, parent, variable, values):
        widget = ttk.Combobox(parent, state="readonly", font=("Microsoft YaHei UI", -14))
        self.choices.append((widget, variable, values))
        widget.bind("<<ComboboxSelected>>", lambda e: variable.set(values[widget.current()]))
        widget.pack(fill="x", pady=3)
        self.controls.append(widget)

    def slider(self, parent, variable, low, high):
        widget = ttk.Scale(parent, variable=variable, from_=low, to=high)
        slider_keys(widget, variable, low, high)
        widget.pack(fill="x", pady=4)
        self.controls.append(widget)

    def ready(self):
        if self.busy:
            return False
        if self.working is None:
            self.status.set(tr("请先打开一张图片。"))
            return False
        return True

    def checkpoint(self):
        self.history.append((self.working.copy(), self.mask.copy(), self.dirty, self.cached, self.review_mask.copy(), self.adjustment_base))
        # Bound history to approximately 256 MiB and at most 12 steps.
        while len(self.history) > 1 and (len(self.history) > 12 or sum(item[0].width*item[0].height*5+item[1].nbytes*2 for item in self.history) > 256*1024**2):
            self.history.pop(0)

    def open_image(self):
        if self.busy:
            return
        if self.dirty and not messagebox.askyesno(tr("尚未保存"), tr("当前结果尚未保存，仍要打开另一张图片吗？")):
            return
        path = filedialog.askopenfilename(filetypes=[(tr("图片与漫画包"), "*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff *.zip *.cbz *.rar *.cbr *.7z"), (tr("所有文件"), "*.*")])
        if path:
            self.import_input(path)

    def load(self, path):
        image = load_image(path)
        self.path = Path(path)
        self.original = image.copy()
        self.working = image
        self.adjustment_base = None
        self.mask = np.zeros((image.height, image.width), bool)
        self.review_mask = np.zeros_like(self.mask)
        self.cached = None
        self.history.clear()
        self.dirty = False
        self.view.set("选区")
        self.fit()
        self.status.set(f"{self.path.name}  ·  {image.width} × {image.height}  ·  " + tr("选择模式，点击自动修复。"))
        self.update_context()

    def fit(self):
        if self.working is not None:
            self.zoom = min(max(1, self.canvas.winfo_width()-40)/self.original.width, max(1, self.canvas.winfo_height()-40)/self.original.height)
            self.offset = ((self.canvas.winfo_width()-self.original.width*self.zoom)/2, (self.canvas.winfo_height()-self.original.height*self.zoom)/2)
        self.draw()

    def draw(self):
        self.canvas.delete("all")
        if self.working is None:
            draw_empty(self)
            return
        self.canvas.configure(bg="#E9EEED")
        self.zoom_info.set(f"{self.zoom:.0%}")
        source = self.working if self.view.get() == "工作图" else self.original
        ox, oy = self.offset
        w, h = self.original.size
        # Crop before resizing so large zoom factors do not allocate huge previews.
        left, top = max(0, int(-ox/self.zoom)), max(0, int(-oy/self.zoom))
        right = min(w, int((self.canvas.winfo_width()-ox)/self.zoom)+1)
        bottom = min(h, int((self.canvas.winfo_height()-oy)/self.zoom)+1)
        if right <= left or bottom <= top:
            return
        sx, sy = source.width/w, source.height/h
        region = source.crop((int(left*sx), int(top*sy), int(right*sx), int(bottom*sy))).convert("RGBA")
        size = (max(1, round((right-left)*self.zoom)), max(1, round((bottom-top)*self.zoom)))
        preview = region.resize(size, Image.Resampling.BILINEAR)
        if self.view.get() == "选区":
            overlay = Image.new("RGBA", (right-left, bottom-top), (153, 99, 255, 0))
            overlay.putalpha(Image.fromarray(self.mask[top:bottom, left:right].astype(np.uint8)*120))
            preview = Image.alpha_composite(preview, overlay.resize(size, Image.Resampling.NEAREST))
            overlay = Image.new("RGBA", (right-left, bottom-top), (255, 163, 59, 0))
            overlay.putalpha(Image.fromarray(self.review_mask[top:bottom, left:right].astype(np.uint8)*120))
            preview = Image.alpha_composite(preview, overlay.resize(size, Image.Resampling.NEAREST))
        self.photo = ImageTk.PhotoImage(preview)
        self.canvas.create_image(ox+left*self.zoom, oy+top*self.zoom, anchor="nw", image=self.photo)

    def wheel(self, event):
        if self.working is None:
            return
        before = self.zoom
        self.zoom = min(8, max(0.02, before*(1.15 if event.delta > 0 else 1/1.15)))
        ox, oy = self.offset
        self.offset = (event.x-(event.x-ox)*self.zoom/before, event.y-(event.y-oy)*self.zoom/before)
        self.draw()

    def point(self, event):
        return ((event.x-self.offset[0])/self.zoom, (event.y-self.offset[1])/self.zoom)

    def press(self, event):
        if not self.ready():
            return
        if self.tool.get() == "平移":
            self.last = (event.x, event.y)
            return
        if self.view.get() != "选区":
            self.status.set(tr("请切换到“选区”视图后绘制。"))
            return
        x, y = self.point(event)
        if not (0 <= x < self.original.width and 0 <= y < self.original.height):
            return
        self.checkpoint()
        self.last = (x, y)
        self.paint(x, y)

    def drag(self, event):
        if self.busy or self.last is None:
            return
        if self.tool.get() == "平移":
            self.offset = (self.offset[0]+event.x-self.last[0], self.offset[1]+event.y-self.last[1])
            self.last = (event.x, event.y)
            self.draw()
        else:
            self.paint(*self.point(event))

    def paint(self, x, y):
        drawing = Image.fromarray(self.mask.astype(np.uint8)*255)
        pen = ImageDraw.Draw(drawing)
        diameter = max(2, int(float(self.brush.get())))
        radius = diameter/2
        color = 0 if self.tool.get() == "橡皮" else 255
        pen.line([self.last, (x, y)], fill=color, width=diameter)
        pen.ellipse((x-radius, y-radius, x+radius, y+radius), fill=color)
        self.mask = np.asarray(drawing) > 0
        self.cached = None
        self.refresh_actions()
        self.last = (x, y)
        self.draw()

    def detect(self):
        if self.ready():
            self.checkpoint()
            self.mask = dark_candidates(self.original, int(float(self.threshold.get())))
            self.cached = None
            self.view.set("选区")
            self.status.set(tr("紫色为候选暗区：请擦除头发、描边、阴影等正常内容，再点击修复。"))
            self.refresh_actions()
            self.draw()

    def expand(self):
        if self.ready():
            self.checkpoint()
            self.mask = expand_mask(self.mask)
            self.cached = None
            self.refresh_actions()
            self.draw()

    def clear(self):
        if self.ready():
            self.checkpoint()
            self.mask[:] = False
            self.cached = None
            self.refresh_actions()
            self.draw()

    def undo(self):
        if not self.busy and self.history:
            self.working, self.mask, self.dirty, self.cached, self.review_mask, self.adjustment_base = self.history.pop()
            self.view.set("选区")
            self.fit()
            self.status.set(tr("已撤销上一步。"))
            self.refresh_actions()

    def run(self, title, operation, completion=None):
        if self.busy:
            return
        self.completion = completion
        self.busy = True
        self.stage_info.set(title)
        self.status.set(title + " · " + tr("正在本机处理，请稍候。"))
        self.progress["value"] = 0
        for widget in self.controls:
            widget.configure(state="disabled")
        self.refresh_actions()
        def worker():
            try:
                self.events.put(("done", operation(lambda value: self.events.put(("progress", value)))))
            except Exception as exc:
                self.events.put(("error", str(exc)))
        threading.Thread(target=worker, daemon=True).start()

    def repair(self):
        if self.ready():
            self.auto_repair(manual=True)

    def enhance(self):
        if self.ready():
            base = self.adjustment_base if self.adjustment_base is not None else self.working
            image = base.copy()
            region = self.mask.copy() if self.adjust_scope.get() == "仅修复区域" else None
            if region is not None and not region.any():
                self.status.set(tr("还没有修复选区，请先修复或改选整图调整。"))
                return
            values = (int(self.scale.get()), self.strength.get(), self.brightness.get(), self.contrast.get(), self.saturation.get(), self.warmth.get())
            def operation(progress):
                result = self.engine.adjust(image, *values, progress=progress)
                if region is not None:
                    from restore_engine import blend_adjustment
                    result = blend_adjustment(image, result, region)
                return result
            def completed(result):
                self.checkpoint()
                self.adjustment_base = image
                self.working = result
                self.cached = None
                self.dirty = True
                self.view.set("工作图")
                self.fit()
                self.status.set(tr("已更新当前页画质；基于调整前结果生成，可改参数再次预览。批量修复不包含此页画质调整。"))
            self.run(tr("正在调整清晰度与颜色"), operation, completed)

    def reset_adjustments(self):
        if not self.ready():
            return
        self.scale.set("1")
        self.strength.set(0)
        for variable in (self.brightness, self.contrast, self.saturation):
            variable.set(1)
        self.warmth.set(0)
        if self.adjustment_base is not None:
            self.adjust_scope.set("整图")
            self.enhance()

    def poll(self):
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == "progress":
                    self.progress["value"] = value*100
                    continue
                if kind == "status":
                    self.status.set(value)
                    self.stage_info.set(tr("正在处理"))
                    continue
                if kind == "done":
                    try:
                        if self.completion:
                            self.completion(value)
                        else:
                            self.checkpoint()
                            self.working = value
                            self.dirty = True
                            self.view.set("工作图")
                            self.fit()
                        self.progress["value"] = 100
                    except Exception as exc:
                        self.status.set(tr("结果显示失败；可查看已保存的批量结果。"))
                        messagebox.showerror(tr("结果显示失败"), str(exc))
                else:
                    self.status.set(tr("处理失败；工作图已保留。"))
                    messagebox.showerror(tr("处理失败"), value)
                self.busy = False
                self.stage_info.set(tr("处理完成") if kind == "done" else tr("需要检查"))
                for widget in self.controls:
                    widget.configure(state="readonly" if isinstance(widget, ttk.Combobox) else "normal")
                self.refresh_actions()
                if self.closing:
                    self.cleanup()
                    return
        except queue.Empty:
            pass
        self.root.after(100, self.poll)

    def save(self):
        if not self.ready():
            return
        path = filedialog.asksaveasfilename(defaultextension=".png", initialfile=self.path.stem+"_restored.png", filetypes=[(tr("PNG 图片"), "*.png")])
        if path:
            try:
                save_png(self.working, path, self.path)
                self.dirty = False
                self.status.set(tr("已保存：") + path)
            except FileExistsError:
                messagebox.showerror(tr("请使用新文件名"), tr("文件已存在。为保留原图和已有结果，请另取文件名。"))
            except Exception as exc:
                messagebox.showerror(tr("保存失败"), str(exc))

    def close(self):
        if self.busy:
            if messagebox.askyesno(tr("正在处理"), tr("完成当前处理后关闭？已完成的批量结果会保留。")):
                self.closing = True
                self.stop_batch()
            return
        if self.dirty and not messagebox.askyesno(tr("尚未保存"), tr("当前结果尚未保存，确定关闭吗？")):
            return
        self.cleanup()

    def cleanup(self):
        if self.collection:
            self.collection.close()
        self.root.destroy()

    def settings(self):
        return RestoreSettings("bar" if self.mode.get() == "黑块／色条" else "mosaic",
                               0.85 if self.level.get() == "标准" else 0.95,
                               1, 0, self.detail.get()=="小区域加强",
                               "lama" if self.mode.get()=="黑块／色条" and self.inpaint_model.get()=="LaMa 动漫补全" else "legacy",
                               {"高清重建":"hd","忠实还原":"faithful","原版恢复":"legacy"}[self.quality.get()]
                               if self.mode.get()=="马赛克" else "legacy")

    def toggle_aux(self):
        if self.aux.winfo_manager():
            self.aux.pack_forget()
            self.aux_toggle.configure(text=tr("展开调整工具  ＋"))
        else:
            self.aux.pack(fill="x")
            self.aux_toggle.configure(text=tr("收起调整工具  −"))
            self.view.set("选区")
            self.draw()

    def open_folder(self):
        if self.busy:
            return
        if self.dirty and not messagebox.askyesno(tr("尚未保存"), tr("切换输入会清除当前试修，继续吗？")):
            return
        path = filedialog.askdirectory()
        if path:
            self.import_input(path)

    def import_input(self, path):
        self.run(tr("正在导入与检查页序"), lambda progress: scan_input(path), self.imported)

    def imported(self, collection):
        if self.collection:
            self.collection.close()
        self.collection, self.job = collection, None
        self.cached = None
        self.current_page = None
        self.original = self.working = None
        self.update_context()
        self.history.clear()
        self.dirty = False
        self.refresh_pages()
        if collection.pages:
            self.page_list.current(0)
            self.select_page(force=True)
        else:
            self.draw()
        self.status.set(tr("导入 {} 页，{} 项导入问题；选择一页试修。", len(collection.pages), len(collection.issues)))

    def refresh_pages(self):
        if self.collection:
            pages = self.job.pages if self.job else self.collection.pages
            self.page_list.configure(values=[f"{i+1} / {len(pages)} · {tr(p.status)} · {p.relative}" for i,p in enumerate(pages)])
            if self.current_page is not None:
                self.page_list.current(self.current_page)

    def select_page(self, event=None, force=False):
        if (self.busy and not force) or not self.collection:
            return
        index = self.page_list.current()
        if index < 0:
            return
        if not force and self.dirty and not messagebox.askyesno(tr("切换页面"), tr("切换页面会清除当前未导出的试修，继续吗？")):
            if self.current_page is not None:
                self.page_list.current(self.current_page)
            return
        page = self.collection.pages[index]
        try:
            self.load(page.path)
            self.current_page = index
            if self.job and self.job.pages[index].output:
                self.working = load_image(self.job.pages[index].output)
                self.view.set("工作图")
                self.fit()
        except Exception as exc:
            self.original = self.working = None
            self.current_page = index
            self.draw()
            self.status.set(tr("此页无法读取：{}", exc))

    def auto_repair(self, manual=False):
        if not self.ready():
            return
        settings, source = self.settings(), self.original.copy()
        mask = self.mask.copy() if manual else None
        relative = self.collection.pages[self.current_page].relative if self.collection and self.current_page is not None else self.path.name
        def operation(progress):
            def update(stage, value):
                from restore_runtime import device_label
                self.events.put(("status", stage + " · " + device_label()))
                progress(value)
            return self.engine.automatic(source, settings, update, override_mask=mask)
        def completed(result):
            self.checkpoint()
            self.working, self.mask, self.review_mask = result.image, result.mask.copy(), result.review_mask.copy()
            self.adjustment_base = None
            self.cached = (relative, settings, result)
            self.dirty = True
            self.view.set("工作图")
            self.fit()
            from restore_runtime import device_label
            self.status.set(result.summary + " · " + device_label())
        self.run(tr("正在自动修复"), operation, completed)

    def start_batch(self):
        if self.busy or not self.collection or not self.collection.pages:
            self.status.set(tr("请先导入漫画图片。"))
            return
        if self.cached is None or self.cached[1] != self.settings():
            self.status.set(tr("请先用当前参数试修一页，再处理全部。"))
            return
        output = filedialog.askdirectory(title=tr("选择输出位置（不能位于输入文件夹内）"))
        if not output:
            return
        try:
            self.job = BatchJob(self.collection, self.settings(), output)
        except Exception as exc:
            messagebox.showerror(tr("无法创建任务"), str(exc))
            return
        self.execute_batch()

    def execute_batch(self, retry=False):
        job, cached = self.job, self.cached
        def operation(progress):
            def update(index, total, stage, fraction):
                from restore_runtime import device_label
                progress(min(1, (index+fraction)/max(1,total)))
                self.events.put(("status", f"{min(index+1,total)} / {total} · {stage} · {device_label()}"))
            return job.run(self.engine, update, cached=cached, retry=retry)
        def completed(value):
            self.refresh_pages()
            self.dirty = False
            complete = sum(p.status == "完成" for p in value.pages)
            counts = tr("完成 {}/{} 页", complete, len(value.pages))
            self.status.set(counts + " · " + (tr("CBZ 已校验并导出") if value.cbz else tr("图片已保存；停止、失败或导入问题使 CBZ 暂未生成")))
            messagebox.showinfo(tr("批量结果"), tr("输出位置：{}", value.directory) + "\n" + counts + "\n" + (tr("CBZ 已生成") if value.cbz else tr("查看结果清单了解未打包原因")) + ("\n" + tr("打包失败：") + value.package_error if value.package_error else ""))
        self.run(tr("开始逐页处理"), operation, completed)

    def retry_batch(self):
        if not self.busy and self.job:
            self.execute_batch(retry=True)
        elif not self.busy:
            self.status.set(tr("尚未创建批量任务。"))

    def stop_batch(self):
        if self.job and self.busy:
            self.job.stop.set()
            self.status.set(tr("将在当前页完成后停止；已有结果保留。"))

    def show_report(self):
        if not self.collection:
            return
        lines = list(self.collection.issues)
        pages = self.job.pages if self.job else self.collection.pages
        lines.extend(f"{p.relative} · {p.error}" for p in pages if p.error)
        if self.job:
            lines.insert(0, tr("输出位置：{}", self.job.directory))
            if self.job.package_error:
                lines.append(tr("打包失败：")+self.job.package_error)
        window = tk.Toplevel(self.root)
        window.title(tr("导入问题与结果清单"))
        text = tk.Text(window, wrap="word", width=90, height=25)
        text.pack(fill="both", expand=True)
        text.insert("1.0", "\n".join(lines) or tr("没有导入问题或失败页面。"))
        text.configure(state="disabled")


def configure_dpi():
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))


if __name__ == "__main__":
    configure_dpi()
    root = tk.Tk()
    app = RestoreApp(root)
    root.mainloop()
