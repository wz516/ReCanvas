import json
import tempfile
import tkinter as tk
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

import restore_i18n as i18n
from restore_app import RestoreApp
from restore_collection import BatchJob, scan_input
from restore_engine import RestoreSettings, RestorationEngine


class LanguageTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        prefs = patch.multiple(i18n, language="en", PREFERENCE=self.folder / "language.txt")
        prefs.start()
        self.addCleanup(prefs.stop)
        i18n.PREFERENCE.write_text("en", encoding="utf-8")

    def test_switch_keeps_preview_and_controls(self):
        try:
            root = tk.Tk()
        except tk.TclError as error:
            self.skipTest(str(error))
        self.addCleanup(root.destroy)
        root.withdraw()
        app = RestoreApp(root)
        app.mode.set("马赛克")
        combo = app.choices[0][0]
        combo.current(1)
        combo.event_generate("<<ComboboxSelected>>")
        self.assertEqual(app.settings().quality, "faithful")
        self.assertEqual(combo.get(), "Faithful")
        path = self.folder / "完成{2}.png"
        Image.new("RGB", (40, 40)).save(path)
        app.imported(scan_input(path))
        app.mask[3, 3] = True
        app.toggle_aux()
        before = app.cached = (path.name, app.settings(), object())
        for lang, label in (("zh", "忠实还原"), ("en", "Faithful")):
            app.language_button.invoke()
            self.assertEqual(i18n.preferred_language(), lang)
            self.assertEqual(combo.get(), label)
            self.assertIn(path.name, app.page_list.get())
            self.assertTrue(app.mask[3, 3])
            self.assertIs(app.cached, before)
            self.assertTrue(app.batch_button.instate(["!disabled"]))
            self.assertTrue(app.aux.winfo_manager())
        for widget, key in app.labels:
            if key != "拾绘 ReCanvas":
                self.assertNotRegex(widget.cget("text"), r"[\u4e00-\u9fff]")
        app.busy = True
        app.switch_language()
        self.assertEqual(i18n.language, "en")

    def test_english_batch_keeps_original_filenames(self):
        path = self.folder / "待处理{1}.png"
        Image.new("RGB", (24, 24)).save(path)
        job = BatchJob(scan_input(path), RestoreSettings(), self.folder)
        import numpy as np
        engine = RestorationEngine()
        result = engine.automatic(Image.new("RGB", (24, 24)), job.settings,
                                  override_mask=np.zeros((24, 24), bool))
        job.run(engine, cached=(path.name, job.settings, result))
        page = json.loads((job.directory / "report.json").read_text(encoding="utf-8"))["pages"][0]
        self.assertEqual(page["status"], "Done")
        self.assertEqual(page["relative"], path.name)
        self.assertIn("Image unchanged", page["summary"])
        self.assertTrue(job.cbz.exists())

    def test_catalog_and_errors(self):
        for key, text in i18n.EN.items():
            self.assertEqual(key.count("{}"), text.count("{}"), key)
        with self.assertRaisesRegex(ValueError, "Input does not exist"):
            scan_input(self.folder / "missing.png")
        i18n.PREFERENCE.write_bytes(b"\xff")
        self.assertIn(i18n.preferred_language(), ("zh", "en"))
