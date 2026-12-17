"""Frozen desktop entry point and opt-in distribution smoke check."""
from restore_i18n import tr
import sys
import os
import traceback
from pathlib import Path


def main():
    from restore_app import RestoreApp, configure_dpi
    import tkinter as tk
    configure_dpi()
    root = tk.Tk()
    app = RestoreApp(root)
    if len(sys.argv) == 3 and sys.argv[1] == "--verify-package":
        import json
        import numpy as np
        from PIL import Image
        from detector import detect_image
        from restore_engine import RestorationEngine
        from restore_runtime import diagnostics
        root.update()
        root.destroy()
        detect_image(np.full((256, 256, 3), 235, np.uint8))
        engine = RestorationEngine()
        image = Image.new("RGB", (256, 256), (200, 180, 160))
        mask = np.zeros((256, 256), bool)
        mask[110:120, 80:160] = True
        result = engine.neural_fill(image, mask)
        np.testing.assert_array_equal(np.asarray(result)[~mask], np.asarray(image)[~mask])
        from restore_lama import fill
        result = fill(engine, image, mask)
        np.testing.assert_array_equal(np.asarray(result)[~mask], np.asarray(image)[~mask])
        from restore_engine import RestoreSettings
        for q in ("faithful","hd"):
            result = engine.automatic(image,RestoreSettings(mode="mosaic",quality=q),override_mask=mask).image
            np.testing.assert_array_equal(np.asarray(result)[~mask], np.asarray(image)[~mask])
        result = engine.enhance(result, 1, .35)
        assert result.size == image.size
        from config import resource_path
        assert Path(resource_path("tools/7zip/7z.exe")).is_file()
        Path(sys.argv[2]).write_text(json.dumps({"ok": True, "runtime": diagnostics()}, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        root.mainloop()


if __name__ == "__main__":
    # Windowed builds do not have standard streams; native libraries may print.
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w")
    try:
        main()
    except Exception:
        log = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "ReCanvas"
        log.mkdir(parents=True, exist_ok=True)
        (log / "startup-error.log").write_text(traceback.format_exc(), encoding="utf-8")
        if "--verify-package" not in sys.argv:
            import ctypes
            import restore_i18n
            restore_i18n.language = restore_i18n.preferred_language()
            ctypes.windll.user32.MessageBoxW(None, tr("启动失败，详情见：{}", log / 'startup-error.log'), "拾绘 ReCanvas", 16)
        sys.exit(1)
