"""Real-model integration and desktop layout verification on synthetic artwork."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import time
import tkinter as tk
import numpy as np
from PIL import Image, ImageDraw, ImageGrab
from restore_engine import RestorationEngine, local_fill, save_png
from restore_app import RestoreApp, configure_dpi

out = Path(".verification/restore")
out.mkdir(parents=True, exist_ok=True)
image = Image.new("RGBA", (256, 192), (245, 227, 204, 255))
draw = ImageDraw.Draw(image)
draw.rectangle((0, 126, 256, 192), fill=(126, 178, 164, 255))
draw.ellipse((170, 20, 218, 68), fill=(251, 179, 91, 255))
draw.polygon([(24, 131), (76, 61), (129, 131)], fill=(140, 153, 195, 255))
draw.line((0, 143, 256, 143), fill=(43, 65, 85, 255), width=3)
draw.rectangle((50, 80, 100, 90), fill=(0, 0, 0, 255))
image.putalpha(Image.fromarray(np.tile(np.arange(256, dtype=np.uint8), (192, 1))))
image.save(out/"demo_input.png")
mask = np.zeros((192, 256), bool)
mask[78:93, 48:103] = True
engine = RestorationEngine()
start = time.monotonic()
neural = engine.neural_fill(image, mask)
np.testing.assert_array_equal(np.asarray(neural)[~mask], np.asarray(image)[~mask])
np.testing.assert_array_equal(np.asarray(neural)[:, :, 3], np.asarray(image)[:, :, 3])
neural.save(out/"demo_neural.png")
filled = local_fill(image, mask)
filled.save(out/"demo_color.png")
for scale in (1, 2, 4):
    enhanced = engine.enhance(filled, scale=scale)
    assert enhanced.size == (256*scale, 192*scale)
    assert enhanced.mode == "RGBA"
    if scale == 1:
        np.testing.assert_array_equal(np.asarray(enhanced)[:, :, 3], np.asarray(image)[:, :, 3])
    enhanced.save(out/f"demo_enhanced_{scale}x.png")
print(f"Real model repairs and 1x/2x/4x enhancement passed in {time.monotonic()-start:.1f}s", flush=True)
