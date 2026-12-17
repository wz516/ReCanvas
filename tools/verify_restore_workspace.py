"""Exercise GUI state transitions and CBZ packaging without expensive inference."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import ctypes
import time
import tkinter as tk
from unittest.mock import patch
import numpy as np
from PIL import Image, ImageDraw, ImageGrab
from restore_app import RestoreApp, configure_dpi
from restore_engine import RestoreResult, RestorationEngine
from restore_collection import BatchJob

out=Path('.verification/workspace')
source=out/'demo_comic'
(source/'第2章').mkdir(parents=True,exist_ok=True)
(source/'第10章').mkdir(exist_ok=True)
for index,relative in enumerate(['第2章/2.png','第2章/10.png','第10章/1.png']):
    image=Image.new('RGB',(384,512),'#e7d7bd')
    draw=ImageDraw.Draw(image)
    draw.rectangle((16,16,367,495),outline='#273244',width=4)
    draw.ellipse((220,50,300,130),fill='#efb15b')
    draw.polygon([(32,360),(155,170),(280,360)],fill='#778f9e')
    draw.rectangle((80,230,280,253),fill='black')
    draw.text((32,32),f'PAGE {index+1}',fill='black')
    image.save(source/relative)

class Engine(RestorationEngine):
    def __init__(self): self.calls=0;self.sources=[]
    def automatic(self,image,settings,progress,override_mask=None):
        self.calls+=1;self.sources.append(np.array(image))
        mask=np.zeros((image.height,image.width),bool)
        mask[228:255,78:283]=True
        if override_mask is not None: mask=override_mask.copy()
        pixels=np.array(image);pixels[mask]=[130,150,160]
        result=Image.fromarray(pixels)
        if settings.mode=='mosaic':result=result.resize((image.width*settings.scale,image.height*settings.scale))
        progress('验证修复',1)
        return RestoreResult(result,mask,np.zeros_like(mask),'界面验证结果')

    def enhance(self, image, scale=1, strength=.35, progress=lambda p: None):
        return image.resize((image.width*scale,image.height*scale))

configure_dpi();root=tk.Tk();app=RestoreApp(root);app.engine=Engine();root.update()
errors=[]
root.report_callback_exception=lambda *args: errors.append(args)
def wait():
    deadline=time.monotonic()+20
    while app.busy and time.monotonic()<deadline:
        root.update();time.sleep(.02)
    assert not app.busy and not errors,errors
    root.update()

app.import_input(source);wait()
assert len(app.collection.pages)==3 and app.current_page==0
app.auto_repair();wait()
assert app.cached and app.mask.any()
original=np.array(app.original)
app.clear();app.repair();wait()
np.testing.assert_array_equal(app.engine.sources[-1],original)
assert not app.mask.any()
app.undo();assert app.mask.sum()==0
app.undo();assert app.mask.any()
app.mode.set('马赛克');app.scale.set('2');app.auto_repair();wait()
assert app.working.size==app.original.size
repaired=np.array(app.working)
app.brightness.set(1.2);app.enhance();wait()
assert app.working.width==app.original.width*2
first=np.array(app.working)
app.enhance();wait()
np.testing.assert_array_equal(np.array(app.working),first)
app.reset_adjustments();wait()
np.testing.assert_array_equal(np.array(app.working),repaired)
app.auto_repair();wait()
assert app.mask.shape==(app.original.height,app.original.width)
app.view.set('选区');app.draw();root.update()
ImageGrab.grab(window=ctypes.windll.user32.GetAncestor(root.winfo_id(),2)).save(out/'workspace.png')
app.job=BatchJob(app.collection,app.settings(),out)
with patch('restore_app.messagebox.showinfo'):
    app.execute_batch();wait()
assert app.job.cbz.exists()
assert app.engine.calls==6, app.engine.calls
app.page_list.current(1);app.select_page()
assert app.current_page==1 and app.working.width==384
app.collection.close();root.destroy()
print('GUI import, immutable-source preview, corrections, undo, scaled masks, cached batch and page navigation passed')
print('CBZ:',app.job.cbz.resolve())
(out/'latest_cbz.txt').write_text(str(app.job.cbz.resolve()),encoding='utf-8')
