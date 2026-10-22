import sys, math
from pptx import Presentation
from pptx.util import Emu
from PIL import ImageFont
F={'Calibri':'/usr/share/fonts/truetype/crosextra/Carlito-Regular.ttf','Calibri-b':'/usr/share/fonts/truetype/crosextra/Carlito-Bold.ttf',
   'Cambria':'/usr/share/fonts/truetype/crosextra/Caladea-Regular.ttf','Cambria-b':'/usr/share/fonts/truetype/crosextra/Caladea-Bold.ttf'}
import os
def font(face,bold,size):
    key=face+('-b' if bold else '')
    path=F.get(key) or F.get(face)
    if path and os.path.exists(path): return ImageFont.truetype(path, int(size*10))
    return None
def width_in(text, face, bold, size):
    f=font(face,bold,size)
    if f is None: return len(text)*size*0.5/72
    return f.getlength(text)/10/72
p=Presentation(sys.argv[1]); W=p.slide_width/914400; H=p.slide_height/914400
issues=0
for i,s in enumerate(p.slides,1):
    for sh in s.shapes:
        x,y=(sh.left or 0)/914400,(sh.top or 0)/914400; w,h=(sh.width or 0)/914400,(sh.height or 0)/914400
        if x<-0.01 or y<-0.01 or x+w>W+0.01 or y+h>H+0.01: print(f'slide {i}: OFF-SLIDE {sh.shape_type} {sh.name} x{x:.2f} y{y:.2f} w{w:.2f} h{h:.2f}'); issues+=1
        if not sh.has_text_frame or not sh.text_frame.text.strip(): continue
        tf=sh.text_frame; avail=w-0.02; need=0
        for para in tf.paragraphs:
            runs=para.runs
            if not runs: need+=0.18; continue
            size=max((r.font.size.pt if r.font.size else 14) for r in runs)
            bold=any(r.font.bold for r in runs)
            face=(runs[0].font.name or ('Cambria' if sh.name.startswith('Title') else 'Calibri'))
            if face.startswith('+'): face='Calibri'
            text=''.join(r.text for r in runs)
            indent=0.25 if para._p.pPr is not None and para._p.pPr.find('{http://schemas.openxmlformats.org/drawingml/2006/main}buChar') is not None else 0
            words=text.split(' '); lines=1; cur=''
            for wd in words:
                t=(cur+' '+wd).strip()
                if width_in(t,face,bold,size) > avail-indent and cur: lines+=1; cur=wd
                else: cur=t
            need+=lines*size*1.2/72 + 0.06
        if need>h+0.05 and h>0.05:
            print(f'slide {i}: OVERFLOW need {need:.2f} > box {h:.2f}  "{tf.text[:70]}"'); issues+=1
print('issues', issues)
