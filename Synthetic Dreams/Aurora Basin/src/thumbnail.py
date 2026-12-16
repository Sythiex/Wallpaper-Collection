"""Square Workshop preview of Synthetic Dreams // Aurora Basin."""
from pathlib import Path
import subprocess as sp
from tempfile import TemporaryDirectory
import numpy as np
import sys, math
from render import Renderer, ROOT, SRC, W,H, FPS, FRAMES
PRE=ROOT/'previews'

def scene(r):
    # Use the same V3.6 masks, lighting, font, and snow. One 6x8 sky glyph
    # per 48x64 source pixels reads at native size after 8x downsampling.
    code=(SRC/'scene.frag').read_text()
    code=code.replace('uniform float t;', 'uniform float t, phaseTime;')
    code=code.replace('} else if(!dry) {', '''} else if(!dry) {
        vec2 largeGrid=grid*4.;
        id=floor(p/largeGrid);
        vec2 anchor=(id+.5)*largeGrid/R;
        vec2 fineCell=cell;
        cell=anchor;
        local=fract(p/largeGrid);
        r=hash(id); s=hash(id+94.1);''')
    # Keep smaller gradients across strokes to preserve the vertical rays.
    code=code.replace('vec3 ink=a*vec3(1.65','a=mix(a,sky(fineCell),.44); vec3 ink=a*vec3(1.65')
    code=code.replace('1./grid.x','1./largeGrid.x')
    code=code.replace('float clock=60.*t/TAU','float clock=36.+4.*phaseTime/TAU')
    code=code.replace('float h=sin(z*445.-uv.x*119.+1.95*f-9.*t);',
                      'float h=sin(z*445.-uv.x*119.+1.95*f-9.*3.769911-phaseTime);')
    code=code.replace('float j=sin(z*884.+uv.x*246.+1.3*h+12.*t);',
                      'float j=sin(z*884.+uv.x*246.+1.3*h+12.*3.769911+phaseTime);')
    # Stagger the lifetimes of the original snow crystals. Each reappears
    # at zero opacity and falls forward even when the aurora changes course.
    snow=(SRC/'snow.vert').read_text().replace('uniform float t;', 'uniform float t, phaseTime;')
    snow=snow.replace('float y=b+', '''float age=fract(phaseTime/TAU+hash(19));
    float driftTime=TAU*(.60+(age-.5)*.067);
    float y=b+''').replace('float y=b+t/TAU','float y=b+driftTime/TAU')
    snow=snow.replace('params=vec4(z,hash(6),falls,strength);',
                      'params=vec4(z,hash(6),falls,strength*smoothstep(0.,.16,min(age,1.-age)));')
    with TemporaryDirectory() as folder:
        f=Path(folder)
        (f/'small.frag').write_text(code)
        r.scene=r.scene_shader(f/'small.frag')
        (f/'snow.vert').write_text(snow)
        for file in ('snow.frag','crystal.glsl'):
            (f/file).write_bytes((SRC/file).read_bytes())
        r.flakes=r.snow_shader(f)
    return r

def frame(r,phase):
    for vao in (r.scene,r.flakes):
        vao.program['phaseTime']=phase
    raw=r.frame(FPS*(36+1.12*math.sin(phase)))
    im=np.frombuffer(raw,'u1').reshape(H,W,4)[:2048,1776:3824,:3]
    return ((im.reshape(256,8,256,8,3).sum((1,3),dtype=np.uint16)+32)//64).astype('u1')

def gif(a,ncolors,delay,path):
    vf=(f'split[a][b];[a]palettegen=max_colors={ncolors}:stats_mode=full[p];'
        '[b][p]paletteuse=dither=none')
    sp.run(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','256x256',
            '-framerate',f'100/{delay}','-i','-','-filter_complex',vf,
            '-loop','0','-final_delay',str(delay),path],input=a.tobytes(),check=True)
    print(path.name,len(a),ncolors,path.stat().st_size,flush=True)

# Suppress small color changes below a palette step. Prime with the prior
# cycle so the same rule applies on both sides of the wrap.
def stable(a,threshold):
    prev=a[-1].astype('i2')
    out=np.empty_like(a)
    for _ in range(2):
        for j,b in enumerate(a):
            change=np.max(np.abs(b-prev),axis=2)>threshold
            prev[change]=b[change]
            out[j]=prev
    return out

def build():
    from PIL import Image, ImageSequence
    r=scene(Renderer())
    n=40
    a=np.stack([frame(r,i*math.tau/n) for i in range(n)])
    assert np.abs(a[0].astype('i2')-frame(r,math.tau)).max()<=2
    out=PRE/'Aurora Basin.gif'
    # More tolerance on the static snowbanks, less on moving light.
    threshold=np.where(np.arange(256)[:,None]<105,9,11)
    for extra,colors in ((0,116),(0,104),(1,104),(2,96),(3,88)):
        gif(stable(a,threshold+extra),colors,10,out)
        if out.stat().st_size<500000: break
    assert out.stat().st_size<500000
    with Image.open(out) as anim:
        assert anim.n_frames==n and anim.size==(256,256) and anim.info['loop']==0
        assert all(f.info['duration']==100 for f in ImageSequence.Iterator(anim))
        rgb=np.stack([np.asarray(f.convert('RGB')) for f in ImageSequence.Iterator(anim)]).astype('i2')
    dif=np.abs(rgb-np.roll(rgb,1,axis=0)).mean((1,2,3))
    print('Wrap and median frame change',dif[0],np.median(dif))
    assert dif.min()>0 and dif[0]<2*np.median(dif)

if __name__=='__main__':build()
