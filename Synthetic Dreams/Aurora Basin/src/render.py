"""Synthetic Dreams // Aurora Basin | GPU renderer and H.264 exporter."""
import argparse
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import moderngl as gl
import numpy as np
from PIL import Image

from terrain import STROKES
from forest import bake
from materials import separate, legend, HORIZON, W, H

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
FPS, SECONDS = 30, 60
FRAMES = FPS * SECONDS
MOVIE = ROOT/'output/Aurora Basin.mp4'
BASE_EFFECTS, VIOLET, BRANCH_LIGHT = 31, 32, 64
ALL_EFFECTS = BASE_EFFECTS | VIOLET | BRANCH_LIGHT

# Original 5 x 7 cell font. Each byte is one scanline aligned to the right.
FONT = {
    '.': [0,0,0,0,0,4,0],
    ':': [0,4,0,0,0,4,0],
    '-': [0,0,0,31,0,0,0],
    '+': [0,4,4,31,4,4,0],
    '=': [0,0,31,0,31,0,0],
    '*': [0,21,14,31,14,21,0],
    '#': [10,10,31,10,31,10,10],
    '@': [14,17,23,21,23,16,15],
    '/': [1,1,2,4,8,16,16],
    chr(92): [16,16,8,4,2,1,1],
    'x': [0,0,17,10,4,10,17],
    '^': [4,10,17,0,0,0,0],
    '%': [17,1,2,4,8,16,17],
    '_': [0,0,0,0,0,0,31],
    '<': [0,2,4,8,4,2,0],
    '>': [0,8,4,2,4,8,0],
    '7': [31,1,2,4,8,8,8],
    '|': [4,4,4,4,4,4,4],
    ',': [0,0,0,0,4,4,8],
    "'": [4,4,8,0,0,0,0],
    ';': [0,4,0,0,4,4,8],
    '~': [0,0,8,21,2,0,0],
    'X': [17,17,10,4,10,17,17],
    '&': [12,18,20,8,21,18,13],
    'M': [17,27,21,21,17,17,17],
    'W': [17,17,17,21,21,21,10],
    '0': [14,17,19,21,25,17,14],
    '1': [4,12,4,4,4,4,14],
    'Y': [17,17,10,4,4,4,4],
    'H': [17,17,17,31,17,17,17],
    'o': [0,0,14,17,17,17,14],
    '!': [4,4,4,4,4,0,4],
}

SCREEN = """#version 430
void main() {
    gl_Position=vec4(vec2((gl_VertexID<<1)&2, gl_VertexID&2)*2.-1.,0.,1.);
}
"""


def star_field():
    """Preserve V3.3 sky coordinates. Only the legacy comparison draws rays."""
    rng=np.random.default_rng(3319)
    rows,cols=H//16,W//12
    field=np.zeros((rows,cols,4),'f')
    positions=rng.choice(cols*88,2350,replace=False)
    values=rng.random((len(positions),2))
    for idx in np.argsort(-values[:,0]):
        y,x=divmod(positions[idx],cols)
        size,phase=values[idx]
        if field[y,x,0]>0:
            continue
        field[y,x]=[size+.001,phase,0.,0.]
        if size>.928 and 0<x<cols-1 and 0<y<rows-1:
            for dy in (-1,0,1):
                for dx in (-1,0,1):
                    if size>field[y+dy,x+dx,0]:
                        field[y+dy,x+dx]=[size+.001,phase,dx,dy]
    return field


class Renderer:
    def __init__(self):
        ctx = self.ctx = gl.create_standalone_context(require=430)
        print(ctx.info['GL_RENDERER'], flush=True)
        def shader(vertex, frag):
            program = ctx.program(vertex_shader=vertex,
                                  fragment_shader=(SRC / frag).read_text())
            return ctx.vertex_array(program, [])
        self.curtains = shader((SRC/'curtain.vert').read_text(), 'curtain.frag')
        self.scene = self.scene_shader(SRC/'scene.frag')
        self.flakes=self.snow_shader(SRC)
        self.stars=ctx.texture((W//12,H//16),4,star_field().tobytes(),dtype='f4')
        self.storm=ctx.texture((W,H),4)
        self.storm_fb=ctx.framebuffer([self.storm])
        with np.load(ROOT/'assets/cells.npz') as data:
            def upload(name):
                array=data[name]
                tex=ctx.texture((W//6,H//8),1 if array.ndim==2 else 4,array.tobytes())
                tex.repeat_x=tex.repeat_y=False
                return tex
            self.reflection=upload('reflection')
            self.ascii=upload('cells')
            self.mask=upload('meta')
            self.pines=[upload(name) for name in ('pineMap','backCells','backMeta')]
        self.light = ctx.texture((W//2,H//2),4,dtype='f2')
        self.light.repeat_x = self.light.repeat_y = False
        self.light_fb = ctx.framebuffer([self.light])
        self.picture = ctx.texture((W,H),4)
        self.fb = ctx.framebuffer([self.picture])
        self.finished = ctx.framebuffer([ctx.texture((W,H),4)])
        self.vignette = shader(SCREEN,'vignette.frag')
        self.vignette.program['picture']=0
        glyphs = np.array([v+[0]*(8-len(v)) for v in (FONT | STROKES).values()],dtype='u1')
        self.font = ctx.texture((8,len(glyphs)),1,glyphs.tobytes(),dtype='u1')
        ctx.blend_func = gl.ONE, gl.ONE

    def snow_shader(self, folder):
        def source(name):
            code=(folder/name).read_text()
            include='#include "crystal.glsl"'
            if include in code:
                code=code.replace(include,(folder/'crystal.glsl').read_text())
            return code
        program=self.ctx.program(vertex_shader=source('snow.vert'),
                                 fragment_shader=source('snow.frag'))
        program['font']=2
        return self.ctx.vertex_array(program, [])

    def scene_shader(self, path):
        program=self.ctx.program(vertex_shader=SCREEN,fragment_shader=path.read_text())
        for unit,name in enumerate(('reflection','lights','font','basinMask','terrain')):
            program[name]=unit
        for unit,name in enumerate(('stars','storm'),5):
            if name in program:
                program[name]=unit
        for unit,name in enumerate(('pineMap','backCells','backMeta'),8):
            if name in program:
                program[name]=unit
        program['lakeHorizon']=HORIZON
        program['fillScale']=1.50  # C in the cell lighting comparison
        return self.ctx.vertex_array(program, [])

    def frame(self, index, scene=None, inspect=False, effects=ALL_EFFECTS, flakes=None, vignette=True):
        if flakes is None:
            flakes=self.flakes
        if scene is None:
            scene=self.scene
        angle = math.tau * index / FRAMES
        for vao in (self.curtains,scene,flakes):
            vao.program['t']=angle
        self.light_fb.use()
        self.light_fb.clear()
        self.ctx.enable(gl.BLEND)
        self.curtains.render(gl.TRIANGLE_STRIP, vertices=4, instances=5400*3)
        self.light.build_mipmaps()
        self.font.use(2)
        if not inspect and 'effects' in scene.program and effects&2:
            # The atlas holds glyph coverage and cell replacement weights for
            # two depth bands. Only the scene shader assigns them any color.
            self.storm_fb.use()
            self.storm_fb.clear()
            self.ctx.blend_equation=gl.MAX
            flakes.render(gl.TRIANGLE_STRIP,vertices=4,instances=2000)
            self.ctx.blend_equation=gl.FUNC_ADD
        self.ctx.disable(gl.BLEND)
        self.fb.use()
        self.reflection.use(0)
        self.light.use(1)
        self.font.use(2)
        self.mask.use(3)
        self.ascii.use(4)
        self.stars.use(5)
        self.storm.use(6)
        if scene is self.scene:
            for unit,texture in enumerate(self.pines,8):
                texture.use(unit)
        if 'inspectWater' in scene.program:
            scene.program['inspectWater']=inspect
        if 'effects' in scene.program:
            scene.program['effects']=effects
        scene.render(vertices=3)
        if inspect or not vignette:
            return self.fb.read(components=4)
        self.finished.use()
        self.picture.use(0)
        self.vignette.render(gl.TRIANGLES,vertices=3)
        return self.finished.read(components=4)


def encode(renderer, mode, cpu):
    preview = mode!='video'
    filename = f'previews/{mode}.mp4' if preview else MOVIE.relative_to(ROOT).as_posix()
    partial = ROOT/filename.replace('.mp4','.partial.mp4')
    opts = (['-c:v','libx264','-preset','fast','-crf','14'] if cpu else
            ['-c:v','h264_nvenc','-preset','p6','-tune','hq','-rc','constqp',
             '-qp','12','-i_qfactor','0.55','-bf','3'] if preview else
            ('-c:v h264_nvenc -preset p7 -tune hq -rc constqp -qp 17 -i_qfactor 0.8 '
             '-bf 3 -b_ref_mode middle -profile:v high -level:v 5.1').split())
    size = '1920:1080' if preview else '3840:2160'
    vf = f'scale={size}:flags=lanczos:out_color_matrix=bt709:out_range=tv,format=yuv420p'
    vf += ',setparams=range=tv:colorspace=bt709:color_primaries=bt709:color_trc=bt709'
    cmd = ['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo',
           '-pix_fmt','rgba','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-an',
           '-vf',vf,*opts,'-g','120' if preview else '300','-color_range','tv',
           '-colorspace','bt709','-color_primaries','bt709',
           '-color_trc','bt709','-movflags','+faststart',str(partial)]
    frames = {'motion': range(-6*FPS,6*FPS), 'highlights': range(30*FPS,46*FPS),
              'video': range(FRAMES)}[mode]
    start = time.monotonic()
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for i,frame in enumerate(frames):
            proc.stdin.write(renderer.frame(frame%FRAMES))
            if i%60==0:
                print(f'{i}/{len(frames)} frames, {time.monotonic()-start:.1f}s',flush=True)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('Encoding failed')
    if not preview:
        # Keep the existing wallpaper in place until validation is complete.
        subprocess.run([sys.executable, str(SRC/'verify.py'), str(partial)],check=True)
        subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(partial),'-f','null','-'],check=True)
    os.replace(partial,ROOT/filename)
    print(f'Wrote {filename} in {time.monotonic()-start:.1f}s')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['bake','still','preview','highlights','video','check'])
    parser.add_argument('--frame',type=int,default=0)
    parser.add_argument('--cpu',action='store_true',help='use x264 for encoding')
    args=parser.parse_args()
    for directory in ['assets','previews','output']:
        (ROOT/directory).mkdir(exist_ok=True)
    if args.mode=='bake':
        with Image.open(ROOT/'assets/landscape.png') as src:
            plate=src.convert('RGBA').resize((W,H),Image.Resampling.LANCZOS)
        layers=separate(plate)
        legend(layers,ROOT/'previews/Source materials.png')
        np.savez_compressed(ROOT/'assets/cells.npz',**bake(plate,layers,FONT))
        return
    renderer=Renderer()
    if args.mode=='still':
        pic=Image.frombytes('RGBA',(W,H),renderer.frame(args.frame)).convert('RGB')
        pic.save(ROOT/f'previews/frame-{args.frame:04}.png',compress_level=2)
        pic.resize((1440,810),Image.Resampling.LANCZOS).save(ROOT/'previews/Aurora Basin.png')
    elif args.mode=='check':
        last=None
        for i in [FRAMES-2,FRAMES-1,0,1,FRAMES]:
            frame=np.frombuffer(renderer.frame(i),'uint8').reshape(-1,4)[:,:3].astype('int16')
            if i==0:
                first=frame
            if i==FRAMES:
                last=first
            if last is not None:
                diff=np.abs(frame-last)
                print(f'Frame {i} | mean difference {diff.mean():.5f} | peak {diff.max()}')
            last=frame
    else:
        encode(renderer,'motion' if args.mode=='preview' else args.mode,args.cpu)


if __name__=='__main__':
    main()
