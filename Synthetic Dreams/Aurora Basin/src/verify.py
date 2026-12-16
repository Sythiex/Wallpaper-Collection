"""Inspect the delivered MP4, including decoded frames around its loop point."""
import json
import subprocess
import numpy as np
import sys
from pathlib import Path
from render import MOVIE, W, H, FPS, SECONDS, FRAMES

movie = Path(sys.argv[1]) if len(sys.argv)>1 else MOVIE
metadata = json.loads(subprocess.check_output([
    'ffprobe','-v','error','-show_streams','-of','json',str(movie)]))
stream, = metadata['streams']
for key in ['codec_name','width','height','pix_fmt','avg_frame_rate','duration','nb_frames','bit_rate']:
    print(key,stream[key])
assert stream['codec_name']=='h264' and stream['pix_fmt']=='yuv420p'
assert (stream['width'],stream['height'])==(W,H)
assert stream['avg_frame_rate']==f'{FPS}/1'
assert int(stream['nb_frames'])==FRAMES and float(stream['duration'])==SECONDS


def luma(offset):
    data = subprocess.check_output([
        'ffmpeg','-v','error','-ss',str(offset),'-i',str(movie),
        '-frames:v','6','-vf','extractplanes=y','-f','rawvideo','-'])
    return np.frombuffer(data,'uint8').reshape(6,H,W)


before = luma(SECONDS-6/FPS)
after = luma(0)
frames = [*before,*after]
errors = [np.abs(a.astype('int16')-b).mean() for a,b in zip(frames,frames[1:])]
print('Mean absolute luma change over 11 steps across the loop')
print(' '.join(f'{e:.4f}' for e in errors))
print('Seam / median',round(errors[5]/np.median(errors),3))
assert 0 < errors[5] < 2*np.median(errors), 'Check for a held frame or discontinuity'
