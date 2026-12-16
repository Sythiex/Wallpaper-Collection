"""Compare the final GPU pass with the reference vignette at matched timestamps."""
import numpy as np
from render import Renderer, ROOT, W, H, FPS, SCREEN

def main():
    r=Renderer()
    source=ROOT/'tests/reference/vignette.frag'
    prog=r.ctx.program(vertex_shader=SCREEN,fragment_shader=source.read_text())
    prog['mode']=1
    prog['picture']=0
    reference=r.ctx.vertex_array(prog,[])
    for second in (0,12,30,36,40,49,59):
        frame=r.frame(second*FPS)
        r.finished.use()
        r.picture.use(0)
        reference.render(vertices=3)
        assert frame==r.finished.read(components=4),second
        base=np.frombuffer(r.fb.read(components=4),'u1').reshape(H,W,4)
        new=np.frombuffer(frame,'u1').reshape(H,W,4)
        assert np.array_equal(base[1064:1096,1904:1936],new[1064:1096,1904:1936])
        assert new[:200,:200,:3].mean()<base[:200,:200,:3].mean()
        assert new[-200:,-200:,:3].mean()<base[-200:,-200:,:3].mean()
    print('Passed center and corner checks at seven times.')
    print('All seven raw frames matched the reference vignette exactly.')

if __name__=='__main__':
    main()

