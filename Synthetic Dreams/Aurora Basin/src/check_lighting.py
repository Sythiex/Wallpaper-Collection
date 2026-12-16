"""Compare the combined lighting with the isolated reference effects."""
import numpy as np
from render import ROOT, Renderer, W, H, FPS, BASE_EFFECTS, VIOLET, BRANCH_LIGHT


def main():
    r=Renderer()
    current=r.scene
    reference=r.scene_shader(ROOT/'tests/reference/lighting.frag')
    # Compare both lighting contributions to the underlying scene, including
    # any antialiased pixels where a branch overlaps a distant mountain.
    for sec in (0,16,30,34,36,40,44,57):
        def sample(shader,mode):
            r.scene=shader
            if shader is reference:
                shader.program['study']=mode
                bits=BASE_EFFECTS
            else:
                bits=BASE_EFFECTS | mode
            raw=r.frame(sec*FPS,effects=bits,vignette=False)
            return np.frombuffer(raw,'u1').reshape(H,W,4)[:,:,:3].astype('i2')
        # Skip alpha and check the entire scene including open water and sky.
        base,a,b=[sample(reference,i) for i in (0,1,2)]
        both=sample(current,VIOLET|BRANCH_LIGHT)
        peak=np.abs(both-(a+b-base)).max()
        assert peak<=2, (sec,peak)
        print(f'{sec}s   A and B combined, maximum channel error {peak}',flush=True)
        if sec in (36,40):
            assert np.max(a-base)>22 and np.max(b-base)>30
        assert np.abs(both[1380:2016,948:2688]-base[1380:2016,948:2688]).max()<=1


if __name__=='__main__':
    main()
