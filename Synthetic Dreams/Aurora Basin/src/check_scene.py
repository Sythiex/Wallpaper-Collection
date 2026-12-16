"""Check the six tree masks, stationary ridge and reference pine layout."""
import numpy as np
from PIL import Image
from render import ROOT, Renderer, W, H, FPS, FONT, STROKES, BASE_EFFECTS


def verify_motion(renderer,shader,tree):
    # Compare identical instants. Moving light, haze and falling flakes are
    # identical in the reference pass, so only displaced geometry differs.
    # Use the exposed summit to the right of the tree and the hill below.
    rows,cols=np.indices((270,640))
    ridge=(cols>=626)&(rows>=121)&(rows<=132)
    assert not tree[ridge].any()
    crown=(cols>=608)&(cols<618)&(rows>=114)&(rows<125)
    def sample(frame,pinned):
        shader.program['pinCrowns']=pinned
        raw=renderer.frame(frame,scene=shader)
        return np.frombuffer(raw,'u1').reshape(H,W,4)[896:1072,3600:,:3].astype('i2')
    def crop(m):
        return m[112:134,600:].repeat(8,0).repeat(6,1)
    moved=[]
    for i in [0,165,315,540,765,870,1050,1275,1485,1620]:
        delta=np.abs(sample(i,False)-sample(i,True))
        assert delta[crop(ridge)].max()==0, i
        moved.append(int(np.any(delta[crop(crown)]>1,axis=1).sum()))
    assert min(moved)>0
    print('Zero change on right ridge. Moving crown pixel counts',moved,flush=True)
    shader.program['pinCrowns']=False

def main():
    with np.load(ROOT/'assets/cells.npz') as data:
        cells, meta = data['cells'], data['meta']
        assert cells.shape == meta.shape == data['reflection'].shape == (H//8,W//6,4)
        assert cells[:,:,3].max() < len(FONT | STROKES)
        flags = meta[:,:,1]
        forest = (flags & 16) != 0
        fine = (flags & 4) != 0
        dry = (flags & 8) != 0
        assert not (forest & fine).any()
        assert not (dry & (meta[:,:,0] > 0)).any()
        assert forest[:,210:440].any() and forest[:,600:].any()
        tree=data['pineMap']
        assert np.array_equal(np.unique(tree),np.arange(7))
        assert np.all(tree[112:200,614:616]==4)
        assert np.all(dry[tree!=0])
        assert data['backMeta'].shape == data['backCells'].shape == cells.shape
        print(f'Forest addresses {forest.sum()}, large terrain coverage {(dry & ~fine).sum()/dry.sum():.1%}')

    renderer=Renderer()
    verify_motion(renderer,renderer.scene,tree)
    raw=renderer.frame(29*FPS,effects=BASE_EFFECTS,vignette=False)
    pic = Image.frombytes('RGBA',(W,H),raw).convert('RGB')
    with Image.open(ROOT/'tests/reference/pines.png') as reference:
        diff = np.abs(np.asarray(pic).astype('i2') - np.asarray(reference.convert('RGB')))
    print('Baseline difference from the approved pine layout',diff.max())
    assert diff.max() <= 1


if __name__ == '__main__':
    main()
