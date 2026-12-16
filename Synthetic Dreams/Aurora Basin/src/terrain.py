"""Build the two-resolution ASCII terrain once, in the camera's rest pose."""
import numpy as np
from materials import W,H,FOREST,MOUNTAIN,PINE,ROCK,SNOW

# Additional strokes for shelves, forks, trunks and broken rock.
STROKES = {
    '♠':[4,4,14,4,14,14,31,4], '↑':[4,14,21,4,4,4,4,4],
    'Λ':[4,4,14,10,10,17,17,4], '⋀':[4,14,4,14,21,14,21,4],
    'A':[4,10,17,17,31,17,17], 'V':[17,17,17,17,10,10,4],
    'T':[31,4,4,4,4,4,4], 'I':[14,4,4,4,4,4,14],
    'L':[16,16,16,16,16,16,31], 'F':[31,16,16,30,16,16,16],
    'J':[7,2,2,2,2,18,12], 'Z':[31,1,2,4,8,16,31],
    '[':[14,8,8,8,8,8,14], ']':[14,2,2,2,2,2,14],
    '(': [2,4,8,8,8,4,2], ')':[8,4,2,2,2,4,8],
    'v':[0,0,0,17,17,10,4], 'i':[4,0,12,4,4,4,14],
    'r':[0,0,22,25,16,16,16], 'j':[2,0,6,2,2,18,12],
    'z':[0,0,31,2,4,8,31], 'n':[0,0,22,25,17,17,17],
    'm':[0,0,26,21,21,21,21], 't':[8,8,30,8,8,9,6],
    '$':[4,15,20,14,5,30,4], 'S':[15,16,16,14,1,1,30],
    'N':[17,25,25,21,19,19,17], 'K':[17,18,20,24,20,18,17],
    'b':[16,16,22,25,17,17,30], 'd':[1,1,13,19,17,17,15],
    'B':[30,17,17,30,17,17,30], '8':[14,17,17,14,17,17,14],
    '╱':[1,1,2,4,8,16,32,32], '╲':[32,32,16,8,4,2,1,1],
    '│':[4]*8, '║':[10]*8, '─':[0,0,0,63,0,0,0],
    '╴':[0,0,0,60,0,0,0], '╶':[0,0,0,15,0,0,0],
    '┬':[0,0,0,63,4,4,4,4], '┴':[4,4,4,63,0,0,0],
    '┤':[4,4,4,60,4,4,4,4], '├':[4,4,4,7,4,4,4,4],
    '░':[34,0,8,0,34,0,8,0], '▒':[21,42]*4,
    '▓':[55,29,59,46]*2, '▀':[63,63,63,63,0,0,0,0],
    '▄':[0,0,0,0,63,63,63,63], '▌':[56]*8, '▐':[7]*8,
    '◢':[0,1,1,3,7,15,31,63], '◤':[63,62,60,56,48,32,32,0],
    '◣':[0,32,32,48,56,60,62,63], '◥':[63,31,15,7,3,1,1,0]
}

# Soft preferences. A strong match to local geometry can override any palette.
PALETTES = [
    "YxXvV*/\\^+<>()r╱╲│",    # evergreen boughs
    "│║|I!i1YjT├┤",            # trunks
    "╱╲/\\^A<>%#XxNK",       # mountain facets
    "#*░▒╱╲/\\=-~^%",       # bright snow
    "._-=~:─╴╶╱╲%#",           # shaded banks and rocks
    "♠↑Λ⋀|iY!^A*/\\X",           # distant firs
]


def match_font(font):
    glyphs=font | STROKES
    bits=np.array([v+[0]*(8-len(v)) for v in glyphs.values()],dtype='uint8')
    masks=((bits[:,:,None]>>np.arange(5,-1,-1))&1).reshape(-1,48).astype('f')
    centered=masks-masks.mean(1,keepdims=True)
    templates=centered/np.linalg.norm(centered,axis=1,keepdims=True)
    # The double angle treats opposite ends of a stroke as the same direction.
    angles={'╱':-1.,'/':-1.,'╲':1.,chr(92):1.,'─':0.,'-':0.,'=':0.,
            '_':0.,'~':0.,'│':np.pi/2,'|':np.pi/2,'║':np.pi/2,'I':np.pi/2}
    axis=np.array([[np.cos(2*angles[c]),np.sin(2*angles[c])] if c in angles else [0.,0.]
                   for c in glyphs],dtype='f')
    preference=np.array([[c in p for c in glyphs] for p in PALETTES],dtype='f')
    return masks,templates,axis,preference


def fit(samples, labels, font, seed):
    """Choose a glyph for each 6 by 8 patch, then solve for its two colors."""
    masks,templates,axis,preference=font
    n=len(samples)
    alpha=samples[:,:,3:4]/255.
    coverage=alpha.mean(axis=1)
    mean=samples[:,:,:3].mean(axis=1)/np.maximum(coverage,.001)
    tone=mean@np.array([.24,.57,.19],'f')
    # Premultiplied taps. Give partial silhouettes a strong, explicit contour.
    rgb=samples[:,:,:3]+(1.-alpha)*mean[:,None,:]
    y=rgb@np.array([.24,.57,.19],'f')+alpha[:,:,0]*65.
    centered=y-y.mean(axis=1,keepdims=True)
    rms=np.sqrt((centered**2).mean(axis=1))
    patch=centered.reshape(n,8,6)
    dy,dx=np.gradient(patch,axis=(1,2))
    # Structure tensor. Its minor eigenvector runs along the edge.
    direction=np.stack(((dy*dy-dx*dx).mean((1,2)),(-2*dx*dy).mean((1,2))),axis=1)
    direction/=((dx*dx+dy*dy).mean((1,2))+5)[:,None]
    # Vote only with the covered part of the cell. Transparent and water
    # pixels have zero weight, including when they share a cell with a branch.
    votes=np.stack([(labels==tag).sum(1) for tag in (PINE,MOUNTAIN,ROCK,SNOW,FOREST)],axis=1)
    material=np.array([0,2,4,3,5])[votes.argmax(1)]
    material[(material==0)&(direction[:,0]<-.52)&(tone<68)]=1
    far=material==5
    # Local shape and directional agreement dominate on ridges. Flat cells
    # rely more on density and material. The tiny seeded tie-break never moves.
    scale=np.linalg.norm(centered,axis=1,keepdims=True)
    score=(centered/(scale+34))@templates.T
    score+=.23*(direction@axis.T)+.15*preference[material]
    score[far]=.54*score[far]+.40*preference[5]
    target=np.clip(.075+tone*.0023,.08,.52)
    density=masks.mean(axis=1)
    score-=.53*np.abs(target[:,None]-density)
    # Reserve solid wedges and half cells for definite, high-contrast edges.
    score[:,-8:]-=.275-.14*np.clip((rms[:,None]-18)/32,0.,1.)
    tie=np.random.default_rng(seed).uniform(-1,1,score.shape).astype('f')
    score+=tie*(.038+.086*np.exp(-rms[:,None]/8.))
    # In ink-only mode stroke count now controls the apparent brightness.
    score-=1.55*np.abs((.17+.26*np.minimum(1.,tone/155.))[:,None]-density)
    score[:,-8:]=-10
    index=score.argmax(axis=1)
    return index,rms,coverage[:,0],np.clip(mean,0,255).astype('uint8')


def grid(a,step):
    rows,cols=H//(8*step),W//(6*step)
    return a.reshape(rows,8*step,cols,6*step,4).transpose(0,2,1,3,4)


def cell_data(layers,font):
    """Fit whole characters. Export a single record per 6x8 address, with
    four identical records for each large 12x16 glyph. No photograph texels."""
    def average(image):
        return grid(image,1).mean((2,3)).round().astype('uint8')

    image=layers.image.copy()
    coverage=layers.coverage.copy()
    coverage[layers.shader[:,:,0]>=128]=0
    image[:,:,:3]=(image[:,:,:3].astype('f')*(coverage/np.maximum(image[:,:,3].astype('f'),1))[:,:,None]).astype('uint8')
    image[:,:,3]=coverage
    water,woods,mist,shadow=average(layers.shader).transpose(2,0,1)
    # Make one material decision for an entire character, including at the
    # shoreline and on tree tips. No antialiased cutout through a glyph.
    reflection=average(layers.image)
    dry=average(image)
    wet=water>=128
    solid=(dry[:,:,3]>=116) & ~wet
    reflection[:,:,:3]=np.where(wet[:,:,None],reflection[:,:,:3],dry[:,:,:3])
    reflection[:,:,3]=np.where(wet,255,dry[:,:,3])
    meta=np.stack((wet*255,(woods>=128)*255,mist,shadow),axis=-1).astype('uint8')
    cells=np.zeros_like(meta)
    flags=np.zeros_like(meta[:,:,0])
    font=match_font(font)
    fine=None
    for step in (2,1):
        tiles=grid(image,step)
        tags=layers.labels.reshape(tiles.shape[0],8*step,tiles.shape[1],6*step).transpose(0,2,1,3)
        if step==2:
            active=tiles[:,:,:,:,3].max((2,3))>0
            fine=np.zeros_like(active)
        else:
            active=np.repeat(np.repeat(fine,2,axis=0),2,axis=1)&solid
        iy,ix=np.where(active)
        for start in range(0,len(iy),4096):
            i,j=iy[start:start+4096],ix[start:start+4096]
            taps=tiles[i,j].astype('f')
            if step==2:
                taps=taps.reshape(-1,8,2,6,2,4).mean((2,4))
            labels=tags[i,j].reshape(len(i),-1)
            index,rms,cover,mean=fit(taps.reshape(-1,48,4),labels,font,start+step)
            if step==2:
                fine[i,j]=(cover<.99)|(rms>20)|(labels==FOREST).any(1)
            for y in range(step):
                for x in range(step):
                    a,b=i*step+y,j*step+x
                    cells[a,b,:3]=mean
                    cells[a,b,3]=index
                    flags[a,b]=2*((labels==SNOW).mean(1)>.45)+4*(step==1)
    near=layers.near.reshape(H//8,8,W//6,6).mean((1,3))>=.5
    flags |= near.astype('uint8')
    flags |= solid.astype('uint8')*8
    meta[:,:,1]=flags+16*(woods>=128).astype('uint8')
    return dict(cells=cells,meta=meta,reflection=reflection)
