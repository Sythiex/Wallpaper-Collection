"""Large terrain characters, matched treeline and six fitted foreground pines."""
import numpy as np

from materials import W,H,projection,SNOW
from terrain import grid,match_font,fit,cell_data,STROKES


def bake(plate,layers,font):
    # Keep the original random tie breaks for cells already at the desired scale.
    base=cell_data(layers,font)
    large=large_grid(layers,base,font)
    forest=bank(layers,large,font)
    result=separate_pine(plate,forest,large,font)
    result['reflection']=base['reflection']
    return result


def large_grid(layers,base,font):
    step=2
    # Preserve identical glyphs wherever the old scale was already correct.
    cells,meta=base['cells'].copy(),base['meta'].copy()
    flags=meta[:,:,1]
    dry=(flags&8)!=0
    fine=(flags&4)!=0
    # The forest pass resolves its boundary. Keep fine shoreline and sky cutouts.
    eligible=dry&fine&((flags&16)==0)
    change=eligible.reshape(H//16,2,W//12,2).all((1,3))
    image=layers.image.copy()
    alpha=layers.coverage.copy()
    alpha[layers.shader[:,:,0]>=128]=0
    image[:,:,:3]=(image[:,:,:3].astype('f')*(alpha/np.maximum(image[:,:,3].astype('f'),1))[:,:,None]).astype('uint8')
    image[:,:,3]=alpha
    tiles=grid(image,step)
    tags=layers.labels.reshape(H//(8*step),8*step,W//(6*step),6*step).transpose(0,2,1,3)
    font=match_font(font)
    iy,ix=np.where(change)
    for start in range(0,len(iy),4096):
        i,j=iy[start:start+4096],ix[start:start+4096]
        taps=tiles[i,j].astype('f')
        taps=taps.reshape(-1,8,2,6,2,4).mean((2,4))
        labels=tags[i,j].reshape(len(i),-1)
        index,_,_,mean=fit(taps.reshape(-1,48,4),labels,font,start+step)
        for y in range(step):
            for x in range(step):
                a,b=i*step+y,j*step+x
                cells[a,b,:3]=mean
                cells[a,b,3]=index
                flags[a,b]=(flags[a,b]&249)+2*((labels==SNOW).mean(1)>.45)
    assert np.array_equal(flags&249,base['meta'][:,:,1]&249)
    return dict(cells=cells,meta=meta)


def bank(layers,large,font):
    # Always resolve mixed forest / mountain tiles as one glyph, including
    # the final row of trees. Leave the water mask and forest edge intact.
    cells,meta=large['cells'].copy(),large['meta'].copy()
    flags=meta[:,:,1]
    forest=flags&16!=0
    patches=forest.reshape(H//16,2,W//12,2)
    ii,jj=np.where(patches.any((1,3)))
    image=grid(layers.image,2)
    tags=layers.labels.reshape(H//16,16,W//12,12).transpose(0,2,1,3)
    taps=image[ii,jj].astype('f').reshape(-1,8,2,6,2,4).mean((2,4))
    n,_,_,mean=fit(taps.reshape(-1,48,4),tags[ii,jj].reshape(-1,192),match_font(font),2)
    trees=patches[ii,:,jj,:].sum((1,2))>=2
    for dy in range(2):
        for dx in range(2):
            y,x=ii*2+dy,jj*2+dx
            cells[y,x,:3]=mean
            cells[y,x,3]=n
            flags[y,x]=(flags[y,x]&9)+16*trees
            meta[y,x,2]*=~trees
    return dict(cells=cells,meta=meta)

# Number of cells to the left and right of the trunk, from the tip down.
CROWN=[[0,0], [1,1], [1,1], [2,2], [1,1], [2,2], [3,2],
       [2,3], [3,2], [4,4], [2,2], [4,4], [5,3], [3,5],
       [6,4], [4,5], [6,6], [3,4], [7,7], [5,5], [6,6],
       [8,7], [6,7], [5,6], [9,9], [6,7], [7,7], [9,9],
       [9,7]]

# Coordinates below use the 320 x 135 display grid. A half cell can belong
# to another material at a silhouette, so ownership lives on the 640 x 270 map.
def line(y,points):
    return np.interp(y,*zip(*points))

def masks(meta):
    y,x=(np.indices((270,640))+.5)/2
    near=(meta[:,:,1]&9)==9
    dry=(meta[:,:,1]&8)!=0
    tree=np.zeros(x.shape,'u1')
    # Left bank. Follow the snow surface under the three trunks.
    ground=line(x,[(0,74),(8,74.8),(15,75),(18,79.5),(21,79),
                   (23,75.5),(31,76),(35,77),(38,79),(43,81),
                   (49,81.5),(55,83.5),(61,87),(68,89)])
    left=dry&(x<70)&(y<ground)&(near|((y<65)&(x<70)))
    split=line(y,[(0,36),(40,38),(45,40),(54,36),(60,38),(70,36),(80,34)])
    tree[left]=1
    tree[left&(x>split)&(y>=21)]=2
    tree[left&(x>line(y,[(37,54),(53,52),(65,51),(78,50)]))&(y>=39)]=3
    # The tall right pine starts with the exact hand-drawn V3.4C crown.
    for row,(left_width,right_width) in enumerate(CROWN):
        r=56+row
        span=(x>=307-left_width)&(x<308+right_width)
        tree[span&(np.floor(y)==r)&near]=4
    # The entire lower skirt, through the last row above the snow bank.
    foot=line(x,[(292,103),(295,105),(300,104),(303,103),
                 (307,102),(310,101),(316,99),(320,98)])
    tree[near&(x>=291)&(y>=81)&(y<foot)]=4
    # The small pines overlap the tall pine on its lower left. Leave the
    # snow cap of the boulder at their feet in the landscape.
    snow=line(x,[(260,120),(264,115),(267,112),(270,113),(273,113),
                 (278,112),(284,110.5),(288,108),(295,105),(300,104)])
    short=near&(y>91)&(y<snow)&(x>260)&(x<line(y,[(91,290),(98,293),(104,298),(110,299)]))
    tree[short&(x<280.5)]=5
    tree[short&(x>=280.5)]=6
    return tree

def underlay(cells,meta,tree):
    # Extend the nearest visible stationary material under either side of
    # the tree. A lateral gust reveals at most two columns of small cells.
    background,flags=cells.copy(),meta.copy()
    for row in range(len(tree)):
        src=np.flatnonzero(tree[row]==0)
        dest=np.flatnonzero(tree[row]!=0)
        if not len(dest): continue
        nearest=src[np.abs(dest[:,None]-src).argmin(1)]
        background[row,dest]=cells[row,nearest]
        flags[row,dest]=meta[row,nearest]
    return background,flags


def separate_pine(plate,data,large,font):
    glyphs=list(font|STROKES)
    cells,meta=data['cells'].copy(),data['meta'].copy()
    raw,_,_=projection(plate)
    tones=grid(raw,2).mean((2,3))
    def put(y,x,symbol,rgb,flags):
        a=np.s_[y*2:y*2+2,x*2:x*2+2]
        cells[a]=[*np.clip(rgb,0,255).astype('u1'),glyphs.index(symbol)]
        meta[a]=[0,flags,0,0]
    # Restore the distant slope through the old straight near-bank mask.
    # Vary hue and compress contrast across the receding trees.
    for y in range(63,83):
        for x in range(262,320):
            is_tree=meta[2*y,2*x,1]&16
            across=x>=294 and y>=round(np.interp(x,[294,298,304,314,319],[67,67,66,65,65]))
            if not(is_tree or across): continue
            if y>80 and x>=297: continue
            rng=(x*73+y*37+x*y*7)%101
            k=glyphs[cells[2*y,2*x,3]]
            if across or k not in r'♠↑Λ⋀|iY!^A*/\X':
                k='iYΛ♠!|↑⋀iY'[rng%10]
            blend=np.clip((x-262)/30,0,1)
            tone=tones[y,x,:3].astype(float)
            tint=tone*.59+np.array([19,36,53])
            if across and y<81:
                # Carry the atmosphere across to the right edge of the view.
                mountain=np.clip((79-y)/10,0,1)
                tint+=mountain*np.array([5,10,15])
            tint*=.95+.09*rng/101
            original=cells[2*y,2*x,:3]
            put(y,x,k,tint*blend+original*(1-blend),24)
    # Reserve the crown silhouette over the receding hillside. Keep the
    # same cell fitting through the whole tree, including below the lake line.
    for row,(left,right) in enumerate(CROWN):
        y=56+row
        for x in range(307-left,308+right):
            if x!=307 and row<7 and tones[y,x,1]<12:
                continue
            meta[y*2:y*2+2,x*2:x*2+2]=[0,9,0,0]
    tree=masks(meta)
    pine=tree==4
    cells[pine]=large['cells'][pine]
    meta[pine,1]=9+(large['meta'][pine,1]&6)
    # Fill a transparent source sample at the tip with a small fork.
    cells[pine&(cells[:,:,1]==0)]=[14,26,43,glyphs.index('Y')]
    back_cells,back_meta=underlay(cells,meta,tree)
    return dict(cells=cells,meta=meta,pineMap=tree,backCells=back_cells,backMeta=back_meta)

