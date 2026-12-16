"""Fixed-camera landscape segmentation in screen space, shared by the CPU and GPU."""
from dataclasses import dataclass
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W,H = 3840,2160
HORIZON=.618
VIEW=(696/941,1.13)
SKY, MOUNTAIN, FOREST, WATER, PINE, ROCK, SNOW = range(7)
NAMES=('Open sky','Mountain','Far forest','Water','Near pines','Rocks','Snow')
COLORS=np.array([[9,17,39],[106,99,181],[31,140,113],[39,114,185],
                 [127,219,161],[194,118,71],[213,239,255]],dtype='uint8')
# Landscape coordinates. Control points describe the envelope, not a straight horizon.
TREELINE=[(0,601),(355,601),(389,604),(434,605),(473,609),(512,609),
          (552,612),(590,616),(632,622),(670,628),(709,634),(741,635),
          (774,633),(817,630),(850,631),(880,633),(918,630),(958,640),
          (996,647),(1032,652),(1080,660),(1120,661),(1156,656),
          (1198,648),(1240,652),(1280,659),(1320,651),(1364,637),(1400,619),
          (1440,601),(1480,584),(1510,574),(1550,567),(1672,561)]
FAR_BANK=[(0,696),(432,696),(549,695),(787,695),(940,694),(1118,693),
          (1282,694),(1404,695),(1672,695)]
LEFT_BANK=[(0,814),(37,810),(86,807),(118,799),(178,797),(215,791),
           (253,790),(290,782),(317,779),(348,778),(374,771)]
# Solid edges in local 4K coordinates at (2640,1320). The two near
# boulders meet water below their caps. A small gap remains between them.
BOULDERS=[
 [(78,801),(94,781),(106,750),(119,726),(135,708),(150,697),
  (172,686),(196,681),(211,681),(231,685),(253,696),(266,710),
  (282,732),(296,770),(305,800),(287,844),(110,844),(97,821)],
 [(298,707),(310,673),(323,646),(340,623),(362,604),(384,593),
  (405,590),(425,592),(449,604),(463,618),(477,637),(493,673),
  (366,765),(333,765),(315,750)],
 [(281,844),(310,802),(325,790),(351,777),(375,742),(393,719),
  (420,698),(449,682),(491,671),(515,658),(560,626),(629,579),
  (696,539),(745,511),(800,485),(856,452),(1049,304),(1201,230),(1201,844)]
]
SIDE=[(0,1539),(692,1541),(704,1546),(722,1539),(733,1527),
      (746,1537),(751,1524),(762,1532),(772,1520),(799,1507),(820,1503),(941,1503)]


def interp(x,knots):
    return np.interp(x,*zip(*knots)).astype('f')


def smooth(a):
    z=np.clip(a,0.,1.)
    return z*z*(3.-2.*z)


def projection(plate):
    # Exact texel centers for textureLod(land,camera(uv),0.).
    d=(np.arange(H)+.5)/H-HORIZON
    v=VIEW[0]+d*np.where(d<0,VIEW[1],(1-VIEW[0])/(1-HORIZON))
    source=v*H-.5
    weights=(source%1).astype('f')[:,None,None]
    rows=np.floor(source).astype(int)
    raw=np.asarray(plate.convert('RGBa'))
    image=(raw[rows]*(1-weights)+raw[np.minimum(rows+1,H-1)]*weights).astype('uint8')
    return image, ((np.arange(W)+.5)*1672/W-.5).astype('f'), (v*941-.5).astype('f')


def near_bank(rgb, x, y):
    # A narrow trimap around each tree constrains the color-based key to
    # areas where branches actually cross the water. Snow and dark needles
    # depart from the smooth blue reflection in opposite directions.
    red,green,blue=rgb.astype('f').transpose(2,0,1)
    tone=green*.55+red*.29+blue*.16
    local=np.asarray(Image.fromarray(tone.astype('uint8')).filter(ImageFilter.GaussianBlur(5)))
    residual=np.abs(tone-local)
    crest=interp(y,[(732,2),(745,6),(758,12),(770,21),(782,27),(801,40),
                    (816,53),(837,61),(858,67),(889,65)])
    first=np.abs(x-(1426-.085*(y-740)))<crest
    second=np.abs(x-1499)<np.maximum(3,(y-743)*.53+3)
    third=(x>interp(y,SIDE)-9)
    envelope=((first & (y>737)) | (second & (y>744)) |
              ((x>1460)&(x<1494)&(y>793)) | third)
    # In the upper section the water reflects dark trees. Below, it reflects snow.
    deep=smooth((y-748)/34)
    dark=(47+36*deep-blue)/10
    pale=(red-54-16*deep)/12
    neutral=(30+20*deep-(blue-red))/10
    signal=np.maximum.reduce([dark,pale,neutral,(residual-13)/8])
    opacity=smooth(.5+signal)*envelope
    # Protect interior areas on the right and remove isolated specks.
    opacity=np.maximum(opacity,smooth((x-interp(y,SIDE)-10)/3))
    brush=Image.fromarray(np.uint8(255*opacity)).filter(ImageFilter.MedianFilter(3))
    opacity=np.asarray(brush,dtype='f')/255.
    interior=(y>interp(x,[(1344,915),(1370,870),(1392,849),(1410,839),
              (1430,839),(1451,846),(1470,837),(1500,811),(1536,761),(1563,725)]))
    interior&=(x>=1368)
    interior|=(x>interp(y,[(687,1565),(719,1554),(750,1544),(763,1533),(803,1519)]))
    return np.maximum(opacity,interior)


def water_pixels(image,x,y):
    xx,yy=x[None,:],y[:,None]
    water=smooth((yy-interp(xx,FAR_BANK)+.24)/.48)
    # The foreground rocks are independent of the branches overhanging them.
    left=(xx<interp(yy,[(695,354),(720,359),(730,346),(740,360),(751,367),(771,374)]))
    left &= yy<interp(xx,LEFT_BANK)
    water[left]=0
    solid=Image.new('L',(1200,840))
    pen=ImageDraw.Draw(solid)
    for points in BOULDERS:
        pen.polygon(points,255)
    rocks=np.zeros((H,W),bool)
    rocks[1320:,2640:]=np.array(solid)>0
    water[rocks]=0
    rows=slice(np.searchsorted(y,687),np.searchsorted(y,905))
    cols=slice(np.searchsorted(x,1344),W)
    water[rows,cols]*=1-near_bank(image[rows,cols,:3],xx[:,cols],yy[rows,:])
    # Feather in output pixels, after projection. Contact shadow is separate
    # from alpha, and exists only along the water side of a solid bank.
    plane=Image.fromarray(np.uint8(255*water)).filter(ImageFilter.GaussianBlur(.62))
    feet=(left & (yy>=interp(xx,LEFT_BANK)-6)) | (rocks & (yy>906) & (xx<1369))
    occlusion=Image.fromarray(np.uint8(255*feet)).filter(ImageFilter.GaussianBlur(6))
    return np.asarray(plane),np.asarray(occlusion),rocks


def forest_edge(image,x,y):
    # Snap the hand-traced canopy to the strongest nearby fall in brightness.
    # On low-contrast rock the guide carries more weight than the derivative.
    guide=np.searchsorted(y,interp(x,TREELINE))
    gy=image[:,:,1].astype('f')
    offsets=np.arange(-14,15)[:,None]
    rows=guide+offsets
    xx=np.arange(W)
    drop=gy[rows-4,xx]-gy[rows+4,xx]
    snapped=rows[(np.clip(drop,0,70)-np.abs(offsets)*2.3).argmax(0),xx]
    # Build irregular clusters of upright conifers seated on that contour.
    rng=np.random.default_rng(53)
    tops=snapped.astype('f')+5
    start=0
    while start<W:
        width=int(rng.integers(3,10))
        end=min(W,start+width)
        f=np.abs((np.arange(start,end)-start+.5)/width-.5)*2
        apex=snapped[start:end].mean()-rng.uniform(2,16)
        tops[start:end]=np.minimum(tops[start:end],apex+f*rng.uniform(11,22))
        start=end
    # Stagger taller tips along the skyline. A second band of nearer
    # crowns breaks up the vertical stroke pattern over the distant trees.
    tones=Image.new('L',(W,H),128)
    draw=ImageDraw.Draw(tones)
    for layer in range(2):
        for x in range(815,3520,10 if layer==0 else 16):
            cx=x+int(rng.integers(-4,5))
            height=int(rng.uniform(22,59) if not layer else rng.uniform(34,92))
            peak=int(guide[cx]+(rng.uniform(-26,12) if not layer else rng.uniform(15,91)))
            shade=int(rng.uniform(54,134))
            for tier in range(5):
                a=tier/5
                w=max(1,int(height*(.028+.111*a)))
                p=peak+int(height*.16*tier)
                q=p+int(height*.35)
                draw.polygon([(cx,p),(cx-w,q),(cx+w,q)],shade)
                draw.line([(cx,p),(cx-w,q)],shade+40)
                if not layer:
                    xs=np.arange(cx-w,cx+w+1)
                    tops[xs]=np.minimum(tops[xs],p+(q-p)*np.abs(xs-cx)/w)
    return tops,guide,np.asarray(tones)


@dataclass
class Layers:
    image: np.ndarray
    labels: np.ndarray
    shader: np.ndarray
    coverage: np.ndarray
    near: np.ndarray


def separate(plate):
    image,x,y=projection(plate)
    xx,yy=x[None,:],y[:,None]
    water,shadow,rocks=water_pixels(image,x,y)
    tops,guide,tones=forest_edge(image,x,y)
    mid=(xx>interp(yy,[(0,346),(600,358),(695,351)])) & (xx<interp(yy,[(0,1557),(552,1552),(695,1539)]))
    distance=np.arange(H,dtype='f')[:,None]-guide[None,:]
    forest=mid & (np.arange(H)[:,None]>=tops) & (yy<interp(xx,FAR_BANK)-6)
    mountain=mid & ~forest & (yy<interp(xx,FAR_BANK)-6)
    rock=rocks | ((xx<375)&(yy>613+xx*.30))
    labels=np.full((H,W),PINE,'uint8')
    labels[mid & (yy<interp(xx,FAR_BANK))]=ROCK
    labels[mountain]=MOUNTAIN
    labels[rock]=ROCK
    labels[image[:,:,1]>95]=SNOW
    labels[forest]=FOREST
    # Place the extra tree tips above the old contour without inheriting
    # the bright mountain snow from those pixels.
    tint=image[forest,:3].astype('f')
    cap=smooth((15-distance[forest])/19)[:,None]
    tint=tint*(1-cap)+np.minimum(tint,[25,48,81])*cap
    image[forest,:3]=np.clip(tint*(.41+tones[forest,None]/211.),0,255).astype('uint8')
    labels[water>=128]=WATER
    labels[image[:,:,3]<128]=SKY
    # R water, G forest, B distance-weighted mountain mist, A contact shadow.
    shader=np.empty((H,W,4),'uint8')
    shader[:,:,0]=water
    shader[:,:,1]=forest*255
    shader[:,:,2]=(255*mountain*np.exp(-((distance+6)/78)**2)).astype('uint8')
    shader[:,:,3]=shadow
    coverage=(image[:,:,3].astype('f')*(1-water.astype('f')/255)).round().astype('uint8')
    # Foreground snow caps share their depth with rocks and pines.
    near=(~mid | rock | (yy>interp(xx,FAR_BANK))) & (water<128)
    return Layers(image,labels,shader,coverage,near)


def legend(layers,path):
    out=Image.new('RGB',(W,H+102),(6,14,30))
    out.paste(Image.fromarray(COLORS[layers.labels]))
    draw=ImageDraw.Draw(out)
    font=ImageFont.truetype('C:/Windows/Fonts/consolab.ttf',40)
    for i,name in enumerate(NAMES):
        x=55+i*541
        draw.rectangle((x,H+31,x+40,H+71),tuple(COLORS[i]))
        draw.text((x+62,H+25),name,font=font,fill='#dcf4ff')
    out.save(path,compress_level=2)
