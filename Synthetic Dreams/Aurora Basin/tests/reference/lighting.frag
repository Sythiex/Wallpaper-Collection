#version 430
uniform sampler2D reflection, lights, terrain;
uniform usampler2D font;
uniform float t;
uniform int study; // 0 unchanged, 1 violet, 2 branch light, 3 water type, 4 lake mist
uniform sampler2D pineMap, backCells, backMeta;
uniform bool pinCrowns;   // Compare at the same instant with only the wind disabled.
bool pineAt(vec2 uv) {
    return texelFetch(pineMap,clamp(ivec2(uv*vec2(640.,270.)),ivec2(0),ivec2(639,269)),0).r>0.;
}
uniform float fillScale;   // 0 = V3.4B, 1 = balanced
float falloff(vec2 uv) {return 1.-.24*pow(length((uv-.5)*1.42),2.);}
float densityOf(int n) {
    int count=0;
    for(int y=0;y<8;y++) count+=bitCount(texelFetch(font,ivec2(y,n),0).r);
    return float(count)/48.;
}
// Fill comes from the cell's own ink before any passing snow or twinkles.
// Apply the vignette once per cell so paper stays the same across it.
vec3 paper(vec3 ink,vec2 center,float level,float density,float target) {
    float comp=clamp((target-density)*.24,-.04,.04);
    float amount=clamp((level+comp)*fillScale,0.,.68);
    return min(ink,1.)*falloff(center)*amount;
}
uniform sampler2D basinMask; // lake, material flags, haze, contact shadow
uniform float lakeHorizon;
uniform bool inspectWater;
uniform int effects; // stars, falling snow, mountain mist strokes, snow glints, glint clusters
uniform sampler2D stars, storm;
out vec4 color;
const vec2 R = vec2(3840,2160);
const vec2 grid = vec2(12,16);

float hash(vec2 p) {
    vec3 r = fract(p.xyx*vec3(.11369,.13787,.10931));
    r += dot(r,r.yzx+19.19);
    return fract((r.x+r.y)*r.z);
}
float lum(vec3 c) {return dot(c,vec3(.24,.57,.19));}
vec3 curtain(vec2 uv) {
    vec3 rays = textureLod(lights,uv,0.).rgb;
    vec3 halo = textureLod(lights,uv,3.).rgb*.32+textureLod(lights,uv,5.).rgb*.55+
                textureLod(lights,uv,7.).rgb*.63;
    // Fine field-aligned rays, coherent from the horizon to the zenith.
    float q=(uv.x-0.47)/(1.+uv.y*0.24);
    float f=sin(84.*q+1.3*sin(q*41.+3.*t)+5.*t);
    float strips = sin(q*462.+3.*f+sin(41.*q+2.*t)+t*6.);
    float fine = sin(1090.*q+strips*1.8+9.*t);
    float beam = 1.+.17*strips+.113*fine+.077*sin(q*2098.+t*4.)+.094*f;
    vec3 c = rays*beam+halo*.72;
    return (1.-exp(-c*1.34)) * vec3(1.,1.03,1.09);
}
vec3 sky(vec2 uv) {
    float y = uv.y;
    float air = exp(-abs(.633-y)*8.2);
    vec3 c=vec3(.010,.022,.074)+vec3(.16,.57,.65)*air;
    c+=vec3(.109,.038,.18)*exp(-abs(.45-y)*6.2);
    c+=curtain(uv);
    return c;
}
float glyph(int n,vec2 local) {
    ivec2 q = ivec2(local*vec2(6.,8.));
    uint row = texelFetch(font,ivec2(q.y,n),0).r;
    return float((row>>uint(5-q.x))&1u);
}
const float TAU = 6.28318530718;

// Equal-weight alternatives keep a glyph legible while the curtain changes hue.
const int alphabet[32]=int[32](
    0,19,0,18,    1,20,19,0,    2,21,11,31,    3,8,9,10,
    4,30,27,28,   5,22,12,29,   6,23,26,24,    7,25,6,24
);
vec2 cycleGlyph(float phase, int group, vec2 local) {
    int stepIndex=int(floor(phase)) & 3;
    float blend=smoothstep(.58,.98,fract(phase));
    int offset=4*clamp(group,0,7);
    int a=alphabet[offset+stepIndex], b=alphabet[offset+((stepIndex+1)&3)];
    return mix(vec2(glyph(a,local),densityOf(a)),vec2(glyph(b,local),densityOf(b)),blend);
}

// Transport glyph changes along the same field lines as the light. The
// phase advances by complete four-character cycles in exactly one minute.
vec2 current(vec2 cell,vec2 local,vec2 seed,float l,out float crest) {
    float q=(cell.x-0.47)/(1.+cell.y*0.24);
    float drift=sin(40.*q-4.*t+sin(15.*q-2.*t));
    float lanes=sin(q*319.+2.4*drift-5.*t);
    float phase=cell.y*33.-q*41.+drift*1.4+seed.x*.7;
    float ribbon=sin(94.*q-7.*t+4.*cell.y+drift);
    // Short, upward-travelling accents with gaps between trains of symbols.
    float trail=cos(phase+9.*t);
    crest=smoothstep(-.35,.94,lanes)*smoothstep(.04,.96,trail);
    float density=clamp(l*8.8+seed.x*1.6-.26+.53*ribbon+1.25*crest,0.,7.);
    int group=int(floor(density));
    float clock=60.*t/TAU+sin(7.*t+seed.y*2.)*.42;
    float cycle=clock+phase*.77+seed.y*1.85+1.65*ribbon;
    vec2 g=mix(cycleGlyph(cycle,group,local),cycleGlyph(cycle,group+1,local),
                smoothstep(.18,.82,fract(density)));
    return g;
}

float wind() {
    return sin(3.*t+.38*sin(2.*t))+.34*sin(7.*t+.5);
}

vec2 sway(vec2 uv) {
    if(pinCrowns) return uv;
    // The wind field is sampled only for foreground pine glyphs.
    float trees=(1.-smoothstep(.182,.22,uv.x)+smoothstep(.914,.982,uv.x))
                *(1.-smoothstep(.27,.62,uv.y));
    float shift=wind()+.55*sin(5.*t-uv.x*23.+uv.y*7.);
    return uv-vec2(trees*shift*.0015,0.);
}
float mist(vec2 uv) {
    float x=uv.x+.019*wind();
    float plume=sin(28.*x+3.*t+sin(66.*x-2.*t+32.*uv.y));
    float h=(uv.y-.554+.014*plume+.026*sin(13.*x+2.*t))/.06;
    return exp(-h*h)*(.6+.22*plume+.18*sin(52.*x+39.*uv.y-3.*t))
           *(1.-smoothstep(.13,.38,abs(uv.x-.5)));
}


// Project the violet component of the live curtain onto exposed facets.
// Remove green-dominant light before integrating down each column.
float violetAt(float x,float y) {
    vec3 a=textureLod(lights,vec2(x,y),5.4).rgb;
    return min(.22,max(0.,min(a.b-a.g,2.*a.r-a.g)));
}
float violetLight(vec2 face) {
    float x=face.x+.009*sin(17.*face.y+6.*face.x);
    float v=.17*violetAt(x,.115)+.25*violetAt(x,.16)+.26*violetAt(x,.202)
           +.20*violetAt(x,.248)+.12*violetAt(x,.287);
    return smoothstep(.007,.098,v);
}

// A glint rolls along the existing pale branch glyphs. Neighboring cells
// share the peak with a short time offset. The period divides the loop.
float frostLight(vec2 coord,vec2 tile,vec3 tint) {
    float snow=smoothstep(.19,.345,tint.g);
    // Avoid the gap where the third tree overlaps a bright shelf of mountain.
    if(coord.x>.2 && coord.x<.25 && coord.y>.473 && coord.y<.53) return 0.;
    vec2 key=floor((coord*R/grid+vec2(0.,.5))/vec2(4.,2.));
    float seed=hash(key+113.);
    float phase=(3.+floor(3.*hash(key+6.)))*t+TAU*seed+.16*mod(coord.x*320.,4.);
    float flash=pow(.5+.5*cos(phase),27.);
    float group=smoothstep(.42,.77,hash(key+81.));
    vec3 skyLight=textureLod(lights,vec2(coord.x,.215+.042*sin(13.*coord.y)),6.2).rgb;
    float power=.31+.69*smoothstep(.012,.22,lum(skyLight));
    return flash*group*power*snow*(.66+.34*hash(tile+32.));
}

// Slow, staggered pockets of cold air across the far bank. World-space
// character centers keep it still within each cell. No new pixel layer.
float bankVapor(vec2 c) {
    float x=c.x-.033*sin(t-.95)-.016*sin(2.*t+.7);
    float body=.5+.25*sin(28.*x+1.2*sin(15.*x+2.*t))+.25*sin(51.*x-2.*t);
    float thread=.5+.5*cos(102.*x+4.*sin(19.*x-t)+2.*t);
    float height=(lakeHorizon-c.y)-(.006+.008*body+.0035*cos(39.*x-2.*t));
    float thin=exp(-pow(abs(height)/(.005+.009*body),2.));
    float sides=smoothstep(.22,.30,c.x)*(1.-smoothstep(.84,.913,c.x));
    return thin*mix(.10,1.,smoothstep(.20,.79,body))*(.66+.34*thread)*sides;
}

// The reflection and the letterforms sample the same wave train. Keep the
// shortest wave in the optical path and out of the character phase.
struct Wave {
    vec2 ripple;
    vec2 q;
    float curl, phase, f, h;
};
Wave waveAt(vec2 uv) {
    float d=max(0.,uv.y-lakeHorizon);
    float z=log(1.+d*4.);
    float curl=sin(53.*uv.x+47.*z-3.*t);
    float phase=z*216.+uv.x*36.+3.*curl+6.*t;
    float f=sin(phase);
    float h=sin(z*445.-uv.x*119.+1.95*f-9.*t);
    float j=sin(z*884.+uv.x*246.+1.3*h+12.*t);
    vec2 ripple=vec2(.0023*(f+.38*j),.0050*(h+.55*j+.92*f+.47*curl));
    vec2 q=vec2(uv.x,lakeHorizon-d)+ripple*smoothstep(.0,.04,d)*(.65+1.7*d);
    return Wave(ripple,q,curl,phase,f,h);
}

// Integrate the moving 2px strokes over a pixel. The 5x7 font has one
// spare column on the left and one spare row at the bottom of a 6x8 cell.
float waterBit(int n,ivec2 p) {
    if(any(lessThan(p,ivec2(0))) || p.x>=6 || p.y>=8) return 0.;
    const uint paired[8]=uint[8](0u,8u,21u,2u,8u,21u,2u,0u);
    uint row=n==-1 ? paired[p.y] : texelFetch(font,ivec2(p.y,n),0).r;
    return float((row>>uint(5-p.x))&1u);
}
float waterGlyph(int n,vec2 p) {
    ivec2 a=ivec2(floor((p-.5)*.5));
    vec2 b=clamp(p-.5-vec2(a)*2.-1.,0.,1.);
    return mix(mix(waterBit(n,a),waterBit(n,a+ivec2(1,0)),b.x),
               mix(waterBit(n,a+ivec2(0,1)),waterBit(n,a+ivec2(1)),b.x),b.y);
}

// Low-pass reflected terrain and sky for a whole character. Alpha blocks
// aurora currents in reflected trees and mountain. Match the left bank too.
vec3 waterProbe(vec2 pos, Wave w, out float light) {
    vec2 shifted=sway(w.q);
    vec4 landAt=textureLod(reflection,pineAt(shifted) ? shifted : w.q,0.);
    float bank=(1.-smoothstep(.190,.239,pos.x))*smoothstep(.726,.76,pos.y);
    vec2 nearUV=pos+.39*w.ripple*smoothstep(.78,.91,pos.y);
    landAt=mix(landAt,vec4(textureLod(reflection,nearUV,0.).rgb,1.),bank);
    vec3 rays=1.-exp(-textureLod(lights,w.q,3.).rgb*1.45);
    light=lum(rays)*(1.-landAt.a);
    return landAt.rgb+(1.-landAt.a)*(vec3(.035,.082,.14)+rays);
}

// Sparse troughs, breaking horizontal strokes, paired strokes at the crest.
const int surf[8]=int[8](0,13,2,21,4,2,21,13);
float waterInk(vec2 cell,vec2 local,float r,float s,out float strength,out float light,
               out vec4 diagnostic,out float density) {
    float d=max(0.,cell.y-lakeHorizon);
    float depth=smoothstep(.002,.088,d);
    Wave w=waveAt(cell);
    vec2 dy=vec2(0.,4./R.y);
    Wave above=waveAt(cell-dy), below=waveAt(cell+dy);
    float la,lb;
    vec3 mid=waterProbe(cell,w,light);
    vec3 ca=waterProbe(cell-dy,above,la);
    vec3 cb=waterProbe(cell+dy,below,lb);
    light=.5*light+.25*(la+lb);
    float aurora=smoothstep(.018,.32,light);
    float contrast=max(length(ca-cb),max(length(ca-mid),length(cb-mid)));
    float strain=abs((below.q.y-above.q.y)*R.y+8.);
    float edge=smoothstep(.048,.32,contrast)*(.47+.53*smoothstep(2.,18.,strain));
    float relief=smoothstep(.09,.40,lum(mid));
    float activity=depth*clamp(.11+.31*relief+.75*edge+.78*aurora+.17*d,0.,1.);

    // Keep phase continuous across boundaries. All clocks advance by
    // integer multiples of eight symbols in a minute, even at the seam.
    float q=(w.q.x-0.47)/(1.+w.q.y*0.24);
    float lane=sin(40.*q-4.*t+sin(15.*q-2.*t));
    float flow=sin(q*94.-7.*t+4.*w.q.y+lane);
    float crest=.5+.5*w.f;
    float shortWave=.64*w.h+.18*(above.h+below.h);
    float phase=w.phase*(8./TAU)+2.+(s-.5)*2.35+.50*shortWave;
    phase+=aurora*(1.15*flow+.73*lane)+edge*.64*shortWave;
    int k=int(floor(phase)) & 7;
    float blend=smoothstep(.23,.77,fract(phase));
    vec2 shift=vec2(-1.+.98*(.68*w.curl+.32*cos(w.phase)),
                     1.46*(.73*w.f+.27*shortWave))*(.22+.78*activity);
    vec2 p=local*grid-shift;
    float breaking=mix(waterGlyph(surf[k],p),waterGlyph(surf[(k+1)&7],p),blend);
    // Quiet water changes slowly in small patches between passing waves.
    float calm=8.*t/TAU+8.*s+cell.x*4.+.34*w.curl+.12*w.f;
    int i=int(floor(calm)) & 7;
    float base=mix(waterGlyph(surf[i],p),waterGlyph(surf[(i+1)&7],p),
                   smoothstep(.33,.85,fract(calm)));
    float band=.5+.5*sin(cell.y*142.+cell.x*33.+w.curl-4.*t);
    float reveal=smoothstep(.05,.76,activity+.23*(r-.5)+.12*(band-.5));
    int mark=reveal>.5 ? surf[(k+int(blend>.5))&7] :
                         surf[(i+int(fract(calm)>.59))&7];
    diagnostic=vec4(float(mark+1)/255.,edge,aurora,reveal);
    density=mix(mix(densityOf(surf[i]),densityOf(surf[(i+1)&7]),smoothstep(.33,.85,fract(calm))),
                mix(densityOf(surf[k]),densityOf(surf[(k+1)&7]),blend),reveal);
    strength=mix(.28+.34*band,.13+.8*crest+.19*edge+.13*aurora*flow,reveal);
    float markInk=mix(base,breaking,reveal);
    if(study==3) {
        // Opposing wave trains bring out a slanted stroke on the flanks
        // and a two-line wave at their intersection. Preserve the optics.
        float slope=sin(w.phase+.65*w.curl);
        float crossWave=sin(cell.x*137.-cell.y*79.+7.*t+1.3*w.curl);
        float meet=smoothstep(.18,.91,abs(slope-crossWave)*.54);
        float localMix=smoothstep(.52,.84,r*.56+meet*.44);
        float gate=depth*(.28+.72*reveal)*localMix;
        float tilt=smoothstep(.47,.86,abs(slope))*meet;
        diagnostic.a=gate;
        float doubleLine=smoothstep(.37,.92,crest+.20*shortWave);
        float angled=mix(waterGlyph(9,p),waterGlyph(8,p),smoothstep(-.25,.25,slope));
        float accent=mix(mix(waterGlyph(21,p),waterGlyph(-1,p),doubleLine),angled,tilt);
        float coverage=mix(mix(5.,10.,doubleLine),7.,tilt)/48.;
        density=mix(density,coverage,gate);
        markInk=mix(markInk,accent,gate);
    }
    return markInk;
}

vec3 lake(vec2 cell,vec2 local,float r,float s,float erase,out vec3 fill) {
    float streak,a,density;
    vec4 diagnostic;
    float g=waterInk(cell,local,r,s,streak,a,diagnostic,density);
    Wave w=waveAt(cell);
    float light;
    vec3 tone=waterProbe(cell,w,light);
    float depth=cell.y-lakeHorizon;
    vec3 ink=tone*mix(vec3(1.06,1.37,1.95),vec3(1.65,2.06,2.15),
                      smoothstep(.025,.18,light))*(1.-.55*depth);
    ink+=vec3(.013,.040,.083)*(.65+.35*w.h);
    ink+=vec3(.01,.05,.047)*streak;
    float bright=smoothstep(.075,.52,lum(tone))*(.57+.43*smoothstep(.025,.18,light));
    float pair=waterGlyph(4,local*grid-vec2(-1.,w.f));
    float pairedWeight=study==3 ? 1.-diagnostic.a : 1.;
    g=mix(g,max(g,pair),bright*(.36+.32*streak)*pairedWeight);
    ink=min(ink*(.95+.44*streak),1.);
    float amount=mix(.225,.34,smoothstep(.016,.28,a));
    fill=paper(ink,cell,amount,density,.114)*(1.-g*(1.-erase));
    return g*(1.-erase)*ink;
}

// Keep the original centers and twinkle phases. Return the old rays' cells
// to the normal sky and let even the strongest star fit inside one glyph.
vec3 starInk(vec2 id,vec2 local,float aurora,inout float g) {
    vec4 star=texelFetch(stars,ivec2(id),0);
    float size=star.x, seed=star.y;
    if(size==0. || any(notEqual(star.zw,vec2(0.)))) return vec3(0.);
    float pulse=.5+.5*sin(TAU*seed+t*(3.+floor(6.*fract(seed*83.)))+
                           .52*sin(2.*t+size*14.));
    float shine=.27+.73*pulse;
    float dim=1.-.58*smoothstep(.07,.90,aurora);
    vec3 tint=mix(vec3(.45,.71,1.),vec3(.96,.98,1.),fract(seed*49.));
    float level=size-.70*max(0.,size-.78);
    float state=level+.19*shine;
    float ink=mix(glyph(0,local),glyph(1,local),smoothstep(.60,.74,state));
    ink=mix(ink,glyph(3,local),smoothstep(.84,.99,state));
    g*=1.-dim*(.62+.38*level);
    float peak=(.28+.94*level)*(1.-.20*smoothstep(.74,.96,size));
    return ink*tint*dim*peak*(.35+.65*shine);
}

// Neighboring snow cells can catch a softer glint just before or after
// the central flash. Only link cells on the same terrain grid and bank.
float adjacentFlash(vec2 tile,vec2 stepSize,int flags,float side) {
    vec2 owner=tile+vec2(side,0.);
    if(hash(owner+42.)<=.91) return 0.;
    vec2 p=(owner+.5)*stepSize;
    if(p.x<0. || p.x>=R.x) return 0.;
    int other=int(round(texelFetch(basinMask,ivec2(p/(grid*.5)),0).g*255.));
    if(other!=flags) return 0.;
    float phase=3.*t+(p.x/R.x)*32.+TAU*hash(owner+12.);
    return pow(.5+.5*cos(phase+.115*side),12.);
}

vec3 renderAt(vec2 p, vec2 rest) {
    vec2 id=floor(p/grid), cell=(id+.5)*grid/R, local=fract(p/grid);
    float r=hash(id), s=hash(id+94.1);
    vec2 small=grid*.5;
    // The fixed world is sampled at the original pixel. Where a moving
    // branch uncovers a strip, use the stationary cells behind that branch.
    bool branch=pineAt(rest);
    if(!branch) rest=p/R;
    bool reveal=!branch && pineAt(rest);
    ivec2 addr=clamp(ivec2(rest*R/small),ivec2(0),ivec2(R/small)-1);
    vec4 layer=reveal ? texelFetch(backMeta,addr,0) : texelFetch(basinMask,addr,0);
    int flags=int(round(255.*layer.g));
    bool dry=(flags&8)!=0, wet=layer.r>.5;
    vec4 snowField=(effects&2)!=0 ? texelFetch(storm,ivec2(p),0) : vec4(0.);
    float visible=dry && (flags&1)!=0 ? 0. : 1.;
    vec2 flake=max(snowField.rg*visible,snowField.ba);
    vec3 c,fill;
    if(wet) {
        c=lake(cell,local,r,s,flake.y,fill)*(1.-.45*layer.a);
        fill*=1.-.45*layer.a;
    } else if(!dry) {
        vec3 a=sky(cell);
        float l=lum(a), aurora=lum(curtain(cell));
        float activeLight=smoothstep(.028,.255,aurora);
        float crest;
        vec2 flow=current(cell,local,vec2(r,s),l,crest);
        float flowing=flow.x;
        // A one-pixel type weight change follows the bright curtain. Keep
        // counters open on the 2px grid by splitting the extra stroke.
        float spare;
        vec2 off=vec2(1./grid.x,0.);
        float left=current(cell,max(local-off,vec2(0.)),vec2(r,s),l,spare).x;
        float right=local.x+off.x<1. ? current(cell,local+off,vec2(r,s),l,spare).x : 0.;
        flowing=max(flowing,(left+right)*.39*smoothstep(.21,.68,aurora));
        float slow=4.*t/TAU+3.9*s+cell.y*3.-cell.x*2.;
        float level=clamp(l*6.3+1.4*r-.26,0.,3.);
        int bgIndex=int(level);
        vec2 bg=mix(cycleGlyph(slow,bgIndex,local),cycleGlyph(slow,bgIndex+1,local),
                     smoothstep(.28,.82,fract(level)));
        float scan=pow(.5+.5*cos(37.*cell.y-4.*t),29.);
        float g=mix(bg.x,flowing,activeLight);
        float density=mix(bg.y,flow.y,activeLight);
        vec3 star=vec3(0.);
        if((effects&1)!=0) star=starInk(id,local,aurora,g);
        vec3 ink=a*vec3(1.65,2.12,1.79)+vec3(.026,.059,.088);
        ink+=crest*activeLight*vec3(.21,.38,.32)+scan*vec3(.013,.034,.05);
        float emerald=smoothstep(.04,.26,a.g)*smoothstep(-.14,.14,a.g-a.r);
        ink.r*=1.32-.55*emerald;
        ink.g+=.078*activeLight*emerald;
        ink.b*=1.-.34*emerald*smoothstep(.21,.78,a.b);
        float amount=.09+.15*smoothstep(.014,.19,aurora)+.17*smoothstep(.18,.68,aurora);
        float target=mix(.06,.32,activeLight);
        fill=paper(ink,cell,amount,density,target)*(1.-min(1.,g+lum(star))*(1.-flake.y));
        c=(g*min(ink,1.)+star)*(1.-flake.y);
    } else {
        vec4 record=reveal ? texelFetch(backCells,addr,0) : texelFetch(terrain,addr,0);
        vec2 stepSize=(flags&4)!=0 ? small : grid;
        vec2 patchCoord=rest*R/stepSize;
        vec2 tile=floor(patchCoord), sub=fract(patchCoord);
        vec2 middle=(tile+.5)*stepSize/R;
        float g=glyph(int(round(record.a*255.)),sub);
        float rx=middle.x+.013*sin(middle.y*29.+middle.x*5.);
        float ry=.242+.081*sin(middle.y*14.+middle.x*3.);
        vec3 glow=1.-exp(-textureLod(lights,vec2(rx,ry),6.6).rgb*1.63);
        float wave=.5+.5*cos(26.*rx+12.*middle.y-4.*t+.42*wind());
        vec3 ink=record.rgb*vec3(1.35,1.49,1.75)+vec3(.023,.058,.102);
        ink/=1.+.24*smoothstep(.18,.71,lum(record.rgb));
        ink*=vec3(.82,.88,1.03)+glow*vec3(.39,.43,.34)+wave*.125;
        if((flags&16)!=0) ink*=vec3(.72,.74,.81);
        if((effects&4)!=0 && layer.b>0.) {
            float veil=smoothstep(.14,.92,mist(middle)+.14*(hash(tile)-.5));
            float mark=mix(glyph(2,sub),glyph(1,sub),smoothstep(.18,.57,veil));
            mark=mix(mark,glyph(0,sub),smoothstep(.62,.96,veil));
            g=mix(g,mark,.49*layer.b*veil);
            ink+=layer.b*vec3(.08,.19,.25)*(.60+.48*mist(middle));
        }
        if(study==1 && !branch && (flags&17)==0 && middle.y<.57) {
            float face=smoothstep(.06,.32,lum(record.rgb))*(1.-smoothstep(.49,.574,middle.y));
            float violet=violetLight(middle)*face;
            violet*=1.-smoothstep(.03,.23,glow.g-glow.b);
            ink+=violet*vec3(.164,-.017,.135);
        }
        if(study==2 && branch) {
            ink+=frostLight(middle,tile,record.rgb)*vec3(.36,.36,.40);
        }
        float amount=mix(.18,.36,smoothstep(.12,.48,lum(record.rgb)));
        float density=densityOf(int(round(record.a*255.)));
        fill=paper(ink,middle,amount,density,.27);
        c=g*min(ink,1.);
        if((effects&8)!=0 && (flags&2)!=0) {
            float flash=.5+.5*cos(3.*t+middle.x*32.+TAU*hash(tile+12.));
            float pulse=hash(tile+42.)>.91 ? pow(flash,12.) : 0.;
            if((effects&16)!=0) {
                float beside=max(adjacentFlash(tile,stepSize,flags,-1.),
                                 adjacentFlash(tile,stepSize,flags, 1.));
                pulse=max(pulse,.31*beside);
            }
            float power=pulse*smoothstep(.045,.56,lum(glow));
            float crystal=mix(glyph(3,sub),glyph(5,sub),smoothstep(.53,.92,power));
            c=mix(c,crystal*vec3(.89,1.,1.),power);
            g=mix(g,crystal,power);
        }
        c*=1.-flake.y;
        fill*=1.-g*(1.-flake.y);
    }
    if(study==4 && !branch && (wet || (dry && (flags&1)==0)) && abs(cell.y-lakeHorizon)<.055) {
        float fog=bankVapor(cell);
        // Lift the gaps slightly more than the strokes to soften the
        // waterline. The original stroke and snowfall masks stay intact.
        vec3 tone=c*falloff(p/R)+fill;
        vec3 air=vec3(.272,.405,.56);
        fill+=.195*fog*(air-tone);
    }
    c=mix(c,vec3(.76,.93,1.)+.16*c,flake.x);
    return c*falloff(p/R)+fill*(1.-flake.x);
}

void main() {
    vec2 p=gl_FragCoord.xy, uv=p/R;
    if(inspectWater) {
        vec2 id=floor(p/grid), cell=(id+.5)*grid/R;
        float strength,light,density;
        vec4 diagnostic;
        waterInk(cell,fract(p/grid),hash(id),hash(id+94.1),strength,light,diagnostic,density);
        color=textureLod(basinMask,uv,0.).r>.99 ? diagnostic : vec4(0.);
        return;
    }
    // Antialias the breeze across neighboring glyph pixels. Sky and falling
    // snow use screen coordinates in both taps, so neither follows the tree.
    float shift=(sway(uv).x-uv.x)*R.x;
    vec2 pos=p+vec2(floor(shift),0.);
    if(!pineAt(uv) && !pineAt(pos/R) && !pineAt((pos+vec2(1.,0.))/R)) {
        pos=p;
        shift=0.;
    }
    vec3 c=renderAt(p,pos/R);
    if(fract(shift)>0.) c=mix(c,renderAt(p,(pos+vec2(1.,0.))/R),fract(shift));
    color=vec4(max(vec3(3.,6.,15.)/255.,c),1.);
}
