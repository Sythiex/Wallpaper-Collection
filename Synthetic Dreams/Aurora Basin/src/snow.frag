#version 430
uniform usampler2D font;
flat in vec2 center;
flat in vec4 params;
out vec4 influence;
float bitAt(int n,ivec2 p) {
    if(p.y<0 || p.y>=8 || p.x<0 || p.x>=6) return 0.;
    uint row=texelFetch(font,ivec2(p.y,n),0).r;
    return float((row>>uint(5-p.x))&1u);
}
flat in float gain;
#include "crystal.glsl"
float letter(int n,vec2 local) {
    return bitAt(n,ivec2(local*vec2(6.,8.)));
}

void main() {
    float z=params.x, seed=params.y, falls=params.z, value=params.w;
    vec2 p=gl_FragCoord.xy;
    float stroke,erase;
    if(z<.19) {
        // Keep V3.3's distant punctuation and its exact handoff.
        vec2 grid=vec2(12.,16.);
        vec2 pos=floor(p/grid);
        vec2 w=1.-smoothstep(vec2(0.),vec2(1.),abs(pos+.5-center/grid));
        int n=seed<.50 ? 0 : (seed<.79 ? 18 : 19);
        stroke=bitAt(n,ivec2(fract(p/grid)*vec2(6.,8.)))*w.x*w.y;
        erase=.68*w.x*w.y;
    } else if(z<.56) {
        // Only the 6x8 cell containing the center can carry a full mark.
        // On a shared edge both cores vanish, leaving inward-facing
        // punctuation to bridge the crossing without cloning a + or x.
        vec2 at=p/vec2(6.,8.), sub=fract(at);
        vec2 d=floor(at)+.5-center/vec2(6.,8.);
        float k=weight(d.x)*weight(d.y);
        vec2 home=1.-smoothstep(vec2(.19),vec2(.5),abs(d));
        float core=home.x*home.y;
        int n=seed<.25 ? 18 : (seed<.54 ? 1 : (seed<.79 ? 10 : 3));
        float tips=mix(letter(18,sub),letter(19,sub),lowerTip(d));
        // Split a fixed amount of ink across the occupied cells. Comma
        // and apostrophe each have three lit pixels, colon two, x and + nine.
        float count=n==18 ? 3. : (n==1 ? 2. : 9.);
        float total=n==18 ? 6. : (n==1 ? 4.5 : 10.);
        stroke=total*k*mix(tips/3.,letter(n,sub)/count,core);
        erase=min(1.44,3.75*k);
    } else {
        // Divide each 12x16 cell into four 6x8 character cells. No stroke
        // translates or rotates. Only complete glyphs and their ink change.
        vec2 stepSize=vec2(6.,8.);
        vec2 at=p/stepSize, sub=fract(at);
        vec2 d=floor(at)+.5-center/stepSize;
        vec4 w=crystal(d,z,falls,erase);
        float tip=mix(letter(0,sub),letter(19,sub),lowerTip(d));
        float axis=mix(letter(2,sub),letter(17,sub),upright(d));
        float diagonal=letter(d.x*d.y>0. ? 9 : 8,sub);
        float heart=letter(seed<.22 ? 10 : (seed<.49 ? 3 : 5),sub);
        stroke=gain*dot(w,vec4(tip,axis,diagonal,heart));
    }
    vec2 mark=vec2(value*stroke,value*erase);
    influence=z<.56 ? vec4(mark,0.,0.) : vec4(0.,0.,mark);
}
