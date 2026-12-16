// Quadratic B-spline weights pass continuously between neighboring cells.
float weight(float x) {
    x=abs(x);
    float a=max(1.5-x,0.);
    return x<.5 ? .75-x*x : .5*a*a;
}

// Weights for punctuation, upright/horizontal strokes, diagonals and cores.
// Compute these identically for the brightness budget and the actual glyph.
vec4 crystal(vec2 d,float z,float falls,out float erase) {
    vec2 radius=mix(vec2(1.18,1.09),vec2(1.54,1.31),smoothstep(.56,1.,z));
    vec2 q=d/radius;
    float delta=.39*falls*1.04*2160./(1800.*8.*radius.y);
    float k=weight(q.x)*(.5*weight(q.y)+.25*(weight(q.y-delta)+weight(q.y+delta)));
    erase=min(1.36,4.2*k);
    vec2 a=abs(d);
    float diag=smoothstep(.12,.43,min(a.x,a.y)/max(.001,a.x+a.y));
    float core=smoothstep(.13,.41,k);
    float arm=smoothstep(.01,.12,k)*(1.-core);
    return vec4(1.-core-arm,arm*(1.-diag),arm*diag,core)*min(1.09,3.25*k);
}

float lowerTip(vec2 d) {
    return smoothstep(-.32,.32,d.y);
}
float upright(vec2 d) {
    return smoothstep(-.25,.25,abs(d.y)-abs(d.x));
}
