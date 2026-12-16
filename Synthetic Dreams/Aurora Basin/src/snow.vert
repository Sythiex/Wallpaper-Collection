#version 430
uniform float t;
flat out vec2 center;
flat out vec4 params;
flat out float gain;
#include "crystal.glsl"

// Sum the lit pixels across the whole crystal. A '*' has 17 lit pixels,
// a '+' or 'x' has 9. The brightest point of a handoff may have four
// smaller centers, so steady total ink is more useful than steady peak.
float balance(vec2 xy,float z,float seed,float falls) {
    vec2 f=.5-fract(xy/vec2(6.,8.));
    float energy=0.;
    for(int j=-2;j<=2;j++) for(int i=-2;i<=2;i++) {
        vec2 d=f+vec2(i,j);
        float erase;
        vec4 w=crystal(d,z,falls,erase);
        vec4 count=vec4(1.+2.*lowerTip(d),5.+2.*upright(d),7.,seed<.49 ? 9.:17.);
        energy+=dot(w,count);
    }
    float target=mix(26.,51.,smoothstep(.56,1.,z))*(seed<.49 ? 1. : 1.46);
    return target/max(energy,1.);
}
const float TAU=6.28318530718;
const vec2 R=vec2(3840.,2160.);
float hash(int k) {
    uint x=uint(k+(gl_InstanceID+2350)*23);
    x = (x^(x>>16u))*0x7feb352du;
    x = (x^(x>>15u))*0x846ca68bu;
    return float(x^(x>>16u))/4294967296.;
}
void main() {
    // Keep V3.3 wind and distant paths. Limit descent on the half grid so
    // each row receives several frames of light, including the handoff.
    float a=hash(1), b=hash(2), z=pow(hash(3),2.3), d=hash(4);
    float falls=floor(1.+z*3.7+hash(8)*1.9);
    if(z>=.19) falls=min(3.,floor(1.22+z*2.05+hash(8)*.96));
    float y=b+t/TAU*falls+.005*sin(5.*t+TAU*d);
    float x=a+(.006+.012*z)*sin(t*2.+b*TAU)+(.004+.009*z)*sin(t*4.+d*TAU)
            +(.015+.032*z)*(sin(3.*t+.38*sin(2.*t))+.34*sin(7.*t+.5))
            +.007*sin(t*8.+d*37.);
    center=(fract(vec2(x,y))*1.04-.02)*R;
    float strength=(.87+.13*sin(t*4.+a*71.))*(.38+.57*sqrt(z));
    // Distant flakes settle towards the far bank before they can reach
    // the foreground. The closest flakes traverse the whole frame.
    strength*=1.-smoothstep(.62+.81*z,.71+.81*z,center.y/R.y);
    params=vec4(z,hash(6),falls,strength);
    gain=z<.56 ? 1. : balance(center,z,params.y,falls);
    vec2 corner=vec2(gl_VertexID&1,gl_VertexID>>1)*2.-1.;
    // Match the original distant punctuation. Cover whole receiving cells
    // for the two closer bands, even as a flake approaches a boundary.
    float extent=z<.19 ? 22. : 32.;
    gl_Position=vec4(2.*(center+extent*corner)/R-1.,0.,1.);
}
