#version 430
uniform sampler2D picture;
out vec4 color;

void main(){
    vec2 pixel=1./vec2(textureSize(picture,0));
    vec2 uv=gl_FragCoord.xy*pixel, radius=2.*uv-1.;
    float r2=dot(radius,radius)*.5;
    vec3 c=texelFetch(picture,ivec2(gl_FragCoord.xy),0).rgb;
    // Terminal study A adjusts the existing V3.5 falloff after cell shading.
    float original=1.-.24*1.42*1.42*.5*r2;
    vec3 goal=1.-.26*r2-vec3(.16,.14,.11)*r2*r2;
    color=vec4(max(vec3(3.,6.,15.)/255.,c*goal/original),1.);
}
