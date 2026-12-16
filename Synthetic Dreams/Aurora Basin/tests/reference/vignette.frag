#version 430
uniform sampler2D picture, previous1, previous2, previous3;
uniform sampler2D snow, snow1, snow2, snow3, materials;
uniform int mode;
uniform float phase;
out vec4 color;

float light(vec3 c){return dot(c,vec3(.2126,.7152,.0722));}

// Bilinear taps approximate a compact Gaussian. Only bright strokes emit.
vec3 halo(vec2 uv,vec2 pixel){
    const float pos[5]=float[5](-3.18,-1.36,0.,1.36,3.18);
    const float weight[5]=float[5](.055,.307,.276,.307,.055);
    vec3 emission=vec3(0.);
    for(int j=0;j<5;j++) for(int i=0;i<5;i++){
        vec3 v=textureLod(picture,uv+pixel*vec2(pos[i],pos[j]),0.).rgb;
        emission+=weight[i]*weight[j]*smoothstep(.34,.74,light(v))*v;
    }
    return emission;
}
bool clearOfSnow(sampler2D particles,ivec2 p){
    return !any(greaterThan(texelFetch(particles,p,0),vec4(0.)));
}
vec3 trace(sampler2D past,sampler2D flakes,ivec2 p,vec3 now){
    if(!clearOfSnow(flakes,p)) return vec3(0.);
    vec3 old=texelFetch(past,p,0).rgb;
    float brightness=light(old);
    return old*smoothstep(.12,.52,brightness)*max(0.,brightness-light(now))/max(.01,brightness);
}
void main(){
    vec2 pixel=1./vec2(textureSize(picture,0));
    vec2 uv=gl_FragCoord.xy*pixel, radius=2.*uv-1.;
    ivec2 p=ivec2(gl_FragCoord.xy);
    float r2=dot(radius,radius)*.5;
    vec3 c=texelFetch(picture,p,0).rgb;
    if(mode==1){
        // Replace the existing falloff rather than applying a second vignette.
        float original=1.-.24*1.42*1.42*.5*r2;
        vec3 goal=1.-.26*r2-vec3(.16,.14,.11)*r2*r2;
        c=max(vec3(3.,6.,15.)/255.,c*goal/original);
    }else if(mode==2){
        c+=.185*halo(uv,pixel)*(1.-c);
    }else if(mode==3){
        // A fixed 4-row period divides both the 8 and 16 pixel cell heights.
        c*=1.-.024*(1.-cos(1.570796327*float(p.y%4)));
    }else if(mode==4){
        vec4 layer=texelFetch(materials,p/ivec2(6,8),0);
        bool dry=(int(round(layer.g*255.))&8)!=0;
        if(!dry && clearOfSnow(snow,p)){
            vec3 ghost=.068*trace(previous1,snow1,p,c)+.028*trace(previous2,snow2,p,c)
                      +.010*trace(previous3,snow3,p,c);
            c+=ghost;
        }
    }else if(mode==5){
        // A single continuous pass every 20s, with the reset offscreen.
        float band=(uv.y-mix(-.24,1.24,phase))/.074;
        c*=1.+.020*exp(-.5*band*band);
    }else if(mode==6){
        vec2 shift=pixel*.72*normalize(radius)*smoothstep(.48,1.,sqrt(r2));
        if(r2>.48*.48){
            c.r=textureLod(picture,uv+shift,0.).r;
            c.b=textureLod(picture,uv-shift,0.).b;
        }
    }
    color=vec4(c,1.);
}
