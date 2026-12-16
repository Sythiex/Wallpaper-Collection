#version 430
in vec2 ray;
flat in vec4 energy;
out vec4 color;
void main() {
    float h=ray.y;
    float edge = smoothstep(-.075,.062,h);
    float body = edge*exp(-2.96*max(h,0.))*(1.-smoothstep(.65,1.14,h));
    vec3 base = mix(vec3(.046,1.39,.35),vec3(.028,1.18,.92),energy.z);
    base = mix(base,vec3(.51,.21,.99),energy.y);
    vec3 rgb = mix(base,vec3(.49,.096,1.27),smoothstep(.2,.71,h));
    rgb *= body;
    rgb += vec3(.065,.29,.105)*exp(-abs(h-.018)*32.);
    color = vec4(rgb*energy.x*.129*exp(-4.5*ray.x*ray.x),1.);
}
