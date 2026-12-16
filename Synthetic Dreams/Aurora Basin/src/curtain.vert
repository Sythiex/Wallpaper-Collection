#version 430
// Sample the foot of each curtain along a folded curve. Rays converge
// towards the same magnetic zenith, even where the curtains double back.
uniform float t;
out vec2 ray;
flat out vec4 energy;
float hash(float p) { return fract(sin(p*53.734+1.943)*14671.456); }
void main(){
    int band = gl_InstanceID/5400;
    float u = float(gl_InstanceID%5400)/3600.-.25;
    float x = u, y, len, power, purple;
    float f = t+band*2.4;
    float wave = sin(u*14.-3.*f+.63*sin(u*21.+2.*t));
    float detail = sin(39.*u+4.*f+2.*wave);
    float ripple = sin(u*97.-8.*t+detail);
    float pulse = .5+.5*sin(17.*u-4.*t+.77*sin(9.*u-2.*t));
    if (band==0) {
        float k = u*18.4-2.35+1.22*sin(2.*t)+.6*sin(3.*t+u*9.);
        x += .036*sin(k)+.009*sin(k*2.1+.85*sin(2.*t))+.004*detail;
        y = .239+.153*sin(u*9.6-2.35+.63*cos(2.*t)+.23*sin(t))
            -.051*cos(k)+.036*wave+.012*detail+.003*ripple;
        len = .311-.062*cos(k)+.06*wave+.13*pulse;
        purple = .025+.32*pow(.5+.5*sin(u*17.-3.*t),3.);
        power = .87+.72*pulse+.16*cos(22.*u-2.*t);
    } else if (band==1) {
        float k = 20.*u+1.03*sin(2.*f-3.*u);
        x += .036*cos(k)+.018*wave+.005*detail;
        y = .409+.067*sin(u*11.-.7+.68*cos(2.*f))-.042*sin(k)
             +.028*wave+.007*detail+.002*ripple;
        len = .186+.053*wave;
        power = .065+.53*pow(.5+.5*sin(12.*u+3.*f),2.);
        purple = .35+.32*cos(9.*u+2.*t);
    } else {
        x += .021*wave;
        y = .125+.115*sin(u*8.+.58*sin(2.*t)+1.3)+.018*detail+.005*ripple;
        len = .238+.05*wave;
        power = .11+.42*pulse;
        purple = .92;
    }

    if(band==0) {
        // The main wave climbs from the left shore to a long high arc,
        // with enough clearance to silhouette the summit.
        float depth=cos(6.3*u-.68+.46*sin(2.*t));
        float arc=cos(5.37*u-.935+.32*sin(2.*t));
        x = mix(x,u,.15)+.025*wave;
        y = .255+.126*arc+.38*(y-.239)+.009*detail+.014*wave;
        len = .44+.064*wave+.115*pulse-.045*depth;
    } else if(band==1) {
        x += .016*wave;
        y = .40+.75*(y-.409)+.045*cos(8.*u+1.2+2.*t);
        len *= .83;
    } else {
        y = .179+.080*cos(6.1*u-4.25+.61*sin(t))+.37*(y-.125);
        len *= 1.12;
    }
    float striae = sin(233.*u+8.*f+4.*sin(40.*u+3.*f));
    float glint = sin(617.*u+11.*f+2.*striae);
    float thread = hash(float(gl_InstanceID));
    power *= max(.06,.57+thread*.66+.31*striae+.18*glint+.16*ripple);
    len *= .85+thread*.28+.17*striae;
    vec2 q = vec2((gl_VertexID&1)*2-1,gl_VertexID/2);
    ray = vec2(q.x,q.y*1.27-.13);
    energy = vec4(power,purple,.5+.5*sin(u*14.-3.*t+wave),thread);
    float height = ray.y*len;
    // Long arc (study C). Rays and ASCII share the same vanishing point.
    x += height*(0.47-x)*0.24/(1.+y*0.24);
    gl_Position = vec4((x+.0017*q.x)*2.-1.,(y-height)*2.-1.,0.,1.);
}
