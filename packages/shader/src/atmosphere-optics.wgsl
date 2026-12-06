#define_import_path forgeax_atmosphere::optics

// SI authoring is converted once to km / inverse km in the host projection.
// RGB linear radiance throughout; exposure belongs to the output transform.
#import forgeax_view::common::{AtmosphereMedium}
#import forgeax_atmosphere::visibility::{atmosphere_scene_visibility}
#import forgeax_atmosphere::table_access::{atmosphere_table_dimensions, atmosphere_table_sample}

struct AtmosphereOpticalSample {
  extinction: vec3<f32>,
  rayleigh: vec3<f32>,
  mie: vec3<f32>,
};
struct AtmosphereTransport {
  luminance: vec3<f32>,
  transmittance: vec3<f32>,
};
const ATMOSPHERE_PI: f32 = 3.141592653589793;

// Scattered sky light is driven by the sun's luminance, not its authored hue.
// The medium already reddens a low sun through its own transmittance; a warm
// tint multiplied over the blue Rayleigh sky would cancel the blue and turn it
// grey. Direct light, the visible disc and Fog in-scatter keep the authored
// colour. A neutral (grey or white) sun passes through bit-for-bit.
fn atmosphere_sun_luminance(light: vec3<f32>) -> vec3<f32> {
  if light.r == light.g && light.g == light.b { return light; }
  return vec3<f32>(dot(light, vec3<f32>(0.2126, 0.7152, 0.0722)));
}

struct AtmosphereSegment {
  integral: vec3<f32>,
  transmittance: vec3<f32>,
};
fn atmosphere_position(m: AtmosphereMedium, worldPosition: vec3<f32>) -> vec3<f32> {
  return worldPosition * 0.001 - m.originRadius.xyz + vec3<f32>(0.0, m.originRadius.w, 0.0);
}
fn atmosphere_height(m: AtmosphereMedium, p: vec3<f32>) -> f32 {
  return max(length(p) - m.originRadius.w, 0.0);
}
fn atmosphere_medium_at_radius(m: AtmosphereMedium, radius: f32) -> AtmosphereOpticalSample {
  let h = max(radius - m.originRadius.w, 0.0);
  let r = m.rayleigh.rgb * exp(-h / m.rayleigh.w);
  let densityM = exp(-h / m.mie.z);
  let s = vec3<f32>(m.mie.x * densityM);
  let a = m.absorption.rgb * max(0.0, 1.0 - abs(h - m.absorption.w) / m.ground.w);
  return AtmosphereOpticalSample(r + s + vec3<f32>(m.mie.y * densityM) + a, r, s);
}
fn atmosphere_medium(m: AtmosphereMedium, p: vec3<f32>) -> AtmosphereOpticalSample {
  return atmosphere_medium_at_radius(m, length(p));
}
fn atmosphere_sphere_at_radius(b: f32, lengthP: f32, radius: f32) -> vec2<f32> {
  let c = (lengthP - radius) * (lengthP + radius);
  let discriminant = b * b - c;
  if discriminant < 0.0 { return vec2<f32>(-1.0); }
  let root = sqrt(discriminant);
  return vec2<f32>(-b - root, -b + root);
}
fn atmosphere_sphere(p: vec3<f32>, direction: vec3<f32>, radius: f32) -> vec2<f32> {
  return atmosphere_sphere_at_radius(dot(p, direction), length(p), radius);
}
// Clip to the spherical atmosphere, the virtual ground and the finite endpoint.
fn atmosphere_interval(m: AtmosphereMedium, p: vec3<f32>, d: vec3<f32>, distance: f32) -> vec2<f32> {
  let b = dot(p, d);
  let lengthP = length(p);
  let top = atmosphere_sphere_at_radius(b, lengthP, m.originRadius.w + m.geometry.x);
  if top.y <= 0.0 { return vec2<f32>(0.0); }
  let start = max(top.x, 0.0);
  var end = min(top.y, distance);
  let ground = atmosphere_sphere_at_radius(b, lengthP, m.originRadius.w);
  if ground.x >= 0.0 { end = min(end, ground.x); }
  return vec2<f32>(start, max(start, end));
}
fn atmosphere_planet_visibility_at(m: AtmosphereMedium, radius: f32, b: f32) -> f32 {
  if radius <= m.originRadius.w {
    // A surface inward ray starts at the zero root; a point inside is occluded.
    return select(0.0, 1.0, radius == m.originRadius.w && b >= 0.0);
  }
  let ground = atmosphere_sphere_at_radius(b, radius, m.originRadius.w);
  return select(1.0, 0.0, ground.x > 0.0 || ground.y > 0.0);
}
fn atmosphere_planet_visibility(m: AtmosphereMedium, p: vec3<f32>, sun: vec3<f32>) -> f32 {
  return atmosphere_planet_visibility_at(m, length(p), dot(p, sun));
}
fn atmosphere_rayleigh_phase(mu: f32) -> f32 {
  return 3.0 * (1.0 + mu * mu) / (16.0 * ATMOSPHERE_PI);
}
fn atmosphere_mie_phase(mu: f32, g: f32) -> f32 {
  return (1.0 - g * g) / (4.0 * ATMOSPHERE_PI * pow(max(1.0 + g*g - 2.0*g*mu, 0.0001), 1.5));
}
// Stable integral of exp(-sigma*s) and segment transmittance, sharing one exp().
fn atmosphere_segment_step(extinction: vec3<f32>, distance: f32) -> AtmosphereSegment {
  let x = extinction * distance;
  let transmittance = exp(-x);
  let regular = (vec3<f32>(1.0) - transmittance) / max(extinction, vec3<f32>(1e-20));
  let integral = select(regular, distance * (vec3<f32>(1.0) - x * 0.5 + x*x / 6.0), x < vec3<f32>(0.001));
  return AtmosphereSegment(integral, transmittance);
}
// Stable integral of exp(-sigma*s), including the zero-extinction limit.
fn atmosphere_segment(extinction: vec3<f32>, distance: f32) -> vec3<f32> {
  return atmosphere_segment_step(extinction, distance).integral;
}
fn atmosphere_sub_uv(uv: vec2<f32>, size: vec2<u32>) -> vec2<f32> {
  return (vec2<f32>(0.5) + clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)) * (vec2<f32>(size) - 1.0)) / vec2<f32>(size);
}
// Distance-to-top mapping concentrates transmittance samples around the horizon.
fn atmosphere_transmittance_uv_at(bottom: f32, top: f32, H: f32, r: f32, mu: f32) -> vec2<f32> {
  let radius = clamp(r, bottom, top);
  let rho = sqrt(max((radius-bottom)*(radius+bottom), 0.0));
  let distance = max(-radius*mu + sqrt(max(radius*radius*mu*mu + (top-radius)*(top+radius), 0.0)), 0.0);
  let minimum = top-radius;
  let maximum = rho+H;
  return vec2<f32>((distance-minimum)/max(maximum-minimum, 0.00001), rho/H);
}
fn atmosphere_transmittance_uv(m: AtmosphereMedium, p: vec3<f32>, direction: vec3<f32>) -> vec2<f32> {
  let bottom = m.originRadius.w;
  let top = bottom + m.geometry.x;
  let r = length(p);
  let mu = dot(p, direction) / max(r, 0.0001);
  let H = sqrt((top-bottom)*(top+bottom));
  return atmosphere_transmittance_uv_at(bottom, top, H, r, mu);
}
fn atmosphere_transmittance_ray(m: AtmosphereMedium, uv: vec2<f32>) -> vec2<f32> {
  let bottom=m.originRadius.w;
  let top=bottom+m.geometry.x;
  let H=sqrt((top-bottom)*(top+bottom));
  let rho=H*uv.y;
  let radius=sqrt(rho*rho+bottom*bottom);
  let distance=mix(top-radius,rho+H,uv.x);
  let mu=select(1.0, ((top-radius)*(top+radius)-distance*distance)/max(2.0*radius*distance,1e-8), distance>0.00001);
  return vec2<f32>(radius,clamp(mu,-1.0,1.0));
}
fn atmosphere_solar_transmittance_at(m: AtmosphereMedium, bottom: f32, top: f32, H: f32, r: f32, b: f32, mu: f32, lut:
#ifdef STORAGE_BUFFER_AVAILABLE
texture_2d<f32>
#else
#ifdef CLUSTER_FORWARD_AVAILABLE
texture_2d<u32>
#else
texture_2d<f32>
#endif
#endif
, lutDims: vec2<u32>, filtering: sampler) -> vec3<f32> {
  if atmosphere_planet_visibility_at(m,r,b)<0.5 { return vec3<f32>(0.0); }
  let uv=atmosphere_transmittance_uv_at(bottom,top,H,r,mu);
  return atmosphere_table_sample(lut,filtering,atmosphere_sub_uv(uv,lutDims),0u);
}
fn atmosphere_solar_transmittance(m: AtmosphereMedium, p: vec3<f32>, sun: vec3<f32>, lut:
#ifdef STORAGE_BUFFER_AVAILABLE
texture_2d<f32>
#else
#ifdef CLUSTER_FORWARD_AVAILABLE
texture_2d<u32>
#else
texture_2d<f32>
#endif
#endif
, filtering: sampler) -> vec3<f32> {
  var position=p;
  var r=length(position);
  var b=dot(position,sun);
  if atmosphere_planet_visibility_at(m,r,b)<0.5 { return vec3<f32>(0.0); }
  let bottom=m.originRadius.w;
  let top=bottom+m.geometry.x;
  if r>top {
    let interval=atmosphere_sphere_at_radius(b,r,top);
    if interval.x<0.0 { return vec3<f32>(1.0); }
    position += sun*interval.x;
    r=length(position);
    b=dot(position,sun);
  }
  let H=sqrt((top-bottom)*(top+bottom));
  let uv=atmosphere_transmittance_uv_at(bottom,top,H,r,b/max(r,0.0001));
  return atmosphere_table_sample(lut,filtering,atmosphere_sub_uv(uv,atmosphere_table_dimensions(lut,0u)),0u);
}
// Directional-light ground reference in planet-local Y-up coordinates, independent of the observer.
fn atmosphere_ground_solar_transmittance(m: AtmosphereMedium, sun: vec3<f32>, lut: texture_2d<f32>, filtering: sampler) -> vec3<f32> {
  return atmosphere_solar_transmittance(m, vec3<f32>(0.0, m.originRadius.w + 0.5, 0.0), sun, lut, filtering);
}
fn atmosphere_multi_source_at(m: AtmosphereMedium, bottom: f32, invHeight: f32, r: f32, mu: f32, lut:
#ifdef STORAGE_BUFFER_AVAILABLE
texture_2d<f32>
#else
#ifdef CLUSTER_FORWARD_AVAILABLE
texture_2d<u32>
#else
texture_2d<f32>
#endif
#endif
, lutDims: vec2<u32>, filtering: sampler) -> vec3<f32> {
  let uv=vec2<f32>(mu*0.5+0.5,max(r-bottom,0.0)*invHeight);
  return atmosphere_table_sample(lut,filtering,atmosphere_sub_uv(uv,lutDims),1u)*m.geometry.y;
}
fn atmosphere_multi_source(m: AtmosphereMedium, p: vec3<f32>, sun: vec3<f32>, lut:
#ifdef STORAGE_BUFFER_AVAILABLE
texture_2d<f32>
#else
#ifdef CLUSTER_FORWARD_AVAILABLE
texture_2d<u32>
#else
texture_2d<f32>
#endif
#endif
, filtering: sampler) -> vec3<f32> {
  let r=length(p);
  let mu=dot(p,sun)/max(r,0.0001);
  return atmosphere_multi_source_at(m,m.originRadius.w,1.0/m.geometry.x,r,mu,lut,atmosphere_table_dimensions(lut,1u),filtering);
}
// Sky View, AP, capture and direct reference all use this finite-segment kernel.
fn atmosphere_integrate_with_sampling(m: AtmosphereMedium, origin: vec3<f32>, direction: vec3<f32>, distance: f32, sun: vec3<f32>, irradiance: vec3<f32>, transmittance:
#ifdef STORAGE_BUFFER_AVAILABLE
texture_2d<f32>
#else
#ifdef CLUSTER_FORWARD_AVAILABLE
texture_2d<u32>
#else
texture_2d<f32>
#endif
#endif
, multiple:
#ifdef STORAGE_BUFFER_AVAILABLE
texture_2d<f32>
#else
#ifdef CLUSTER_FORWARD_AVAILABLE
texture_2d<u32>
#else
texture_2d<f32>
#endif
#endif
, filtering: sampler, sampleCount: u32, opticalScale: f32, phases: vec2<f32>, quadratic: bool) -> AtmosphereTransport {
  let interval=atmosphere_interval(m,origin,direction,distance);
  var result=AtmosphereTransport(vec3<f32>(0.0),vec3<f32>(1.0));
  let count=max(sampleCount,1u);
  let intervalLen=interval.y-interval.x;
  let phaseR=phases.x;
  let phaseM=phases.y;
  let bottom=m.originRadius.w;
  let top=bottom+m.geometry.x;
  let H=sqrt((top-bottom)*(top+bottom));
  let invHeight=1.0/m.geometry.x;
  let transDims=atmosphere_table_dimensions(transmittance,0u);
  let multiDims=atmosphere_table_dimensions(multiple,1u);
  let invCount=1.0/f32(count);
  let sampleOffset=select(0.3,0.5,quadratic);
  for(var i=0u;i<count;i+=1u) {
    let t0 = f32(i) * invCount;
    let t1 = f32(i + 1u) * invCount;
    let begin = select(t0, t0 * t0, quadratic) * intervalLen;
    let end = select(t1, t1 * t1, quadratic) * intervalLen;
    let step=end-begin;
    let p=origin+direction*(interval.x + begin + step * sampleOffset);
    let r=length(p);
    let up=p/max(r,0.0001);
    let mu=dot(up,sun);
    let b=mu*r;
    let medium=atmosphere_medium_at_radius(m,r);
    var solar=vec3<f32>(0.0);
    if atmosphere_planet_visibility_at(m,r,b)>=0.5 {
      let uvT=atmosphere_transmittance_uv_at(bottom,top,H,r,mu);
      solar=atmosphere_table_sample(transmittance,filtering,atmosphere_sub_uv(uvT,transDims),0u)*atmosphere_scene_visibility(m,p);
    }
    let multi=atmosphere_multi_source_at(m,bottom,invHeight,r,mu,multiple,multiDims,filtering);
    let source=irradiance*(solar*(medium.rayleigh*phaseR+medium.mie*phaseM)+multi*(medium.rayleigh+medium.mie));
    let seg=atmosphere_segment_step(medium.extinction,step*opticalScale);
    result.luminance += result.transmittance*source*seg.integral;
    result.transmittance *= seg.transmittance;
  }
  return result;
}

fn atmosphere_integrate_phases(m: AtmosphereMedium, origin: vec3<f32>, direction: vec3<f32>, distance: f32, sun: vec3<f32>, irradiance: vec3<f32>, transmittance:
#ifdef STORAGE_BUFFER_AVAILABLE
texture_2d<f32>
#else
#ifdef CLUSTER_FORWARD_AVAILABLE
texture_2d<u32>
#else
texture_2d<f32>
#endif
#endif
, multiple:
#ifdef STORAGE_BUFFER_AVAILABLE
texture_2d<f32>
#else
#ifdef CLUSTER_FORWARD_AVAILABLE
texture_2d<u32>
#else
texture_2d<f32>
#endif
#endif
, filtering: sampler, sampleCount: u32, opticalScale: f32, phases: vec2<f32>) -> AtmosphereTransport {
  return atmosphere_integrate_with_sampling(m, origin, direction, distance, sun, irradiance,
    transmittance, multiple, filtering, sampleCount, opticalScale, phases, true);
}

fn atmosphere_integrate(m: AtmosphereMedium, origin: vec3<f32>, direction: vec3<f32>, distance: f32, sun: vec3<f32>, irradiance: vec3<f32>, transmittance:
#ifdef STORAGE_BUFFER_AVAILABLE
texture_2d<f32>
#else
#ifdef CLUSTER_FORWARD_AVAILABLE
texture_2d<u32>
#else
texture_2d<f32>
#endif
#endif
, multiple:
#ifdef STORAGE_BUFFER_AVAILABLE
texture_2d<f32>
#else
#ifdef CLUSTER_FORWARD_AVAILABLE
texture_2d<u32>
#else
texture_2d<f32>
#endif
#endif
, filtering: sampler, sampleCount: u32, opticalScale: f32) -> AtmosphereTransport {
  let mu=dot(direction,sun);
  return atmosphere_integrate_phases(m,origin,direction,distance,sun,irradiance,transmittance,multiple,filtering,sampleCount,opticalScale,vec2<f32>(atmosphere_rayleigh_phase(mu),atmosphere_mie_phase(mu,m.mie.w)));
}
