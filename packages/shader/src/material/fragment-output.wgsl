#define_import_path forgeax_material::fragment_output

#import forgeax_view::tone_mapping::{mapTone}
#import forgeax_view::output_encoding::{encodeOutput}

// Optional authored output contract: tone mode, exposure, encode flag, output gamut.
// Data materials use (0, 1, 0, 0). No tone mapping leaves HDR values unbounded;
// the destination attachment, rather than an intermediate shader clamp, owns storage.
fn applyFragmentOutput(color : vec4<f32>, control : vec4<f32>) -> vec4<f32> {
  var rgb = color.rgb;
  if (control.x > 0.0) {
    rgb = mapTone(rgb, control.y, 1.0, u32(control.x), u32(control.w));
  }
  if (control.z > 0.0) {
    return encodeOutput(rgb, color.a, u32(control.w));
  }
  return vec4<f32>(rgb, color.a);
}

// Pipeline specialization: false on HDR floating-point passes where fullscreen
// tone mapping owns display encoding; true when writing directly to a display surface.
@id(64021) override standardDirectOutputTonemap : bool = true;

// View-owned direct output: tone-map and display-encode straight-alpha fragment
// color when Standard Forward writes directly to the display surface.
// Carried in `view.ssrParams = (exposure, whitePoint, 0, -flags)` with `flags >= 16`
// when directOutput is active (SSR is disabled, so w < -0.5 never collides with SSR).
fn applyViewFragmentOutput(color : vec4<f32>, viewOutput : vec4<f32>) -> vec4<f32> {
  if (!standardDirectOutputTonemap) {
    return color;
  }
  if (!(viewOutput.w < -0.5)) {
    return color;
  }
  let flags = u32(-viewOutput.w + 0.5);
  if ((flags & 16u) == 0u) {
    return color;
  }
  let mode = flags & 15u;
  let gamut = (flags >> 5u) & 1u;
  let mapped = mapTone(color.rgb, viewOutput.x, max(viewOutput.y, 1e-5), mode, gamut);
  return encodeOutput(mapped, color.a, gamut);
}

// View-owned direct output for premultiplied-alpha writers (such as sprites).
fn applyViewPremultipliedOutput(color : vec4<f32>, viewOutput : vec4<f32>) -> vec4<f32> {
  if (!standardDirectOutputTonemap) {
    return color;
  }
  if (!(viewOutput.w < -0.5)) {
    return color;
  }
  let flags = u32(-viewOutput.w + 0.5);
  if ((flags & 16u) == 0u) {
    return color;
  }
  let alpha = color.a;
  if (alpha <= 1e-5) {
    return vec4<f32>(0.0, 0.0, 0.0, alpha);
  }
  let encoded = applyViewFragmentOutput(vec4<f32>(color.rgb / alpha, alpha), viewOutput);
  return vec4<f32>(encoded.rgb * alpha, alpha);
}
