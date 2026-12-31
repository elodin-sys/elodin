#import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput

@group(0) @binding(0) var screen_texture: texture_2d<f32>;
// Float, not texture_depth_2d: WebGL2 can only compare against a depth sampler.
@group(0) @binding(1) var depth_texture: texture_2d<f32>;
@group(0) @binding(2) var texture_sampler: sampler;

struct SensorOutputSettings {
    // x: effect, y: palette, z: flags, w: deterministic frame seed
    mode: vec4<u32>,
    // width, height, near, far
    viewport: vec4<f32>,
    // Bevy camera rotation quaternion, xyzw
    view_rotation: vec4<f32>,
    // vertical FOV radians, aspect ratio, AGC statistics-map min °C, max °C
    lens: vec4<f32>,
    // legacy effect param_a, param_b, gamma, sky offset
    legacy: vec4<f32>,
    // air °C, sky zenith °C, terrain base °C, solar/luminance gain °C
    thermal: vec4<f32>,
    // AGC min °C, max °C, reserved, DDE strength
    agc: vec4<f32>,
    // MTF blur px, temporal noise DN, column FPN DN, vignette strength
    sensor: vec4<f32>,
    // transmission km, dead-pixel ppm, reserved, reserved
    range: vec4<f32>,
    // terrain clutter RMS °C (0 = off), coarsest wavelength m, octave gain, octaves
    clutter: vec4<f32>,
    // camera world position wrapped to the clutter period, reserved
    clutter_origin: vec4<f32>,
}
@group(0) @binding(3) var<uniform> settings: SensorOutputSettings;
@group(0) @binding(4) var palette_lut: texture_2d<f32>;
@group(0) @binding(5) var thermal_mask: texture_2d<f32>;

const EFFECT_NORMAL: u32 = 0u;
const EFFECT_THERMAL: u32 = 1u;
const EFFECT_NIGHT_VISION: u32 = 2u;
const EFFECT_DEPTH: u32 = 3u;
const EFFECT_LWIR: u32 = 4u;
const FLAG_THERMAL_MASK: u32 = 1u;
const PI: f32 = 3.141592653589793;
// Thermal-mask encoding range. Must match ThrusterThermal::{MIN,MAX}_TEMPERATURE_C.
const THERMAL_MASK_MIN_C: f32 = -100.0;
const THERMAL_MASK_MAX_C: f32 = 3000.0;
// Base-octave lattice cells per clutter period. Must match CLUTTER_PERIOD_CELLS
// in sensor_camera.rs, which wraps the camera position to this period.
const CLUTTER_PERIOD_CELLS: i32 = 256;

fn hash(value: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(value.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn frame_noise(pixel: vec2<f32>) -> f32 {
    // Full 32-bit seeds swamp f32 precision, collapsing the hash into a grid.
    let seed = f32(settings.mode.w & 0xffffu);
    let first = max(hash(pixel + vec2(seed * 0.013, seed * 0.037)), 1e-7);
    let second = hash(pixel.yx + vec2(seed * 0.071, seed * 0.019));
    return sqrt(-2.0 * log(first)) * cos(2.0 * PI * second);
}

fn raw_depth_at(uv: vec2<f32>) -> f32 {
    // Sampled, not loaded: WebGL2 reads depth only through a nearest sampler.
    return textureSampleLevel(depth_texture, texture_sampler, uv, 0.0).x;
}

fn view_distance(raw_depth: f32) -> f32 {
    if raw_depth <= 1e-7 {
        return settings.viewport.w;
    }
    return clamp(settings.viewport.z / raw_depth, settings.viewport.z, settings.viewport.w);
}

fn luminance(color: vec3<f32>) -> f32 {
    return dot(color, vec3<f32>(0.299, 0.587, 0.114));
}

fn rotate_by_quaternion(vector: vec3<f32>, quaternion: vec4<f32>) -> vec3<f32> {
    let twice_cross = 2.0 * cross(quaternion.xyz, vector);
    return vector + quaternion.w * twice_cross + cross(quaternion.xyz, twice_cross);
}

fn tan_half_vfov() -> f32 {
    if settings.range.z > 0.0 {
        return settings.range.z;
    }
    return tan(settings.lens.x * 0.5);
}

fn world_view_ray(uv: vec2<f32>) -> vec3<f32> {
    let ndc = vec2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let th = tan_half_vfov();
    let camera_ray = normalize(vec3(
        ndc.x * settings.lens.y * th,
        ndc.y * th,
        -1.0,
    ));
    return normalize(rotate_by_quaternion(camera_ray, settings.view_rotation));
}

// Uniform in [-1, 1]. Hashing the wrapped cell keeps the noise seamless when
// the CPU-side origin wraps. Period must be a power of two for the mask.
fn lattice_value(cell: vec3<i32>, period: i32) -> f32 {
    let wrapped = bitcast<vec3<u32>>(cell) & vec3(u32(period - 1));
    var h = (wrapped.x * 73856093u) ^ (wrapped.y * 19349663u) ^ (wrapped.z * 83492791u);
    h = h * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h = (h >> 22u) ^ h;
    return f32(h) / 4294967295.0 * 2.0 - 1.0;
}

fn value_noise(p: vec3<f32>, period: i32) -> f32 {
    let base = floor(p);
    let f = p - base;
    let u = f * f * (3.0 - 2.0 * f);
    let c = vec3<i32>(base);
    let x00 = mix(lattice_value(c, period), lattice_value(c + vec3(1, 0, 0), period), u.x);
    let x10 = mix(
        lattice_value(c + vec3(0, 1, 0), period),
        lattice_value(c + vec3(1, 1, 0), period),
        u.x,
    );
    let x01 = mix(
        lattice_value(c + vec3(0, 0, 1), period),
        lattice_value(c + vec3(1, 0, 1), period),
        u.x,
    );
    let x11 = mix(
        lattice_value(c + vec3(0, 1, 1), period),
        lattice_value(c + vec3(1, 1, 1), period),
        u.x,
    );
    return mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z);
}

fn camera_offset(uv: vec2<f32>, distance: f32) -> vec3<f32> {
    let ndc = vec2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let th = tan_half_vfov();
    return vec3(
        ndc.x * settings.lens.y * th,
        ndc.y * th,
        -1.0,
    ) * distance;
}

fn neighbor_camera_offset(uv: vec2<f32>) -> vec3<f32> {
    let clamped = clamp(uv, vec2(0.0), vec2(1.0));
    return camera_offset(clamped, view_distance(raw_depth_at(clamped)));
}

// Zero-mean world-anchored temperature detail finer than the terrain texture.
fn terrain_clutter(uv: vec2<f32>, distance: f32) -> f32 {
    let center = camera_offset(uv, distance);
    let world = settings.clutter_origin.xyz + rotate_by_quaternion(center, settings.view_rotation);
    // Neighbor depths give the surface footprint, which grows at grazing angles.
    let pixel = 1.0 / settings.viewport.xy;
    let footprint = max(
        length(neighbor_camera_offset(uv + vec2(pixel.x, 0.0)) - center),
        length(neighbor_camera_offset(uv + vec2(0.0, pixel.y)) - center),
    );

    let octaves = u32(settings.clutter.w);
    let gain = settings.clutter.z;
    let g2 = gain * gain;
    let norm = select(
        f32(octaves),
        (1.0 - pow(g2, f32(octaves))) / max(1.0 - g2, 1e-6),
        abs(1.0 - g2) > 1e-5,
    );

    var sum = 0.0;
    var amplitude = 1.0;
    var wavelength = settings.clutter.y;
    var period = CLUTTER_PERIOD_CELLS;
    for (var octave = 0u; octave < octaves; octave += 1u) {
        if wavelength <= footprint {
            break;
        }
        // Fade octaves below Nyquist so distant terrain does not shimmer.
        let fade = smoothstep(footprint, 2.0 * footprint, wavelength);
        sum += amplitude * fade * value_noise(world / wavelength, period);
        amplitude *= gain;
        wavelength *= 0.5;
        period *= 2;
    }
    // Lattice values have RMS 1/sqrt(3).
    return settings.clutter.x * sqrt(3.0) * sum / sqrt(max(norm, 1e-6));
}

fn sky_temperature(uv: vec2<f32>) -> f32 {
    // Bevy local +Y is geodetic up at the scene origin. Warm the sky only in
    // a ~10-degree wedge above the physical horizon (long atmospheric path);
    // the rest of the dome stays at the cold zenith temperature regardless of
    // camera pitch or roll.
    let sin_elevation = clamp(world_view_ray(uv).y, 0.0, 1.0);
    let cold_sky = smoothstep(0.0, 0.17364818, sin_elevation);
    return mix(settings.thermal.x, settings.thermal.y, cold_sky);
}

fn palette(value: f32) -> vec3<f32> {
    return textureSampleLevel(
        palette_lut,
        texture_sampler,
        vec2(clamp(value, 0.0, 1.0), 0.5),
        0.0,
    ).rgb;
}

fn apply_legacy_thermal(color: vec4<f32>, uv: vec2<f32>) -> vec4<f32> {
    let contrasted = clamp(
        (luminance(color.rgb) - 0.5) * settings.legacy.x + 0.5,
        0.0,
        1.0,
    );
    let noise = frame_noise(uv * settings.viewport.xy) * settings.legacy.y;
    return vec4(palette(contrasted + noise), 1.0);
}

fn apply_night_vision(color: vec4<f32>, uv: vec2<f32>) -> vec4<f32> {
    let amplified = clamp(luminance(color.rgb) * settings.legacy.x, 0.0, 1.0);
    let grain = frame_noise(uv * settings.viewport.xy) * settings.legacy.y;
    let value = clamp(amplified + grain, 0.0, 1.0);
    return vec4(0.1 * value, value, 0.05 * value, 1.0);
}

fn apply_depth(uv: vec2<f32>) -> vec4<f32> {
    let raw_depth = raw_depth_at(uv);
    if raw_depth <= 1e-7 {
        return vec4(0.0, 0.0, 0.0, 1.0);
    }
    let distance = view_distance(raw_depth);
    let log_range = max(log2(settings.viewport.w / settings.viewport.z), 1e-6);
    let normalized = clamp(log2(distance / settings.viewport.z) / log_range, 0.0, 1.0);
    return vec4(vec3(1.0 - normalized), 1.0);
}

fn thermal_mask_texel(uv: vec2<f32>) -> vec4<f32> {
    let dimensions = vec2<i32>(textureDimensions(thermal_mask));
    let coord = clamp(
        vec2<i32>(uv * vec2<f32>(dimensions)),
        vec2<i32>(0),
        dimensions - vec2<i32>(1),
    );
    return textureLoad(thermal_mask, coord, 0);
}

// Alpha-blended R = normalized temperature × emissivity × coverage and
// G = emissivity × coverage, so G is the thermal weight and R/G the
// emissivity-weighted temperature, even where particles overlap.
fn thermal_mask_weight(uv: vec2<f32>) -> f32 {
    if (settings.mode.z & FLAG_THERMAL_MASK) == 0u {
        return 0.0;
    }
    return clamp(thermal_mask_texel(uv).g, 0.0, 1.0);
}

fn pseudo_temperature(uv: vec2<f32>) -> f32 {
    let raw_depth = raw_depth_at(uv);
    var scene_temperature: f32;
    if raw_depth <= 1e-7 {
        scene_temperature = sky_temperature(uv);
    } else {
        let color = textureSampleLevel(screen_texture, texture_sampler, uv, 0.0);
        // Clamp HDR scene luminance to [0, 1] so specular highlights cannot
        // push surface_temperature outside the nominal sun_gain span.
        let lit_luminance = clamp(luminance(color.rgb), 0.0, 1.0);
        let distance = view_distance(raw_depth);
        var surface_temperature =
            settings.thermal.z + settings.thermal.w * (lit_luminance - 0.5) * 2.0;
        if settings.clutter.x > 0.0 {
            surface_temperature += terrain_clutter(uv, distance);
        }
        let transmission_distance = max(settings.range.x * 1000.0, 1.0);
        let transmission = exp(-distance / transmission_distance);
        scene_temperature = mix(settings.thermal.x, surface_temperature, transmission);
    }

    if (settings.mode.z & FLAG_THERMAL_MASK) != 0u {
        let encoded = thermal_mask_texel(uv);
        let weight = clamp(encoded.g, 0.0, 1.0);
        if weight > 1e-6 {
            let tagged_c = mix(
                THERMAL_MASK_MIN_C,
                THERMAL_MASK_MAX_C,
                clamp(encoded.r / weight, 0.0, 1.0),
            );
            scene_temperature = mix(scene_temperature, tagged_c, weight);
        }
    }
    return scene_temperature;
}

fn optically_softened_thermal_weight(uv: vec2<f32>) -> f32 {
    let pixel = 1.0 / settings.viewport.xy;
    let center = thermal_mask_weight(uv);
    let left = thermal_mask_weight(clamp(uv - vec2(pixel.x, 0.0), vec2(0.0), vec2(1.0)));
    let right = thermal_mask_weight(clamp(uv + vec2(pixel.x, 0.0), vec2(0.0), vec2(1.0)));
    let up = thermal_mask_weight(clamp(uv - vec2(0.0, pixel.y), vec2(0.0), vec2(1.0)));
    let down = thermal_mask_weight(clamp(uv + vec2(0.0, pixel.y), vec2(0.0), vec2(1.0)));
    let cross_average = (left + right + up + down) * 0.25;
    return mix(center, cross_average, clamp(settings.sensor.x, 0.0, 1.0));
}

fn is_untagged_sky(uv: vec2<f32>) -> bool {
    if raw_depth_at(uv) > 1e-7 {
        return false;
    }
    // Optical MTF spreads a hot particle into adjacent detector pixels. Those
    // pixels are part of the same pre-AGC thermal scene even when their own
    // depth sample is sky, so the AGC sky mask must follow the softened
    // effective thermal weight instead of alpha coverage alone. In particular,
    // a fully covered zero-emissivity particle must remain sky to the AGC.
    return optically_softened_thermal_weight(uv) <= 1e-6;
}

fn neighbor_cross_temperature(uv: vec2<f32>) -> f32 {
    let pixel = 1.0 / settings.viewport.xy;
    let left = pseudo_temperature(clamp(uv - vec2(pixel.x, 0.0), vec2(0.0), vec2(1.0)));
    let right = pseudo_temperature(clamp(uv + vec2(pixel.x, 0.0), vec2(0.0), vec2(1.0)));
    let up = pseudo_temperature(clamp(uv - vec2(0.0, pixel.y), vec2(0.0), vec2(1.0)));
    let down = pseudo_temperature(clamp(uv + vec2(0.0, pixel.y), vec2(0.0), vec2(1.0)));
    return (left + right + up + down) * 0.25;
}

struct LwirOutput {
    color: vec4<f32>,
    temp: vec4<f32>,
}

fn apply_lwir(uv: vec2<f32>) -> LwirOutput {
    let is_sky = is_untagged_sky(uv);
    let center = pseudo_temperature(uv);
    let cross_average = neighbor_cross_temperature(uv);
    let optically_softened = mix(
        center,
        cross_average,
        clamp(settings.sensor.x, 0.0, 1.0),
    );
    let detailed = optically_softened + settings.agc.w * (center - cross_average);
    let span = max(settings.agc.y - settings.agc.x, 1e-3);
    var signal = clamp((detailed - settings.agc.x) / span, 0.0, 1.0);
    signal = pow(signal, max(settings.legacy.z, 0.1));
    if is_sky {
        // Cosmetic video black level: keeps detector noise visible against a
        // clamped-cold sky. Post-AGC, so it cannot influence AGC statistics.
        signal = max(signal, settings.legacy.w);
    }

    let pixel_coord = uv * settings.viewport.xy;
    let temporal = frame_noise(pixel_coord) * settings.sensor.y / 255.0;
    let column = (hash(vec2(floor(pixel_coord.x), 17.0)) - 0.5)
        * 3.4641016
        * settings.sensor.z
        / 255.0;
    signal += temporal + column;

    let centered = uv * 2.0 - 1.0;
    signal *= 1.0 - settings.sensor.w * dot(centered, centered) * 0.5;

    let dead_threshold = max(settings.range.y, 0.0) / 1000000.0;
    let dead_hash = hash(floor(pixel_coord) + vec2(91.0, 37.0));
    if dead_hash < dead_threshold {
        signal = select(0.0, 1.0, dead_hash < dead_threshold * 0.25);
    }

    // AGC observes the same post-MTF field as the display, so a thin hot
    // source isn't artificially sub-pixel in the histogram.
    let temp_norm = clamp(
        (optically_softened - settings.lens.z) / (settings.lens.w - settings.lens.z),
        0.0,
        1.0,
    );
    return LwirOutput(
        vec4(palette(signal), 1.0),
        vec4(temp_norm, select(0.0, 1.0, is_sky), 0.0, 1.0),
    );
}

struct SensorFragmentOutput {
    @location(0) color: vec4<f32>,
    // AGC statistics side channel, read back on the CPU (never sent to the
    // DB): R = temperature over the lens.zw statistics range, G = sky.
    @location(1) temp: vec4<f32>,
}

@fragment
fn fragment(in: FullscreenVertexOutput) -> SensorFragmentOutput {
    let color = textureSample(screen_texture, texture_sampler, in.uv);
    var out: SensorFragmentOutput;
    out.temp = vec4(0.0, 0.0, 0.0, 1.0);
    switch settings.mode.x {
        case EFFECT_NORMAL: {
            out.color = color;
        }
        case EFFECT_THERMAL: {
            out.color = apply_legacy_thermal(color, in.uv);
        }
        case EFFECT_NIGHT_VISION: {
            out.color = apply_night_vision(color, in.uv);
        }
        case EFFECT_DEPTH: {
            out.color = apply_depth(in.uv);
        }
        case EFFECT_LWIR: {
            let lwir = apply_lwir(in.uv);
            out.color = lwir.color;
            out.temp = lwir.temp;
        }
        default: {
            out.color = color;
        }
    }
    return out;
}

// LWIR Pass 1: evaluate scene pseudo-temperature and sky mask once per pixel.
@fragment
fn fragment_lwir_temp(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let temp_c = pseudo_temperature(in.uv);
    let is_sky = is_untagged_sky(in.uv);
    return vec4(temp_c, select(0.0, 1.0, is_sky), 0.0, 1.0);
}

fn sample_temp_field(uv: vec2<f32>) -> vec2<f32> {
    return textureSampleLevel(
        screen_texture,
        texture_sampler,
        clamp(uv, vec2(0.0), vec2(1.0)),
        0.0,
    ).rg;
}

// LWIR Pass 2: 5-tap MTF/DDE + AGC + detector noise + palette from Pass 1 temp field.
@fragment
fn fragment_lwir_output(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let uv = in.uv;
    let pixel = 1.0 / settings.viewport.xy;
    let center_sample = sample_temp_field(uv);
    let center = center_sample.x;
    let is_sky = center_sample.y >= 0.5;
    let cross_average = (
        sample_temp_field(uv - vec2(pixel.x, 0.0)).x
        + sample_temp_field(uv + vec2(pixel.x, 0.0)).x
        + sample_temp_field(uv - vec2(0.0, pixel.y)).x
        + sample_temp_field(uv + vec2(0.0, pixel.y)).x
    ) * 0.25;
    let optically_softened = mix(
        center,
        cross_average,
        clamp(settings.sensor.x, 0.0, 1.0),
    );
    let detailed = optically_softened + settings.agc.w * (center - cross_average);
    let span = max(settings.agc.y - settings.agc.x, 1e-3);
    var signal = clamp((detailed - settings.agc.x) / span, 0.0, 1.0);
    signal = pow(signal, max(settings.legacy.z, 0.1));
    if is_sky {
        signal = max(signal, settings.legacy.w);
    }

    let pixel_coord = uv * settings.viewport.xy;
    let temporal = frame_noise(pixel_coord) * settings.sensor.y / 255.0;
    let column = (hash(vec2(floor(pixel_coord.x), 17.0)) - 0.5)
        * 3.4641016
        * settings.sensor.z
        / 255.0;
    signal += temporal + column;

    let centered = uv * 2.0 - 1.0;
    signal *= 1.0 - settings.sensor.w * dot(centered, centered) * 0.5;

    let dead_threshold = max(settings.range.y, 0.0) / 1000000.0;
    let dead_hash = hash(floor(pixel_coord) + vec2(91.0, 37.0));
    if dead_hash < dead_threshold {
        signal = select(0.0, 1.0, dead_hash < dead_threshold * 0.25);
    }
    return vec4(palette(signal), 1.0);
}

// LWIR Auto-AGC statistics pass: writes downsampled post-MTF temperature & sky mask.
@fragment
fn fragment_lwir_temp_map(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let uv = in.uv;
    let pixel = 1.0 / settings.viewport.xy;
    let center_sample = sample_temp_field(uv);
    let cross_average = (
        sample_temp_field(uv - vec2(pixel.x, 0.0)).x
        + sample_temp_field(uv + vec2(pixel.x, 0.0)).x
        + sample_temp_field(uv - vec2(0.0, pixel.y)).x
        + sample_temp_field(uv + vec2(0.0, pixel.y)).x
    ) * 0.25;
    let optically_softened = mix(
        center_sample.x,
        cross_average,
        clamp(settings.sensor.x, 0.0, 1.0),
    );
    let temp_norm = clamp(
        (optically_softened - settings.lens.z) / (settings.lens.w - settings.lens.z),
        0.0,
        1.0,
    );
    return vec4(temp_norm, center_sample.y, 0.0, 1.0);
}
