//! Compatibility for Bevy shaders compiled for browser WebGPU.
use super::gpu_info::GpuInfo;
use bevy::{
    asset::AssetEventSystems,
    prelude::*,
    shader::{ShaderImport, Source},
};

pub(crate) fn plugin(app: &mut App) {
    // Patch newly loaded shaders before their asset events reach the renderer.
    app.add_systems(PostUpdate, patch_browser_shaders.before(AssetEventSystems));
}

fn patch_browser_shaders(
    gpu: Option<Res<GpuInfo>>,
    mut shaders: ResMut<Assets<Shader>>,
    mut shadow_id: Local<Option<AssetId<Shader>>>,
    mut bloom_id: Local<Option<AssetId<Shader>>>,
) {
    let Some(gpu) = gpu else { return };
    if gpu.0.backend != wgpu::Backend::BrowserWebGpu || (!gpu.is_changed() && !shaders.is_changed())
    {
        return;
    }
    // Shadow maps have one mip. Use explicit level zero to allow sampling in
    // non-uniform control flow on WebGPU.
    patch_wgsl(
        &mut shaders,
        &mut shadow_id,
        |shader| matches!(&shader.import_path, ShaderImport::Custom(path) if path == "bevy_pbr::shadow_sampling"),
        "textureSampleCompare(",
        "textureSampleCompareLevel(",
    );

    // Match the literal in Bevy’s bloom.wgsl before Naga rewrites it.
    // Naga emits that upper bound as a 38-digit decimal literal
    // that Safari rejects. The HDR input is rgba16float, so its largest
    // finite channel value already bounds every finite sample.
    patch_wgsl(
        &mut shaders,
        &mut bloom_id,
        |shader| shader.path.ends_with("bevy_post_process/bloom/bloom.wgsl"),
        "3.40282347E+37",
        "65504.0",
    );
}

fn patch_wgsl(
    shaders: &mut Assets<Shader>,
    cached_id: &mut Option<AssetId<Shader>>,
    matches: impl Fn(&Shader) -> bool,
    from: &str,
    to: &str,
) {
    if cached_id.is_none_or(|id| !shaders.contains(id)) {
        *cached_id = shaders
            .iter()
            .find_map(|(id, shader)| matches(shader).then_some(id));
    }
    let Some(id) = *cached_id else { return };
    let Some(shader) = shaders.get(id) else {
        return;
    };
    if let Source::Wgsl(source) = &shader.source
        && source.contains(from)
    {
        let patched = source.replace(from, to);
        if let Some(mut shader) = shaders.get_mut(id) {
            shader.source = Source::Wgsl(patched.into());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plugins::gpu_info::tests::backend;

    fn shadow_shader() -> Shader {
        Shader::from_wgsl(
            "#define_import_path bevy_pbr::shadow_sampling\n\
             fn shadow() { textureSampleCompare(map, sampler, uv, depth); }",
            "shadow_sampling.wgsl",
        )
    }

    #[test]
    fn webgpu_rewrites_the_embedded_bevy_bloom_shader() {
        use bevy::asset::io::embedded::EmbeddedAssetRegistry;
        use bevy::post_process::bloom::BloomPlugin;

        let mut app = App::new();
        app.init_resource::<EmbeddedAssetRegistry>()
            .init_resource::<Assets<Shader>>()
            .insert_resource(backend(
                wgpu::Backend::BrowserWebGpu,
                wgpu::DeviceType::Other,
            ))
            .add_plugins((BloomPlugin, plugin));
        let key = "bevy_post_process/bloom/bloom.wgsl";
        let embedded = app
            .world()
            .resource::<EmbeddedAssetRegistry>()
            .remove_asset(key.as_ref())
            .unwrap();
        let source = std::str::from_utf8(embedded.value()).unwrap();
        let shader = app
            .world_mut()
            .resource_mut::<Assets<Shader>>()
            .add(Shader::from_wgsl(source.to_owned(), key));
        app.update();
        assert!(matches!(
            &app.world().resource::<Assets<Shader>>().get(&shader).unwrap().source,
            Source::Wgsl(source) if source.contains("clamp(sample, vec3<f32>(0.0001), vec3<f32>(65504.0))")
        ));
    }

    #[test]
    fn webgpu_patch_waits_for_adapter_and_preserves_unrelated_shaders() {
        let mut app = App::new();
        app.init_resource::<Assets<Shader>>().add_plugins(plugin);
        let shadow = app
            .world_mut()
            .resource_mut::<Assets<Shader>>()
            .add(shadow_shader());
        let other = app
            .world_mut()
            .resource_mut::<Assets<Shader>>()
            .add(Shader::from_wgsl(
                "fn unrelated() { textureSampleCompare(map, sampler, uv, depth); }",
                "other.wgsl",
            ));
        app.update();
        assert!(matches!(
            &app.world().resource::<Assets<Shader>>().get(&shadow).unwrap().source,
            Source::Wgsl(source) if source.contains("textureSampleCompare(")
        ));
        // Browser adapters may report Other: the backend, not the device
        // classification, decides whether the shader needs adaptation.
        app.insert_resource(backend(
            wgpu::Backend::BrowserWebGpu,
            wgpu::DeviceType::Other,
        ));
        app.update();
        let shaders = app.world().resource::<Assets<Shader>>();
        assert!(matches!(
            &shaders.get(&shadow).unwrap().source,
            Source::Wgsl(source) if source.contains("textureSampleCompareLevel(")
        ));
        assert!(matches!(
            &shaders.get(&other).unwrap().source,
            Source::Wgsl(source) if source.contains("textureSampleCompare(")
        ));
    }

    #[test]
    fn webgl_and_native_shadows_remain_unchanged() {
        for api in [
            wgpu::Backend::Gl,
            wgpu::Backend::Metal,
            wgpu::Backend::Vulkan,
        ] {
            let mut app = App::new();
            app.init_resource::<Assets<Shader>>()
                .insert_resource(backend(api, wgpu::DeviceType::IntegratedGpu))
                .add_plugins(plugin);
            let shadow = app
                .world_mut()
                .resource_mut::<Assets<Shader>>()
                .add(shadow_shader());
            app.update();
            assert!(matches!(
                &app.world().resource::<Assets<Shader>>().get(&shadow).unwrap().source,
                Source::Wgsl(source) if source.contains("textureSampleCompare(")
            ));
        }
    }
}
