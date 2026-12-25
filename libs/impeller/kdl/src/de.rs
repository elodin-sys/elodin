use crate::color_names::color_from_name;
use bevy_geo_frames::{GeoFrame, RotationKind};
use impeller_wkt::{
    ArrowThickness, Color, Schematic, SchematicElem, ThemeConfig, VectorArrow3d, WindowSchematic,
};
use kdl::{KdlDocument, KdlNode};
use std::collections::HashMap;
use std::str::FromStr;
use std::time::Duration;

use impeller_wkt::*;

use crate::KdlSchematicError;

fn parse_kernel_shape(text: &str) -> Option<Vec<u64>> {
    let mut shape = Vec::new();
    for part in text.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        shape.push(part.parse().ok()?);
    }
    Some(shape)
}

fn parse_kernel_inputs(node: &KdlNode) -> Vec<DisplayKernelInput> {
    let Some(children) = node.children() else {
        return Vec::new();
    };
    children
        .nodes()
        .iter()
        .filter(|child| child.name().value() == "input")
        .filter_map(|child| {
            let component = child
                .entries()
                .iter()
                .find(|entry| entry.name().is_none())
                .and_then(|entry| entry.value().as_string())
                .map(str::to_string)?;
            let dtype = child
                .get("dtype")
                .and_then(|value| value.as_string())
                .unwrap_or("")
                .to_string();
            let shape = child
                .get("shape")
                .and_then(|value| value.as_string())
                .and_then(parse_kernel_shape)
                .unwrap_or_default();
            Some(DisplayKernelInput {
                component,
                shape,
                dtype,
            })
        })
        .collect()
}

fn parse_kernel_binding(node: &KdlNode, prop: &str) -> Option<DisplayKernelBinding> {
    let asset = node
        .get(prop)
        .and_then(|value| value.as_string())?
        .to_string();
    let hash = asset
        .rsplit('/')
        .next()
        .unwrap_or(asset.as_str())
        .to_string();
    Some(DisplayKernelBinding {
        hash,
        asset,
        inputs: parse_kernel_inputs(node),
    })
}

pub fn parse_schematic(input: &str) -> Result<Schematic, KdlSchematicError> {
    let doc = input
        .parse::<KdlDocument>()
        .map_err(|source| KdlSchematicError::ParseError {
            source,
            src: input.to_string(),
            span: (0, input.len()).into(),
        })?;

    let mut schematic = Schematic::default();

    for node in doc.nodes() {
        if node.name().value() == "map_overlay" {
            schematic.map_overlays.push(parse_map_overlay(node, input)?);
            continue;
        }
        if node.name().value() == "terrain" {
            schematic.terrain = Some(parse_terrain(node, input)?);
            continue;
        }
        if node.name().value() == "skybox" {
            schematic.skybox = Some(parse_skybox(node, input)?);
            continue;
        }
        if node.name().value() == "environment" {
            schematic.environment = Some(parse_environment(node, input)?);
            continue;
        }
        if node.name().value() == "telemetry_mode" {
            schematic.telemetry_mode = parse_telemetry_mode(node, input)?;
            continue;
        }

        let elem = parse_schematic_elem(node, input)?;
        match elem {
            SchematicElem::Theme(theme) => schematic.theme = Some(theme),
            SchematicElem::Timeline(timeline) => {
                if schematic.timeline.is_some() {
                    return Err(KdlSchematicError::InvalidValue {
                        property: "timeline".to_string(),
                        node: "timeline".to_string(),
                        expected: "at most one timeline node per schematic".to_string(),
                        src: input.to_string(),
                        span: node.span(),
                    });
                }
                schematic.timeline = Some(timeline);
            }
            SchematicElem::Coordinate(coordinate) => {
                schematic.frame = Some(coordinate.frame);
                schematic.origin = coordinate.origin;
                schematic.body = coordinate.body;
            }
            other => schematic.elems.push(other),
        }
    }

    validate_cinematic_earth(&schematic, input)?;
    Ok(schematic)
}

fn schematic_viewports(schematic: &Schematic) -> Vec<&Viewport> {
    let mut out = Vec::new();
    for elem in &schematic.elems {
        if let SchematicElem::Panel(panel) = elem {
            collect_viewports(panel, &mut out);
        }
    }
    out
}

fn collect_viewports<'a>(panel: &'a Panel, out: &mut Vec<&'a Viewport>) {
    match panel {
        Panel::Viewport(viewport) => out.push(viewport),
        Panel::VSplit(split) | Panel::HSplit(split) => {
            for child in &split.panels {
                collect_viewports(child, out);
            }
        }
        Panel::Tabs(tabs) => {
            for child in tabs {
                collect_viewports(child, out);
            }
        }
        _ => {}
    }
}

fn validate_cinematic_earth(schematic: &Schematic, src: &str) -> Result<(), KdlSchematicError> {
    let viewports = schematic_viewports(schematic);
    let cinematic_count = viewports.iter().filter(|v| v.cinematic).count();
    let has_hdr = viewports.iter().any(|v| v.hdr);
    let has_earth = schematic
        .environment
        .as_ref()
        .is_some_and(|env| env.earth.is_some());
    let span = (0, src.len()).into();

    if cinematic_count > 1 {
        return Err(KdlSchematicError::InvalidValue {
            property: "cinematic".to_string(),
            node: "viewport".to_string(),
            expected: "at most one cinematic=#true viewport per schematic".to_string(),
            src: src.to_string(),
            span,
        });
    }
    if cinematic_count > 0 && has_hdr {
        return Err(KdlSchematicError::InvalidValue {
            property: "hdr".to_string(),
            node: "viewport".to_string(),
            expected: "hdr=#true cannot mix with cinematic=#true in the same schematic".to_string(),
            src: src.to_string(),
            span,
        });
    }
    if has_earth && cinematic_count != 1 {
        return Err(KdlSchematicError::InvalidValue {
            property: "cinematic".to_string(),
            node: "viewport".to_string(),
            expected: "environment { earth } requires exactly one cinematic=#true viewport"
                .to_string(),
            src: src.to_string(),
            span,
        });
    }
    if cinematic_count == 1 && !has_earth {
        return Err(KdlSchematicError::InvalidValue {
            property: "cinematic".to_string(),
            node: "viewport".to_string(),
            expected: "cinematic=#true requires environment { earth }".to_string(),
            src: src.to_string(),
            span,
        });
    }
    Ok(())
}

fn parse_map_overlay(node: &KdlNode, src: &str) -> Result<MapOverlayConfig, KdlSchematicError> {
    let invalid = || KdlSchematicError::InvalidValue {
        property: "path/visible".into(),
        node: "map_overlay".into(),
        expected: "relative JSON asset path and optional boolean visible".into(),
        src: src.into(),
        span: node.span(),
    };
    let config = MapOverlayConfig {
        path: node
            .get("path")
            .and_then(|v| v.as_string())
            .ok_or_else(invalid)?
            .to_owned(),
        visible: match node.get("visible") {
            Some(v) => v.as_bool().ok_or_else(invalid)?,
            None => true,
        },
    };
    if !config.is_valid() {
        return Err(invalid());
    }
    Ok(config)
}

fn parse_terrain(node: &KdlNode, src: &str) -> Result<TerrainConfig, KdlSchematicError> {
    let terrain = match (node.get("asset_id"), node.get("path")) {
        (Some(id), None) => id
            .as_integer()
            .and_then(|id| i64::try_from(id).ok())
            .map(|asset_id| TerrainConfig::Ion { asset_id }),
        (None, Some(path)) => path.as_string().map(|path| TerrainConfig::Asset {
            path: path.to_string(),
        }),
        _ => None,
    };
    terrain
        .filter(TerrainConfig::is_valid)
        .ok_or_else(|| KdlSchematicError::InvalidValue {
            property: "asset_id/path".to_string(),
            node: "terrain".to_string(),
            expected:
                "exactly one positive asset_id or relative asset path (optionally prefixed db:)"
                    .to_string(),
            src: src.to_string(),
            span: node.span(),
        })
}

fn parse_skybox(node: &KdlNode, src: &str) -> Result<SkyboxConfig, KdlSchematicError> {
    Ok(SkyboxConfig {
        name: require_name(node, src)?,
    })
}

fn float_prop(node: &KdlNode, prop: &str) -> Option<f32> {
    node.get(prop)
        .and_then(|value| {
            value
                .as_float()
                .or_else(|| value.as_integer().map(|value| value as f64))
        })
        .map(|value| value as f32)
}

/// Parses the top-level `environment` node:
///
/// ```kdl
/// environment {
///     sun azimuth=320.0 elevation=32.0 illuminance=130000.0 shadows=#true
///     ambient scale=0.02
///     sky color="black"
/// }
/// ```
fn parse_environment(node: &KdlNode, src: &str) -> Result<EnvironmentConfig, KdlSchematicError> {
    let mut config = EnvironmentConfig::default();
    let Some(children) = node.children() else {
        return Ok(config);
    };
    for child in children.nodes() {
        match child.name().value() {
            "sun" => {
                let mut sun = SunConfig::default();
                if let Some(azimuth) = float_prop(child, "azimuth") {
                    sun.azimuth_deg = Some(azimuth);
                }
                if let Some(elevation) = float_prop(child, "elevation") {
                    sun.elevation_deg = Some(elevation);
                }
                if let Some(illuminance) = float_prop(child, "illuminance") {
                    sun.illuminance = illuminance;
                }
                if let Some(shadows) = bool_prop(child, "shadows") {
                    sun.shadows = shadows;
                }
                if let Some(direction) = parse_tuple3::<f32>(child, "direction") {
                    sun.direction = Some(direction);
                }
                config.sun = Some(sun);
            }
            "ambient" => {
                config.ambient_scale = float_prop(child, "scale").ok_or_else(|| {
                    KdlSchematicError::MissingProperty {
                        property: "scale".to_string(),
                        node: "ambient".to_string(),
                        src: src.to_string(),
                        span: child.span(),
                    }
                })?;
            }
            "sky" => {
                config.sky_color =
                    Some(parse_named_color_field(child, "color").ok_or_else(|| {
                        KdlSchematicError::InvalidValue {
                            property: "color".to_string(),
                            node: "sky".to_string(),
                            expected: "a named color or tuple string like \"(0,0,0)\"".to_string(),
                            src: src.to_string(),
                            span: child.span(),
                        }
                    })?);
            }
            "atmosphere" => {
                let mut atmosphere = AtmosphereConfig::default();
                if let Some(origin) = parse_tuple3::<f64>(child, "origin") {
                    atmosphere.origin = origin;
                }
                if let Some(inner) = float_prop(child, "inner_radius") {
                    atmosphere.inner_radius = inner;
                }
                if let Some(outer) = float_prop(child, "outer_radius") {
                    atmosphere.outer_radius = outer;
                }
                if let Some(albedo) = parse_tuple3::<f32>(child, "ground_albedo") {
                    atmosphere.ground_albedo = albedo;
                }
                if let Some(raymarched) = child.get("raymarched").and_then(|v| v.as_bool()) {
                    atmosphere.raymarched = raymarched;
                }
                if atmosphere.outer_radius <= atmosphere.inner_radius {
                    return Err(KdlSchematicError::InvalidValue {
                        property: "outer_radius".to_string(),
                        node: "atmosphere".to_string(),
                        expected: "outer_radius must be greater than inner_radius".to_string(),
                        src: src.to_string(),
                        span: child.span(),
                    });
                }
                config.atmosphere = Some(atmosphere);
            }
            "earth" => {
                config.earth = Some(parse_earth(child, src)?);
            }
            other => {
                return Err(KdlSchematicError::UnknownNode {
                    node_type: format!("environment.{other}"),
                    src: src.to_string(),
                    span: child.span(),
                });
            }
        }
    }
    Ok(config)
}

fn parse_earth(node: &KdlNode, src: &str) -> Result<EarthConfig, KdlSchematicError> {
    let mut earth = EarthConfig::default();
    let Some(children) = node.children() else {
        return Ok(earth.clamp());
    };
    for child in children.nodes() {
        match child.name().value() {
            "stars" => {
                if let Some(density) = float_prop(child, "density") {
                    earth.stars.density = density;
                }
                if let Some(size) = float_prop(child, "size") {
                    earth.stars.size = size;
                }
                if let Some(brightness) = float_prop(child, "brightness") {
                    earth.stars.brightness = brightness;
                }
            }
            "city_lights" => {
                if let Some(density) = float_prop(child, "density") {
                    earth.city_lights.density = density;
                }
                if let Some(size) = float_prop(child, "size") {
                    earth.city_lights.size = size;
                }
                if let Some(height) = float_prop(child, "height") {
                    earth.city_lights.height = height;
                }
                if let Some(brightness) = float_prop(child, "brightness") {
                    earth.city_lights.brightness = brightness;
                }
            }
            "airglow" => {
                if let Some(density) = float_prop(child, "density") {
                    earth.airglow.density = density;
                }
                if let Some(size) = float_prop(child, "size") {
                    earth.airglow.size = size;
                }
                if let Some(brightness) = float_prop(child, "brightness") {
                    earth.airglow.brightness = brightness;
                }
            }
            "night_map" => {
                if let Some(brightness) = float_prop(child, "brightness") {
                    earth.night_map.brightness = brightness;
                }
            }
            other => {
                return Err(KdlSchematicError::UnknownNode {
                    node_type: format!("environment.earth.{other}"),
                    src: src.to_string(),
                    span: child.span(),
                });
            }
        }
    }
    Ok(earth.clamp())
}

fn parse_telemetry_mode(node: &KdlNode, src: &str) -> Result<bool, KdlSchematicError> {
    let Some(entry) = node.entries().first() else {
        return Err(KdlSchematicError::MissingProperty {
            property: "value".to_string(),
            node: "telemetry_mode".to_string(),
            src: src.to_string(),
            span: node.span(),
        });
    };
    if entry.name().is_some() {
        return Err(KdlSchematicError::InvalidValue {
            property: "telemetry_mode".to_string(),
            node: "telemetry_mode".to_string(),
            expected: "a positional bool like telemetry_mode #true".to_string(),
            src: src.to_string(),
            span: node.span(),
        });
    }
    entry
        .value()
        .as_bool()
        .ok_or_else(|| KdlSchematicError::InvalidValue {
            property: "telemetry_mode".to_string(),
            node: "telemetry_mode".to_string(),
            expected: "#true or #false".to_string(),
            src: src.to_string(),
            span: node.span(),
        })
}

fn parse_schematic_elem(node: &KdlNode, src: &str) -> Result<SchematicElem, KdlSchematicError> {
    match node.name().value() {
        "tabs" | "hsplit" | "vsplit" | "viewport" | "graph" | "component_monitor"
        | "geo_position_gauge" | "orientation_gauge" | "horizon_gauge" | "action_pane"
        | "query_table" | "query_plot" | "inspector" | "hierarchy" | "schematic_tree"
        | "data_overview" | "telemetry_panel" => Ok(SchematicElem::Panel(parse_panel(node, src)?)),
        "window" => Ok(SchematicElem::Window(parse_window(node, src)?)),
        "theme" => Ok(SchematicElem::Theme(parse_theme(node, src)?)),
        "timeline" => Ok(SchematicElem::Timeline(parse_timeline(node, src)?)),
        "object_3d" => Ok(SchematicElem::Object3d(parse_object_3d(node, src)?)),
        "line_3d" => Ok(SchematicElem::Line3d(parse_line_3d(node, src)?)),
        "point_trails" => Ok(SchematicElem::PointTrails(parse_point_trails(node, src)?)),
        "vector_arrow" => Ok(SchematicElem::VectorArrow(parse_vector_arrow(node, src)?)),
        "coordinate" => Ok(SchematicElem::Coordinate(parse_coordinate(node, src)?)),
        _ => Err(KdlSchematicError::UnknownNode {
            node_type: node.name().to_string(),
            src: src.to_string(),
            span: node.span(),
        }),
    }
}

fn push_parsed_schematic_node(
    schematic: &mut Schematic,
    node: &KdlNode,
    src: &str,
) -> Result<(), KdlSchematicError> {
    if node.name().value() == "map_overlay" {
        schematic.map_overlays.push(parse_map_overlay(node, src)?);
        return Ok(());
    }
    if node.name().value() == "terrain" {
        schematic.terrain = Some(parse_terrain(node, src)?);
        return Ok(());
    }
    if node.name().value() == "skybox" {
        schematic.skybox = Some(parse_skybox(node, src)?);
        return Ok(());
    }
    if node.name().value() == "environment" {
        schematic.environment = Some(parse_environment(node, src)?);
        return Ok(());
    }
    if node.name().value() == "telemetry_mode" {
        schematic.telemetry_mode = parse_telemetry_mode(node, src)?;
        return Ok(());
    }

    let elem = parse_schematic_elem(node, src)?;
    match elem {
        SchematicElem::Theme(theme) => schematic.theme = Some(theme),
        SchematicElem::Timeline(timeline) => {
            if schematic.timeline.is_some() {
                return Err(KdlSchematicError::InvalidValue {
                    property: "timeline".to_string(),
                    node: "timeline".to_string(),
                    expected: "at most one timeline node per schematic".to_string(),
                    src: src.to_string(),
                    span: node.span(),
                });
            }
            schematic.timeline = Some(timeline);
        }
        SchematicElem::Coordinate(coordinate) => {
            schematic.frame = Some(coordinate.frame);
            schematic.origin = coordinate.origin;
            schematic.body = coordinate.body;
        }
        other => schematic.elems.push(other),
    }
    Ok(())
}

fn window_content_is_nonempty(content: &Schematic) -> bool {
    !content.elems.is_empty()
        || content.terrain.is_some()
        || content.skybox.is_some()
        || content.environment.is_some()
        || content.theme.is_some()
        || content.timeline.is_some()
        || content.frame.is_some()
        || content.telemetry_mode
}

fn parse_window(node: &KdlNode, src: &str) -> Result<WindowSchematic, KdlSchematicError> {
    let path = node
        .get("path")
        .or_else(|| node.get("file"))
        .or_else(|| node.get("name"))
        .and_then(|v| v.as_string())
        .map(|raw| {
            let path = raw.trim();
            if path.is_empty() {
                return Err(KdlSchematicError::InvalidValue {
                    property: "path".to_string(),
                    node: node.name().to_string(),
                    expected: "a non-empty relative path".to_string(),
                    src: src.to_string(),
                    span: node.span(),
                });
            }
            if path.contains('{') || path.contains('}') {
                return Err(KdlSchematicError::InvalidValue {
                    property: "path".to_string(),
                    node: node.name().to_string(),
                    expected: "a path without braces".to_string(),
                    src: src.to_string(),
                    span: node.span(),
                });
            }
            Ok(path.to_string())
        })
        .transpose()?;

    let title = node
        .get("title")
        .or_else(|| node.get("display"))
        .and_then(|v| v.as_string())
        .map(|s| s.to_string())
        .filter(|s| !s.is_empty());

    let screen_idx = node
        .get("screen")
        .and_then(|value| value.as_integer())
        .map(|value| value as u32);

    let mut screen_rect = None;
    let mut content = Schematic::default();
    if let Some(children) = node.children() {
        for child in children.nodes() {
            if child.name().value() == "rect" {
                screen_rect = Some(parse_window_rect(child, src)?);
                continue;
            }
            push_parsed_schematic_node(&mut content, child, src)?;
        }
    }

    Ok(WindowSchematic {
        title,
        path,
        screen: screen_idx,
        screen_rect,
        content: window_content_is_nonempty(&content).then_some(content),
    })
}

fn parse_theme(node: &KdlNode, _src: &str) -> Result<ThemeConfig, KdlSchematicError> {
    let mode = node
        .get("mode")
        .and_then(|v| v.as_string())
        .or_else(|| {
            node.entries()
                .first()
                .and_then(|entry| entry.value().as_string())
        })
        .map(|s| s.trim().to_lowercase())
        .filter(|s| !s.is_empty());

    let scheme = node
        .get("scheme")
        .and_then(|v| v.as_string())
        .map(|s| s.trim().to_lowercase())
        .filter(|s| !s.is_empty());

    Ok(ThemeConfig { mode, scheme })
}

fn parse_timeline(node: &KdlNode, src: &str) -> Result<TimelineConfig, KdlSchematicError> {
    const TIMELINE_PROPERTIES: &[&str] =
        &["played_color", "future_color", "follow_latest", "range"];
    const TIMELINE_CHILDREN: &[&str] = &["played_color", "future_color"];

    for entry in node.entries() {
        let Some(name) = entry.name() else {
            return Err(KdlSchematicError::InvalidValue {
                property: "timeline".to_string(),
                node: "timeline".to_string(),
                expected: "named properties only".to_string(),
                src: src.to_string(),
                span: node.span(),
            });
        };

        if !TIMELINE_PROPERTIES.contains(&name.value()) {
            return Err(KdlSchematicError::InvalidValue {
                property: name.value().to_string(),
                node: "timeline".to_string(),
                expected: format!("one of: {}", TIMELINE_PROPERTIES.join(", ")),
                src: src.to_string(),
                span: node.span(),
            });
        }
    }

    if let Some(children) = node.children() {
        for child in children.nodes() {
            if !TIMELINE_CHILDREN.contains(&child.name().value()) {
                return Err(KdlSchematicError::InvalidValue {
                    property: child.name().value().to_string(),
                    node: "timeline".to_string(),
                    expected: format!("one of: {}", TIMELINE_CHILDREN.join(", ")),
                    src: src.to_string(),
                    span: child.span(),
                });
            }
        }
    }

    let parse_timeline_color = |names: &[&str], default: Color| {
        if let Some(value) = names.iter().find_map(|name| node.get(*name)) {
            let raw = value
                .as_string()
                .ok_or_else(|| KdlSchematicError::InvalidValue {
                    property: names[0].to_string(),
                    node: "timeline".to_string(),
                    expected: "a named color or tuple string like \"(255,255,0,200)\"".to_string(),
                    src: src.to_string(),
                    span: node.span(),
                })?;
            parse_color_from_text(raw).ok_or_else(|| KdlSchematicError::InvalidValue {
                property: names[0].to_string(),
                node: "timeline".to_string(),
                expected: "a named color or tuple string like \"(255,255,0,200)\"".to_string(),
                src: src.to_string(),
                span: node.span(),
            })
        } else if let Some(child) = node.children().and_then(|children| {
            children
                .nodes()
                .iter()
                .find(|child| names.contains(&child.name().value()))
        }) {
            parse_color_from_node(child).ok_or_else(|| KdlSchematicError::InvalidValue {
                property: names[0].to_string(),
                node: "timeline".to_string(),
                expected: "a named color, RGBA values, or tuple string".to_string(),
                src: src.to_string(),
                span: child.span(),
            })
        } else {
            Ok(default)
        }
    };

    let played_color = parse_timeline_color(&["played_color"], default_timeline_played_color())?;
    let future_color = parse_timeline_color(&["future_color"], default_timeline_future_color())?;

    let follow_latest = node
        .get("follow_latest")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let range = if let Some(value) = node.get("range") {
        let raw = value
            .as_string()
            .ok_or_else(|| KdlSchematicError::InvalidValue {
                property: "range".to_string(),
                node: "timeline".to_string(),
                expected: "a string like \"last_5s\" or \"full\"".to_string(),
                src: src.to_string(),
                span: node.span(),
            })?;
        if !is_valid_timeline_range(raw) {
            return Err(KdlSchematicError::InvalidValue {
                property: "range".to_string(),
                node: "timeline".to_string(),
                expected: "full, last_5s, last_15s, last_30s, last_1m, last_5m, last_15m, last_30m, last_1h, last_6h, last_12h, last_24h, or last_<N>s".to_string(),
                src: src.to_string(),
                span: node.span(),
            });
        }
        Some(raw.trim().to_string())
    } else {
        None
    };

    Ok(TimelineConfig {
        played_color,
        future_color,
        follow_latest,
        range,
    })
}

fn is_valid_timeline_range(raw: &str) -> bool {
    let normalized = raw.trim().to_ascii_lowercase().replace('-', "_");
    matches!(
        normalized.as_str(),
        "full"
            | "full_range"
            | "fullrange"
            | "last_5s"
            | "5s"
            | "last_15s"
            | "15s"
            | "last_30s"
            | "30s"
            | "last_1m"
            | "1m"
            | "last_60s"
            | "60s"
            | "last_5m"
            | "5m"
            | "last_15m"
            | "15m"
            | "last_30m"
            | "30m"
            | "last_1h"
            | "1h"
            | "last_6h"
            | "6h"
            | "last_12h"
            | "12h"
            | "last_24h"
            | "24h"
    ) || {
        let secs = normalized
            .strip_prefix("last_")
            .unwrap_or(&normalized)
            .strip_suffix('s')
            .and_then(|n| n.parse::<u64>().ok());
        secs.is_some()
    }
}

fn parse_coordinate(node: &KdlNode, src: &str) -> Result<CoordinateConfig, KdlSchematicError> {
    let frame_str = node
        .get("frame")
        .and_then(|v| v.as_string())
        .ok_or_else(|| KdlSchematicError::MissingProperty {
            property: "frame".to_string(),
            node: "coordinate".to_string(),
            src: src.to_string(),
            span: node.span(),
        })?;

    let frame = GeoFrame::from_str(frame_str).map_err(|_| KdlSchematicError::InvalidValue {
        property: "frame".to_string(),
        node: "coordinate".to_string(),
        expected: "ENU, NED, or ECEF".to_string(),
        src: src.to_string(),
        span: node.span(),
    })?;

    let get_number = |property: &str| -> Result<Option<f64>, KdlSchematicError> {
        node.get(property)
            .map(|v| {
                v.as_float()
                    .or_else(|| v.as_integer().map(|i| i as f64))
                    .ok_or_else(|| KdlSchematicError::InvalidValue {
                        property: property.to_string(),
                        node: "coordinate".to_string(),
                        expected: "a number".to_string(),
                        src: src.to_string(),
                        span: node.span(),
                    })
            })
            .transpose()
    };

    let lat = get_number("lat")?;
    let lon = get_number("lon")?;
    let alt = get_number("alt")?;
    let origin = match (lat, lon) {
        (Some(latitude), Some(longitude)) => Some(GeoOriginConfig {
            latitude,
            longitude,
            altitude: alt.unwrap_or(0.0),
        }),
        (None, None) if alt.is_none() => None,
        _ => {
            return Err(KdlSchematicError::InvalidValue {
                property: "lat/lon".to_string(),
                node: "coordinate".to_string(),
                expected: "both lat and lon (alt optional)".to_string(),
                src: src.to_string(),
                span: node.span(),
            });
        }
    };

    let body =
        match node.get("body").and_then(|v| v.as_string()) {
            Some(s) => Some(CelestialBody::from_str_ci(s).ok_or_else(|| {
                KdlSchematicError::InvalidValue {
                    property: "body".to_string(),
                    node: "coordinate".to_string(),
                    expected: "earth or moon".to_string(),
                    src: src.to_string(),
                    span: node.span(),
                }
            })?),
            None => None,
        };

    Ok(CoordinateConfig {
        frame,
        origin,
        body,
    })
}

fn parse_name(node: &KdlNode) -> Option<String> {
    node.get("name")
        .and_then(|v| v.as_string())
        .map(|s| s.to_string())
}

fn require_name(node: &KdlNode, src: &str) -> Result<String, KdlSchematicError> {
    parse_name(node).ok_or_else(|| KdlSchematicError::MissingProperty {
        property: "name".to_string(),
        node: node.name().to_string(),
        src: src.to_string(),
        span: node.span(),
    })
}

fn parse_window_rect(node: &KdlNode, src: &str) -> Result<WindowRect, KdlSchematicError> {
    if node.entries().len() != 4 {
        return Err(KdlSchematicError::InvalidValue {
            property: "rect".to_string(),
            node: node.name().to_string(),
            expected: "rect requires four numeric entries (x%, y%, width%, height%)".to_string(),
            src: src.to_string(),
            span: node.span(),
        });
    }

    let mut values = [0f64; 4];
    for (idx, entry) in node.entries().iter().enumerate() {
        if let Some(value) = entry.value().as_float() {
            values[idx] = value;
        } else if let Some(value) = entry.value().as_integer() {
            values[idx] = value as f64;
        } else {
            return Err(KdlSchematicError::InvalidValue {
                property: "rect".to_string(),
                node: node.name().to_string(),
                expected: "rect entries must be numeric percentages".to_string(),
                src: src.to_string(),
                span: node.span(),
            });
        }
    }

    Ok(WindowRect {
        x: clamp_percent(values[0]),
        y: clamp_percent(values[1]),
        width: clamp_percent(values[2]),
        height: clamp_percent(values[3]),
    })
}

fn clamp_percent(value: f64) -> u32 {
    value.round().clamp(0.0, 100.0) as u32
}

fn parse_panel(node: &KdlNode, kdl_src: &str) -> Result<Panel, KdlSchematicError> {
    match node.name().value() {
        "tabs" => {
            let mut panels = Vec::new();
            if let Some(children) = node.children() {
                for child in children.nodes() {
                    panels.push(parse_panel(child, kdl_src)?);
                }
            }
            Ok(Panel::Tabs(panels))
        }
        "hsplit" => parse_split(node, kdl_src, true),
        "vsplit" => parse_split(node, kdl_src, false),
        "viewport" => parse_viewport(node, kdl_src),
        "graph" => parse_graph(node, kdl_src),
        "component_monitor" => parse_component_monitor(node, kdl_src),
        "geo_position_gauge" => parse_geo_position_gauge(node, kdl_src),
        "orientation_gauge" => parse_orientation_gauge(node, kdl_src),
        "horizon_gauge" => parse_horizon_gauge(node, kdl_src),
        "action_pane" => parse_action_pane(node, kdl_src),
        "query_table" => parse_query_table(node),
        "query_plot" => parse_query_plot(node, kdl_src),
        "inspector" => Ok(Panel::Inspector),
        "hierarchy" => Ok(Panel::Hierarchy),
        "schematic_tree" => Ok(Panel::SchematicTree(parse_name(node))),
        "data_overview" => Ok(Panel::DataOverview(parse_name(node))),
        "video_stream" | "sensor_view" => parse_video_stream(node, kdl_src),
        "log_stream" => parse_log_stream(node),
        "telemetry_panel" => parse_telemetry_panel(node, kdl_src),
        _ => Err(KdlSchematicError::UnknownNode {
            node_type: node.name().to_string(),
            src: kdl_src.to_string(),
            span: node.span(),
        }),
    }
}

fn parse_split(
    node: &KdlNode,
    kdl_src: &str,
    is_horizontal: bool,
) -> Result<Panel, KdlSchematicError> {
    let mut panels = Vec::new();
    let mut shares = HashMap::new();

    if let Some(children) = node.children() {
        for (i, child) in children.nodes().iter().enumerate() {
            panels.push(parse_panel(child, kdl_src)?);

            // Look for share property on child
            if let Some(share_val) = child.get("share")
                && let Some(share) = share_val.as_float()
            {
                shares.insert(i, share as f32);
            }
        }
    }

    let active = node
        .get("active")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let name = parse_name(node);

    let split = Split {
        panels,
        shares,
        active,
        name,
    };

    if is_horizontal {
        Ok(Panel::HSplit(split))
    } else {
        Ok(Panel::VSplit(split))
    }
}

/// Bool value parser that also accepts case-insensitive `"true"`/`"false"`
/// strings. In KDL 2.0 only `#true`/`#false` are booleans; a bare `True`
/// parses as a string, which previously made `hdr=True` silently false.
fn parse_bool_value(value: &kdl::KdlValue) -> Option<bool> {
    if let Some(b) = value.as_bool() {
        return Some(b);
    }
    match value.as_string()?.to_ascii_lowercase().as_str() {
        "true" => Some(true),
        "false" => Some(false),
        _ => None,
    }
}

fn bool_prop(node: &KdlNode, prop: &str) -> Option<bool> {
    node.get(prop).and_then(parse_bool_value)
}

fn parse_viewport(node: &KdlNode, kdl_src: &str) -> Result<Panel, KdlSchematicError> {
    let cinematic = bool_prop(node, "cinematic").unwrap_or(false);
    let fov = node.get("fov").and_then(|v| v.as_float()).unwrap_or(45.0) as f32;
    let near = node
        .get("near")
        .and_then(|v| v.as_float().or_else(|| v.as_integer().map(|i| i as f64)))
        .map(|v| v as f32);
    let far = node
        .get("far")
        .and_then(|v| v.as_float().or_else(|| v.as_integer().map(|i| i as f64)))
        .map(|v| v as f32);
    let aspect = node
        .get("aspect")
        .or_else(|| node.get("aspect_ratio"))
        .and_then(|v| v.as_float().or_else(|| v.as_integer().map(|i| i as f64)))
        .map(|v| v as f32);

    if let Some(near) = near
        && near <= 0.0
    {
        return Err(KdlSchematicError::InvalidValue {
            property: "near".to_string(),
            node: "viewport".to_string(),
            expected: "near must be > 0".to_string(),
            src: kdl_src.to_string(),
            span: node.span(),
        });
    }
    if let Some(far) = far
        && far <= 0.0
    {
        return Err(KdlSchematicError::InvalidValue {
            property: "far".to_string(),
            node: "viewport".to_string(),
            expected: "far must be > 0".to_string(),
            src: kdl_src.to_string(),
            span: node.span(),
        });
    }
    if let (Some(near), Some(far)) = (near, far)
        && far <= near
    {
        return Err(KdlSchematicError::InvalidValue {
            property: "far".to_string(),
            node: "viewport".to_string(),
            expected: "far must be > near".to_string(),
            src: kdl_src.to_string(),
            span: node.span(),
        });
    }
    if let Some(aspect) = aspect
        && aspect <= 0.0
    {
        return Err(KdlSchematicError::InvalidValue {
            property: "aspect".to_string(),
            node: "viewport".to_string(),
            expected: "aspect must be > 0".to_string(),
            src: kdl_src.to_string(),
            span: node.span(),
        });
    }

    let active = bool_prop(node, "active").unwrap_or(false);

    let name = parse_name(node);
    let show_grid = bool_prop(node, "show_grid").unwrap_or(false);

    let show_arrows = bool_prop(node, "show_arrows").unwrap_or(true);

    let create_frustum = bool_prop(node, "create_frustum").unwrap_or(false);

    let show_frustums = node
        .get("show_frustums")
        .or_else(|| node.get("show_frustum"))
        .and_then(parse_bool_value)
        .unwrap_or(false);

    let frustums_color = if let Some(value) = node.get("frustums_color") {
        parse_viewport_color(value).ok_or_else(|| KdlSchematicError::InvalidValue {
            property: "frustums_color".to_string(),
            node: "viewport".to_string(),
            expected: "a named color or tuple string like \"(255,255,0,200)\"".to_string(),
            src: kdl_src.to_string(),
            span: node.span(),
        })?
    } else {
        default_viewport_frustums_color()
    };
    let projection_color = if let Some(value) = node.get("projection_color") {
        parse_viewport_color(value).ok_or_else(|| KdlSchematicError::InvalidValue {
            property: "projection_color".to_string(),
            node: "viewport".to_string(),
            expected: "a named color or tuple string like \"(255,255,0,200)\"".to_string(),
            src: kdl_src.to_string(),
            span: node.span(),
        })?
    } else {
        default_viewport_projection_color()
    };
    let frustums_thickness = node
        .get("frustums_thickness")
        .and_then(|v| v.as_float().or_else(|| v.as_integer().map(|i| i as f64)))
        .map(|v| v as f32)
        .unwrap_or_else(default_viewport_frustums_thickness);
    if frustums_thickness <= 0.0 {
        return Err(KdlSchematicError::InvalidValue {
            property: "frustums_thickness".to_string(),
            node: "viewport".to_string(),
            expected: "frustums_thickness must be > 0".to_string(),
            src: kdl_src.to_string(),
            span: node.span(),
        });
    }

    let frustums_up_marker = parse_frustum_up_marker(node, kdl_src)?;
    let frustums_up_marker_overlay = bool_prop(node, "frustums_up_marker_overlay").unwrap_or(false);

    let show_view_cube = bool_prop(node, "show_view_cube").unwrap_or(true);
    let view_cube_frame = parse_optional_geo_frame(node, "view_cube_frame", "viewport", kdl_src)?;
    let effects = bool_prop(node, "effects").unwrap_or(true);

    let hdr = bool_prop(node, "hdr").unwrap_or(false);
    let bloom = parse_viewport_bloom(node, kdl_src)?;
    let ev100 = node
        .get("ev100")
        .and_then(|v| v.as_float().or_else(|| v.as_integer().map(|i| i as f64)))
        .map(|v| v as f32);

    let pos = node
        .get("pos")
        .and_then(|v| v.as_string())
        .map(|s| s.to_string())
        .and_then(|s| {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        });

    let look_at = node
        .get("look_at")
        .and_then(|v| v.as_string())
        .map(|s| s.to_string())
        .and_then(|s| {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        });

    let frame = node
        .get("frame")
        .and_then(|v| v.as_string())
        .and_then(|s| GeoFrame::from_str(s).ok());
    let up = node
        .get("up")
        .and_then(|v| v.as_string())
        .map(|s| s.to_string())
        .and_then(|s| {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        });

    let smoothing = node
        .get("smoothing")
        .and_then(|v| v.as_float().or_else(|| v.as_integer().map(|i| i as f64)))
        .map(|v| v as f32)
        .unwrap_or(0.0);
    if !smoothing.is_finite() || smoothing < 0.0 {
        return Err(KdlSchematicError::InvalidValue {
            property: "smoothing".to_string(),
            node: "viewport".to_string(),
            expected: "smoothing must be >= 0".to_string(),
            src: kdl_src.to_string(),
            span: node.span(),
        });
    }

    let mut local_arrows = Vec::new();
    if let Some(children) = node.children() {
        for child in children.nodes() {
            if child.name().value() == "vector_arrow" {
                local_arrows.push(parse_vector_arrow(child, kdl_src)?);
            }
        }
    }

    Ok(Panel::Viewport(Viewport {
        fov,
        near,
        far,
        aspect,
        active,
        show_grid,
        show_arrows,
        create_frustum,
        show_frustums,
        frustums_color,
        projection_color,
        frustums_thickness,
        frustums_up_marker,
        frustums_up_marker_overlay,
        show_view_cube,
        view_cube_frame,
        effects,
        hdr,
        cinematic,
        bloom,
        ev100,
        name,
        pos,
        look_at,
        frame,
        up,
        smoothing,
        local_arrows,
        node_id: NodeId::default(),
    }))
}

fn parse_frustum_up_marker(
    node: &KdlNode,
    src: &str,
) -> Result<FrustumUpMarker, KdlSchematicError> {
    match node.get("frustums_up_marker").and_then(|v| v.as_string()) {
        None => Ok(FrustumUpMarker::default()),
        Some(value) => {
            FrustumUpMarker::from_str(value).map_err(|_| KdlSchematicError::InvalidValue {
                property: "frustums_up_marker".to_string(),
                node: "viewport".to_string(),
                expected: "none or highlight".to_string(),
                src: src.to_string(),
                span: node.span(),
            })
        }
    }
}

fn parse_viewport_bloom(
    node: &KdlNode,
    src: &str,
) -> Result<Option<BloomConfig>, KdlSchematicError> {
    let Some(children) = node.children() else {
        return Ok(None);
    };
    let Some(bloom_node) = children
        .nodes()
        .iter()
        .find(|n| n.name().value() == "bloom")
    else {
        return Ok(None);
    };

    let preset = match bloom_node.get("preset").and_then(|v| v.as_string()) {
        None | Some("natural") => BloomPreset::Natural,
        Some("old_school") => BloomPreset::OldSchool,
        Some(_) => {
            return Err(KdlSchematicError::InvalidValue {
                property: "preset".to_string(),
                node: "bloom".to_string(),
                expected: "\"natural\" or \"old_school\"".to_string(),
                src: src.to_string(),
                span: bloom_node.span(),
            });
        }
    };

    let config = BloomConfig {
        preset,
        intensity: float_prop(bloom_node, "intensity"),
        threshold: float_prop(bloom_node, "threshold"),
        threshold_softness: float_prop(bloom_node, "threshold_softness"),
    };

    for (prop, value) in [
        ("intensity", config.intensity),
        ("threshold", config.threshold),
        ("threshold_softness", config.threshold_softness),
    ] {
        if let Some(value) = value
            && value < 0.0
        {
            return Err(KdlSchematicError::InvalidValue {
                property: prop.to_string(),
                node: "bloom".to_string(),
                expected: "a non-negative number".to_string(),
                src: src.to_string(),
                span: bloom_node.span(),
            });
        }
    }

    Ok(Some(config))
}

fn parse_graph(node: &KdlNode, src: &str) -> Result<Panel, KdlSchematicError> {
    let kernel = parse_kernel_binding(node, "kernel");
    let eql = node
        .entries()
        .iter()
        .find(|e| e.name().is_none())
        .and_then(|e| e.value().as_string())
        .map(str::to_string)
        .unwrap_or_default();
    if kernel.is_none() && eql.is_empty() {
        return Err(KdlSchematicError::MissingProperty {
            property: "eql".to_string(),
            node: "graph".to_string(),
            src: src.to_string(),
            span: node.span(),
        });
    }

    let name = parse_name(node);

    let graph_type = node
        .get("type")
        .and_then(|v| v.as_string())
        .map(|s| match s {
            "line" => GraphType::Line,
            "point" => GraphType::Point,
            "bar" => GraphType::Bar,
            _ => GraphType::Line,
        })
        .unwrap_or(GraphType::Line);

    let locked = node.get("lock").and_then(|v| v.as_bool()).unwrap_or(false);

    let auto_y_range = node
        .get("auto_y_range")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);

    let y_range = if let (Some(y_min), Some(y_max)) = (
        node.get("y_min").and_then(|v| v.as_float()),
        node.get("y_max").and_then(|v| v.as_float()),
    ) {
        y_min..y_max
    } else {
        0.0..1.0
    };
    let colors: Vec<_> = parse_color_children_from_node(node).collect();

    Ok(Panel::Graph(Graph {
        eql,
        kernel,
        name,
        graph_type,
        locked,
        auto_y_range,
        y_range,
        node_id: NodeId::default(),
        colors,
    }))
}

fn parse_component_monitor(node: &KdlNode, src: &str) -> Result<Panel, KdlSchematicError> {
    let name = parse_name(node);
    let component_name = node
        .get("component_name")
        .and_then(|v| v.as_string())
        .ok_or_else(|| KdlSchematicError::MissingProperty {
            property: "component_name".to_string(),
            node: "component_monitor".to_string(),
            src: src.to_string(),
            span: node.span(),
        })?;

    Ok(Panel::ComponentMonitor(ComponentMonitor {
        component_name: component_name.to_string(),
        name,
    }))
}

/// Shared front matter of both gauges: positional (or named) `eql` and the
/// optional `source` frame (omit → inherit the schematic `coordinate`).
fn parse_gauge_eql_source(
    node: &KdlNode,
    src: &str,
    node_name: &str,
) -> Result<(String, Option<GeoFrame>), KdlSchematicError> {
    // Prefer positional eql (matches the grammar / graph), fall back to named.
    let eql = node
        .entries()
        .iter()
        .find(|e| e.name().is_none())
        .and_then(|e| e.value().as_string())
        .or_else(|| node.get("eql").and_then(|v| v.as_string()))
        .ok_or_else(|| KdlSchematicError::MissingProperty {
            property: "eql".to_string(),
            node: node_name.to_string(),
            src: src.to_string(),
            span: node.span(),
        })?
        .to_string();

    let source = match node.get("source").and_then(|v| v.as_string()) {
        Some(s) => Some(
            GeoFrame::from_str(s).map_err(|_| KdlSchematicError::InvalidValue {
                property: "source".to_string(),
                node: node_name.to_string(),
                expected: "ENU, NED, or ECEF".to_string(),
                src: src.to_string(),
                span: node.span(),
            })?,
        ),
        None => None,
    };
    Ok((eql, source))
}

fn parse_geo_position_gauge(node: &KdlNode, src: &str) -> Result<Panel, KdlSchematicError> {
    let name = parse_name(node);
    let (eql, source) = parse_gauge_eql_source(node, src, "geo_position_gauge")?;

    let display = match node.get("display").and_then(|v| v.as_string()) {
        Some(s) => DisplayFrame::from_str_ci(s).ok_or_else(|| KdlSchematicError::InvalidValue {
            property: "display".to_string(),
            node: "geo_position_gauge".to_string(),
            expected: "ECEF, NED, ENU, or LLA".to_string(),
            src: src.to_string(),
            span: node.span(),
        })?,
        None => DisplayFrame::default(),
    };

    Ok(Panel::GeoPositionGauge(GeoPositionGauge {
        eql,
        source,
        display,
        name,
        node_id: NodeId::default(),
    }))
}

fn parse_orientation_gauge(node: &KdlNode, src: &str) -> Result<Panel, KdlSchematicError> {
    let name = parse_name(node);
    let (eql, source) = parse_gauge_eql_source(node, src, "orientation_gauge")?;

    // Cartesian frames only: LLA is geodetic, not a rotation basis.
    let display = match node.get("display").and_then(|v| v.as_string()) {
        Some(s) => Some(
            GeoFrame::from_str(s).map_err(|_| KdlSchematicError::InvalidValue {
                property: "display".to_string(),
                node: "orientation_gauge".to_string(),
                expected: "ECEF, NED, or ENU".to_string(),
                src: src.to_string(),
                span: node.span(),
            })?,
        ),
        None => None,
    };

    // Optional `reference x y z w` child: the body→source attitude shown as
    // neutral by the gimbal.
    let reference = parse_optional_reference(node, src, "orientation_gauge")?;

    Ok(Panel::OrientationGauge(OrientationGauge {
        eql,
        source,
        display,
        reference,
        name,
        node_id: NodeId::default(),
    }))
}

fn parse_horizon_gauge(node: &KdlNode, src: &str) -> Result<Panel, KdlSchematicError> {
    let name = parse_name(node);
    // No `display`: a horizon is intrinsically local, so there is nothing to
    // re-express the attitude into.
    let (eql, source) = parse_gauge_eql_source(node, src, "horizon_gauge")?;
    let reference = parse_optional_reference(node, src, "horizon_gauge")?;

    Ok(Panel::HorizonGauge(HorizonGauge {
        eql,
        source,
        reference,
        name,
        node_id: NodeId::default(),
    }))
}

/// The optional `reference x y z w` child of a gauge node, if present.
fn parse_optional_reference(
    node: &KdlNode,
    src: &str,
    node_name: &str,
) -> Result<Option<[f64; 4]>, KdlSchematicError> {
    node.children()
        .into_iter()
        .flat_map(|c| c.nodes())
        .find(|child| child.name().value() == "reference")
        .map(|child| parse_reference_quat(child, src, node_name))
        .transpose()
}

fn parse_reference_quat(
    node: &KdlNode,
    src: &str,
    node_name: &str,
) -> Result<[f64; 4], KdlSchematicError> {
    let invalid = || KdlSchematicError::InvalidValue {
        property: "reference".to_string(),
        node: node_name.to_string(),
        expected: "four numeric entries: reference x y z w".to_string(),
        src: src.to_string(),
        span: node.span(),
    };
    let entries: Vec<_> = node
        .entries()
        .iter()
        .filter(|e| e.name().is_none())
        .collect();
    if entries.len() != 4 {
        return Err(invalid());
    }
    let mut q = [0f64; 4];
    for (idx, entry) in entries.iter().enumerate() {
        q[idx] = entry
            .value()
            .as_float()
            .or_else(|| entry.value().as_integer().map(|v| v as f64))
            .ok_or_else(invalid)?;
    }
    Ok(q)
}

fn parse_action_pane(node: &KdlNode, src: &str) -> Result<Panel, KdlSchematicError> {
    let name = require_name(node, src)?;

    let lua = node
        .get("lua")
        .and_then(|v| v.as_string())
        .ok_or_else(|| KdlSchematicError::MissingProperty {
            property: "lua".to_string(),
            node: "action_pane".to_string(),
            src: src.to_string(),
            span: node.span(),
        })?
        .to_string();

    Ok(Panel::ActionPane(ActionPane { name, lua }))
}

/// Typed properties of a node. A value it cannot use is an error rather than a
/// default, which the next save would write over what the author meant.
struct Props<'a> {
    node: &'a KdlNode,
    src: &'a str,
}

impl Props<'_> {
    fn get<T>(
        &self,
        key: &str,
        expected: &str,
        parse: impl FnOnce(&kdl::KdlValue) -> Option<T>,
    ) -> Result<Option<T>, KdlSchematicError> {
        let Some(entry) = self.node.entry(key) else {
            return Ok(None);
        };
        match parse(entry.value()) {
            Some(value) => Ok(Some(value)),
            None => Err(KdlSchematicError::InvalidValue {
                property: key.to_string(),
                node: self.node.name().to_string(),
                expected: expected.to_string(),
                src: self.src.to_string(),
                span: entry.span(),
            }),
        }
    }

    fn string(&self, key: &str) -> Result<Option<String>, KdlSchematicError> {
        self.get(key, "a string", |v| v.as_string().map(str::to_string))
    }

    fn number(&self, key: &str) -> Result<Option<f64>, KdlSchematicError> {
        self.get(key, "a number", |v| {
            v.as_float().or_else(|| v.as_integer().map(|i| i as f64))
        })
    }

    fn integer<T: TryFrom<i128>>(&self, key: &str) -> Result<Option<T>, KdlSchematicError> {
        self.get(key, "a non-negative integer in range", |v| {
            T::try_from(v.as_integer()?).ok()
        })
    }

    fn flag(&self, key: &str) -> Result<Option<bool>, KdlSchematicError> {
        self.get(key, "#true or #false", parse_bool_value)
    }

    /// A color property or child node.
    fn color(&self, key: &str) -> Result<Option<Color>, KdlSchematicError> {
        match parse_named_color_field(self.node, key) {
            Some(color) => Ok(Some(color)),
            None => self.get(key, "a color name or \"(r,g,b[,a])\"", |_| None),
        }
    }

    /// The `index`th positional argument, or the property `key`.
    fn required(&self, index: usize, key: &str) -> Result<String, KdlSchematicError> {
        let mut positional = self.node.entries().iter().filter(|e| e.name().is_none());
        if let Some(value) = positional.nth(index).and_then(|e| e.value().as_string()) {
            return Ok(value.to_string());
        }
        self.string(key)?.ok_or_else(|| self.missing(key))
    }

    fn missing(&self, key: &str) -> KdlSchematicError {
        KdlSchematicError::MissingProperty {
            property: key.to_string(),
            node: self.node.name().to_string(),
            src: self.src.to_string(),
            span: self.node.span(),
        }
    }

    fn children<T>(
        &self,
        parse: impl Fn(Props) -> Result<T, KdlSchematicError>,
    ) -> Result<Vec<T>, KdlSchematicError> {
        let nodes = self.node.children().map(|doc| doc.nodes());
        nodes
            .into_iter()
            .flatten()
            .map(|node| {
                parse(Props {
                    node,
                    src: self.src,
                })
            })
            .collect()
    }

    fn unknown_node(&self) -> KdlSchematicError {
        KdlSchematicError::UnknownNode {
            node_type: self.node.name().to_string(),
            src: self.src.to_string(),
            span: self.node.span(),
        }
    }
}

fn parse_video_overlay(props: Props) -> Result<VideoOverlay, KdlSchematicError> {
    match props.node.name().value() {
        "overlay_marker" => Ok(VideoOverlay::Marker {
            pos: props.required(0, "pos")?,
            active: props.string("active")?,
            size: props.string("size")?,
            shape: props
                .get("shape", "ring, circle, cross, plus, diamond, or box", |v| {
                    OverlayShape::from_str_ci(v.as_string()?)
                })?
                .unwrap_or_default(),
            radius: props.number("radius")?.map(|v| v as f32),
            color: props.color("color")?.unwrap_or(Color::WHITE),
            line_width: props.number("line_width")?.map(|v| v as f32),
            label: props.string("label")?,
            label_eql: props.string("label_eql")?,
            highlight_eql: props.string("highlight_eql")?,
            highlight_mask: props.integer("highlight_mask")?,
            highlight_color: props.color("highlight_color")?,
            group: props.string("group")?,
            filter_eql: props.string("filter_eql")?,
            max_age_ms: props.integer("max_age_ms")?,
        }),
        "overlay_ellipse" => Ok(VideoOverlay::Ellipse {
            center: props.required(0, "center")?,
            covariance: props
                .string("covariance")?
                .ok_or_else(|| props.missing("covariance"))?,
            active: props.string("active")?,
            confidence: props.number("confidence")?,
            color: props.color("color")?.unwrap_or(Color::WHITE),
            line_width: props.number("line_width")?.map(|v| v as f32),
            dashed: props.flag("dashed")?.unwrap_or(false),
            label: props.string("label")?,
            max_age_ms: props.integer("max_age_ms")?,
        }),
        _ => Err(props.unknown_node()),
    }
}

fn parse_video_stream(node: &KdlNode, src: &str) -> Result<Panel, KdlSchematicError> {
    let msg_name = node
        .entries()
        .iter()
        .find(|e| e.name().is_none())
        .and_then(|e| e.value().as_string())
        .unwrap_or_default()
        .to_string();

    let name = parse_name(node);
    let props = Props { node, src };

    Ok(Panel::VideoStream(VideoStream {
        msg_name,
        name,
        width: props.integer("width")?,
        height: props.integer("height")?,
        frame_time_eql: props.string("frame_time_eql")?,
        overlays: props.children(parse_video_overlay)?,
    }))
}

fn parse_log_stream(node: &KdlNode) -> Result<Panel, KdlSchematicError> {
    let msg_name = node
        .entries()
        .iter()
        .find(|e| e.name().is_none())
        .and_then(|e| e.value().as_string())
        .unwrap_or_default()
        .to_string();

    let name = parse_name(node);

    Ok(Panel::LogStream(LogStream { msg_name, name }))
}

fn parse_cam_params(s: &str) -> Option<[f64; 9]> {
    let vals: Vec<f64> = s
        .split(',')
        .map(|part| part.trim().parse::<f64>().ok())
        .collect::<Option<Vec<_>>>()?;
    vals.try_into().ok()
}

fn parse_telemetry_field(props: Props) -> Result<TelemetryField, KdlSchematicError> {
    if props.node.name().value() != "field" {
        return Err(props.unknown_node());
    }
    let format = props
        .get(
            "format",
            "a format such as scalar, enum, age, uv, or vec3",
            |v| TelemetryFormat::from_str_ci(v.as_string()?),
        )?
        .unwrap_or_default();
    let cam_params = props.get(
        "cam_params",
        "\"fx,fy,cx,cy,w,h,yaw_c2b,pitch_c2b,roll_c2b\"",
        |v| parse_cam_params(v.as_string()?),
    )?;
    if format.needs_camera() && cam_params.is_none() {
        return Err(props.missing("cam_params"));
    }
    Ok(TelemetryField {
        label: props.required(0, "label")?,
        eql: props.required(1, "eql")?,
        column: props.integer("column")?.unwrap_or(0),
        format,
        scale: props.number("scale")?,
        offset: props.number("offset")?,
        precision: props.integer("precision")?,
        unit: props.string("unit")?,
        signed: props.flag("signed")?.unwrap_or(false),
        enum_map: props.string("enum_map")?,
        bitmask: props.integer("bitmask")?,
        filter_eql: props.string("filter_eql")?,
        index_eql: props.string("index_eql")?,
        max_age_ms: props.integer("max_age_ms")?,
        cam_params,
        geoid_undulation_m: props.number("geoid_undulation_m")?,
        color: props.color("color")?,
    })
}

fn parse_telemetry_section(props: Props) -> Result<TelemetrySection, KdlSchematicError> {
    if props.node.name().value() != "section" {
        return Err(props.unknown_node());
    }
    Ok(TelemetrySection {
        title: props.required(0, "title")?,
        columns: props
            .get("columns", "1, 2, or 3", |v| {
                let columns = u8::try_from(v.as_integer()?).ok()?;
                (1..=3).contains(&columns).then_some(columns)
            })?
            .unwrap_or(1),
        col_titles: props
            .string("col_titles")?
            .map(|titles| titles.split('|').map(str::to_string).collect())
            .unwrap_or_default(),
        fields: props.children(parse_telemetry_field)?,
    })
}

fn parse_telemetry_panel(node: &KdlNode, src: &str) -> Result<Panel, KdlSchematicError> {
    let props = Props { node, src };
    Ok(Panel::TelemetryPanel(TelemetryPanel {
        name: parse_name(node),
        font_size: props.number("font_size")?.map(|v| v as f32),
        hide_empty: props.flag("hide_empty")?.unwrap_or(true),
        sections: props.children(parse_telemetry_section)?,
    }))
}

fn parse_query_table(node: &KdlNode) -> Result<Panel, KdlSchematicError> {
    let name = parse_name(node);
    let query = node
        .entries()
        .iter()
        .find(|e| e.name().is_none())
        .and_then(|e| e.value().as_string())
        .unwrap_or_default()
        .to_string();

    let query_type = node
        .get("type")
        .and_then(|v| v.as_string())
        .map(|s| match s {
            "sql" => QueryType::SQL,
            "eql" => QueryType::EQL,
            _ => QueryType::EQL,
        })
        .unwrap_or(QueryType::EQL);

    Ok(Panel::QueryTable(QueryTable {
        name,
        query,
        query_type,
    }))
}

fn parse_query_plot(node: &KdlNode, src: &str) -> Result<Panel, KdlSchematicError> {
    let name = require_name(node, src)?;

    let query = node
        .get("query")
        .and_then(|v| v.as_string())
        .ok_or_else(|| KdlSchematicError::MissingProperty {
            property: "query".to_string(),
            node: "query_plot".to_string(),
            src: src.to_string(),
            span: node.span(),
        })?
        .to_string();

    let refresh_interval = node
        .get("refresh_interval")
        .and_then(|v| v.as_integer())
        .map(|ms| Duration::from_millis(ms as u64))
        .unwrap_or(Duration::from_secs(1));

    let auto_refresh = node
        .get("auto_refresh")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let color = parse_color_from_node_or_children(node, None).unwrap_or(Color::WHITE);

    let query_type = node
        .get("type")
        .and_then(|v| v.as_string())
        .map(|s| match s {
            "sql" => QueryType::SQL,
            "eql" => QueryType::EQL,
            _ => QueryType::EQL,
        })
        .unwrap_or(QueryType::EQL);

    // Parse plot mode: "timeseries" (default) or "xy"
    let plot_mode = node
        .get("mode")
        .and_then(|v| v.as_string())
        .map(|s| match s.to_lowercase().as_str() {
            "xy" => PlotMode::XY,
            "timeseries" | "time_series" | "time-series" => PlotMode::TimeSeries,
            _ => PlotMode::TimeSeries,
        })
        .unwrap_or(PlotMode::TimeSeries);

    // Parse optional axis labels
    let x_label = node
        .get("x_label")
        .and_then(|v| v.as_string())
        .map(|s| s.to_string());

    let y_label = node
        .get("y_label")
        .and_then(|v| v.as_string())
        .map(|s| s.to_string());

    Ok(Panel::QueryPlot(QueryPlot {
        name,
        query,
        refresh_interval,
        auto_refresh,
        color,
        query_type,
        plot_mode,
        x_label,
        y_label,
        node_id: NodeId::default(),
    }))
}

fn parse_object_3d(node: &KdlNode, src: &str) -> Result<Object3D, KdlSchematicError> {
    let kernel = parse_kernel_binding(node, "kernel");
    let eql = node
        .entries()
        .iter()
        .find(|e| e.name().is_none())
        .and_then(|e| e.value().as_string())
        .map(str::to_string)
        .unwrap_or_default();
    if kernel.is_none() && eql.is_empty() {
        return Err(KdlSchematicError::MissingProperty {
            property: "eql".to_string(),
            node: "object_3d".to_string(),
            src: src.to_string(),
            span: node.span(),
        });
    }

    let frame = node
        .get("frame")
        .and_then(|v| v.as_string())
        .and_then(|s| GeoFrame::from_str(s).ok());
    let frame_orientation = parse_optional_geo_frame(node, "frame_orientation", "object_3d", src)?;
    let orientation = parse_rotation_kind(node, src)?;
    let sensor_visible = node
        .get("sensor_visible")
        .and_then(|value| value.as_bool())
        .unwrap_or(true);
    let mut icon = None;
    let mut mesh_visibility_range = None;
    let mut thrusters = Vec::new();

    let mesh = if let Some(children) = node.children() {
        let children_nodes = children.nodes();
        let mesh_node = children_nodes
            .iter()
            .find(|child| is_object_3d_mesh_node(child.name().value()));
        let mut parsed_mesh = parse_object_3d_mesh(mesh_node, src)?;

        if let Some(mn) = mesh_node {
            mesh_visibility_range = parse_visibility_range_from_children(mn);
        }

        let mut animations = Vec::new();
        for child in children_nodes {
            let child_name = child.name().value();
            if child_name == "animate" {
                let joint_name = child
                    .get("joint")
                    .and_then(|v| v.as_string())
                    .ok_or_else(|| KdlSchematicError::MissingProperty {
                        property: "joint".to_string(),
                        node: "animate".to_string(),
                        src: src.to_string(),
                        span: child.span(),
                    })?
                    .to_string();

                let eql_expr = child
                    .get("rotation_vector")
                    .and_then(|v| v.as_string())
                    .ok_or_else(|| KdlSchematicError::MissingProperty {
                        property: "rotation_vector".to_string(),
                        node: "animate".to_string(),
                        src: src.to_string(),
                        span: child.span(),
                    })?
                    .to_string();

                let interpolation = match child.get("interpolation") {
                    None => JointInterpolation::Linear,
                    Some(value) => match value.as_string() {
                        Some("linear") => JointInterpolation::Linear,
                        Some("step") => JointInterpolation::Step,
                        _ => {
                            return Err(KdlSchematicError::InvalidValue {
                                property: "interpolation".into(),
                                node: "animate".into(),
                                expected: "linear or step".into(),
                                src: src.to_string(),
                                span: child.span(),
                            });
                        }
                    },
                };
                animations.push(JointAnimation {
                    interpolation,
                    joint_name,
                    eql_expr,
                });
            } else if child_name == "icon" {
                icon = Some(parse_object_3d_icon(child, src)?);
            } else if child_name == "thruster" {
                thrusters.push(parse_thruster(child, src)?);
            }
        }

        if !animations.is_empty()
            && let Object3DMesh::Glb {
                path,
                scale,
                translate,
                rotate,
                emissivity,
                glow,
                glow_color,
                ..
            } = parsed_mesh
        {
            parsed_mesh = Object3DMesh::Glb {
                path,
                scale,
                translate,
                rotate,
                animations,
                emissivity,
                glow,
                glow_color,
            };
        }

        parsed_mesh
    } else {
        return Err(KdlSchematicError::MissingProperty {
            property: "mesh".to_string(),
            node: "object_3d".to_string(),
            src: src.to_string(),
            span: node.span(),
        });
    };

    Ok(Object3D {
        eql,
        mesh,
        frame,
        frame_orientation,
        orientation,
        sensor_visible,
        kernel,
        icon,
        thrusters,
        mesh_visibility_range,
        node_id: NodeId::default(),
    })
}

fn parse_optional_geo_frame(
    node: &KdlNode,
    property: &str,
    node_name: &str,
    src: &str,
) -> Result<Option<GeoFrame>, KdlSchematicError> {
    match node.get(property).and_then(|v| v.as_string()) {
        None => Ok(None),
        Some(value) => {
            GeoFrame::from_str(value)
                .map(Some)
                .map_err(|_| KdlSchematicError::InvalidValue {
                    property: property.to_string(),
                    node: node_name.to_string(),
                    expected: "ENU, NED, or ECEF".to_string(),
                    src: src.to_string(),
                    span: node.span(),
                })
        }
    }
}

fn parse_rotation_kind(node: &KdlNode, src: &str) -> Result<RotationKind, KdlSchematicError> {
    match node.get("orientation").and_then(|v| v.as_string()) {
        None => Ok(RotationKind::default()),
        Some(value) => match value.to_ascii_lowercase().as_str() {
            "relative" => Ok(RotationKind::Relative),
            "absolute" => Ok(RotationKind::Absolute),
            _ => Err(KdlSchematicError::InvalidValue {
                property: "orientation".to_string(),
                node: "object_3d".to_string(),
                expected: r#""relative" or "absolute""#.to_string(),
                src: src.to_string(),
                span: node.span(),
            }),
        },
    }
}

fn is_object_3d_mesh_node(name: &str) -> bool {
    matches!(
        name,
        "glb" | "sphere" | "box" | "cylinder" | "plane" | "ellipsoid"
    )
}

fn parse_thruster(node: &KdlNode, src: &str) -> Result<Thruster, KdlSchematicError> {
    let position = parse_tuple3::<f32>(node, "position").ok_or_else(|| {
        KdlSchematicError::MissingProperty {
            property: "position".to_string(),
            node: "thruster".to_string(),
            src: src.to_string(),
            span: node.span(),
        }
    })?;
    let direction = parse_tuple3::<f32>(node, "direction");
    let intensity = node
        .get("intensity")
        .and_then(|v| v.as_string())
        .ok_or_else(|| KdlSchematicError::MissingProperty {
            property: "intensity".to_string(),
            node: "thruster".to_string(),
            src: src.to_string(),
            span: node.span(),
        })?
        .trim()
        .to_string();
    if intensity.is_empty() {
        return Err(KdlSchematicError::InvalidValue {
            property: "intensity".to_string(),
            node: "thruster".to_string(),
            expected: "a non-empty EQL expression".to_string(),
            src: src.to_string(),
            span: node.span(),
        });
    }

    let scale = match node.entry("scale") {
        None => Thruster::default_scale(),
        Some(entry) => {
            let value = entry.value();
            if let Some(value) = value.as_float() {
                value as f32
            } else if let Some(value) = value.as_integer() {
                value as f32
            } else {
                return Err(KdlSchematicError::InvalidValue {
                    property: "scale".to_string(),
                    node: "thruster".to_string(),
                    expected: "a numeric value".to_string(),
                    src: src.to_string(),
                    span: entry.span(),
                });
            }
        }
    };

    let light = node
        .children()
        .and_then(|children| {
            children
                .nodes()
                .iter()
                .find(|child| child.name().value() == "light")
        })
        .map(|child| parse_thruster_light(child, src))
        .transpose()?;
    let thermal = node
        .children()
        .and_then(|children| {
            children
                .nodes()
                .iter()
                .find(|child| child.name().value() == "thermal")
        })
        .map(|child| parse_thruster_thermal(child, src))
        .transpose()?;

    // Repeated `effect "path"` child nodes: stacked layers rendered from the
    // same emitter (e.g. a camera-facing halo over a streaked core).
    let mut extra_effects = Vec::new();
    if let Some(children) = node.children() {
        for child in children.nodes() {
            if child.name().value() != "effect" {
                continue;
            }
            let path = child
                .entries()
                .iter()
                .find(|entry| entry.name().is_none())
                .and_then(|entry| entry.value().as_string())
                .ok_or_else(|| KdlSchematicError::MissingProperty {
                    property: "effect path (positional string)".to_string(),
                    node: "effect".to_string(),
                    src: src.to_string(),
                    span: child.span(),
                })?;
            extra_effects.push(path.to_string());
        }
    }

    Ok(Thruster {
        name: parse_name(node),
        body_frame: bool_prop(node, "body_frame").unwrap_or(false),
        position,
        direction,
        intensity,
        effect: node
            .get("effect")
            .and_then(|v| v.as_string())
            .map(|s| s.to_string())
            .unwrap_or_else(Thruster::default_effect),
        extra_effects,
        emission_rate: node
            .get("emission_rate")
            .and_then(|v| v.as_float().or_else(|| v.as_integer().map(|i| i as f64)))
            .map(|v| v as f32),
        cutoff: node
            .get("cutoff")
            .and_then(|v| v.as_float().or_else(|| v.as_integer().map(|i| i as f64)))
            .map(|v| v as f32)
            .unwrap_or_else(Thruster::default_cutoff),
        scale,
        light,
        thermal,
    })
}

fn parse_thruster_thermal(node: &KdlNode, src: &str) -> Result<ThrusterThermal, KdlSchematicError> {
    let numeric_prop = |name: &str| -> Result<Option<f32>, KdlSchematicError> {
        let Some(entry) = node.entry(name) else {
            return Ok(None);
        };
        entry
            .value()
            .as_float()
            .or_else(|| entry.value().as_integer().map(|value| value as f64))
            .map(|value| Some(value as f32))
            .ok_or_else(|| KdlSchematicError::InvalidValue {
                property: name.to_string(),
                node: "thermal".to_string(),
                expected: "a numeric value".to_string(),
                src: src.to_string(),
                span: entry.span(),
            })
    };
    let temperature_c =
        numeric_prop("temperature_c")?.ok_or_else(|| KdlSchematicError::MissingProperty {
            property: "temperature_c".to_string(),
            node: "thermal".to_string(),
            src: src.to_string(),
            span: node.span(),
        })?;
    ThrusterThermal::new(
        temperature_c,
        numeric_prop("end_temperature_c")?,
        numeric_prop("emissivity")?.unwrap_or(1.0),
    )
    .map_err(|expected| KdlSchematicError::InvalidValue {
        property: "thermal".to_string(),
        node: "thermal".to_string(),
        expected: expected.to_string(),
        src: src.to_string(),
        span: node.span(),
    })
}

fn parse_thruster_light(node: &KdlNode, src: &str) -> Result<ThrusterLight, KdlSchematicError> {
    let float_prop = |name: &str| {
        node.get(name)
            .and_then(|v| v.as_float().or_else(|| v.as_integer().map(|i| i as f64)))
            .map(|v| v as f32)
    };
    let color =
        parse_tuple3::<f32>(node, "color").ok_or_else(|| KdlSchematicError::MissingProperty {
            property: "color".to_string(),
            node: "light".to_string(),
            src: src.to_string(),
            span: node.span(),
        })?;
    let intensity = float_prop("intensity").ok_or_else(|| KdlSchematicError::MissingProperty {
        property: "intensity".to_string(),
        node: "light".to_string(),
        src: src.to_string(),
        span: node.span(),
    })?;
    Ok(ThrusterLight {
        color,
        intensity,
        range: float_prop("range").unwrap_or_else(ThrusterLight::default_range),
        offset: float_prop("offset").unwrap_or(0.0),
        spot_angle: float_prop("spot_angle"),
        shadows: bool_prop(node, "shadows").unwrap_or(false),
    })
}

fn parse_object_3d_icon(node: &KdlNode, src: &str) -> Result<Object3DIcon, KdlSchematicError> {
    let has_path = node.get("path").and_then(|v| v.as_string()).is_some();
    let has_builtin = node.get("builtin").and_then(|v| v.as_string()).is_some();

    let source = if has_path && has_builtin {
        return Err(KdlSchematicError::MissingProperty {
            property: "path OR builtin (not both)".to_string(),
            node: "icon".to_string(),
            src: src.to_string(),
            span: node.span(),
        });
    } else if let Some(path) = node.get("path").and_then(|v| v.as_string()) {
        Object3DIconSource::Path(path.to_string())
    } else if let Some(name) = node.get("builtin").and_then(|v| v.as_string()) {
        Object3DIconSource::Builtin(name.to_string())
    } else {
        return Err(KdlSchematicError::MissingProperty {
            property: "path or builtin".to_string(),
            node: "icon".to_string(),
            src: src.to_string(),
            span: node.span(),
        });
    };

    let color = parse_color_from_node_or_children(node, None).unwrap_or_else(default_icon_color);

    let size = node
        .get("size")
        .and_then(|v| v.as_float().or_else(|| v.as_integer().map(|i| i as f64)))
        .map(|v| v as f32)
        .unwrap_or_else(default_icon_size);

    let visibility_range = parse_visibility_range_from_children(node);

    Ok(Object3DIcon {
        source,
        color,
        size,
        visibility_range,
        fill: bool_prop(node, "fill").unwrap_or(true),
    })
}

fn parse_visibility_range_from_children(node: &KdlNode) -> Option<VisRange> {
    let children = node.children()?;
    let vr_node = children
        .nodes()
        .iter()
        .find(|n| n.name().value() == "visibility_range")?;

    let min = vr_node
        .get("min")
        .and_then(|v| v.as_float().or_else(|| v.as_integer().map(|i| i as f64)))
        .map(|v| v as f32)
        .unwrap_or(0.0);
    let max = vr_node
        .get("max")
        .and_then(|v| v.as_float().or_else(|| v.as_integer().map(|i| i as f64)))
        .map(|v| v as f32)
        .unwrap_or(f32::MAX);
    let fade_distance = vr_node
        .get("fade_distance")
        .and_then(|v| v.as_float().or_else(|| v.as_integer().map(|i| i as f64)))
        .map(|v| v as f32)
        .unwrap_or(0.0);

    Some(VisRange {
        min,
        max,
        fade_distance,
    })
}

fn parse_object_3d_mesh(
    node: Option<&KdlNode>,
    src: &str,
) -> Result<Object3DMesh, KdlSchematicError> {
    let node = node.ok_or_else(|| KdlSchematicError::MissingProperty {
        property: "mesh".to_string(),
        node: "object_3d".to_string(),
        src: src.to_string(),
        span: (0, 0).into(),
    })?;

    fn numeric_prop(node: &KdlNode, prop: &str) -> Option<f64> {
        node.get(prop)
            .and_then(|v| v.as_float().or_else(|| v.as_integer().map(|i| i as f64)))
    }

    match node.name().value() {
        "glb" => {
            let path = node
                .get("path")
                .and_then(|v| v.as_string())
                .ok_or_else(|| KdlSchematicError::MissingProperty {
                    property: "path".to_string(),
                    node: "glb".to_string(),
                    src: src.to_string(),
                    span: node.span(),
                })?
                .to_string();

            let scale = node.get("scale").and_then(|v| v.as_float()).unwrap_or(1.0) as f32;

            let translate = parse_tuple3::<f32>(node, "translate").unwrap_or((0.0, 0.0, 0.0));
            let rotate = parse_tuple3::<f32>(node, "rotate").unwrap_or((0.0, 0.0, 0.0));
            let emissivity = numeric_prop(node, "emissivity")
                .map(|v| v as f32)
                .unwrap_or(0.0);
            let glow = numeric_prop(node, "glow").map(|v| v as f32).unwrap_or(0.0);
            let glow_color = node.get("glow_color").and_then(parse_viewport_color);

            Ok(Object3DMesh::Glb {
                path,
                scale,
                translate,
                rotate,
                animations: Vec::new(), // Animations are parsed at object_3d level, not glb level
                emissivity,
                glow,
                glow_color,
            })
        }
        "sphere" => {
            let radius =
                numeric_prop(node, "radius").ok_or_else(|| KdlSchematicError::MissingProperty {
                    property: "radius".to_string(),
                    node: "sphere".to_string(),
                    src: src.to_string(),
                    span: node.span(),
                })? as f32;

            let mesh = Mesh::Sphere { radius };
            let material = parse_material_from_node(node).unwrap_or(Material::color(1.0, 1.0, 1.0));

            Ok(Object3DMesh::Mesh { mesh, material })
        }
        "box" => {
            let x = numeric_prop(node, "x").ok_or_else(|| KdlSchematicError::MissingProperty {
                property: "x".to_string(),
                node: "box".to_string(),
                src: src.to_string(),
                span: node.span(),
            })? as f32;

            let y = numeric_prop(node, "y").ok_or_else(|| KdlSchematicError::MissingProperty {
                property: "y".to_string(),
                node: "box".to_string(),
                src: src.to_string(),
                span: node.span(),
            })? as f32;

            let z = numeric_prop(node, "z").ok_or_else(|| KdlSchematicError::MissingProperty {
                property: "z".to_string(),
                node: "box".to_string(),
                src: src.to_string(),
                span: node.span(),
            })? as f32;

            let mesh = Mesh::Box { x, y, z };
            let material = parse_material_from_node(node).unwrap_or(Material::color(1.0, 1.0, 1.0));

            Ok(Object3DMesh::Mesh { mesh, material })
        }
        "cylinder" => {
            let radius =
                numeric_prop(node, "radius").ok_or_else(|| KdlSchematicError::MissingProperty {
                    property: "radius".to_string(),
                    node: "cylinder".to_string(),
                    src: src.to_string(),
                    span: node.span(),
                })? as f32;

            let height =
                numeric_prop(node, "height").ok_or_else(|| KdlSchematicError::MissingProperty {
                    property: "height".to_string(),
                    node: "cylinder".to_string(),
                    src: src.to_string(),
                    span: node.span(),
                })? as f32;

            let mesh = Mesh::Cylinder { radius, height };
            let material = parse_material_from_node(node).unwrap_or(Material::color(1.0, 1.0, 1.0));

            Ok(Object3DMesh::Mesh { mesh, material })
        }
        "plane" => {
            let size = numeric_prop(node, "size").map(|v| v as f32).unwrap_or(10.0);

            let width = numeric_prop(node, "width")
                .map(|v| v as f32)
                .unwrap_or(size);

            let depth = numeric_prop(node, "depth")
                .map(|v| v as f32)
                .unwrap_or(size);

            let mesh = Mesh::Plane { width, depth };
            let material = parse_material_from_node(node).unwrap_or(Material::color(1.0, 1.0, 1.0));

            Ok(Object3DMesh::Mesh { mesh, material })
        }
        "ellipsoid" => {
            let scale = node
                .get("scale")
                .and_then(|v| v.as_string())
                .map(str::to_string)
                .unwrap_or_else(impeller_wkt::default_ellipsoid_scale_expr);

            let color = parse_color_from_node_or_children(node, None)
                .unwrap_or_else(impeller_wkt::default_ellipsoid_color);

            let error_covariance_cholesky = node
                .get("error_covariance_cholesky")
                .and_then(|v| v.as_string())
                .map(str::to_string);

            let error_covariance = node
                .get("error_covariance")
                .and_then(|v| v.as_string())
                .map(str::to_string);

            let error_confidence_interval = node
                .get("error_confidence_interval")
                .and_then(|v| v.as_float())
                .map(|f| f as f32)
                .unwrap_or_else(impeller_wkt::default_ellipsoid_confidence_interval);

            let show_grid = node
                .get("show_grid")
                .and_then(|v| v.as_bool())
                .unwrap_or_else(impeller_wkt::default_ellipsoid_show_grid);

            let grid_color = node
                .children()
                .and_then(|c| c.nodes().iter().find(|n| n.name().value() == "grid_color"))
                .and_then(parse_color_from_node)
                .unwrap_or_else(impeller_wkt::default_ellipsoid_grid_color);

            Ok(Object3DMesh::Ellipsoid {
                scale,
                color,
                error_covariance_cholesky,
                error_covariance,
                error_covariance_cholesky_kernel: parse_kernel_binding(
                    node,
                    "error_covariance_cholesky_kernel",
                ),
                error_covariance_kernel: parse_kernel_binding(node, "error_covariance_kernel"),
                error_confidence_interval,
                show_grid,
                grid_color,
            })
        }
        _ => Err(KdlSchematicError::UnknownNode {
            node_type: node.name().value().to_string(),
            src: src.to_string(),
            span: node.span(),
        }),
    }
}

fn parse_line_3d(node: &KdlNode, src: &str) -> Result<Line3d, KdlSchematicError> {
    let eql = node
        .entries()
        .iter()
        .find(|e| e.name().is_none())
        .and_then(|e| e.value().as_string())
        .ok_or_else(|| KdlSchematicError::MissingProperty {
            property: "eql".to_string(),
            node: "line_3d".to_string(),
            src: src.to_string(),
            span: node.span(),
        })?
        .to_string();

    let line_width = node
        .get("line_width")
        .and_then(|v| v.as_float())
        .unwrap_or(1.0) as f32;

    let color = parse_color_from_node_or_children(node, None);
    let future_color = parse_named_color_field(node, "future_color");

    let perspective = node
        .get("perspective")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);

    let frame = node
        .get("frame")
        .and_then(|v| v.as_string())
        .and_then(|s| GeoFrame::from_str(s).ok());

    Ok(Line3d {
        eql,
        line_width,
        color,
        future_color,
        perspective,
        frame,
        node_id: NodeId::default(),
    })
}

fn parse_point_trails(node: &KdlNode, src: &str) -> Result<PointTrails, KdlSchematicError> {
    let component = node
        .entries()
        .iter()
        .find(|e| e.name().is_none())
        .and_then(|e| e.value().as_string())
        .ok_or_else(|| KdlSchematicError::MissingProperty {
            property: "component".to_string(),
            node: "point_trails".to_string(),
            src: src.to_string(),
            span: node.span(),
        })?
        .to_string();
    let float = |name: &str| float_prop(node, name).unwrap_or(1.0);
    let frame = node
        .get("frame")
        .and_then(|v| v.as_string())
        .and_then(|s| GeoFrame::from_str(s).ok());
    let head_shape = match node.get("head_shape").and_then(|v| v.as_string()) {
        None | Some("cube") => PointTrailsHeadShape::Cube,
        Some("sphere") => PointTrailsHeadShape::Sphere,
        Some(_) => {
            return Err(KdlSchematicError::InvalidValue {
                property: "head_shape".to_string(),
                node: "point_trails".to_string(),
                expected: r#""cube" or "sphere""#.to_string(),
                src: src.to_string(),
                span: node.span(),
            });
        }
    };
    let max_length = float_prop(node, "max_length");
    if max_length.is_some_and(|value| !value.is_finite() || value <= 0.0) {
        return Err(KdlSchematicError::InvalidValue {
            property: "max_length".to_string(),
            node: "point_trails".to_string(),
            expected: "a positive distance in meters".to_string(),
            src: src.to_string(),
            span: node.span(),
        });
    }

    Ok(PointTrails {
        component,
        status: node
            .get("status")
            .and_then(|v| v.as_string())
            .map(str::to_string),
        start: node
            .get("start")
            .and_then(|v| v.as_string())
            .map(str::to_string),
        head_size: float("head_size"),
        head_shape,
        line_width: float("line_width"),
        max_length,
        color: parse_color_from_node_or_children(node, None),
        hit_color: parse_named_color_field(node, "hit_color"),
        frame,
        node_id: NodeId::default(),
    })
}

/// Parses a named color field (e.g. `future_color`) from a property string or a
/// matching child node. Unlike [`parse_color_from_node_or_children`], this never
/// reads the node's own positional color args.
fn parse_named_color_field(node: &KdlNode, field: &str) -> Option<Color> {
    if let Some(text) = node.get(field).and_then(|v| v.as_string())
        && let Some(color) = parse_color_from_text(text)
    {
        return Some(color);
    }

    if let Some(children) = node.children() {
        for child in children.nodes() {
            if child.name().value() == field
                && let Some(color) = parse_color_from_node(child)
            {
                return Some(color);
            }
        }
    }

    None
}

fn parse_arrow_thickness(node: &KdlNode, src: &str) -> Result<ArrowThickness, KdlSchematicError> {
    let Some(entry) = node.entry("arrow_thickness") else {
        return Ok(ArrowThickness::default());
    };

    let value = entry.value();
    if let Some(value) = value.as_float() {
        return Ok(ArrowThickness::new(value as f32));
    }
    if let Some(value) = value.as_integer() {
        return Ok(ArrowThickness::new(value as f32));
    }
    if let Some(value) = value.as_string() {
        if let Ok(parsed) = value.parse::<f32>() {
            return Ok(ArrowThickness::new(parsed));
        }

        return Err(KdlSchematicError::InvalidValue {
            property: "arrow_thickness".to_string(),
            node: "vector_arrow".to_string(),
            expected: "a numeric value for arrow_thickness (e.g. 1.000)".to_string(),
            src: src.to_string(),
            span: entry.span(),
        });
    }

    Err(KdlSchematicError::InvalidValue {
        property: "arrow_thickness".to_string(),
        node: "vector_arrow".to_string(),
        expected: "a numeric value for arrow_thickness (e.g. 1.000)".to_string(),
        src: src.to_string(),
        span: entry.span(),
    })
}

fn parse_vector_arrow(node: &KdlNode, src: &str) -> Result<VectorArrow3d, KdlSchematicError> {
    let vector = node
        .entries()
        .iter()
        .find(|e| e.name().is_none())
        .and_then(|e| e.value().as_string())
        .ok_or_else(|| KdlSchematicError::MissingProperty {
            property: "vector".to_string(),
            node: "vector_arrow".to_string(),
            src: src.to_string(),
            span: node.span(),
        })?
        .to_string();

    let origin = node
        .get("origin")
        .and_then(|v| v.as_string())
        .map(|s| s.to_string());

    let scale = match node.entry("scale") {
        None => 1.0,
        Some(entry) => {
            let value = entry.value();
            if let Some(value) = value.as_float() {
                value
            } else if let Some(value) = value.as_integer() {
                value as f64
            } else {
                return Err(KdlSchematicError::InvalidValue {
                    property: "scale".to_string(),
                    node: "vector_arrow".to_string(),
                    expected: "a numeric value".to_string(),
                    src: src.to_string(),
                    span: entry.span(),
                });
            }
        }
    };

    let name = parse_name(node);

    let body_frame = node
        .get("body_frame")
        .or_else(|| node.get("in_body_frame"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let normalize = node
        .get("normalize")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let show_name = node
        .get("show_name")
        .or_else(|| node.get("display_name"))
        .and_then(|v| v.as_bool())
        .unwrap_or(true);

    let thickness = parse_arrow_thickness(node, src)?;

    let label_position = match node.entry("label_position") {
        None => LabelPosition::None,
        Some(entry) => {
            let value = entry.value();
            if let Some(s) = value.as_string() {
                if let Some(prior) = s.strip_suffix("m") {
                    match prior.parse() {
                        Ok(v) => LabelPosition::Absolute(v),
                        Err(e) => {
                            return Err(KdlSchematicError::InvalidValue {
                                property: "label_position".to_string(),
                                node: "vector_arrow".to_string(),
                                expected: format!(
                                    "a numeric value before the meter marker 'm' but had error: {e}"
                                ),
                                src: src.to_string(),
                                span: entry.span(),
                            });
                        }
                    }
                } else {
                    match s.parse::<f32>() {
                        Ok(v) => {
                            if (0.0..=1.0).contains(&v) {
                                LabelPosition::Proportionate(v)
                            } else {
                                return Err(KdlSchematicError::InvalidValue {
                                    property: "label_position".to_string(),
                                    node: "vector_arrow".to_string(),
                                    expected: format!(
                                        "a numeric value between [0,1] but was {v:.2}"
                                    ),
                                    src: src.to_string(),
                                    span: entry.span(),
                                });
                            }
                        }
                        Err(e) => {
                            return Err(KdlSchematicError::InvalidValue {
                                property: "label_position".to_string(),
                                node: "vector_arrow".to_string(),
                                expected: format!("a numeric value expected but had error: {e}"),
                                src: src.to_string(),
                                span: entry.span(),
                            });
                        }
                    }
                }
            } else {
                let label_position = if let Some(value) = value.as_float() {
                    value as f32
                } else if let Some(value) = value.as_integer() {
                    value as f32
                } else {
                    return Err(KdlSchematicError::InvalidValue {
                        property: "label_position".to_string(),
                        node: "vector_arrow".to_string(),
                        expected: "a numeric value between 0.0 and 1.0".to_string(),
                        src: src.to_string(),
                        span: entry.span(),
                    });
                };
                LabelPosition::Proportionate(label_position.clamp(0.0, 1.0))
            }
        }
    };

    let color = parse_color_from_node_or_children(node, None).unwrap_or(Color::WHITE);

    let frame = node
        .get("frame")
        .and_then(|v| v.as_string())
        .and_then(|s| GeoFrame::from_str(s).ok());

    Ok(VectorArrow3d {
        vector,
        origin,
        scale,
        name,
        color,
        body_frame,
        normalize,
        show_name,
        thickness,
        label_position,
        frame,
        node_id: NodeId::default(),
    })
}

fn parse_color_from_node_or_children(node: &KdlNode, color_tag: Option<&str>) -> Option<Color> {
    // First try to parse color from the node itself
    if let Some(color) = parse_color_from_node(node) {
        return Some(color);
    }

    // If no color found on the node, look for color child nodes
    if let Some(children) = node.children() {
        for child in children.nodes() {
            let name = child.name().value();
            let matches_tag = if let Some(color_tag) = color_tag {
                name == color_tag
            } else {
                // Accept both “color” and the British “colour” spelling for compatibility
                matches!(name, "color" | "colour")
            };

            if matches_tag && let Some(color) = parse_color_from_node(child) {
                return Some(color);
            }
        }
    }

    None
}

fn parse_tuple3<T: FromStr>(node: &KdlNode, property: &str) -> Option<(T, T, T)> {
    let value_str = node.get(property).and_then(|v| v.as_string())?;

    // Parse string like "(1.0, 2.0, 3.0)" or "(1, 2, 3)"
    let trimmed = value_str.trim();
    if !trimmed.starts_with('(') || !trimmed.ends_with(')') {
        return None;
    }

    let inner = &trimmed[1..trimmed.len() - 1];
    let parts: Vec<&str> = inner.split(',').collect();

    if parts.len() != 3 {
        return None;
    }

    let x = parts[0].trim().parse::<T>().ok()?;
    let y = parts[1].trim().parse::<T>().ok()?;
    let z = parts[2].trim().parse::<T>().ok()?;

    Some((x, y, z))
}

fn color_component_from_integer(value: i64) -> Option<f32> {
    if (0..=255).contains(&value) {
        Some((value as f32) / 255.0)
    } else {
        None
    }
}

fn parse_color_component_value(value: &kdl::KdlValue) -> Option<f32> {
    if let Some(integer) = value.as_integer() {
        let Ok(integer) = i64::try_from(integer) else {
            return None;
        };
        color_component_from_integer(integer)
    } else {
        None
    }
}

fn parse_color_component_str(value: &str) -> Option<f32> {
    value
        .parse::<i64>()
        .ok()
        .and_then(color_component_from_integer)
}

fn parse_color_from_text(value: &str) -> Option<Color> {
    let trimmed = value.trim();

    if let Some(named) = parse_named_color(trimmed) {
        return Some(named);
    }

    if !trimmed.starts_with('(') || !trimmed.ends_with(')') {
        return None;
    }

    let values: Vec<&str> = trimmed[1..trimmed.len() - 1]
        .split(',')
        .map(|s| s.trim())
        .collect();
    if values.len() < 3 {
        return None;
    }

    let (Some(r), Some(g), Some(b)) = (
        parse_color_component_str(values[0]),
        parse_color_component_str(values[1]),
        parse_color_component_str(values[2]),
    ) else {
        return None;
    };

    let a = values
        .get(3)
        .and_then(|v| parse_color_component_str(v))
        .unwrap_or(1.0);
    Some(Color::rgba(r, g, b, a))
}

fn parse_viewport_color(value: &kdl::KdlValue) -> Option<Color> {
    value.as_string().and_then(parse_color_from_text)
}

fn parse_named_color(name: &str) -> Option<Color> {
    color_from_name(name)
}

fn parse_color_from_node(node: &KdlNode) -> Option<Color> {
    // First try to read from positional arguments (0,1,2,3)
    let entries = node.entries();
    let positional_entries: Vec<_> = entries.iter().filter(|e| e.name().is_none()).collect();

    if positional_entries.len() >= 3
        && let (Some(r), Some(g), Some(b)) = (
            parse_color_component_value(positional_entries[0].value()),
            parse_color_component_value(positional_entries[1].value()),
            parse_color_component_value(positional_entries[2].value()),
        )
    {
        let a = positional_entries
            .get(3)
            .and_then(|entry| parse_color_component_value(entry.value()))
            .unwrap_or(1.0);

        return Some(Color::rgba(r, g, b, a));
    }

    if let Some(first) = positional_entries.first()
        && let Some(name) = first.value().as_string()
        && let Some(mut color) = parse_named_color(name)
    {
        if let Some(alpha_entry) = positional_entries.get(1)
            && let Some(alpha) = parse_color_component_value(alpha_entry.value())
        {
            color.a = alpha;
        }
        return Some(color);
    }

    if let Some(color_value) = node.get("color").and_then(|v| v.as_string()) {
        if color_value.starts_with('(') && color_value.ends_with(')') {
            let values: Vec<&str> = color_value[1..color_value.len() - 1]
                .split(',')
                .map(|s| s.trim())
                .collect();

            if values.len() >= 3
                && let (Some(r), Some(g), Some(b)) = (
                    parse_color_component_str(values[0]),
                    parse_color_component_str(values[1]),
                    parse_color_component_str(values[2]),
                )
            {
                let a = values
                    .get(3)
                    .and_then(|v| parse_color_component_str(v))
                    .unwrap_or(1.0);

                return Some(Color::rgba(r, g, b, a));
            }
        }

        // Fall back to named colors
        parse_named_color(color_value)
    } else {
        None
    }
}

fn parse_color_children_from_node(node: &KdlNode) -> impl Iterator<Item = Color> {
    node.children()
        .into_iter()
        .flat_map(|c| c.nodes())
        .filter_map(parse_color_from_node)
}

fn parse_emissivity_value(value: &kdl::KdlValue) -> Option<f32> {
    let parsed = if let Some(number) = value.as_float() {
        number as f32
    } else if let Some(integer) = value.as_integer() {
        i64::try_from(integer).ok()? as f32
    } else {
        value.as_string()?.parse::<f32>().ok()?
    };

    Some(parsed.clamp(0.0, 1.0))
}

fn parse_material_from_node(node: &KdlNode) -> Option<Material> {
    parse_color_from_node_or_children(node, None).map(|color| {
        let emissivity = node
            .get("emissivity")
            .and_then(parse_emissivity_value)
            .unwrap_or(0.0);
        Material {
            base_color: color,
            emissivity,
        }
    })
}

#[cfg(test)]
mod tests {
    use crate::ser::serialize_schematic;

    use super::*;

    #[test]
    fn parse_window_inline_content_roundtrip() {
        let kdl = r#"window title="Motor Panel" {
    tabs {
        graph "drone.motor_input"
    }
}
"#;
        let parsed = parse_schematic(kdl).unwrap();
        let serialized = serialize_schematic(&parsed);
        let again = parse_schematic(&serialized).unwrap();
        assert_eq!(parsed, again);
    }

    #[test]
    fn test_parse_timeline_config() {
        let kdl = r#"timeline played_color="mint" future_color="white" follow_latest=#true"#;
        let schematic = parse_schematic(kdl).unwrap();

        assert!(schematic.elems.is_empty());
        let timeline = schematic
            .timeline
            .expect("timeline config should be parsed");
        assert_eq!(timeline.played_color, Color::MINT);
        assert_eq!(timeline.future_color, Color::WHITE);
        assert!(timeline.follow_latest);
    }

    #[test]
    fn test_parse_timeline_range_and_telemetry_mode() {
        let kdl = r#"
timeline follow_latest=#true range="last_5s"
telemetry_mode #true
"#;
        let schematic = parse_schematic(kdl).unwrap();
        let timeline = schematic
            .timeline
            .expect("timeline config should be parsed");
        assert_eq!(timeline.range.as_deref(), Some("last_5s"));
        assert!(schematic.telemetry_mode);
    }

    #[test]
    fn test_duplicate_timeline_nodes_are_rejected() {
        let err = parse_schematic(
            r#"
timeline range="last_30s"
timeline
"#,
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("at most one timeline") || msg.contains("timeline"),
            "unexpected error: {msg}"
        );
    }

    #[test]
    fn test_parse_timeline_unknown_range_is_rejected() {
        let err = parse_schematic(r#"timeline range="last_3days""#).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("range") || msg.contains("last_3days"),
            "unexpected error: {msg}"
        );
    }

    #[test]
    fn test_parse_skybox_config() {
        let schematic = parse_schematic(r#"skybox name="desert_night""#).unwrap();

        assert!(schematic.elems.is_empty());
        assert_eq!(
            schematic
                .skybox
                .expect("skybox config should be parsed")
                .name,
            "desert_night"
        );
    }

    #[test]
    fn test_parse_rc_jet_schematic_has_no_skybox() {
        let kdl = include_str!("../tests/corpus/sources/examples/bdx.kdl");
        let schematic = parse_schematic(kdl).expect("rc-jet schematic should parse");
        assert!(
            schematic.skybox.is_none(),
            "rc-jet schematic must not embed a skybox; activate via the command palette"
        );
    }

    #[test]
    fn test_parse_apollo_lander_schematic_keeps_truth_as_trail_only() {
        let kdl = include_str!("../tests/corpus/sources/examples/apollo-lander.kdl");
        let schematic = parse_schematic(kdl).expect("apollo lander schematic should parse");

        let object_eqls: Vec<_> = schematic
            .elems
            .iter()
            .filter_map(|elem| match elem {
                SchematicElem::Object3d(obj) => Some(obj.eql.as_str()),
                _ => None,
            })
            .collect();

        assert!(object_eqls.contains(&"lander.world_pos"));
        assert!(
            !object_eqls.contains(&"lander_truth.world_pos"),
            "lander_truth should remain replay data/trail, not a second rendered LM"
        );
        assert!(schematic.elems.iter().any(|elem| matches!(
            elem,
            SchematicElem::Line3d(line) if line.eql == "lander_truth.world_pos"
        )));
    }

    #[test]
    fn test_parse_timeline_unknown_properties_are_rejected() {
        let kdl = r#"timeline unexpected=#true"#;
        assert!(parse_schematic(kdl).is_err());
    }

    #[test]
    fn test_parse_timeline_child_color() {
        let kdl = r#"
timeline follow_latest=#true {
  played_color mint
  future_color hyperblue
}
"#;
        let schematic = parse_schematic(kdl).unwrap();

        let timeline = schematic
            .timeline
            .expect("timeline config should be parsed");
        assert_eq!(timeline.played_color, Color::MINT);
        assert_eq!(timeline.future_color, Color::HYPERBLUE);
        assert!(timeline.follow_latest);
    }

    #[test]
    fn test_parse_simple_viewport() {
        let kdl = r#"viewport name="main" fov=60.0 active=#true show_grid=#true"#;
        let schematic = parse_schematic(kdl).unwrap();

        assert_eq!(schematic.elems.len(), 1);
        if let SchematicElem::Panel(Panel::Viewport(viewport)) = &schematic.elems[0] {
            assert_eq!(viewport.name, Some("main".to_string()));
            assert_eq!(viewport.fov, 60.0);
            assert!(viewport.active);
            assert!(viewport.show_grid);
            assert!(viewport.show_view_cube);
        } else {
            panic!("Expected viewport panel");
        }
    }

    #[test]
    fn test_parse_viewport_bool_string_values() {
        // Bare identifiers like `True` are strings in KDL 2.0, not booleans;
        // they previously parsed as false silently.
        for (kdl, expected_hdr) in [
            (r#"viewport hdr=True"#, true),
            (r#"viewport hdr="true""#, true),
            (r#"viewport hdr=#true"#, true),
            (r#"viewport hdr=False"#, false),
            (r#"viewport hdr=#false"#, false),
        ] {
            let schematic = parse_schematic(kdl).unwrap();
            let SchematicElem::Panel(Panel::Viewport(viewport)) = &schematic.elems[0] else {
                panic!("Expected viewport panel");
            };
            assert_eq!(viewport.hdr, expected_hdr, "kdl: {kdl}");
        }
    }

    #[test]
    fn test_parse_viewport_with_view_cube_disabled() {
        let kdl = r#"viewport show_view_cube=#false"#;
        let schematic = parse_schematic(kdl).unwrap();

        assert_eq!(schematic.elems.len(), 1);
        if let SchematicElem::Panel(Panel::Viewport(viewport)) = &schematic.elems[0] {
            assert!(!viewport.show_view_cube);
            assert!(viewport.effects);
        } else {
            panic!("Expected viewport panel");
        }
    }

    #[test]
    fn test_parse_viewport_with_view_cube_frame() {
        let kdl = r#"viewport frame="ECEF" view_cube_frame="ENU""#;
        let schematic = parse_schematic(kdl).unwrap();

        assert_eq!(schematic.elems.len(), 1);
        if let SchematicElem::Panel(Panel::Viewport(viewport)) = &schematic.elems[0] {
            assert_eq!(viewport.frame, Some(GeoFrame::ECEF));
            assert_eq!(viewport.view_cube_frame, Some(GeoFrame::ENU));
        } else {
            panic!("Expected viewport panel");
        }
    }

    #[test]
    fn test_parse_viewport_invalid_view_cube_frame_is_an_error() {
        let err = parse_schematic(r#"viewport view_cube_frame="ECI""#)
            .expect_err("invalid view_cube_frame should fail");
        let msg = err.to_string();
        assert!(
            msg.contains("view_cube_frame") && msg.contains("ENU"),
            "unexpected error: {msg}"
        );
    }

    #[test]
    fn test_parse_viewport_effects_disabled() {
        let kdl = r#"viewport effects=#false"#;
        let schematic = parse_schematic(kdl).unwrap();

        assert_eq!(schematic.elems.len(), 1);
        if let SchematicElem::Panel(Panel::Viewport(viewport)) = &schematic.elems[0] {
            assert!(!viewport.effects);
        } else {
            panic!("Expected viewport panel");
        }
    }

    #[test]
    fn test_cinematic_viewport_requires_earth() {
        let err = parse_schematic("viewport cinematic=#true").unwrap_err();
        let KdlSchematicError::InvalidValue {
            property, expected, ..
        } = err
        else {
            panic!("expected InvalidValue, got {err:?}");
        };
        assert_eq!(property, "cinematic");
        assert!(expected.contains("earth"), "{expected}");
    }

    #[test]
    fn test_earth_requires_cinematic_viewport() {
        let err = parse_schematic("environment { earth }").unwrap_err();
        let KdlSchematicError::InvalidValue {
            property, expected, ..
        } = err
        else {
            panic!("expected InvalidValue, got {err:?}");
        };
        assert_eq!(property, "cinematic");
        assert!(expected.contains("cinematic"), "{expected}");
    }

    #[test]
    fn test_cinematic_rejects_hdr_mix() {
        let kdl = r#"
environment { earth }
viewport name="cine" cinematic=#true
viewport name="hdr" hdr=#true
"#;
        let err = parse_schematic(kdl).unwrap_err();
        let KdlSchematicError::InvalidValue {
            property, expected, ..
        } = err
        else {
            panic!("expected InvalidValue, got {err:?}");
        };
        assert_eq!(property, "hdr");
        assert!(expected.contains("cinematic"), "{expected}");
    }

    #[test]
    fn test_cinematic_rejects_two_cinematic_viewports() {
        let kdl = r#"
environment { earth }
viewport name="a" cinematic=#true
viewport name="b" cinematic=#true
"#;
        let err = parse_schematic(kdl).unwrap_err();
        let KdlSchematicError::InvalidValue { expected, .. } = err else {
            panic!("expected InvalidValue, got {err:?}");
        };
        assert!(expected.contains("at most one"), "{expected}");
    }

    #[test]
    fn test_earth_with_cinematic_and_regular_viewport() {
        let kdl = r#"
environment { earth }
hsplit {
    viewport name="cine" cinematic=#true
    viewport name="aux"
}
"#;
        let schematic = parse_schematic(kdl).unwrap();
        assert!(schematic.environment.unwrap().earth.is_some());
        let SchematicElem::Panel(Panel::HSplit(split)) = &schematic.elems[0] else {
            panic!("expected hsplit");
        };
        let Panel::Viewport(cine) = &split.panels[0] else {
            panic!("expected cine viewport");
        };
        let Panel::Viewport(aux) = &split.panels[1] else {
            panic!("expected aux viewport");
        };
        assert!(cine.cinematic);
        assert!(!aux.cinematic);
        assert!(!cine.hdr);
        assert!(!aux.hdr);
        assert_eq!(cine.fov, 45.0);
        assert_eq!(aux.fov, 45.0);
    }

    #[test]
    fn falcon9_style_cinematic_viewport_is_a_single_owner() {
        let schematic = parse_schematic(
            r#"
environment { earth }
viewport name="Chase" cinematic=#true ev100=13.5
"#,
        )
        .unwrap();
        impeller_wkt::validate_single_cinematic_environment(Some(&schematic), &[]).unwrap();
    }

    #[test]
    fn cinematic_viewport_plus_cinematic_sensor_is_rejected() {
        let schematic = parse_schematic(
            r#"
environment { earth }
viewport name="Chase" cinematic=#true
"#,
        )
        .unwrap();
        let err = impeller_wkt::validate_single_cinematic_environment(
            Some(&schematic),
            &[impeller_wkt::SensorCameraConfig {
                camera_name: "bdx.fpv_cam".into(),
                cinematic: true,
                ..Default::default()
            }],
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("Chase"), "{msg}");
        assert!(msg.contains("bdx.fpv_cam"), "{msg}");
        assert!(msg.contains("Bevy 0.19"), "{msg}");
    }

    #[test]
    fn test_parse_viewport_show_frustums() {
        let kdl = r#"viewport show_frustums=#true"#;
        let schematic = parse_schematic(kdl).unwrap();

        assert_eq!(schematic.elems.len(), 1);
        let SchematicElem::Panel(Panel::Viewport(viewport)) = &schematic.elems[0] else {
            panic!("Expected viewport panel");
        };
        assert!(viewport.show_frustums);
    }

    #[test]
    fn test_parse_viewport_create_frustum() {
        let kdl = r#"viewport create_frustum=#true"#;
        let schematic = parse_schematic(kdl).unwrap();

        assert_eq!(schematic.elems.len(), 1);
        let SchematicElem::Panel(Panel::Viewport(viewport)) = &schematic.elems[0] else {
            panic!("Expected viewport panel");
        };
        assert!(viewport.create_frustum);
    }

    #[test]
    fn test_parse_viewport_show_frustum_legacy() {
        let kdl = r#"viewport show_frustum=#true"#;
        let schematic = parse_schematic(kdl).unwrap();

        assert_eq!(schematic.elems.len(), 1);
        let SchematicElem::Panel(Panel::Viewport(viewport)) = &schematic.elems[0] else {
            panic!("Expected viewport panel");
        };
        assert!(viewport.show_frustums);
    }

    #[test]
    fn test_parse_viewport_near_far() {
        let kdl = r#"viewport near=0.05 far=500.0"#;
        let schematic = parse_schematic(kdl).unwrap();

        assert_eq!(schematic.elems.len(), 1);
        let SchematicElem::Panel(Panel::Viewport(viewport)) = &schematic.elems[0] else {
            panic!("Expected viewport panel");
        };
        assert_eq!(viewport.near, Some(0.05));
        assert_eq!(viewport.far, Some(500.0));
    }

    #[test]
    fn test_parse_viewport_aspect() {
        let kdl = r#"viewport aspect=1.7778"#;
        let schematic = parse_schematic(kdl).unwrap();

        assert_eq!(schematic.elems.len(), 1);
        let SchematicElem::Panel(Panel::Viewport(viewport)) = &schematic.elems[0] else {
            panic!("Expected viewport panel");
        };
        assert_eq!(viewport.aspect, Some(1.7778));
    }

    #[test]
    fn test_parse_viewport_smoothing() {
        let kdl = r#"viewport smoothing=0.3"#;
        let schematic = parse_schematic(kdl).unwrap();

        assert_eq!(schematic.elems.len(), 1);
        let SchematicElem::Panel(Panel::Viewport(viewport)) = &schematic.elems[0] else {
            panic!("Expected viewport panel");
        };
        assert!((viewport.smoothing - 0.3).abs() < f32::EPSILON);
    }

    #[test]
    fn test_parse_viewport_smoothing_defaults_to_zero() {
        let kdl = r#"viewport"#;
        let schematic = parse_schematic(kdl).unwrap();

        let SchematicElem::Panel(Panel::Viewport(viewport)) = &schematic.elems[0] else {
            panic!("Expected viewport panel");
        };
        assert_eq!(viewport.smoothing, 0.0);
    }

    #[test]
    fn test_parse_viewport_rejects_negative_smoothing() {
        let kdl = r#"viewport smoothing=-0.5"#;
        let err = parse_schematic(kdl).unwrap_err();

        match err {
            KdlSchematicError::InvalidValue { property, node, .. } => {
                assert_eq!(property, "smoothing");
                assert_eq!(node, "viewport");
            }
            other => panic!("Expected invalid value error, got {other:?}"),
        }
    }

    #[test]
    fn test_parse_viewport_rejects_invalid_near_far_pair() {
        let kdl = r#"viewport near=1.0 far=0.5"#;
        let err = parse_schematic(kdl).unwrap_err();

        match err {
            KdlSchematicError::InvalidValue { property, node, .. } => {
                assert_eq!(property, "far");
                assert_eq!(node, "viewport");
            }
            other => panic!("Expected invalid value error, got {other:?}"),
        }
    }

    #[test]
    fn test_parse_viewport_rejects_invalid_aspect() {
        let kdl = r#"viewport aspect=0.0"#;
        let err = parse_schematic(kdl).unwrap_err();

        match err {
            KdlSchematicError::InvalidValue { property, node, .. } => {
                assert_eq!(property, "aspect");
                assert_eq!(node, "viewport");
            }
            other => panic!("Expected invalid value error, got {other:?}"),
        }
    }

    #[test]
    fn test_parse_viewport_frustums_style() {
        let kdl = r#"viewport show_frustums=#true frustums_color="yalk" projection_color="mint" frustums_thickness=0.012"#;
        let schematic = parse_schematic(kdl).unwrap();

        assert_eq!(schematic.elems.len(), 1);
        let SchematicElem::Panel(Panel::Viewport(viewport)) = &schematic.elems[0] else {
            panic!("Expected viewport panel");
        };
        assert!(viewport.show_frustums);
        assert_eq!(viewport.frustums_color, Color::YALK);
        assert_eq!(viewport.projection_color, Color::MINT);
        assert!((viewport.frustums_thickness - 0.012).abs() < f32::EPSILON);
    }

    #[test]
    fn test_parse_viewport_frustums_up_marker() {
        for (value, expected) in [
            ("none", FrustumUpMarker::None),
            ("HIGHLIGHT", FrustumUpMarker::Highlight),
        ] {
            let kdl = format!(r#"viewport create_frustum=#true frustums_up_marker="{value}""#);
            let schematic = parse_schematic(&kdl).unwrap();
            let SchematicElem::Panel(Panel::Viewport(viewport)) = &schematic.elems[0] else {
                panic!("Expected viewport panel");
            };
            assert_eq!(viewport.frustums_up_marker, expected);
        }
    }

    #[test]
    fn test_parse_viewport_frustums_up_marker_defaults_to_none() {
        let schematic = parse_schematic(r#"viewport create_frustum=#true"#).unwrap();
        let SchematicElem::Panel(Panel::Viewport(viewport)) = &schematic.elems[0] else {
            panic!("Expected viewport panel");
        };
        assert_eq!(viewport.frustums_up_marker, FrustumUpMarker::None);
        assert!(!viewport.frustums_up_marker_overlay);
    }

    #[test]
    fn test_parse_viewport_frustums_up_marker_overlay() {
        let schematic = parse_schematic(
            r#"viewport create_frustum=#true frustums_up_marker="highlight" frustums_up_marker_overlay=#true"#,
        )
        .unwrap();
        let SchematicElem::Panel(Panel::Viewport(viewport)) = &schematic.elems[0] else {
            panic!("Expected viewport panel");
        };
        assert!(viewport.frustums_up_marker_overlay);
    }

    #[test]
    fn test_parse_viewport_rejects_invalid_frustums_up_marker() {
        let err = parse_schematic(r#"viewport frustums_up_marker="triangle""#).unwrap_err();

        match err {
            KdlSchematicError::InvalidValue { property, node, .. } => {
                assert_eq!(property, "frustums_up_marker");
                assert_eq!(node, "viewport");
            }
            other => panic!("Expected invalid value error, got {other:?}"),
        }
    }

    #[test]
    fn test_parse_viewport_rejects_invalid_frustums_thickness() {
        let kdl = r#"viewport frustums_thickness=0.0"#;
        let err = parse_schematic(kdl).unwrap_err();

        match err {
            KdlSchematicError::InvalidValue { property, node, .. } => {
                assert_eq!(property, "frustums_thickness");
                assert_eq!(node, "viewport");
            }
            other => panic!("Expected invalid value error, got {other:?}"),
        }
    }

    #[test]
    fn test_parse_viewport_rejects_invalid_frustums_color() {
        let kdl = r#"viewport frustums_color="not_a_color""#;
        let err = parse_schematic(kdl).unwrap_err();

        match err {
            KdlSchematicError::InvalidValue { property, node, .. } => {
                assert_eq!(property, "frustums_color");
                assert_eq!(node, "viewport");
            }
            other => panic!("Expected invalid value error, got {other:?}"),
        }
    }

    #[test]
    fn test_parse_viewport_rejects_invalid_projection_color() {
        let kdl = r#"viewport projection_color="not_a_color""#;
        let err = parse_schematic(kdl).unwrap_err();

        match err {
            KdlSchematicError::InvalidValue { property, node, .. } => {
                assert_eq!(property, "projection_color");
                assert_eq!(node, "viewport");
            }
            other => panic!("Expected invalid value error, got {other:?}"),
        }
    }

    #[test]
    fn test_parse_viewport_rejects_partial_color_tuple() {
        let kdl = r#"viewport frustums_color="(255,)""#;
        let err = parse_schematic(kdl).unwrap_err();
        match err {
            KdlSchematicError::InvalidValue { property, .. } => {
                assert_eq!(property, "frustums_color");
            }
            other => panic!("Expected invalid value error, got {other:?}"),
        }
    }

    #[test]
    fn test_parse_viewport_rejects_two_component_color_tuple() {
        let kdl = r#"viewport frustums_color="(255,128)""#;
        let err = parse_schematic(kdl).unwrap_err();
        match err {
            KdlSchematicError::InvalidValue { property, .. } => {
                assert_eq!(property, "frustums_color");
            }
            other => panic!("Expected invalid value error, got {other:?}"),
        }
    }

    #[test]
    fn test_parse_graph_kernel_binding() {
        let kdl = r#"
graph kernel="schematics/kernels/abc123" name="Cholesky" {
    input "drone.nav.covariance"
}
"#;
        let schematic = parse_schematic(kdl).unwrap();
        let SchematicElem::Panel(Panel::Graph(graph)) = &schematic.elems[0] else {
            panic!("Expected graph panel");
        };
        let kernel = graph.kernel.as_ref().expect("kernel binding");
        assert_eq!(kernel.asset, "schematics/kernels/abc123");
        assert_eq!(kernel.hash, "abc123");
        assert_eq!(kernel.inputs[0].component, "drone.nav.covariance");
        let roundtrip = crate::serialize_schematic(&schematic);
        let parsed = parse_schematic(&roundtrip).unwrap();
        assert_eq!(parsed, schematic);
    }

    #[test]
    fn test_kernel_input_dtype_and_shape_roundtrip() {
        let kdl = r#"
graph kernel="schematics/kernels/abc123" name="Cholesky" {
    input "drone.nav.covariance" dtype="f32" shape="3,3"
}
object_3d kernel="schematics/kernels/poseabc" {
    input "drone.world_pos" dtype="f64" shape="7"
    sphere radius=0.2
}
object_3d "drone.world_pos" {
    ellipsoid error_covariance_cholesky_kernel="schematics/kernels/cholabc" {
        input "drone.nav.covariance" dtype="f32" shape="3,3"
    }
}
"#;
        let schematic = parse_schematic(kdl).unwrap();
        let SchematicElem::Panel(Panel::Graph(graph)) = &schematic.elems[0] else {
            panic!("Expected graph panel");
        };
        let graph_input = &graph.kernel.as_ref().expect("kernel").inputs[0];
        assert_eq!(graph_input.dtype, "f32");
        assert_eq!(graph_input.shape, vec![3, 3]);

        let SchematicElem::Object3d(pose) = &schematic.elems[1] else {
            panic!("expected pose object");
        };
        let pose_input = &pose.kernel.as_ref().expect("pose kernel").inputs[0];
        assert_eq!(pose_input.dtype, "f64");
        assert_eq!(pose_input.shape, vec![7]);

        let SchematicElem::Object3d(ellip) = &schematic.elems[2] else {
            panic!("expected ellipsoid object");
        };
        let impeller_wkt::Object3DMesh::Ellipsoid {
            error_covariance_cholesky_kernel: Some(chol),
            ..
        } = &ellip.mesh
        else {
            panic!("expected cholesky kernel");
        };
        assert_eq!(chol.inputs[0].dtype, "f32");
        assert_eq!(chol.inputs[0].shape, vec![3, 3]);

        let roundtrip = crate::serialize_schematic(&schematic);
        let parsed = parse_schematic(&roundtrip).unwrap();
        assert_eq!(parsed, schematic);
    }

    #[test]
    fn test_parse_object_and_ellipsoid_kernel_bindings() {
        let kdl = r#"
object_3d kernel="schematics/kernels/poseabc" {
    input "drone.world_pos"
    sphere radius=0.2
}
object_3d "drone.world_pos" {
    ellipsoid error_covariance_cholesky_kernel="schematics/kernels/cholabc" {
        input "drone.nav.covariance"
    }
}
"#;
        let schematic = parse_schematic(kdl).unwrap();
        let SchematicElem::Object3d(pose) = &schematic.elems[0] else {
            panic!("expected object");
        };
        let pose_kernel = pose.kernel.as_ref().expect("pose kernel");
        assert_eq!(pose_kernel.hash, "poseabc");
        assert_eq!(pose_kernel.inputs[0].component, "drone.world_pos");
        let SchematicElem::Object3d(ellip) = &schematic.elems[1] else {
            panic!("expected ellipsoid object");
        };
        let impeller_wkt::Object3DMesh::Ellipsoid {
            error_covariance_cholesky_kernel: Some(chol),
            ..
        } = &ellip.mesh
        else {
            panic!("expected cholesky kernel");
        };
        assert_eq!(chol.hash, "cholabc");
        assert_eq!(chol.inputs[0].component, "drone.nav.covariance");
        let roundtrip = crate::serialize_schematic(&schematic);
        let parsed = parse_schematic(&roundtrip).unwrap();
        assert_eq!(parsed, schematic);
    }

    #[test]
    fn test_ellipsoid_kernel_preserves_translucent_color() {
        let kdl = r#"
object_3d "drone.world_pos" {
    ellipsoid error_covariance_cholesky_kernel="schematics/kernels/cholabc" {
        input "drone.nav.covariance"
        color 64 180 255 40
    }
}
"#;
        let schematic = parse_schematic(kdl).unwrap();
        let SchematicElem::Object3d(ellip) = &schematic.elems[0] else {
            panic!("expected ellipsoid object");
        };
        let impeller_wkt::Object3DMesh::Ellipsoid {
            color,
            error_covariance_cholesky_kernel: Some(_),
            ..
        } = &ellip.mesh
        else {
            panic!("expected cholesky kernel ellipsoid");
        };
        assert!((color.a - 40.0 / 255.0).abs() < f32::EPSILON);
        let roundtrip = crate::serialize_schematic(&schematic);
        assert!(
            roundtrip.contains("color 64 180 255 40"),
            "kernel inputs must not drop ellipsoid color: {roundtrip}"
        );
        let parsed = parse_schematic(&roundtrip).unwrap();
        let SchematicElem::Object3d(ellip) = &parsed.elems[0] else {
            panic!("expected ellipsoid object");
        };
        let impeller_wkt::Object3DMesh::Ellipsoid { color, .. } = &ellip.mesh else {
            panic!("expected ellipsoid");
        };
        assert!((color.r - 64.0 / 255.0).abs() < f32::EPSILON);
        assert!((color.g - 180.0 / 255.0).abs() < f32::EPSILON);
        assert!((color.b - 255.0 / 255.0).abs() < f32::EPSILON);
        assert!((color.a - 40.0 / 255.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_display_kernel_hash_payload_is_canonical() {
        let artifact = DisplayKernelArtifact {
            version: 1,
            hash: "should-not-appear".into(),
            batch_size: 256,
            inputs: vec![DisplayKernelTensor {
                name: "cov".into(),
                component: "drone.nav.covariance".into(),
                shape: vec![6],
                dtype: "f64".into(),
            }],
            outputs: vec![DisplayKernelTensor {
                name: String::new(),
                component: String::new(),
                shape: vec![3, 3],
                dtype: "f64".into(),
            }],
            scalar_mlir: "module {}".into(),
            batched_mlir: "module {}".into(),
        };
        let payload = String::from_utf8(artifact.hash_payload().unwrap()).unwrap();
        assert!(!payload.contains("should-not-appear"));
        assert!(!payload.contains("\"version\""));
        assert_eq!(
            payload,
            r#"{"batch_size":256,"batched_mlir":"module {}","inputs":[{"component":"drone.nav.covariance","dtype":"f64","name":"cov","shape":[6]}],"outputs":[{"dtype":"f64","shape":[3,3]}],"scalar_mlir":"module {}"}"#
        );
    }

    #[test]
    fn test_parse_graph() {
        let kdl = r#"graph "a.world_pos" name="Position Graph" type="line""#;
        let schematic = parse_schematic(kdl).unwrap();

        assert_eq!(schematic.elems.len(), 1);
        if let SchematicElem::Panel(Panel::Graph(graph)) = &schematic.elems[0] {
            assert_eq!(graph.eql, "a.world_pos");
            assert_eq!(graph.name, Some("Position Graph".to_string()));
            assert_eq!(graph.graph_type, GraphType::Line);
        } else {
            panic!("Expected graph panel");
        }
    }

    #[test]
    fn test_parse_graph_colors() {
        let kdl = r#"
graph "rocket.fins[2], rocket.fins[3]" {
    color 255 0 0
    color 0 255 0
}
"#;
        let schematic = parse_schematic(kdl).unwrap();

        assert_eq!(schematic.elems.len(), 1);
        let SchematicElem::Panel(Panel::Graph(graph)) = &schematic.elems[0] else {
            panic!("Expected graph panel");
        };
        assert_eq!(graph.colors.len(), 2);
        assert_eq!(graph.colors[0], Color::rgb(1.0, 0.0, 0.0));
        assert_eq!(graph.colors[1], Color::rgb(0.0, 1.0, 0.0));
    }

    /// I would like for this test to pass in the future. That is, I want the
    /// parsing to fail because color is given no positional arguments, but it
    /// looks sensible given its keyword arguments. Currently this will parse
    /// without error and the sphere will be white instead of red.
    #[ignore]
    #[test]
    fn test_parse_object_3d_sphere_old() {
        let kdl = r#"
object_3d "a.world_pos" {
    sphere radius=0.2 {
        color r=1.0 g=0.0 b=0.0
    }
}
    "#;
        assert!(parse_schematic(kdl).is_err());
    }

    #[test]
    fn test_parse_object_3d_sphere() {
        let kdl = r#"
object_3d "a.world_pos" {
    sphere radius=0.2 {
        color 255 0 0
    }
}
"#;
        let schematic = parse_schematic(kdl).unwrap();

        assert_eq!(schematic.elems.len(), 1);
        if let SchematicElem::Object3d(obj) = &schematic.elems[0] {
            assert_eq!(obj.eql, "a.world_pos");
            if let Object3DMesh::Mesh { mesh, material } = &obj.mesh {
                if let Mesh::Sphere { radius } = mesh {
                    assert_eq!(*radius, 0.2);
                } else {
                    panic!("Expected sphere mesh");
                }
                assert_eq!(material.base_color.r, 1.0);
                assert_eq!(material.base_color.g, 0.0);
                assert_eq!(material.base_color.b, 0.0);
            } else {
                panic!("Expected mesh object");
            }
        } else {
            panic!("Expected object_3d");
        }
    }

    #[test]
    fn test_parse_coordinate_with_origin() {
        let kdl = r#"coordinate frame="NED" lat=34.72 lon=-86.64 alt=180"#;
        let schematic = parse_schematic(kdl).unwrap();
        assert_eq!(schematic.frame, Some(GeoFrame::NED));
        assert_eq!(
            schematic.origin,
            Some(GeoOriginConfig {
                latitude: 34.72,
                longitude: -86.64,
                altitude: 180.0,
            })
        );
    }

    #[test]
    fn test_parse_coordinate_origin_alt_defaults_to_zero() {
        let kdl = r#"coordinate frame="ENU" lat=10.5 lon=20.25"#;
        let schematic = parse_schematic(kdl).unwrap();
        assert_eq!(
            schematic.origin,
            Some(GeoOriginConfig {
                latitude: 10.5,
                longitude: 20.25,
                altitude: 0.0,
            })
        );
    }

    #[test]
    fn test_parse_coordinate_without_origin() {
        let schematic = parse_schematic(r#"coordinate frame="NED""#).unwrap();
        assert_eq!(schematic.frame, Some(GeoFrame::NED));
        assert_eq!(schematic.origin, None);
    }

    #[test]
    fn test_parse_coordinate_lat_without_lon_is_an_error() {
        assert!(parse_schematic(r#"coordinate frame="NED" lat=34.72"#).is_err());
        assert!(parse_schematic(r#"coordinate frame="NED" lon=-86.64"#).is_err());
        assert!(parse_schematic(r#"coordinate frame="NED" alt=100.0"#).is_err());
    }

    #[test]
    fn test_parse_object_3d_with_ned_frame() {
        let kdl = r#"
object_3d frame="NED" "ball.world_pos" {
    sphere radius=0.2 {
        color orange
    }
}
"#;
        let schematic = parse_schematic(kdl).unwrap();

        assert_eq!(schematic.elems.len(), 1);
        if let SchematicElem::Object3d(obj) = &schematic.elems[0] {
            assert_eq!(obj.eql, "ball.world_pos");
            assert!(matches!(obj.frame, Some(GeoFrame::NED)));
            assert_eq!(obj.orientation, RotationKind::Relative);
        } else {
            panic!("Expected object_3d");
        }
    }

    #[test]
    fn test_parse_object_3d_with_absolute_orientation() {
        let kdl = r#"
object_3d frame="NED" orientation=absolute sensor_visible=#false "ball.world_pos" {
    glb path="compass.glb"
}
"#;
        let schematic = parse_schematic(kdl).unwrap();

        assert_eq!(schematic.elems.len(), 1);
        if let SchematicElem::Object3d(obj) = &schematic.elems[0] {
            assert_eq!(obj.eql, "ball.world_pos");
            assert!(matches!(obj.frame, Some(GeoFrame::NED)));
            assert_eq!(obj.orientation, RotationKind::Absolute);
            assert!(!obj.sensor_visible);
        } else {
            panic!("Expected object_3d");
        }
    }

    #[test]
    fn test_parse_object_3d_invalid_orientation_is_an_error() {
        let kdl = r#"
object_3d frame="NED" orientation=world "ball.world_pos" {
    sphere radius=0.2
}
"#;
        assert!(parse_schematic(kdl).is_err());
    }

    #[test]
    fn test_roundtrip_object_3d_absolute_orientation() {
        let original = r#"
object_3d frame="NED" orientation=absolute "ball.world_pos" {
    sphere radius=0.2 {
        color orange
    }
}
"#;
        let parsed = parse_schematic(original).unwrap();
        let serialized = crate::ser::serialize_schematic(&parsed);
        let reparsed = parse_schematic(&serialized).unwrap();
        if let SchematicElem::Object3d(obj) = &reparsed.elems[0] {
            assert_eq!(obj.orientation, RotationKind::Absolute);
        } else {
            panic!("Expected object_3d");
        }
    }

    #[test]
    fn test_roundtrip_object_3d_icon_fill() {
        let original = r#"
object_3d "ball.world_pos" {
    sphere radius=0.2
    icon builtin="radio_button_unchecked" fill=#false
}
object_3d "ball.world_pos" {
    sphere radius=0.2
    icon builtin="circle"
}
"#;
        let parsed = parse_schematic(original).unwrap();
        let serialized = crate::ser::serialize_schematic(&parsed);
        let reparsed = parse_schematic(&serialized).unwrap();
        let fills: Vec<_> = reparsed
            .elems
            .iter()
            .map(|elem| match elem {
                SchematicElem::Object3d(obj) => obj.icon.as_ref().expect("icon").fill,
                _ => panic!("Expected object_3d"),
            })
            .collect();
        assert_eq!(fills, [false, true]);
    }

    #[test]
    fn test_parse_object_3d_with_frame_orientation() {
        let kdl = r#"
object_3d frame="ECEF" frame_orientation="NED" "(0,0,0,1, 0,0,0)" {
    sphere radius=0.2 {
        color orange
    }
}
"#;
        let schematic = parse_schematic(kdl).unwrap();

        if let SchematicElem::Object3d(obj) = &schematic.elems[0] {
            assert_eq!(obj.frame, Some(GeoFrame::ECEF));
            assert_eq!(obj.frame_orientation, Some(GeoFrame::NED));
        } else {
            panic!("Expected object_3d");
        }
    }

    #[test]
    fn test_parse_object_3d_invalid_frame_orientation_is_an_error() {
        let kdl = r#"
object_3d frame_orientation="ECI" "ball.world_pos" {
    sphere radius=0.2
}
"#;
        assert!(parse_schematic(kdl).is_err());
    }

    #[test]
    fn test_roundtrip_object_3d_frame_orientation() {
        let original = r#"
object_3d frame="ECEF" frame_orientation="NED" "ball.world_pos" {
    sphere radius=0.2 {
        color orange
    }
}
"#;
        let parsed = parse_schematic(original).unwrap();
        let serialized = crate::ser::serialize_schematic(&parsed);
        let reparsed = parse_schematic(&serialized).unwrap();
        if let SchematicElem::Object3d(obj) = &reparsed.elems[0] {
            assert_eq!(obj.frame, Some(GeoFrame::ECEF));
            assert_eq!(obj.frame_orientation, Some(GeoFrame::NED));
        } else {
            panic!("Expected object_3d");
        }
    }

    #[test]
    fn test_parse_object_3d_with_enu_frame() {
        let kdl = r#"
object_3d "entity.world_pos" frame="ENU" {
    glb path="model.glb"
}
"#;
        let schematic = parse_schematic(kdl).unwrap();

        assert_eq!(schematic.elems.len(), 1);
        if let SchematicElem::Object3d(obj) = &schematic.elems[0] {
            assert_eq!(obj.eql, "entity.world_pos");
            assert!(matches!(obj.frame, Some(GeoFrame::ENU)));
        } else {
            panic!("Expected object_3d");
        }
    }

    #[test]
    fn test_parse_object_3d_default_frame() {
        let kdl = r#"
object_3d "a.world_pos" {
    sphere radius=0.5
}
"#;
        let schematic = parse_schematic(kdl).unwrap();

        assert_eq!(schematic.elems.len(), 1);
        if let SchematicElem::Object3d(obj) = &schematic.elems[0] {
            assert!(obj.frame.is_none());
        } else {
            panic!("Expected object_3d");
        }
    }

    #[test]
    fn test_parse_object_3d_vector_thruster() {
        let kdl = r#"
object_3d lander.world_pos {
    sphere radius=0.1
    thruster name="DPS" body_frame=#true position="(0, -0.55, 0)" intensity=lander.main_thrust_viz
}
"#;
        let schematic = parse_schematic(kdl).unwrap();
        let SchematicElem::Object3d(obj) = &schematic.elems[0] else {
            panic!("Expected object_3d");
        };
        assert_eq!(obj.thrusters.len(), 1);
        let thruster = &obj.thrusters[0];
        assert!(thruster.vector_intensity());
        assert_eq!(thruster.direction, None);
        assert_eq!(thruster.intensity, "lander.main_thrust_viz");
        assert_eq!(thruster.position, (0.0, -0.55, 0.0));
    }

    #[test]
    fn test_parse_object_3d_scalar_thruster_indexed_intensity() {
        // Indexed EQL must be quoted: KDL 2.0 bare strings cannot contain `[`/`]`.
        let kdl = r#"
object_3d lander.world_pos {
    sphere radius=0.1
    thruster name="rcs_0" effect="cold_gas" body_frame=#true position="(2.15, 0.85, 1.45)" direction="(-1, 0, 0)" intensity="lander.rcs_thruster_viz[0]" emission_rate=140.0 cutoff=0.006
}
"#;
        let schematic = parse_schematic(kdl).unwrap();
        let SchematicElem::Object3d(obj) = &schematic.elems[0] else {
            panic!("Expected object_3d");
        };
        let thruster = &obj.thrusters[0];
        assert!(!thruster.vector_intensity());
        assert_eq!(thruster.intensity, "lander.rcs_thruster_viz[0]");
        assert_eq!(thruster.direction, Some((-1.0, 0.0, 0.0)));
        assert_eq!(thruster.effect, "cold_gas");
    }

    #[test]
    fn test_parse_thruster_thermal_defaults_end_temperature_and_emissivity() {
        let schematic = parse_schematic(
            r#"object_3d rocket.world_pos {
                sphere radius=0.1
                thruster position="(-0.5, 0, 0)" direction="(-1, 0, 0)" intensity="rocket.thrust" {
                    thermal temperature_c=1800.0
                }
            }"#,
        )
        .unwrap();
        let SchematicElem::Object3d(obj) = &schematic.elems[0] else {
            panic!("Expected object_3d");
        };
        let thermal = obj.thrusters[0].thermal.expect("thermal profile");
        assert_eq!(thermal.temperature_c, 1800.0);
        assert_eq!(thermal.end_temperature_c, 1800.0);
        assert_eq!(thermal.emissivity, 1.0);
    }

    #[test]
    fn test_parse_thruster_thermal_rejects_invalid_values() {
        for thermal in [
            "thermal temperature_c=3001.0",
            "thermal temperature_c=100.0 end_temperature_c=-101.0",
            "thermal temperature_c=100.0 emissivity=1.01",
        ] {
            let kdl = format!(
                "object_3d rocket.world_pos {{ sphere radius=0.1; thruster position=\"(-0.5, 0, 0)\" direction=\"(-1, 0, 0)\" intensity=\"rocket.thrust\" {{ {thermal}; }} }}"
            );
            assert!(parse_schematic(&kdl).is_err(), "accepted {thermal}");
        }
    }

    #[test]
    fn test_parse_viewport_with_frame() {
        let kdl =
            r#"viewport name="main" frame="NED" pos="(0,0,0,0, 8,2,4)" look_at="(0,0,0,0, 0,0,3)""#;
        let schematic = parse_schematic(kdl).unwrap();

        assert_eq!(schematic.elems.len(), 1);
        if let SchematicElem::Panel(Panel::Viewport(viewport)) = &schematic.elems[0] {
            assert_eq!(viewport.name, Some("main".to_string()));
            assert!(matches!(viewport.frame, Some(GeoFrame::NED)));
        } else {
            panic!("Expected viewport panel");
        }
    }

    #[test]
    fn test_parse_line_3d_with_frame() {
        let kdl = r#"line_3d frame="NED" "ball.world_pos" line_width=2.0"#;
        let schematic = parse_schematic(kdl).unwrap();

        assert_eq!(schematic.elems.len(), 1);
        if let SchematicElem::Line3d(line) = &schematic.elems[0] {
            assert_eq!(line.eql, "ball.world_pos");
            assert!(matches!(line.frame, Some(GeoFrame::NED)));
        } else {
            panic!("Expected line_3d");
        }
    }

    #[test]
    fn test_parse_vector_arrow_with_frame() {
        let kdl = r#"vector_arrow frame="ENU" "ball.velocity" origin="ball.world_pos""#;
        let schematic = parse_schematic(kdl).unwrap();

        assert_eq!(schematic.elems.len(), 1);
        if let SchematicElem::VectorArrow(arrow) = &schematic.elems[0] {
            assert_eq!(arrow.vector, "ball.velocity");
            assert!(matches!(arrow.frame, Some(GeoFrame::ENU)));
        } else {
            panic!("Expected vector_arrow");
        }
    }

    #[test]
    fn test_parse_object_3d_plane() {
        let kdl = r#"
object_3d "a.world_pos" {
    plane width=12.5 depth=8.0 {
        color 0 255 0
    }
}
"#;

        let schematic = parse_schematic(kdl).unwrap();
        assert_eq!(schematic.elems.len(), 1);

        let SchematicElem::Object3d(obj) = &schematic.elems[0] else {
            panic!("Expected object_3d");
        };

        assert_eq!(obj.eql, "a.world_pos");

        let Object3DMesh::Mesh { mesh, material } = &obj.mesh else {
            panic!("Expected mesh object");
        };

        let Mesh::Plane { width, depth } = mesh else {
            panic!("Expected plane mesh");
        };

        assert!((*width - 12.5).abs() < f32::EPSILON);
        assert!((*depth - 8.0).abs() < f32::EPSILON);
        assert_eq!(material.base_color.r, 0.0);
        assert_eq!(material.base_color.g, 1.0);
        assert_eq!(material.base_color.b, 0.0);
    }

    #[test]
    fn test_parse_object_3d_plane_size_default() {
        let kdl = r#"
object_3d "a.world_pos" {
    plane size=4.0 {
        color 0 0 255
    }
}
"#;

        let schematic = parse_schematic(kdl).unwrap();
        assert_eq!(schematic.elems.len(), 1);

        let SchematicElem::Object3d(obj) = &schematic.elems[0] else {
            panic!("Expected object_3d");
        };

        let Object3DMesh::Mesh { mesh, material } = &obj.mesh else {
            panic!("Expected mesh object");
        };

        let Mesh::Plane { width, depth } = mesh else {
            panic!("Expected plane mesh");
        };

        assert!((*width - 4.0).abs() < f32::EPSILON);
        assert!((*depth - 4.0).abs() < f32::EPSILON);
        assert_eq!(material.base_color.r, 0.0);
        assert_eq!(material.base_color.g, 0.0);
        assert_eq!(material.base_color.b, 1.0);
    }

    #[test]
    fn test_parse_object_3d_plane_integer_dimensions() {
        let kdl = r#"
object_3d "a.world_pos" {
    plane width=100 depth=200 {
        color 0 255 0
    }
}
"#;

        let schematic = parse_schematic(kdl).unwrap();
        assert_eq!(schematic.elems.len(), 1);

        let SchematicElem::Object3d(obj) = &schematic.elems[0] else {
            panic!("Expected object_3d");
        };

        let Object3DMesh::Mesh { mesh, .. } = &obj.mesh else {
            panic!("Expected mesh object");
        };

        let Mesh::Plane { width, depth } = mesh else {
            panic!("Expected plane mesh");
        };

        assert!((*width - 100.0).abs() < f32::EPSILON);
        assert!((*depth - 200.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_parse_object_3d_integer_primitive_dimensions() {
        type MeshCheck = fn(&Mesh) -> bool;
        let cases: [(&str, MeshCheck); 3] = [
            (
                r#"object_3d "a.world_pos" { sphere radius=50 }"#,
                |mesh: &Mesh| match mesh {
                    Mesh::Sphere { radius } => (*radius - 50.0).abs() < f32::EPSILON,
                    _ => false,
                },
            ),
            (
                r#"object_3d "a.world_pos" { box x=1 y=2 z=3 }"#,
                |mesh: &Mesh| match mesh {
                    Mesh::Box { x, y, z } => {
                        (*x - 1.0).abs() < f32::EPSILON
                            && (*y - 2.0).abs() < f32::EPSILON
                            && (*z - 3.0).abs() < f32::EPSILON
                    }
                    _ => false,
                },
            ),
            (
                r#"object_3d "a.world_pos" { cylinder radius=4 height=5 }"#,
                |mesh: &Mesh| match mesh {
                    Mesh::Cylinder { radius, height } => {
                        (*radius - 4.0).abs() < f32::EPSILON && (*height - 5.0).abs() < f32::EPSILON
                    }
                    _ => false,
                },
            ),
        ];

        for (kdl, validate) in cases {
            let schematic = parse_schematic(kdl).unwrap();
            let SchematicElem::Object3d(obj) = &schematic.elems[0] else {
                panic!("Expected object_3d");
            };
            let Object3DMesh::Mesh { mesh, .. } = &obj.mesh else {
                panic!("Expected mesh object");
            };
            assert!(validate(mesh));
        }
    }

    #[test]
    fn test_parse_object_3d_glb_emissivity() {
        let kdl = r#"object_3d "a.world_pos" { glb path="moon.glb" emissivity=0.5 }"#;
        let schematic = parse_schematic(kdl).unwrap();
        let SchematicElem::Object3d(obj) = &schematic.elems[0] else {
            panic!("Expected object_3d");
        };
        let Object3DMesh::Glb { emissivity, .. } = &obj.mesh else {
            panic!("Expected glb");
        };
        assert!((*emissivity - 0.5).abs() < f32::EPSILON);
    }

    #[test]
    fn test_parse_object_3d_glb_glow() {
        let kdl = r#"object_3d "a.world_pos" { glb path="moon.glb" glow=2.5 glow_color="cyan" }"#;
        let schematic = parse_schematic(kdl).unwrap();
        let SchematicElem::Object3d(obj) = &schematic.elems[0] else {
            panic!("Expected object_3d");
        };
        let Object3DMesh::Glb {
            glow, glow_color, ..
        } = &obj.mesh
        else {
            panic!("Expected glb");
        };

        assert!((*glow - 2.5).abs() < f32::EPSILON);
        assert_eq!(*glow_color, Some(Color::CYAN));

        let serialized = serialize_schematic(&schematic);
        assert!(serialized.contains("glow=2.5"));
        assert!(
            serialized.contains("glow_color=cyan") || serialized.contains("glow_color=\"cyan\"")
        );
    }

    #[test]
    fn test_parse_viewport_bloom() {
        let kdl = r#"
viewport hdr=#true {
    bloom preset="old_school" intensity=0.4 threshold=1.0 threshold_softness=0.2
}
"#;
        let schematic = parse_schematic(kdl).unwrap();
        let SchematicElem::Panel(Panel::Viewport(viewport)) = &schematic.elems[0] else {
            panic!("Expected viewport");
        };
        let bloom = viewport.bloom.as_ref().expect("expected bloom config");
        assert_eq!(bloom.preset, BloomPreset::OldSchool);
        assert_eq!(bloom.intensity, Some(0.4));
        assert_eq!(bloom.threshold, Some(1.0));
        assert_eq!(bloom.threshold_softness, Some(0.2));

        let serialized = serialize_schematic(&schematic);
        assert!(serialized.contains("bloom"));
        assert!(
            serialized.contains("preset=old_school")
                || serialized.contains("preset=\"old_school\"")
        );
        assert!(serialized.contains("intensity=0.4"));
        assert!(serialized.contains("threshold=1.0"));
        assert!(serialized.contains("threshold_softness=0.2"));
    }

    #[test]
    fn test_parse_object_3d_material_emissivity() {
        let kdl = r#"
object_3d "a.world_pos" {
    sphere radius=0.2 emissivity=0.25 {
        color yellow 128
    }
}
"#;

        let schematic = parse_schematic(kdl).unwrap();
        assert_eq!(schematic.elems.len(), 1);

        if let SchematicElem::Object3d(obj) = &schematic.elems[0] {
            let Object3DMesh::Mesh { material, .. } = &obj.mesh else {
                panic!("Expected mesh object");
            };
            assert!((material.base_color.r - Color::YELLOW.r).abs() < f32::EPSILON);
            assert!((material.base_color.g - Color::YELLOW.g).abs() < f32::EPSILON);
            assert!((material.base_color.b - Color::YELLOW.b).abs() < f32::EPSILON);
            assert!((material.base_color.a - 128.0 / 255.0).abs() < f32::EPSILON);
            assert!((material.emissivity - 0.25).abs() < f32::EPSILON);
        } else {
            panic!("Expected object_3d");
        }
    }

    #[test]
    fn test_parse_object_3d_ellipsoid() {
        let kdl = r#"
object_3d "rocket.world_pos" {
    ellipsoid scale="rocket.scale" {
        color 64 128 255 96
    }
}
"#;

        let schematic = parse_schematic(kdl).unwrap();
        assert_eq!(schematic.elems.len(), 1);

        if let SchematicElem::Object3d(obj) = &schematic.elems[0] {
            assert_eq!(obj.eql, "rocket.world_pos");
            match &obj.mesh {
                Object3DMesh::Ellipsoid {
                    scale,
                    color,
                    error_covariance_cholesky,
                    error_confidence_interval,
                    show_grid,
                    ..
                } => {
                    assert_eq!(scale, "rocket.scale");
                    assert!((color.r - 64.0 / 255.0).abs() < f32::EPSILON);
                    assert!((color.g - 128.0 / 255.0).abs() < f32::EPSILON);
                    assert!((color.b - 1.0).abs() < f32::EPSILON);
                    assert!(error_covariance_cholesky.is_none());
                    assert!((*error_confidence_interval - 70.0).abs() < f32::EPSILON);
                    assert!(!*show_grid);
                    assert!((color.a - 96.0 / 255.0).abs() < f32::EPSILON);
                }
                _ => panic!("Expected ellipsoid mesh"),
            }
        } else {
            panic!("Expected object_3d");
        }
    }

    #[test]
    fn test_parse_object_3d_ellipsoid_error_covariance() {
        let kdl = r#"
object_3d "satellite.world_pos" {
    ellipsoid error_covariance_cholesky="(1, 0, 1, 0, 0, 1)" error_confidence_interval=95.0 show_grid=#true {
        color 200 200 0 120
    }
}
"#;

        let schematic = parse_schematic(kdl).unwrap();
        assert_eq!(schematic.elems.len(), 1);

        if let SchematicElem::Object3d(obj) = &schematic.elems[0] {
            assert_eq!(obj.eql, "satellite.world_pos");
            match &obj.mesh {
                Object3DMesh::Ellipsoid {
                    color,
                    error_covariance_cholesky,
                    error_confidence_interval,
                    show_grid,
                    ..
                } => {
                    assert_eq!(
                        error_covariance_cholesky.as_deref(),
                        Some("(1, 0, 1, 0, 0, 1)")
                    );
                    assert!((*error_confidence_interval - 95.0).abs() < f32::EPSILON);
                    assert!(*show_grid);
                    assert!((color.r - 200.0 / 255.0).abs() < f32::EPSILON);
                    assert!((color.a - 120.0 / 255.0).abs() < f32::EPSILON);
                }
                _ => panic!("Expected ellipsoid mesh"),
            }
        } else {
            panic!("Expected object_3d");
        }
    }

    #[test]
    fn test_parse_object_3d_ellipsoid_symmetric_error_covariance() {
        let kdl = r#"
object_3d "satellite.world_pos" {
    ellipsoid error_covariance="(1, 0, 0, 1, 0, 1)" error_confidence_interval=90.0 {
        color white
    }
}
"#;

        let schematic = parse_schematic(kdl).unwrap();
        assert_eq!(schematic.elems.len(), 1);

        if let SchematicElem::Object3d(obj) = &schematic.elems[0] {
            match &obj.mesh {
                Object3DMesh::Ellipsoid {
                    error_covariance_cholesky,
                    error_covariance,
                    error_confidence_interval,
                    ..
                } => {
                    assert!(error_covariance_cholesky.is_none());
                    assert_eq!(error_covariance.as_deref(), Some("(1, 0, 0, 1, 0, 1)"));
                    assert!((*error_confidence_interval - 90.0).abs() < f32::EPSILON);
                }
                _ => panic!("Expected ellipsoid mesh"),
            }
        } else {
            panic!("Expected object_3d");
        }
    }

    #[test]
    fn test_parse_object_3d_material_emissivity_property() {
        let kdl = r#"
object_3d "a.world_pos" {
    sphere radius=0.2 emissivity=0.5 {
        color 255 0 0
    }
}
"#;

        let schematic = parse_schematic(kdl).unwrap();
        assert_eq!(schematic.elems.len(), 1);

        if let SchematicElem::Object3d(obj) = &schematic.elems[0] {
            let Object3DMesh::Mesh { material, .. } = &obj.mesh else {
                panic!("Expected mesh object");
            };
            assert!((material.base_color.r - 1.0).abs() < f32::EPSILON);
            assert!((material.emissivity - 0.5).abs() < f32::EPSILON);
        } else {
            panic!("Expected object_3d");
        }
    }

    #[test]
    fn test_parse_tabs_with_children() {
        let kdl = r#"
tabs {
    viewport name="camera1" fov=45.0
    graph "data.position" name="Position"
}
"#;
        let schematic = parse_schematic(kdl).unwrap();

        assert_eq!(schematic.elems.len(), 1);
        if let SchematicElem::Panel(Panel::Tabs(tabs)) = &schematic.elems[0] {
            assert_eq!(tabs.len(), 2);

            if let Panel::Viewport(viewport) = &tabs[0] {
                assert_eq!(viewport.name, Some("camera1".to_string()));
            } else {
                panic!("Expected viewport in first tab");
            }

            if let Panel::Graph(graph) = &tabs[1] {
                assert_eq!(graph.eql, "data.position");
                assert_eq!(graph.name, Some("Position".to_string()));
            } else {
                panic!("Expected graph in second tab");
            }
        } else {
            panic!("Expected tabs panel");
        }
    }

    #[test]
    fn test_parse_line_3d() {
        let kdl = r#"line_3d "trajectory" line_width=2.0 color="mint" perspective=#false"#;
        let schematic = parse_schematic(kdl).unwrap();

        assert_eq!(schematic.elems.len(), 1);
        if let SchematicElem::Line3d(line) = &schematic.elems[0] {
            assert_eq!(line.eql, "trajectory");
            assert_eq!(line.line_width, 2.0);
            let color = line.color.expect("color");
            assert_eq!(color.r, Color::MINT.r);
            assert_eq!(color.g, Color::MINT.g);
            assert_eq!(color.b, Color::MINT.b);
            assert!(!line.perspective);
        } else {
            panic!("Expected line_3d");
        }
    }

    #[test]
    fn test_parse_point_trails() {
        let schematic = parse_schematic(
            r#"point_trails "effector.cube_pos_ecef" status="effector.cube_hit_tick" start="effector.cube_cloud_fired" frame="ECEF" head_size=0.15 head_shape="sphere" line_width=4.0 max_length=3.0 { color 0 255 0; hit_color 255 255 255 }"#,
        )
        .unwrap();
        let SchematicElem::PointTrails(trails) = &schematic.elems[0] else {
            panic!("Expected point_trails");
        };
        assert_eq!(trails.component, "effector.cube_pos_ecef");
        assert_eq!(trails.status.as_deref(), Some("effector.cube_hit_tick"));
        assert_eq!(trails.start.as_deref(), Some("effector.cube_cloud_fired"));
        assert!((trails.head_size - 0.15).abs() < 1e-6);
        assert_eq!(trails.head_shape, PointTrailsHeadShape::Sphere);
        assert_eq!(trails.line_width, 4.0);
        assert_eq!(trails.max_length, Some(3.0));
        assert_eq!(trails.color, Some(Color::GREEN));
        assert_eq!(trails.hit_color, Some(Color::WHITE));
        assert_eq!(trails.frame, Some(GeoFrame::ECEF));

        let schematic = parse_schematic(r#"point_trails "cloud.pos""#).unwrap();
        let SchematicElem::PointTrails(trails) = &schematic.elems[0] else {
            panic!("Expected point_trails");
        };
        assert_eq!((trails.head_size, trails.line_width), (1.0, 1.0));
        assert_eq!(trails.head_shape, PointTrailsHeadShape::Cube);
        assert_eq!(trails.max_length, None);
        assert_eq!((trails.color, trails.hit_color), (None, None));
        assert_eq!(trails.status, None);
        assert_eq!(trails.start, None);
        assert_eq!(trails.frame, None);

        let schematic =
            parse_schematic(r#"point_trails "cloud.pos" head_size=2 line_width=4 max_length=3"#)
                .unwrap();
        let SchematicElem::PointTrails(trails) = &schematic.elems[0] else {
            panic!("Expected point_trails");
        };
        assert_eq!(trails.head_size, 2.0);
        assert_eq!(trails.line_width, 4.0);
        assert_eq!(trails.max_length, Some(3.0));
    }

    #[test]
    fn test_parse_line_3d_color_optional() {
        // Explicit KDL color must be honored.
        let schematic = parse_schematic(r#"line_3d "traj" { color 0 255 0 }"#).unwrap();
        let SchematicElem::Line3d(line) = &schematic.elems[0] else {
            panic!("Expected line_3d");
        };
        assert_eq!(line.color, Some(Color::GREEN));

        // No color falls back to the timeline trail colors (None at parse time).
        let schematic = parse_schematic(r#"line_3d "traj""#).unwrap();
        let SchematicElem::Line3d(line) = &schematic.elems[0] else {
            panic!("Expected line_3d");
        };
        assert_eq!(line.color, None);
        assert_eq!(line.future_color, None);
    }

    #[test]
    fn test_parse_line_3d_future_color() {
        // Played and future colors can be set independently from KDL.
        let schematic =
            parse_schematic(r#"line_3d "traj" { color 0 255 0; future_color 255 255 255 }"#)
                .unwrap();
        let SchematicElem::Line3d(line) = &schematic.elems[0] else {
            panic!("Expected line_3d");
        };
        assert_eq!(line.color, Some(Color::GREEN));
        assert_eq!(line.future_color, Some(Color::WHITE));

        // `future_color` also accepts a named color as a child node.
        let schematic =
            parse_schematic(r#"line_3d "traj" { color green; future_color green }"#).unwrap();
        let SchematicElem::Line3d(line) = &schematic.elems[0] else {
            panic!("Expected line_3d");
        };
        assert_eq!(line.color, Some(Color::GREEN));
        assert_eq!(line.future_color, Some(Color::GREEN));
    }

    #[test]
    fn test_parse_vector_arrow() {
        let kdl = r#"
vector_arrow "ball.world_vel[3],ball.world_vel[4],ball.world_vel[5]" origin="ball.world_pos" scale=1.5 name="Velocity" body_frame=#true normalize=#true show_name=#false arrow_thickness=1.23456 {
    color 0 0 255
}
"#;
        let schematic = parse_schematic(kdl).unwrap();

        assert_eq!(schematic.elems.len(), 1);
        if let SchematicElem::VectorArrow(arrow) = &schematic.elems[0] {
            assert_eq!(
                arrow.vector,
                "ball.world_vel[3],ball.world_vel[4],ball.world_vel[5]"
            );
            assert_eq!(arrow.origin.as_deref(), Some("ball.world_pos"));
            assert_eq!(arrow.scale, 1.5);
            assert_eq!(arrow.name.as_deref(), Some("Velocity"));
            assert!(arrow.body_frame);
            assert!(arrow.normalize);
            assert!(!arrow.show_name);
            assert!(
                (arrow.thickness.value() - 1.235).abs() < 1e-6,
                "unexpected arrow_thickness {}",
                arrow.thickness.value()
            );
            assert_eq!(arrow.color.b, 1.0);
        } else {
            panic!("Expected vector_arrow");
        }
    }

    #[test]
    fn test_parse_vector_arrow_in_body_frame_alias() {
        let kdl = r#"
vector_arrow "ball.world_vel[3],ball.world_vel[4],ball.world_vel[5]" in_body_frame=#true
"#;
        let schematic = parse_schematic(kdl).unwrap();

        assert_eq!(schematic.elems.len(), 1);
        if let SchematicElem::VectorArrow(arrow) = &schematic.elems[0] {
            assert!(arrow.body_frame);
            assert!(!arrow.normalize);
            assert!(arrow.show_name);
        } else {
            panic!("Expected vector_arrow");
        }
    }

    #[test]
    fn test_parse_vector_arrow_rejects_string_thickness() {
        let kdl = r#"vector_arrow "a.vector" arrow_thickness="not_a_number""#;

        let err = parse_schematic(kdl).unwrap_err();

        match err {
            KdlSchematicError::InvalidValue { property, node, .. } => {
                assert_eq!(property, "arrow_thickness");
                assert_eq!(node, "vector_arrow");
            }
            _ => panic!("Expected InvalidValue error"),
        }
    }

    #[test]
    fn test_parse_vector_arrow_integer_scale() {
        let kdl = r#"
vector_arrow "a.vector" scale=2 {
    color "mint"
}
"#;
        let schematic = parse_schematic(kdl).unwrap();

        assert_eq!(schematic.elems.len(), 1);
        if let SchematicElem::VectorArrow(arrow) = &schematic.elems[0] {
            assert_eq!(arrow.scale, 2.0);
        } else {
            panic!("Expected vector_arrow");
        }
    }

    #[test]
    fn test_parse_vector_arrow_invalid_scale() {
        let kdl = r#"vector_arrow "a.vector" scale="big""#;

        let err = parse_schematic(kdl).unwrap_err();

        match err {
            KdlSchematicError::InvalidValue { property, node, .. } => {
                assert_eq!(property, "scale");
                assert_eq!(node, "vector_arrow");
            }
            other => panic!("Expected invalid value error, got {other:?}"),
        }
    }

    #[test]
    fn test_parse_complex_example() {
        let kdl = r#"
tabs {
    viewport fov=45.0 active=#true show_grid=#false hdr=#true
    graph "a.world_pos" name="a world_pos"
}

object_3d "a.world_pos" {
    sphere radius=0.2
}
"#;
        let schematic = parse_schematic(kdl).unwrap();

        assert_eq!(schematic.elems.len(), 2);

        // Check tabs panel
        if let SchematicElem::Panel(Panel::Tabs(tabs)) = &schematic.elems[0] {
            assert_eq!(tabs.len(), 2);
        } else {
            panic!("Expected tabs panel");
        }

        // Check object_3d
        if let SchematicElem::Object3d(obj) = &schematic.elems[1] {
            assert_eq!(obj.eql, "a.world_pos");
        } else {
            panic!("Expected object_3d");
        }
    }

    #[test]
    fn test_component_monitor() {
        let kdl = r#"component_monitor component_name="a.world_pos""#;
        let schematic = parse_schematic(kdl).unwrap();

        assert_eq!(schematic.elems.len(), 1);

        if let SchematicElem::Panel(Panel::ComponentMonitor(monitor)) = &schematic.elems[0] {
            assert_eq!(monitor.component_name, "a.world_pos");
        } else {
            panic!("Expected component_monitor");
        }
    }

    #[test]
    fn test_geo_position_gauge() {
        let kdl = r#"geo_position_gauge "NAVEKFSTATE.POS_ECEF" name="Missile" source="ECEF" display="NED""#;
        let schematic = parse_schematic(kdl).unwrap();

        assert_eq!(schematic.elems.len(), 1);
        if let SchematicElem::Panel(Panel::GeoPositionGauge(gauge)) = &schematic.elems[0] {
            assert_eq!(gauge.eql, "NAVEKFSTATE.POS_ECEF");
            assert_eq!(gauge.source, Some(GeoFrame::ECEF));
            assert_eq!(gauge.display, DisplayFrame::NED);
            assert_eq!(gauge.name.as_deref(), Some("Missile"));
        } else {
            panic!("Expected geo_position_gauge");
        }
    }

    #[test]
    fn test_orientation_gauge_reference_round_trip() {
        // No `reference` child ⇒ None, and save must not invent one.
        let plain = parse_schematic(r#"orientation_gauge "a.q""#).unwrap();
        if let SchematicElem::Panel(Panel::OrientationGauge(g)) = &plain.elems[0] {
            assert_eq!(g.reference, None);
        } else {
            panic!("Expected orientation_gauge");
        }
        assert!(!crate::serialize_schematic(&plain).contains("reference"));

        let kdl = r#"
        orientation_gauge "a.q" display="NED" {
            reference 0.0 0.6 0.0 0.8
        }
        "#;
        let parsed = parse_schematic(kdl).unwrap();
        let SchematicElem::Panel(Panel::OrientationGauge(g)) = &parsed.elems[0] else {
            panic!("Expected orientation_gauge");
        };
        assert_eq!(g.reference, Some([0.0, 0.6, 0.0, 0.8]));
        assert_eq!(g.display, Some(GeoFrame::NED));

        let serialized = crate::serialize_schematic(&parsed);
        let reparsed = parse_schematic(&serialized).unwrap();
        let SchematicElem::Panel(Panel::OrientationGauge(g2)) = &reparsed.elems[0] else {
            panic!("Expected orientation_gauge after round-trip");
        };
        assert_eq!(g2.reference, g.reference);
        assert_eq!(g2.display, g.display);

        // Wrong arity is a parse error, not a silent identity.
        assert!(parse_schematic(r#"orientation_gauge "a.q" { reference 1 0 0 }"#).is_err());
        // LLA is geodetic, not a rotation frame.
        assert!(parse_schematic(r#"orientation_gauge "a.q" display="LLA""#).is_err());
    }

    #[test]
    fn test_horizon_gauge_round_trip() {
        // Bare form: positional eql, everything else inherited.
        let plain = parse_schematic(r#"horizon_gauge "bdx.world_pos""#).unwrap();
        let SchematicElem::Panel(Panel::HorizonGauge(g)) = &plain.elems[0] else {
            panic!("Expected horizon_gauge");
        };
        assert_eq!(g.eql, "bdx.world_pos");
        assert_eq!(g.source, None);
        assert_eq!(g.reference, None);
        assert!(!crate::serialize_schematic(&plain).contains("reference"));

        let kdl = r#"
        horizon_gauge "bdx.world_pos" name="ADI" source="ECEF" {
            reference 0.0 0.6 0.0 0.8
        }
        "#;
        let parsed = parse_schematic(kdl).unwrap();
        let SchematicElem::Panel(Panel::HorizonGauge(g)) = &parsed.elems[0] else {
            panic!("Expected horizon_gauge");
        };
        assert_eq!(g.name.as_deref(), Some("ADI"));
        assert_eq!(g.source, Some(GeoFrame::ECEF));
        assert_eq!(g.reference, Some([0.0, 0.6, 0.0, 0.8]));

        let serialized = crate::serialize_schematic(&parsed);
        let reparsed = parse_schematic(&serialized).unwrap();
        let SchematicElem::Panel(Panel::HorizonGauge(g2)) = &reparsed.elems[0] else {
            panic!("Expected horizon_gauge after round-trip");
        };
        assert_eq!(g2.eql, g.eql);
        assert_eq!(g2.name, g.name);
        assert_eq!(g2.source, g.source);
        assert_eq!(g2.reference, g.reference);

        // Wrong reference arity is a parse error, and the eql is mandatory.
        assert!(parse_schematic(r#"horizon_gauge "a.q" { reference 1 0 0 }"#).is_err());
        assert!(parse_schematic(r#"horizon_gauge"#).is_err());
        // The horizon has no display frame to re-express into: `display` is not
        // a property of this node, so it is simply ignored rather than honoured.
        let ignored = parse_schematic(r#"horizon_gauge "a.q" display="NED""#).unwrap();
        assert!(!crate::serialize_schematic(&ignored).contains("display"));
    }

    #[test]
    fn test_parse_coordinate_body() {
        // Default: no body property means Earth's WGS84, left implicit.
        let earth = parse_schematic(r#"coordinate frame="ECEF""#).unwrap();
        assert_eq!(earth.body, None);
        assert!(!crate::serialize_schematic(&earth).contains("body"));

        for (spelling, expected) in [
            ("moon", CelestialBody::Moon),
            ("Moon", CelestialBody::Moon),
            ("earth", CelestialBody::Earth),
        ] {
            let kdl = format!(r#"coordinate frame="ECEF" body="{spelling}""#);
            let schematic = parse_schematic(&kdl).unwrap();
            assert_eq!(schematic.body, Some(expected));
            // Round-trips through the canonical lowercase spelling.
            let reparsed = parse_schematic(&crate::serialize_schematic(&schematic)).unwrap();
            assert_eq!(reparsed.body, Some(expected));
        }

        // The body travels with the origin and frame.
        let full = parse_schematic(r#"coordinate frame="ECEF" lat=0 lon=0 body="moon""#).unwrap();
        assert_eq!(full.frame, Some(GeoFrame::ECEF));
        assert_eq!(full.body, Some(CelestialBody::Moon));
        let reparsed = parse_schematic(&crate::serialize_schematic(&full)).unwrap();
        assert_eq!(reparsed.origin, full.origin);
        assert_eq!(reparsed.body, full.body);

        // Unknown bodies are rejected rather than silently treated as Earth.
        assert!(parse_schematic(r#"coordinate frame="ECEF" body="mars""#).is_err());
        assert!(parse_schematic(r#"coordinate frame="ECEF" body="""#).is_err());
    }

    #[test]
    fn test_gauges_named_eql() {
        // Named eql= is also accepted (same as older schematics / docs examples).
        let schematic =
            parse_schematic(r#"geo_position_gauge name="Missile" eql="NAVEKFSTATE.POS_ECEF""#)
                .unwrap();
        if let SchematicElem::Panel(Panel::GeoPositionGauge(gauge)) = &schematic.elems[0] {
            assert_eq!(gauge.eql, "NAVEKFSTATE.POS_ECEF");
            assert_eq!(gauge.name.as_deref(), Some("Missile"));
            assert_eq!(gauge.source, None);
        } else {
            panic!("Expected geo_position_gauge");
        }

        let schematic =
            parse_schematic(r#"orientation_gauge name="Att" eql="NAVEKFSTATE.Q""#).unwrap();
        if let SchematicElem::Panel(Panel::OrientationGauge(gauge)) = &schematic.elems[0] {
            assert_eq!(gauge.eql, "NAVEKFSTATE.Q");
            assert_eq!(gauge.name.as_deref(), Some("Att"));
            assert_eq!(gauge.source, None);
            assert_eq!(gauge.display, None);
        } else {
            panic!("Expected orientation_gauge");
        }
    }

    #[test]
    fn test_geo_position_gauge_defaults_and_round_trip() {
        // Omitted source stays unset (inherits schematic coordinate at load);
        // omitted display defaults to NED.
        let schematic = parse_schematic(r#"geo_position_gauge "a.pos""#).unwrap();
        let SchematicElem::Panel(panel) = &schematic.elems[0] else {
            panic!("Expected panel");
        };
        let Panel::GeoPositionGauge(gauge) = panel else {
            panic!("Expected geo_position_gauge");
        };
        assert_eq!(gauge.source, None);
        assert_eq!(gauge.display, DisplayFrame::NED);

        // Save must not invent `source=` when it was omitted — otherwise the
        // gauge stops tracking a changed global `coordinate` after reload.
        let serialized_inherit = crate::serialize_schematic(&schematic);
        assert!(
            !serialized_inherit.contains("source="),
            "omitted source must stay omitted on save, got:\n{serialized_inherit}"
        );
        let reparsed_inherit = parse_schematic(&serialized_inherit).unwrap();
        if let SchematicElem::Panel(Panel::GeoPositionGauge(g)) = &reparsed_inherit.elems[0] {
            assert_eq!(g.source, None);
        } else {
            panic!("Expected geo_position_gauge after inherit round-trip");
        }

        // LLA round-trips through serialization (positional eql).
        let kdl = r#"geo_position_gauge "a.pos" name="M" source="NED" display="LLA""#;
        let parsed = parse_schematic(kdl).unwrap();
        let serialized = crate::serialize_schematic(&parsed);
        assert!(
            serialized.contains("geo_position_gauge a.pos")
                || serialized.contains(r#"geo_position_gauge "a.pos""#),
            "expected positional eql in: {serialized}"
        );
        assert!(
            !serialized.contains("eql="),
            "eql should be positional, not named, in: {serialized}"
        );
        let reparsed = parse_schematic(&serialized).unwrap();
        if let SchematicElem::Panel(Panel::GeoPositionGauge(g)) = &reparsed.elems[0] {
            assert_eq!(g.eql, "a.pos");
            assert_eq!(g.source, Some(GeoFrame::NED));
            assert_eq!(g.display, DisplayFrame::LLA);
            assert_eq!(g.name.as_deref(), Some("M"));
        } else {
            panic!("Expected geo_position_gauge after round-trip");
        }
    }

    #[test]
    fn test_parse_mesh_example() {
        let kdl = r#"
tabs {
    viewport fov=45.0 active=#true show_grid=#false hdr=#true
    graph "a.world_pos" name="a world_pos"
}

object_3d "a.world_pos" {
    glb path="hi"
}
"#;
        let schematic = parse_schematic(kdl).unwrap();

        assert_eq!(schematic.elems.len(), 2);

        // Check tabs panel
        if let SchematicElem::Panel(Panel::Tabs(tabs)) = &schematic.elems[0] {
            assert_eq!(tabs.len(), 2);
        } else {
            panic!("Expected tabs panel");
        }

        // Check object_3d
        if let SchematicElem::Object3d(obj) = &schematic.elems[1] {
            assert_eq!(obj.eql, "a.world_pos");
            match &obj.mesh {
                Object3DMesh::Glb {
                    path,
                    scale,
                    translate,
                    rotate,
                    animations,
                    ..
                } => {
                    assert_eq!(path.as_str(), "hi");
                    assert_eq!(*scale, 1.0);
                    assert_eq!(*translate, (0.0, 0.0, 0.0));
                    assert_eq!(*rotate, (0.0, 0.0, 0.0));
                    assert!(animations.is_empty());
                }
                _ => panic!("Expected glb"),
            }
        } else {
            panic!("Expected object_3d");
        }
    }

    #[test]
    fn test_parse_object_3d_glb_with_animations() {
        let kdl = r#"
object_3d "rocket.world_pos" {
    glb path="flappy-rocket.glb"
    animate joint="Root.Fin_0" rotation_vector="(0, 3.14/2, 0)"
    animate joint="Root.Fin_1" rotation_vector="(0, 3.14/2, 0)"
    animate joint="Root.Fin_2" rotation_vector="rocket.fin_deflect"
}
"#;
        let schematic = parse_schematic(kdl).unwrap();

        assert_eq!(schematic.elems.len(), 1);

        if let SchematicElem::Object3d(obj) = &schematic.elems[0] {
            assert_eq!(obj.eql, "rocket.world_pos");
            match &obj.mesh {
                Object3DMesh::Glb {
                    path,
                    scale,
                    translate,
                    rotate,
                    animations,
                    ..
                } => {
                    assert_eq!(path.as_str(), "flappy-rocket.glb");
                    assert_eq!(*scale, 1.0);
                    assert_eq!(*translate, (0.0, 0.0, 0.0));
                    assert_eq!(*rotate, (0.0, 0.0, 0.0));
                    assert_eq!(animations.len(), 3);

                    assert_eq!(animations[0].joint_name, "Root.Fin_0");
                    assert_eq!(animations[0].eql_expr, "(0, 3.14/2, 0)");

                    assert_eq!(animations[1].joint_name, "Root.Fin_1");
                    assert_eq!(animations[1].eql_expr, "(0, 3.14/2, 0)");

                    assert_eq!(animations[2].joint_name, "Root.Fin_2");
                    assert_eq!(animations[2].eql_expr, "rocket.fin_deflect");
                }
                _ => panic!("Expected glb"),
            }
        } else {
            panic!("Expected object_3d");
        }
    }

    #[test]
    fn test_parse_object_3d_glb_joint_animation_with_cast_in_rotation_vector() {
        let kdl = r#"
object_3d "rocket.world_pos" {
    glb path="model.glb"
    animate joint="Root.Fin_0" rotation_vector="(0, test_fixture0.actual_position.cast(f32)/1000.0 - 22, 0)"
}
"#;
        let schematic = parse_schematic(kdl).unwrap();
        let SchematicElem::Object3d(obj) = &schematic.elems[0] else {
            panic!("Expected object_3d");
        };
        let Object3DMesh::Glb { animations, .. } = &obj.mesh else {
            panic!("Expected glb");
        };
        assert_eq!(animations.len(), 1);
        assert_eq!(animations[0].joint_name, "Root.Fin_0");
        assert_eq!(
            animations[0].eql_expr,
            "(0, test_fixture0.actual_position.cast(f32)/1000.0 - 22, 0)"
        );
    }

    #[test]
    fn test_parse_object_3d_glb_without_animations() {
        let kdl = r#"
object_3d "rocket.world_pos" {
    glb path="rocket.glb"
}
"#;
        let schematic = parse_schematic(kdl).unwrap();

        assert_eq!(schematic.elems.len(), 1);

        if let SchematicElem::Object3d(obj) = &schematic.elems[0] {
            match &obj.mesh {
                Object3DMesh::Glb { animations, .. } => {
                    assert!(animations.is_empty());
                }
                _ => panic!("Expected glb"),
            }
        } else {
            panic!("Expected object_3d");
        }
    }

    #[test]
    fn test_parse_color_tuple_rgba() {
        let kdl = r#"
object_3d "test" {
    sphere radius=0.2 color="(1.0, 0.5, 0.0, 0.8)"
}
"#;
        let schematic = parse_schematic(kdl).unwrap();

        assert_eq!(schematic.elems.len(), 1);
        if let SchematicElem::Object3d(obj) = &schematic.elems[0] {
            if let Object3DMesh::Mesh { material, .. } = &obj.mesh {
                assert_eq!(material.base_color, Color::WHITE);
            } else {
                panic!("Expected mesh object");
            }
        } else {
            panic!("Expected object_3d");
        }
    }

    #[test]
    fn test_parse_color_tuple_rgb() {
        let kdl = r#"
object_3d "test" {
    sphere radius=0.2 color="(0.0, 1.0, 0.0)"
}
"#;
        let schematic = parse_schematic(kdl).unwrap();

        assert_eq!(schematic.elems.len(), 1);
        if let SchematicElem::Object3d(obj) = &schematic.elems[0] {
            if let Object3DMesh::Mesh { material, .. } = &obj.mesh {
                assert_eq!(material.base_color, Color::WHITE);
            } else {
                panic!("Expected mesh object");
            }
        } else {
            panic!("Expected object_3d");
        }
    }

    #[test]
    fn test_parse_color_tuple_rgb_no_quotes() {
        let kdl = r#"
object_3d "test" {
    sphere radius=0.2 {
       color 0 255 0
    }
}
"#;
        let schematic = parse_schematic(kdl).unwrap();

        assert_eq!(schematic.elems.len(), 1);
        if let SchematicElem::Object3d(obj) = &schematic.elems[0] {
            if let Object3DMesh::Mesh { material, .. } = &obj.mesh {
                assert_eq!(material.base_color.r, 0.0);
                assert_eq!(material.base_color.g, 1.0);
                assert_eq!(material.base_color.b, 0.0);
                assert_eq!(material.base_color.a, 1.0); // Should default to 1.0
            } else {
                panic!("Expected mesh object");
            }
        } else {
            panic!("Expected object_3d");
        }
    }

    #[test]
    fn test_parse_color_children_from_node() {
        let kdl = r#"
node {
    color 255 0 0
    color 0 255 0
    color 0 0 255
    other_node "not a color"
}
"#;
        let doc = kdl.parse::<KdlDocument>().unwrap();
        let node = &doc.nodes()[0];

        let colors = parse_color_children_from_node(node).collect::<Vec<_>>();

        assert_eq!(colors.len(), 3);
        assert_eq!(colors[0].r, 1.0);
        assert_eq!(colors[0].g, 0.0);
        assert_eq!(colors[0].b, 0.0);
        assert_eq!(colors[1].r, 0.0);
        assert_eq!(colors[1].g, 1.0);
        assert_eq!(colors[1].b, 0.0);
        assert_eq!(colors[2].r, 0.0);
        assert_eq!(colors[2].g, 0.0);
        assert_eq!(colors[2].b, 1.0);
    }

    #[test]
    fn test_parse_color_children_from_sphere() {
        let kdl = r#"
sphere radius=0.2 {
        color 255 0 255
    }
"#;
        let doc = kdl.parse::<KdlDocument>().unwrap();
        let node = &doc.nodes()[0];
        assert_eq!(node.name().to_string(), "sphere");
        assert_eq!(node.children().iter().count(), 1);
        let color_doc = node.children().iter().next().copied().unwrap();
        let s = format!("{}", color_doc);
        assert_eq!("color 255 0 255", s.as_str().trim());
        let color_node = color_doc.get("color").unwrap();
        assert_eq!(color_node.entries().len(), 3);
        let mut entries = color_node.entries().iter().filter(|e| e.name().is_none());
        assert_eq!(entries.clone().count(), 3);
        let r = entries.next().and_then(|e| {
            e.value()
                .as_float()
                .or_else(|| e.value().as_integer().map(|x| x as f64))
        });
        assert_eq!(r, Some(255.0));
        let color = parse_color_from_node(color_node);
        assert!(color.is_some());

        let colors = parse_color_children_from_node(node).collect::<Vec<_>>();

        assert_eq!(colors.len(), 1);
        assert_eq!(colors[0].r, 1.0);
        assert_eq!(colors[0].g, 0.0);
        assert_eq!(colors[0].b, 1.0);
        assert_eq!(colors[0].a, 1.0);
    }

    #[test]
    fn test_parse_named_color_yalk() {
        let kdl = r#"
graph "value" {
    color yalk
}
"#;
        let schematic = parse_schematic(kdl).unwrap();

        let SchematicElem::Panel(Panel::Graph(graph)) = &schematic.elems[0] else {
            panic!("Expected graph panel");
        };
        assert_eq!(graph.colors.len(), 1);
        let color = graph.colors[0];
        assert_eq!(color, Color::YALK);
    }

    #[test]
    fn test_parse_named_color_red() {
        let kdl = r#"
graph "value" {
    color red
}
"#;
        let schematic = parse_schematic(kdl).unwrap();

        let SchematicElem::Panel(Panel::Graph(graph)) = &schematic.elems[0] else {
            panic!("Expected graph panel");
        };
        assert_eq!(graph.colors.len(), 1);
        assert_eq!(graph.colors[0], Color::RED);
    }

    #[test]
    fn test_parse_named_color_with_alpha() {
        let kdl = r#"
graph "value" {
    color yalk 120
}
"#;
        let schematic = parse_schematic(kdl).unwrap();

        let SchematicElem::Panel(Panel::Graph(graph)) = &schematic.elems[0] else {
            panic!("Expected graph panel");
        };
        assert_eq!(graph.colors.len(), 1);
        let color = graph.colors[0];
        assert_eq!(color.r, Color::YALK.r);
        assert_eq!(color.g, Color::YALK.g);
        assert_eq!(color.b, Color::YALK.b);
        assert!((color.a - (120.0 / 255.0)).abs() < f32::EPSILON);
    }

    #[test]
    fn test_parse_error_report() {
        use miette::{GraphicalReportHandler, GraphicalTheme};
        let kdl = r#"
blah
graph "value" {
    color yalk
}
"#;
        let err = parse_schematic(kdl).unwrap_err();
        assert_eq!("Unknown node type 'blah'", format!("{}", err));
        let reporter = GraphicalReportHandler::new_themed(GraphicalTheme::unicode_nocolor());
        let mut b = String::new();
        reporter.render_report(&mut b, &err).unwrap();
        assert_eq!(
            "kdl_schematic::unknown_node\n\n  × Unknown node type 'blah'\n   ╭─[2:1]\n 1 │ \n 2 │ blah\n   · ──┬─\n   ·   ╰── unknown node\n 3 │ graph \"value\" {\n   ╰────\n",
            &b
        );
    }
}

#[cfg(test)]
mod terrain_tests {
    use super::*;

    #[test]
    fn terrain_asset_roundtrips_and_rewrites_for_the_db() {
        let mut scene = parse_schematic("terrain path=\"terrain/Falcon9/tileset.json\"").unwrap();
        assert_eq!(
            crate::collect_local_asset_paths(&scene),
            ["terrain/Falcon9/tileset.json"]
        );
        crate::rewrite_asset_paths(&mut scene, |path| Some(format!("db:{path}")));
        assert!(crate::collect_local_asset_paths(&scene).is_empty());
        assert_eq!(
            crate::collect_db_asset_names(&scene),
            ["terrain/Falcon9/tileset.json"]
        );
        let kdl = crate::serialize_schematic(&scene);
        assert_eq!(parse_schematic(&kdl).unwrap(), scene);
        let python = crate::schematic_to_python(&kdl, None).unwrap();
        assert!(python.contains("ui.terrain.from_asset("));
        assert!(python.contains("db:terrain/Falcon9/tileset.json"));
    }

    #[test]
    fn terrain_rejects_ambiguous_or_nonportable_paths() {
        for invalid in [
            "terrain asset_id=1 path=\"terrain/a.json\"",
            "terrain path=\"\"",
            "terrain path=\"/tmp/a.json\"",
            "terrain path=\"../a.json\"",
            "terrain path=\"db:terrain/../a.json\"",
            "terrain path=\"https://example.com/a.json?token=secret\"",
            "terrain path=\"db:terrain/%2e%2e/a.json\"",
        ] {
            assert!(parse_schematic(invalid).is_err(), "{invalid}");
        }
    }

    #[test]
    fn terrain_and_origin_are_independent_and_roundtrip() {
        let terrain = parse_schematic("terrain asset_id=2275207").unwrap();
        assert_eq!(
            terrain.terrain,
            Some(TerrainConfig::Ion { asset_id: 2275207 })
        );
        assert!(terrain.origin.is_none());
        assert_eq!(
            parse_schematic(&crate::ser::serialize_schematic(&terrain)).unwrap(),
            terrain
        );
        let coordinate =
            parse_schematic("coordinate frame=ECEF lat=28.60839 lon=-80.60433").unwrap();
        assert!(coordinate.origin.is_some());
        assert!(coordinate.terrain.is_none());
        for invalid in [
            "terrain",
            "terrain asset_id=-1",
            "terrain asset_id=0",
            "terrain asset_id=1.5",
        ] {
            assert!(parse_schematic(invalid).is_err(), "{invalid}");
        }
    }

    #[test]
    fn video_stream_overlays_parse_distinct_highlight_color_and_roundtrip() {
        let src = r#"
hsplit {
    video_stream drone.cam name="Camera" width=640 height=512 frame_time_eql="(d.cam.ent,d.cam.lat)" {
        overlay_ellipse "(d.prior.u,d.prior.v)" covariance="(d.prior.puu,d.prior.puv,d.prior.pvv)" confidence=70.0 line_width=1.8 dashed=#true label="PRIOR" max_age_ms=200 color="(60,145,255)"
        overlay_marker "(d.trk.u,d.trk.v)" active="d.trk.alive" label_eql="d.trk.id" highlight_eql="d.trk.flags" highlight_mask=128 shape="circle" radius=4.5 group="track" filter_eql="d.det.seq_time" max_age_ms=250 color="(165,125,245)" highlight_color="(255,220,40)"
    }
}
"#;
        let parsed = parse_schematic(src).unwrap();
        let serialized = crate::ser::serialize_schematic(&parsed);
        let reparsed = parse_schematic(&serialized).unwrap();
        assert_eq!(parsed, reparsed);

        let SchematicElem::Panel(Panel::HSplit(split)) = &parsed.elems[0] else {
            panic!("expected HSplit panel");
        };
        let Panel::VideoStream(vs) = &split.panels[0] else {
            panic!("expected VideoStream panel");
        };
        assert_eq!(vs.width, Some(640));
        assert_eq!(vs.height, Some(512));
        assert_eq!(vs.frame_time_eql.as_deref(), Some("(d.cam.ent,d.cam.lat)"));
        assert_eq!(vs.overlays.len(), 2);
        let VideoOverlay::Marker {
            color,
            highlight_color,
            highlight_mask,
            filter_eql,
            ..
        } = &vs.overlays[1]
        else {
            panic!("expected Marker overlay");
        };
        assert_eq!(highlight_mask, &Some(128));
        assert_eq!(filter_eql.as_deref(), Some("d.det.seq_time"));
        assert!(color.b > 0.9 && color.r < 0.7);
        let hl = highlight_color.expect("highlight_color parsed");
        assert!(hl.r > 0.95 && hl.g > 0.8 && hl.b < 0.25);
    }

    #[test]
    fn telemetry_panel_roundtrips_sections_and_formats() {
        let src = r#"
hsplit {
    telemetry_panel name="Frame Telemetry" {
        section "TIMING" columns=3 col_titles="SENSOR TIMING|TARGET TIMING|ASSOCIATION" {
            field "NOW" "d.det.seq_time" column=0 format="scalar" scale=1e-9 precision=3 unit="s" filter_eql="d.det.seq_time"
            field "HOLD" "d.det.seq_time" column=0 format="age" filter_eql="d.det.seq_time"
            field "STATE" "d.trk.state" column=2 format="enum" enum_map="0=SEARCH,1=LOCKED" color="(255,220,40)"
        }
        section "GEOMETRY" columns=1 {
            field "COV" "(d.res.s_uu,d.res.s_uv,d.res.s_vv)" format="cov2d_axes"
            field "CAM" "(d.nav.pos,d.nav.q,d.tgt.pos)" format="cam_geom" cam_params="2000,2000,320,256,640,512,180,-97,0"
        }
    }
}
"#;
        let parsed = parse_schematic(src).unwrap();
        let serialized = crate::ser::serialize_schematic(&parsed);
        let reparsed = parse_schematic(&serialized).unwrap();
        assert_eq!(parsed, reparsed);

        let SchematicElem::Panel(Panel::HSplit(split)) = &parsed.elems[0] else {
            panic!("expected HSplit");
        };
        let Panel::TelemetryPanel(tp) = &split.panels[0] else {
            panic!("expected TelemetryPanel");
        };
        assert_eq!(tp.name.as_deref(), Some("Frame Telemetry"));
        assert!(tp.hide_empty);
        assert_eq!(tp.sections.len(), 2);
        assert_eq!(tp.sections[0].columns, 3);
        assert_eq!(tp.sections[0].col_titles.len(), 3);
        assert_eq!(tp.sections[1].fields[1].format, TelemetryFormat::CamGeom);
        assert_eq!(tp.sections[1].fields[1].cam_params.unwrap()[7], -97.0);
    }

    /// A save rewrites the document, so anything dropped here would be deleted.
    #[test]
    fn malformed_overlays_and_readouts_are_errors_not_omissions() {
        let video = |child: &str| format!("hsplit {{ video_stream cam {{ {child} }} }}");
        let field =
            |field: &str| format!("hsplit {{ telemetry_panel {{ section \"S\" {{ {field} }} }} }}");
        for (src, at_fault) in [
            (video(r#"overlay_marker shape="ring""#), "pos"),
            (video(r#"overlay_ellipse "d.px""#), "covariance"),
            (video(r#"overlay_marker "d.px" shape="blob""#), "shape"),
            (video(r#"overlay_marker "d.px" radius="big""#), "radius"),
            (video(r#"overlay_marker "d.px" active=1"#), "active"),
            (
                video(r#"overlay_marker "d.px" max_age_ms=-5"#),
                "max_age_ms",
            ),
            (video(r#"overlay_marker "d.px" color="blurple""#), "color"),
            (video(r#"overlay_text "d.px""#), "overlay_text"),
            (field(r#"field "A""#), "eql"),
            (field(r#"field "A" "d.x" format="hex""#), "format"),
            (field(r#"field "A" "d.x" column=256"#), "column"),
            (field(r#"field "A" "d.x" format="cam_geom""#), "cam_params"),
            (field(r#"field "A" "d.x" cam_params="1,2""#), "cam_params"),
            (field(r#"row "A" "d.x""#), "row"),
            (
                r#"hsplit { telemetry_panel { section "S" columns=4 } }"#.to_string(),
                "columns",
            ),
        ] {
            let named = match parse_schematic(&src).expect_err(&src) {
                KdlSchematicError::MissingProperty { property, .. } => property,
                KdlSchematicError::InvalidValue { property, .. } => property,
                KdlSchematicError::UnknownNode { node_type, .. } => node_type,
                other => panic!("{src}: {other}"),
            };
            assert_eq!(named, at_fault, "{src}");
        }
    }
}
