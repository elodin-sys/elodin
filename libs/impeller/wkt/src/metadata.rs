use impeller::types::{ComponentId, EntityId};
use postcard_schema::Schema;
use serde::{Deserialize, Serialize, Serializer};
use std::collections::{BTreeMap, HashMap};

#[derive(Clone, Serialize, Deserialize, Debug, PartialEq, Schema)]
#[cfg_attr(feature = "bevy", derive(bevy::prelude::Component))]
pub struct ComponentMetadata {
    pub component_id: ComponentId,
    pub name: String,
    #[serde(default, serialize_with = "sorted")]
    pub metadata: HashMap<String, String>,
}

/// Serialize a map in key order, so equal maps always give equal bytes.
pub(crate) fn sorted<S: Serializer>(
    map: &HashMap<String, String>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    serializer.collect_map(map.iter().collect::<BTreeMap<_, _>>())
}

impl ComponentMetadata {
    pub fn element_names(&self) -> &str {
        self.metadata
            .get("element_names")
            .map(|v| v.as_str())
            .unwrap_or_default()
    }

    /// Returns true if this component is a timestamp source field.
    /// Timestamp source components contain raw clock values used as timestamps
    /// for other components, and should be excluded from time range calculations.
    pub fn is_timestamp_source(&self) -> bool {
        self.metadata
            .get("_is_timestamp_source")
            .map(|v| v == "true")
            .unwrap_or(false)
    }

    /// Marks this component as a timestamp source field.
    pub fn set_timestamp_source(&mut self, is_source: bool) {
        if is_source {
            self.metadata
                .insert("_is_timestamp_source".to_string(), "true".to_string());
        } else {
            self.metadata.remove("_is_timestamp_source");
        }
    }

    /// Returns true if this component's metadata contains `"private": "true"`.
    /// Private components are skipped by `elodin-db export` unless `--include-private`
    /// is passed.
    pub fn is_private(&self) -> bool {
        self.metadata
            .get("private")
            .map(|v| v == "true")
            .unwrap_or(false)
    }

    /// Returns true when every telemetry commit should be recorded even if the
    /// component bytes are unchanged. Components are sparse by default.
    pub fn record_every_tick(&self) -> bool {
        self.metadata
            .get("record_every_tick")
            .is_some_and(|value| value == "true")
    }

    /// Returns true if this component's metadata contains `"transient": "true"`.
    /// Transient simulation components remain in world memory but are not recorded.
    pub fn is_transient(&self) -> bool {
        self.metadata
            .get("transient")
            .is_some_and(|value| value == "true")
    }

    /// Asset key of an imported video whose frames this component indexes.
    pub fn video_asset(&self) -> Option<&str> {
        self.metadata
            .get(VIDEO_ASSET_METADATA_KEY)
            .map(String::as_str)
    }
}

/// Component metadata key holding the asset key of an imported video.
pub const VIDEO_ASSET_METADATA_KEY: &str = "video.asset";

#[derive(Clone, Serialize, Deserialize, Debug, PartialEq, Schema)]
#[cfg_attr(feature = "bevy", derive(bevy::prelude::Component))]
pub struct EntityMetadata {
    pub entity_id: EntityId,
    pub name: String,
    #[serde(default)]
    pub metadata: HashMap<String, String>,
}

pub trait MetadataExt {
    fn metadata_mut(&mut self) -> &mut HashMap<String, String>;
    fn metadata(&self) -> &HashMap<String, String>;
    fn priority(&self) -> i64 {
        self.metadata()
            .get("priority")
            .and_then(|v| v.parse().ok())
            .unwrap_or(10)
    }
    fn set_priority(&mut self, priority: i64) {
        self.set("priority", &priority.to_string());
    }
    fn set(&mut self, key: &str, value: &str) {
        self.metadata_mut()
            .insert(key.to_string(), value.to_string());
    }
    fn get(&self, key: &str) -> Option<&str> {
        self.metadata().get(key).map(|v| v.as_str())
    }
}

impl MetadataExt for ComponentMetadata {
    fn metadata_mut(&mut self) -> &mut HashMap<String, String> {
        &mut self.metadata
    }
    fn metadata(&self) -> &HashMap<String, String> {
        &self.metadata
    }
}

impl MetadataExt for EntityMetadata {
    fn metadata_mut(&mut self) -> &mut HashMap<String, String> {
        &mut self.metadata
    }
    fn metadata(&self) -> &HashMap<String, String> {
        &self.metadata
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn metadata(values: &[(&str, &str)]) -> ComponentMetadata {
        ComponentMetadata {
            component_id: ComponentId::new("value"),
            name: "value".into(),
            metadata: values
                .iter()
                .map(|(key, value)| ((*key).into(), (*value).into()))
                .collect(),
        }
    }

    #[test]
    fn sparse_recording_is_default() {
        assert!(!metadata(&[]).record_every_tick());
        assert!(!metadata(&[("record_every_tick", "false")]).record_every_tick());
        assert!(metadata(&[("record_every_tick", "true")]).record_every_tick());
    }

    #[test]
    fn transient_is_opt_in() {
        assert!(!metadata(&[]).is_transient());
        assert!(!metadata(&[("transient", "false")]).is_transient());
        assert!(metadata(&[("transient", "true")]).is_transient());
    }

    #[test]
    fn metadata_serializes_in_key_order_with_the_map_wire_format() {
        let value = metadata(&[("c", "3"), ("a", "1"), ("b", "2"), ("d", "4")]);
        let sorted: BTreeMap<_, _> = value.metadata.clone().into_iter().collect();
        let bytes = postcard::to_allocvec(&value).unwrap();
        assert_eq!(
            bytes,
            postcard::to_allocvec(&(value.component_id, &value.name, sorted)).unwrap()
        );
        assert_eq!(
            postcard::from_bytes::<ComponentMetadata>(&bytes).unwrap(),
            value
        );
    }
}

pub trait Metadatatize {
    fn metadata() -> impl Iterator<Item = ComponentMetadata> {
        core::iter::empty()
    }
}

macro_rules! impl_metadatatize {
    ($($ty:tt),+) => {
        impl<$($ty),*> Metadatatize for ($($ty,)*)
        where
            $($ty: Metadatatize),+
        {
        }
    };
}

impl_metadatatize!(T1);
impl_metadatatize!(T1, T2);
impl_metadatatize!(T1, T2, T3);
impl_metadatatize!(T1, T2, T3, T4);
impl_metadatatize!(T1, T2, T3, T4, T5);
impl_metadatatize!(T1, T2, T3, T4, T5, T6);
impl_metadatatize!(T1, T2, T3, T4, T5, T6, T7);
impl_metadatatize!(T1, T2, T3, T4, T5, T6, T7, T8);
impl_metadatatize!(T1, T2, T3, T4, T5, T6, T7, T9, T10);
impl_metadatatize!(T1, T2, T3, T4, T5, T6, T7, T9, T10, T11);
impl_metadatatize!(T1, T2, T3, T4, T5, T6, T7, T9, T10, T11, T12);
impl_metadatatize!(T1, T2, T3, T4, T5, T6, T7, T9, T10, T11, T12, T13);
impl_metadatatize!(T1, T2, T3, T4, T5, T6, T7, T9, T10, T11, T12, T13, T14);
impl_metadatatize!(T1, T2, T3, T4, T5, T6, T7, T9, T10, T11, T12, T13, T14, T15);
impl_metadatatize!(
    T1, T2, T3, T4, T5, T6, T7, T9, T10, T11, T12, T13, T14, T15, T16
);
impl_metadatatize!(
    T1, T2, T3, T4, T5, T6, T7, T9, T10, T11, T12, T13, T14, T15, T16, T17
);
impl_metadatatize!(
    T1, T2, T3, T4, T5, T6, T7, T9, T10, T11, T12, T13, T14, T15, T16, T17, T18
);
