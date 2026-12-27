#![doc = include_str!("README.md")]

mod abs;
mod angular;
mod arccos;
mod atan2;
mod cast;
mod clip;
mod degrees;
mod direction;
mod fft;
mod fftfreq;
mod frame_convert;
mod linear;
mod norm;
mod rotate;
mod rotate_world;
mod sign;
mod sqrt;
mod time_slice;
mod translate;
mod translate_world;
pub use abs::*;
pub use angular::*;
pub use arccos::*;
pub use atan2::*;
pub use cast::*;
pub use clip::*;
pub use degrees::*;
pub use direction::*;
pub use fft::*;
pub use fftfreq::*;
pub use frame_convert::*;
pub use linear::*;
pub use norm::*;
pub use rotate::*;
pub use rotate_world::*;
pub use sign::*;
pub use sqrt::*;
pub use time_slice::*;
pub use translate::*;
pub use translate_world::*;

use crate::{Context, Error, Expr};
use std::collections::HashMap;
use std::sync::Arc;

/// Flatten the parser's nested pair-tuples: `Tuple(Tuple(a, b), c)` → `[a, b, c]`.
pub(crate) fn flatten_comma_args(args: &[Expr]) -> Vec<Expr> {
    if args.len() == 1 {
        flatten_nested_pair_tuples(&args[0])
    } else {
        args.to_vec()
    }
}

fn flatten_nested_pair_tuples(expr: &Expr) -> Vec<Expr> {
    match expr {
        Expr::Tuple(els) if els.len() == 2 => {
            let mut out = flatten_nested_pair_tuples(&els[0]);
            out.push(els[1].clone());
            out
        }
        Expr::Tuple(els) => els.clone(),
        other => vec![other.clone()],
    }
}

/// Trailing `true`/`false` on body-frame translate/direction (absolute vs relative).
pub(crate) fn orientation_flag(expr: &Expr) -> Result<bool, Error> {
    match expr {
        Expr::StringLiteral(s) if s.eq_ignore_ascii_case("true") => Ok(true),
        Expr::StringLiteral(s) if s.eq_ignore_ascii_case("false") => Ok(false),
        _ => Err(Error::InvalidMethodCall(
            "orientation flag must be true or false".to_string(),
        )),
    }
}

/// Element slice extracted by spatial projection formulas (`linear()`, `angular()`).
/// SpatialTransform (7): angular = 0..4, linear = 4..7.
/// SpatialMotion (6): angular = 0..3, linear = 3..6.
pub fn spatial_slice_range(name: &str, len: usize) -> Option<std::ops::Range<usize>> {
    match (name, len) {
        ("linear", 7) => Some(4..7),
        ("linear", 6) => Some(3..6),
        ("angular", 7) => Some(0..4),
        ("angular", 6) => Some(0..3),
        _ => None,
    }
}

pub trait Formula: Send + Sync + std::fmt::Debug {
    fn name(&self) -> &'static str;

    fn parse(&self, recv: Expr, args: &[Expr]) -> Result<Expr, Error>;

    fn to_column_name(&self, expr: &Expr) -> Option<String> {
        expr.to_column_name()
            .map(|name| format!("{}({})", self.name(), name))
    }

    fn to_qualified_field(&self, expr: &Expr) -> Result<String, Error> {
        Ok(format!("{}({})", self.name(), expr.to_qualified_field()?))
    }

    fn to_field(&self, expr: &Expr) -> Result<String, Error> {
        Ok(format!("{}({})", self.name(), expr.to_field()?))
    }

    fn suggestions(&self, _expr: &Expr, _context: &Context) -> Vec<String> {
        Vec::new()
    }

    fn to_select_part(&self, expr: &Expr) -> Result<String, Error> {
        if let Some(column_name) = self.to_column_name(expr) {
            Ok(format!(
                "{} as '{}'",
                self.to_qualified_field(expr)?,
                column_name
            ))
        } else {
            self.to_qualified_field(expr)
        }
    }

    fn to_sql(&self, expr: &Expr, _context: &Context) -> Result<String, Error> {
        Ok(format!(
            "select {} from {}",
            self.to_select_part(expr)?,
            expr.to_table()?
        ))
    }

    /// When this formula is `cast`, the resolved target type for editor-side evaluation.
    fn editor_cast_target(&self) -> Option<cast::CastTarget> {
        None
    }

    /// Directed ENU/NED/ECEF conversion metadata for editor runtime.
    fn frame_conversion(&self) -> Option<FrameConversion> {
        None
    }
}

/// A formula registry that allows dynamic registration and lookup of formulas
#[derive(Debug, Clone)]
pub struct FormulaRegistry {
    formulas: HashMap<String, Arc<dyn Formula>>,
}

impl FormulaRegistry {
    /// Create a new empty formula registry
    pub fn new() -> Self {
        Self {
            formulas: HashMap::new(),
        }
    }

    /// Register a formula in the registry
    pub fn register<F: Formula + 'static>(&mut self, formula: F) {
        let name = formula.name().to_string();
        self.formulas.insert(name, Arc::new(formula));
    }

    /// Get a formula by name
    pub fn get(&self, name: &str) -> Option<&Arc<dyn Formula>> {
        self.formulas.get(name)
    }

    /// Get all registered formula names
    pub fn formula_names(&self) -> impl Iterator<Item = &str> {
        self.formulas.keys().map(|s| s.as_str())
    }

    /// Check if a formula is registered
    pub fn contains(&self, name: &str) -> bool {
        self.formulas.contains_key(name)
    }

    pub fn iter(&self) -> impl Iterator<Item = &Arc<dyn Formula>> {
        self.formulas.values()
    }
}

impl Default for FormulaRegistry {
    fn default() -> Self {
        Self::new()
    }
}

/// Create a default formula registry with all built-in formulas
pub fn create_default_registry() -> FormulaRegistry {
    let mut registry = FormulaRegistry::new();

    // Register all built-in formulas
    registry.register(Abs);
    registry.register(Angular);
    registry.register(Arccos);
    registry.register(Atan2);
    registry.register(Cast::default());
    registry.register(Clip);
    registry.register(Degrees);
    registry.register(Fft);
    registry.register(FftFreq);
    registry.register(Linear);
    registry.register(Norm);
    registry.register(RotateX);
    registry.register(RotateY);
    registry.register(RotateZ);
    registry.register(Rotate);
    registry.register(RotateWorldX);
    registry.register(RotateWorldY);
    registry.register(RotateWorldZ);
    registry.register(RotateWorld);
    registry.register(Sign);
    registry.register(Sqrt);
    registry.register(TimeSlice::Last(None));
    registry.register(TimeSlice::First(None));
    registry.register(TranslateX);
    registry.register(TranslateY);
    registry.register(TranslateZ);
    registry.register(Translate);
    registry.register(TranslateWorldX);
    registry.register(TranslateWorldY);
    registry.register(TranslateWorldZ);
    registry.register(TranslateWorld);
    registry.register(Direction);
    for fc in all_frame_converts() {
        registry.register(fc);
    }

    registry
}
