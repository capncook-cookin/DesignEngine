use std::collections::{BTreeMap, HashMap};

use serde::{Deserialize, Serialize};

use crate::error::ParamError;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ParamValue {
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Enum(String),
}

impl ParamValue {
    pub fn type_name(&self) -> &'static str {
        match self {
            ParamValue::Bool(_) => "bool",
            ParamValue::Int(_) => "int",
            ParamValue::Float(_) => "float",
            ParamValue::Str(_) => "string",
            ParamValue::Enum(_) => "enum",
        }
    }
}

#[derive(Clone, Debug)]
pub enum ParamType {
    Bool,
    Int { min: i64, max: i64 },
    Float { min: f64, max: f64, step: f64 },
    Enum { choices: Vec<String> },
    Str,
}

#[derive(Clone, Debug)]
pub struct ParamSpec {
    pub key: String,
    pub label: String,
    pub ty: ParamType,
    pub default: ParamValue,
}

#[derive(Clone, Debug)]
pub struct ParamSchema {
    specs: Vec<ParamSpec>,
    by_key: HashMap<String, usize>,
}

impl ParamSchema {
    pub fn new(specs: Vec<ParamSpec>) -> Self {
        let by_key = specs
            .iter()
            .enumerate()
            .map(|(i, s)| (s.key.clone(), i))
            .collect();
        Self { specs, by_key }
    }

    pub fn specs(&self) -> &[ParamSpec] {
        &self.specs
    }

    pub fn get(&self, key: &str) -> Option<&ParamSpec> {
        self.by_key.get(key).map(|&i| &self.specs[i])
    }

    pub fn validate(&self, key: &str, value: &ParamValue) -> Result<(), ParamError> {
        let spec = self
            .get(key)
            .ok_or_else(|| ParamError::UnknownKey(key.to_string()))?;
        match (&spec.ty, value) {
            (ParamType::Bool, ParamValue::Bool(_)) => Ok(()),
            (ParamType::Int { min, max }, ParamValue::Int(v)) => {
                if v < min || v > max {
                    Err(ParamError::OutOfRange {
                        key: key.to_string(),
                        value: v.to_string(),
                    })
                } else {
                    Ok(())
                }
            }
            (
                ParamType::Float { min, max, step: _ },
                ParamValue::Float(v),
            ) => {
                if !v.is_finite() || v < min || v > max {
                    Err(ParamError::OutOfRange {
                        key: key.to_string(),
                        value: v.to_string(),
                    })
                } else {
                    Ok(())
                }
            }
            (ParamType::Enum { choices }, ParamValue::Enum(v))
            | (ParamType::Enum { choices }, ParamValue::Str(v)) => {
                if choices.iter().any(|c| c == v) {
                    Ok(())
                } else {
                    Err(ParamError::InvalidEnum {
                        key: key.to_string(),
                        value: v.clone(),
                    })
                }
            }
            (ParamType::Str, ParamValue::Str(_)) => Ok(()),
            (ty, value) => {
                let expected = match ty {
                    ParamType::Bool => "bool",
                    ParamType::Int { .. } => "int",
                    ParamType::Float { .. } => "float",
                    ParamType::Enum { .. } => "enum",
                    ParamType::Str => "string",
                };
                Err(ParamError::WrongType {
                    key: key.to_string(),
                    expected: expected.to_string(),
                    got: value.type_name().to_string(),
                })
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct ParamValues {
    values: BTreeMap<String, ParamValue>,
    version: u64,
}

impl ParamValues {
    pub fn from_overrides(
        schema: &ParamSchema,
        overrides: &BTreeMap<String, ParamValue>,
    ) -> Result<Self, ParamError> {
        for key in overrides.keys() {
            if schema.get(key).is_none() {
                return Err(ParamError::UnknownKey(key.clone()));
            }
        }
        let mut values = BTreeMap::new();
        for spec in schema.specs() {
            let mut value = overrides
                .get(&spec.key)
                .cloned()
                .unwrap_or_else(|| spec.default.clone());
            if let (ParamType::Enum { .. }, ParamValue::Str(s)) = (&spec.ty, &value) {
                // Untagged JSON deserializes enum params as plain strings; coerce back.
                value = ParamValue::Enum(s.clone());
            }
            schema.validate(&spec.key, &value)?;
            values.insert(spec.key.clone(), value);
        }
        Ok(Self { values, version: 0 })
    }

    pub fn get(&self, key: &str) -> Option<&ParamValue> {
        self.values.get(key)
    }

    pub fn set(
        &mut self,
        schema: &ParamSchema,
        key: &str,
        value: ParamValue,
    ) -> Result<bool, ParamError> {
        schema.validate(key, &value)?;
        let old = self.values.get(key);
        if old == Some(&value) {
            return Ok(false);
        }
        self.values.insert(key.to_string(), value);
        self.version += 1;
        Ok(true)
    }

    pub fn version(&self) -> u64 {
        self.version
    }

    pub fn bool(&self, key: &str) -> Result<bool, ParamError> {
        match self.values.get(key) {
            Some(ParamValue::Bool(v)) => Ok(*v),
            Some(other) => Err(ParamError::WrongType {
                key: key.to_string(),
                expected: "bool".to_string(),
                got: other.type_name().to_string(),
            }),
            None => Err(ParamError::UnknownKey(key.to_string())),
        }
    }

    pub fn int(&self, key: &str) -> Result<i64, ParamError> {
        match self.values.get(key) {
            Some(ParamValue::Int(v)) => Ok(*v),
            Some(other) => Err(ParamError::WrongType {
                key: key.to_string(),
                expected: "int".to_string(),
                got: other.type_name().to_string(),
            }),
            None => Err(ParamError::UnknownKey(key.to_string())),
        }
    }

    pub fn float(&self, key: &str) -> Result<f64, ParamError> {
        match self.values.get(key) {
            Some(ParamValue::Float(v)) => Ok(*v),
            Some(other) => Err(ParamError::WrongType {
                key: key.to_string(),
                expected: "float".to_string(),
                got: other.type_name().to_string(),
            }),
            None => Err(ParamError::UnknownKey(key.to_string())),
        }
    }

    pub fn str(&self, key: &str) -> Result<String, ParamError> {
        match self.values.get(key) {
            Some(ParamValue::Str(v)) => Ok(v.clone()),
            Some(other) => Err(ParamError::WrongType {
                key: key.to_string(),
                expected: "string".to_string(),
                got: other.type_name().to_string(),
            }),
            None => Err(ParamError::UnknownKey(key.to_string())),
        }
    }

    pub fn enum_str(&self, key: &str) -> Result<String, ParamError> {
        match self.values.get(key) {
            Some(ParamValue::Enum(v)) => Ok(v.clone()),
            Some(other) => Err(ParamError::WrongType {
                key: key.to_string(),
                expected: "enum".to_string(),
                got: other.type_name().to_string(),
            }),
            None => Err(ParamError::UnknownKey(key.to_string())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn schema() -> ParamSchema {
        ParamSchema::new(vec![
            ParamSpec {
                key: "radius".into(),
                label: "Radius".into(),
                ty: ParamType::Float {
                    min: 0.0,
                    max: 32.0,
                    step: 1.0,
                },
                default: ParamValue::Float(4.0),
            },
            ParamSpec {
                key: "count".into(),
                label: "Count".into(),
                ty: ParamType::Int { min: 1, max: 10 },
                default: ParamValue::Int(2),
            },
            ParamSpec {
                key: "enabled".into(),
                label: "Enabled".into(),
                ty: ParamType::Bool,
                default: ParamValue::Bool(true),
            },
            ParamSpec {
                key: "mode".into(),
                label: "Mode".into(),
                ty: ParamType::Enum {
                    choices: vec!["a".into(), "b".into()],
                },
                default: ParamValue::Enum("a".into()),
            },
            ParamSpec {
                key: "path".into(),
                label: "Path".into(),
                ty: ParamType::Str,
                default: ParamValue::Str("".into()),
            },
        ])
    }

    #[test]
    fn defaults_filled() {
        let s = schema();
        let p = ParamValues::from_overrides(&s, &BTreeMap::new()).unwrap();
        assert_eq!(p.get("radius"), Some(&ParamValue::Float(4.0)));
        assert_eq!(p.get("count"), Some(&ParamValue::Int(2)));
        assert_eq!(p.bool("enabled").unwrap(), true);
        assert_eq!(p.int("count").unwrap(), 2);
        assert_eq!(p.float("radius").unwrap(), 4.0);
        assert_eq!(p.str("path").unwrap(), "");
        assert_eq!(p.enum_str("mode").unwrap(), "a");
        assert_eq!(p.version(), 0);
    }

    #[test]
    fn override_changes_value_and_version() {
        let s = schema();
        let mut overrides = BTreeMap::new();
        overrides.insert("radius".to_string(), ParamValue::Float(8.0));
        let p = ParamValues::from_overrides(&s, &overrides).unwrap();
        assert_eq!(p.get("radius"), Some(&ParamValue::Float(8.0)));
        assert_eq!(p.version(), 0);
    }

    #[test]
    fn set_same_value_keeps_version() {
        let s = schema();
        let mut p = ParamValues::from_overrides(&s, &BTreeMap::new()).unwrap();
        assert!(!p.set(&s, "radius", ParamValue::Float(4.0)).unwrap());
        assert_eq!(p.version(), 0);
        assert!(p.set(&s, "radius", ParamValue::Float(8.0)).unwrap());
        assert_eq!(p.version(), 1);
    }

    #[test]
    fn rejects_out_of_range_and_wrong_types() {
        let s = schema();
        let mut p = ParamValues::from_overrides(&s, &BTreeMap::new()).unwrap();
        assert!(matches!(
            p.set(&s, "radius", ParamValue::Float(33.0)),
            Err(ParamError::OutOfRange { .. })
        ));
        assert!(matches!(
            p.set(&s, "count", ParamValue::Int(0)),
            Err(ParamError::OutOfRange { .. })
        ));
        assert!(matches!(
            p.set(&s, "radius", ParamValue::Int(2)),
            Err(ParamError::WrongType { .. })
        ));
        assert!(matches!(
            p.set(&s, "mode", ParamValue::Enum("z".into())),
            Err(ParamError::InvalidEnum { .. })
        ));
        assert!(matches!(
            p.set(&s, "missing", ParamValue::Bool(true)),
            Err(ParamError::UnknownKey(_))
        ));
        assert!(matches!(
            p.set(&s, "enabled", ParamValue::Float(1.0)),
            Err(ParamError::WrongType { .. })
        ));
    }

    #[test]
    fn rejects_unknown_override_key() {
        let s = schema();
        let mut overrides = BTreeMap::new();
        overrides.insert("nope".to_string(), ParamValue::Bool(true));
        assert!(matches!(
            ParamValues::from_overrides(&s, &overrides),
            Err(ParamError::UnknownKey(_))
        ));
    }

    #[test]
    fn enum_string_override_coerced_to_enum() {
        let s = schema();
        let mut overrides = BTreeMap::new();
        overrides.insert("mode".to_string(), ParamValue::Str("b".into()));
        let p = ParamValues::from_overrides(&s, &overrides).unwrap();
        assert_eq!(p.get("mode"), Some(&ParamValue::Enum("b".into())));
        assert_eq!(p.enum_str("mode").unwrap(), "b");
        overrides.insert("mode".to_string(), ParamValue::Str("zzz".into()));
        assert!(ParamValues::from_overrides(&s, &overrides).is_err());
    }

    #[test]
    fn rejects_invalid_override_value() {
        let s = schema();
        let mut overrides = BTreeMap::new();
        overrides.insert("radius".to_string(), ParamValue::Float(-1.0));
        assert!(matches!(
            ParamValues::from_overrides(&s, &overrides),
            Err(ParamError::OutOfRange { .. })
        ));
    }
}
