use serde::Serialize;
use serde::de::DeserializeOwned;

use crate::error::FormatError;
use crate::graph::document::{Document, FORMAT_VERSION};

pub fn to_json<T: Serialize>(value: &T) -> Result<String, FormatError> {
    serde_json::to_string_pretty(value).map_err(|e| FormatError::Json(e.to_string()))
}

pub fn from_json<T: DeserializeOwned>(s: &str) -> Result<T, FormatError> {
    serde_json::from_str(s).map_err(|e| FormatError::Json(e.to_string()))
}

pub fn parse_document(s: &str) -> Result<Document, FormatError> {
    let doc: Document = from_json(s)?;
    if doc.format_version != FORMAT_VERSION {
        return Err(FormatError::UnsupportedVersion(doc.format_version));
    }
    Ok(doc)
}
