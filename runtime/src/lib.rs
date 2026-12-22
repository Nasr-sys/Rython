//! Runtime crate placeholder. The initial emitter currently uses Rust std directly.
//! Shared Python-compatible dynamic values will be introduced here as semantics grow.
#![forbid(unsafe_code)]

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PyError {
    pub kind: &'static str,
    pub message: String,
}

impl PyError {
    pub fn new(kind: &'static str, message: impl Into<String>) -> Self {
        Self { kind, message: message.into() }
    }
}
