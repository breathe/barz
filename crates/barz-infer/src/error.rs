use std::fmt;

/// What went wrong loading or running a model.
#[derive(Debug)]
pub enum Error {
    /// The runtime failed: what it was doing, and its own error.
    Runtime {
        runtime: &'static str,
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    /// A request that does not fit the model: an unknown signature, inputs of the wrong
    /// count, type or shape, a type the runtime cannot carry.
    Invalid(String),
}

/// The result of loading or running a model.
pub type Result<T> = std::result::Result<T, Error>;

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Runtime { runtime, source } => write!(f, "{runtime}: {source}"),
            Error::Invalid(what) => f.write_str(what),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Runtime { source, .. } => Some(source.as_ref()),
            Error::Invalid(_) => None,
        }
    }
}
