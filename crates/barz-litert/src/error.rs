use barz_litert_sys::LiteRtStatus;
use std::fmt;

/// What went wrong in a call into LiteRT, or before one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// A LiteRT call returned a status other than `Ok`.
    Status {
        /// The C function that returned it.
        call: &'static str,
        /// The `LiteRtStatus` code.
        code: LiteRtStatus::Type,
    },
    /// A request LiteRT was never asked: an index out of range, a path with a NUL byte, a
    /// slice of the wrong element type.
    Invalid(String),
}

/// The result of a call into LiteRT.
pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    /// The name of a `LiteRtStatus` code, as LiteRT's header spells it.
    #[allow(non_upper_case_globals)]
    pub fn status_name(code: LiteRtStatus::Type) -> Option<&'static str> {
        use LiteRtStatus::*;
        Some(match code {
            kLiteRtStatusOk => "Ok",
            kLiteRtStatusErrorInvalidArgument => "ErrorInvalidArgument",
            kLiteRtStatusErrorMemoryAllocationFailure => "ErrorMemoryAllocationFailure",
            kLiteRtStatusErrorRuntimeFailure => "ErrorRuntimeFailure",
            kLiteRtStatusErrorMissingInputTensor => "ErrorMissingInputTensor",
            kLiteRtStatusErrorUnsupported => "ErrorUnsupported",
            kLiteRtStatusErrorNotFound => "ErrorNotFound",
            kLiteRtStatusErrorTimeoutExpired => "ErrorTimeoutExpired",
            kLiteRtStatusErrorWrongVersion => "ErrorWrongVersion",
            kLiteRtStatusErrorUnknown => "ErrorUnknown",
            kLiteRtStatusErrorAlreadyExists => "ErrorAlreadyExists",
            kLiteRtStatusCancelled => "Cancelled",
            kLiteRtStatusErrorFileIO => "ErrorFileIO",
            kLiteRtStatusErrorInvalidFlatbuffer => "ErrorInvalidFlatbuffer",
            kLiteRtStatusErrorDynamicLoading => "ErrorDynamicLoading",
            kLiteRtStatusErrorSerialization => "ErrorSerialization",
            kLiteRtStatusErrorCompilation => "ErrorCompilation",
            kLiteRtStatusErrorIndexOOB => "ErrorIndexOOB",
            _ => return None,
        })
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Status { call, code } => match Error::status_name(*code) {
                Some(name) => write!(f, "{call} returned {name} ({code})"),
                None => write!(f, "{call} returned status {code}"),
            },
            Error::Invalid(what) => f.write_str(what),
        }
    }
}

impl std::error::Error for Error {}

/// Turns a status into a result, naming the call that returned it.
pub(crate) fn check(call: &'static str, code: LiteRtStatus::Type) -> Result<()> {
    if code == LiteRtStatus::kLiteRtStatusOk {
        Ok(())
    } else {
        Err(Error::Status { call, code })
    }
}

/// Calls a LiteRT function, naming it in the error: `call!(LiteRtFoo(a, b))`.
macro_rules! call {
    ($f:ident($($arg:expr),* $(,)?)) => {
        $crate::error::check(stringify!($f), barz_litert_sys::$f($($arg),*))
    };
}
pub(crate) use call;
