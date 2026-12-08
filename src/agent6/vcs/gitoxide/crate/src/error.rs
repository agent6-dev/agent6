//! One error type with the kinds agent6 tells apart.

use std::fmt;

pub use crate::protocol::ErrorKind as Kind;

#[derive(Debug, Clone)]
pub struct Error {
    pub kind: Kind,
    pub message: String,
}

pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    pub fn new(kind: Kind, message: impl Into<String>) -> Self {
        Error { kind, message: message.into() }
    }

    pub fn no_answer(message: impl Into<String>) -> Self {
        Error::new(Kind::NoAnswer, message)
    }

    pub fn refused(message: impl Into<String>) -> Self {
        Error::new(Kind::Refused, message)
    }

    pub fn failed(message: impl Into<String>) -> Self {
        Error::new(Kind::Failed, message)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Error {}

/// Convert any gix error: a denial anywhere in its source chain reads as a refusal naming the
/// denied file.
pub fn from_any(e: impl std::error::Error) -> Error {
    let message = one_line(&e);
    let mut source: Option<&dyn std::error::Error> = Some(&e);
    while let Some(cause) = source {
        let text = one_line(cause);
        if text.contains("Permission denied") || text.contains("os error 13") {
            let detail = if text == message { message } else { format!("{message}: {text}") };
            return Error::refused(format!("a file of this repository lies outside it: {detail}"));
        }
        source = cause.source();
    }
    Error::failed(message)
}

fn one_line(e: &dyn std::error::Error) -> String {
    e.to_string().split_whitespace().collect::<Vec<_>>().join(" ")
}

/// `?` on any gix error converts it.
pub trait OrFail<T> {
    fn or_fail(self) -> Result<T>;
}

impl<T, E: std::error::Error> OrFail<T> for std::result::Result<T, E> {
    fn or_fail(self) -> Result<T> {
        self.map_err(from_any)
    }
}
