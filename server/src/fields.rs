//! Reads what clients send, who may write a number as text or leave a field null.
use serde_json::{Map, Value};

use crate::chat::Error;

pub struct Fields<'a>(pub &'a Map<String, Value>);

impl<'a> Fields<'a> {
    /// None if it is missing or null.
    pub fn get(&self, name: &str) -> Option<&'a Value> {
        self.0.get(name).filter(|v| !v.is_null())
    }

    fn wrong(name: &str, what: &str) -> Error {
        Error::Refused(format!("{name} has to be {what}"))
    }

    pub fn float(&self, name: &str) -> Result<Option<f64>, Error> {
        let read = |v: &Value| v.as_f64().or_else(|| v.as_str()?.trim().parse().ok());
        self.get(name).map(|v| read(v).ok_or_else(|| Self::wrong(name, "a number"))).transpose()
    }

    pub fn int(&self, name: &str) -> Result<Option<i64>, Error> {
        let whole = |x: f64| (x.is_finite() && x.abs() < 9e15).then_some(x as i64);
        let read = |v: &Value| v.as_i64().or_else(|| v.as_f64().and_then(whole)).or_else(|| v.as_str()?.trim().parse().ok());
        self.get(name).map(|v| read(v).ok_or_else(|| Self::wrong(name, "a whole number"))).transpose()
    }

    /// A number that cannot be negative.
    pub fn count(&self, name: &str) -> Result<Option<usize>, Error> {
        let positive = |n| usize::try_from(n).map_err(|_| Self::wrong(name, "at least 0"));
        self.int(name)?.map(positive).transpose()
    }

    pub fn text(&self, name: &str) -> Result<Option<&'a str>, Error> {
        self.get(name).map(|v| v.as_str().ok_or_else(|| Self::wrong(name, "text"))).transpose()
    }

    /// Whether it is anything but missing, null, false, 0 or empty.
    pub fn is_set(&self, name: &str) -> bool {
        self.get(name).is_some_and(|v| match v {
            Value::Null => false,
            Value::Bool(b) => *b,
            Value::Number(n) => n.as_f64() != Some(0.0),
            Value::String(s) => !s.is_empty(),
            Value::Array(a) => !a.is_empty(),
            Value::Object(o) => !o.is_empty(),
        })
    }
}
