//! The Jinja template that comes with a model and writes conversations the way the model has learned them.
use std::path::Path;

use minijinja::syntax::SyntaxConfig;
use minijinja::value::{Kwargs, Serde, Value as Item};
use minijinja::{Environment, ErrorKind, context};
use serde::Serialize;
use serde_json::{Map, Value, json};

use crate::chat::Error;

pub struct ChatTemplate {
    /// Empty if the model comes without one.
    pub source: String,
    /// Tokens that templates know by name, such as bos_token.
    special: Vec<(String, String)>,
    env: Environment<'static>,
    /// Whether it reads messages in parts only, as those of models that see may do.
    apart: bool,
}

/// JSON as Python writes it, with a space after commas and colons.
struct Spaced;

impl serde_json::ser::Formatter for Spaced {
    fn begin_array_value<W: ?Sized + std::io::Write>(&mut self, w: &mut W, first: bool) -> std::io::Result<()> {
        if first { Ok(()) } else { w.write_all(b", ") }
    }

    fn begin_object_key<W: ?Sized + std::io::Write>(&mut self, w: &mut W, first: bool) -> std::io::Result<()> {
        self.begin_array_value(w, first)
    }

    fn begin_object_value<W: ?Sized + std::io::Write>(&mut self, w: &mut W) -> std::io::Result<()> {
        w.write_all(b": ")
    }
}

fn tojson(value: &Item, options: Kwargs) -> Result<Item, minijinja::Error> {
    let bad = |e: &dyn std::fmt::Display| minijinja::Error::new(ErrorKind::InvalidOperation, e.to_string());
    let indent: Option<usize> = options.get("indent")?;
    let _: Option<bool> = options.get("ensure_ascii")?;
    options.assert_all_used()?;
    let mut out = Vec::new();
    match indent {
        None => value.serialize(&mut serde_json::Serializer::with_formatter(&mut out, Spaced)),
        Some(n) => {
            let indent = " ".repeat(n);
            let form = serde_json::ser::PrettyFormatter::with_indent(indent.as_bytes());
            value.serialize(&mut serde_json::Serializer::with_formatter(&mut out, form))
        }
    }
    .map_err(|e| bad(&e))?;
    String::from_utf8(out).map(Item::from).map_err(|e| bad(&e))
}

/// Templates may mark what the model writes, for those who train one: {% generation %}. That does nothing here.
fn without_marks(source: &str) -> String {
    let mut out = String::new();
    let mut rest = source;
    while let Some((before, tag)) = rest.split_once("{%") {
        let end = tag.find("%}").unwrap_or(tag.len());
        let inside = &tag[..end];
        let name = inside.trim_matches(|c: char| c.is_whitespace() || c == '-' || c == '+');
        let other = match name {
            "generation" => inside.replace("generation", "if true"),
            "endgeneration" => inside.replace("endgeneration", "endif"),
            _ => inside.into(),
        };
        out.extend([before, "{%", &other]);
        rest = &tag[end..];
    }
    out + rest
}

fn read(dir: &Path, name: &str) -> Result<Option<String>, Error> {
    match std::fs::read_to_string(dir.join(name)) {
        Ok(text) => Ok(Some(text)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(Error::Unfit(format!("{name}: {e}"))),
    }
}

/// A JSON file in the directory of a model, or null.
pub fn read_json(dir: &Path, name: &str) -> Result<Value, Error> {
    let parse = |text: String| serde_json::from_str(&text).map_err(|e| Error::Unfit(format!("{name}: {e}")));
    read(dir, name)?.map_or(Ok(Value::Null), parse)
}

impl ChatTemplate {
    pub fn load(dir: &Path) -> Result<Self, Error> {
        let config = read_json(dir, "tokenizer_config.json")?;
        let mut source = config["chat_template"].clone();
        if let Some(text) = read(dir, "chat_template.jinja")? {
            source = text.into();
        } else if source.is_null() {
            source = read_json(dir, "chat_template.json")?["chat_template"].clone();
        }
        if let Some(several) = source.as_array() {
            let named = |name: &str| several.iter().find(|t| t["name"] == name).map(|t| t["template"].clone());
            source = named("tool_use").or_else(|| named("default")).unwrap_or_default();
        }
        let source = source.as_str().unwrap_or_default().to_string();
        let special = ["bos_token", "eos_token", "pad_token", "unk_token"].into_iter().filter_map(|name| {
            let token = config[name].as_str().or_else(|| config[name]["content"].as_str())?;
            (!token.is_empty()).then(|| (name.to_string(), token.to_string()))
        });
        let special = special.collect();

        let mut env = Environment::new();
        env.set_syntax(
            SyntaxConfig::builder().trim_blocks(true).lstrip_blocks(true).build().expect("the marks are the usual ones"),
        );
        env.set_auto_escape_callback(|_| minijinja::AutoEscape::None);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_filter("tojson", tojson);
        env.add_function("raise_exception", |text: String| -> Result<Item, minijinja::Error> {
            Err(minijinja::Error::new(ErrorKind::InvalidOperation, text))
        });
        env.add_function("strftime_now", |form: String| jiff::ZonedDateTime::now().strftime(&form).to_string());
        env.add_template_owned("chat", without_marks(&source)).map_err(|e| Error::Unfit(format!("chat template: {e}")))?;
        let mut new = Self { source, special, env, apart: false };
        let probe = new.write(context! { messages => Serde(json!([{"role": "user", "content": "(probe)"}])) });
        new.apart = probe.is_ok_and(|text| !text.contains("(probe)"));
        Ok(new)
    }

    pub fn special(&self, name: &str) -> Option<&str> {
        self.special.iter().find(|s| s.0 == name).map(|s| s.1.as_str())
    }

    fn write(&self, context: Item) -> Result<String, minijinja::Error> {
        let special: Map<String, Value> = self.special.iter().map(|(k, v)| (k.clone(), v.clone().into())).collect();
        self.env.get_template("chat")?.render(context! { ..context, ..Item::from(Serde(special)) })
    }

    /// answer: up to where the model's next one starts. options: what else the template knows of.
    pub fn render(
        &self,
        messages: &[Value],
        thinking: bool,
        answer: bool,
        options: &Map<String, Value>,
    ) -> Result<String, Error> {
        if self.source.is_empty() {
            return Err(Error::Unfit("this model comes without a chat template".into()));
        }
        let mut messages = messages.to_vec();
        if self.apart {
            for m in &mut messages {
                if let Some(text) = m["content"].as_str() {
                    m["content"] = json!([{"type": "text", "text": text}]);
                }
            }
        }
        let told = context! {
            messages => Serde(messages), add_generation_prompt => answer, enable_thinking => thinking, thinking, tools => Item::from(()),
        };
        let context = context! { ..Item::from(Serde(options)), ..told };
        self.write(context).map_err(|e| Error::Refused(format!("chat template: {e}")))
    }
}
