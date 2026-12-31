//! How a model writes a conversation, as tokens.
use std::path::Path;

use serde_json::{Map, Value, json};
use tokenizers::{DecodeOptions, EncodeOptions, Tokenizer};

use crate::template::{ChatTemplate, read_json};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// Something about the model.
    #[error("{0}")]
    Unfit(String),
    /// Something about a request.
    #[error("{0}")]
    Refused(String),
}

/// A turn reads `user` + text + `assistant` + answer + `eos` + `gap`.
#[derive(Clone, Default)]
struct Form {
    bos: String,
    eos: String,
    user: String,
    assistant: String,
    system: [String; 2],
    gap: String,
    /// What earlier answers start with.
    lead: String,
    /// How answers start, with thoughts and without, if read from the model's own template...
    starts: [String; 2],
    /// ...and what to add to what that writes.
    more: String,
}

/// The first one whose special tokens the tokenizer knows is used: bos, eos, user, assistant, before and after the
/// instructions, gap, lead.
const FORMS: [[&str; 8]; 4] = [
    ["<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>", "", "", "", ""], // DeepSeek V3, R1
    ["<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "User: ", "\n\nAssistant:", "", "\n\n", "", " "], // V2
    [
        "",
        "<|im_end|>",
        "<|im_start|>user\n",
        "<|im_end|>\n<|im_start|>assistant\n",
        "<|im_start|>system\n",
        "<|im_end|>\n",
        "\n",
        "",
    ], // Qwen
    [
        "<|begin_of_text|>",
        "<|eot_id|>",
        "<|start_header_id|>user<|end_header_id|>\n\n",
        "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
        "<|start_header_id|>system<|end_header_id|>\n\n",
        "<|eot_id|>",
        "",
        "",
    ], // Llama 3
];

/// The special tokens in a text: whatever is between <| and |>, or DeepSeek's wide bars.
fn marks(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut from = 0;
    while let Some(at) = text[from..].find("<|").into_iter().chain(text[from..].find("<｜")).min() {
        let start = from + at;
        let open = if text[start..].starts_with("<|") { "<|" } else { "<｜" }.len();
        let rest = &text[start + open..];
        let Some(end) = rest.find("|>").map(|i| i + 2).into_iter().chain(rest.find("｜>").map(|i| i + 4)).min() else { break };
        from = start + open + end;
        out.push(&text[start..from]);
    }
    out
}

fn user(text: &str) -> Value {
    json!({"role": "user", "content": text})
}

fn system(text: &str) -> Value {
    json!({"role": "system", "content": text})
}

/// Finds out how a family that is not listed here writes a conversation, by having its own template write one.
fn derive(template: &ChatTemplate, marks: &[String]) -> Result<Form, Error> {
    let unfit = |why: &str| Error::Unfit(format!("this model's chat template {why}"));
    let (asked, said, again) = ("(first question)", "(some answer)", "(second question)");
    let none = Map::new();
    let turns = [user(asked), json!({"role": "assistant", "content": said}), user(again)];
    let whole = template.render(&turns, false, true, &none)?;
    if [asked, said, again].iter().any(|x| whole.matches(x).count() != 1) {
        return Err(unfit("does not allow for a conversation that goes on"));
    }
    let parts = || {
        let (before, rest) = whole.split_once(asked)?;
        let (assistant, rest) = rest.split_once(said)?;
        Some((before, assistant, rest.split_once(again)?.0))
    };
    let (before, assistant, between) = parts().ok_or_else(|| unfit("changes the order of messages"))?;
    // An answer ends with a special token. In GLM's case it is the one that starts the next turn.
    let mut between = between.trim_start().to_string();
    let found = marks.iter().filter(|m| !m.is_empty() && between.starts_with(*m)).max_by_key(|m| m.len());
    let eos = match (found, template.special("eos_token")) {
        (Some(mark), _) => mark.clone(),
        // Some leave it out, though the model writes it: LLaVA's.
        (None, Some(end)) if marks.iter().any(|m| m == end) => {
            between.insert_str(0, end);
            end.into()
        }
        _ => return Err(unfit("shows no token that ends an answer")),
    };
    let start = |thinking| -> Result<String, Error> {
        let text = template.render(&[user(asked)], thinking, true, &none)?;
        Ok(text.split(asked).nth(1).unwrap_or_default().into())
    };
    let (mut starts, mut more) = ([start(true)?, start(false)?], String::new());
    if starts.iter().all(|s| assistant.strip_suffix('\n') == Some(s)) {
        // GLM-4, which leaves it to the model to go to the next line.
        (starts, more) = ([assistant.into(), assistant.into()], "\n".into());
    }
    let bos = template.special("bos_token").filter(|b| before.starts_with(b)).unwrap_or_default();
    Ok(Form {
        bos: bos.into(),
        user: before[bos.len()..].into(),
        assistant: assistant.into(),
        gap: between[eos.len()..].into(),
        eos,
        starts,
        more,
        ..Form::default()
    })
}

/// The text of a message, which clients may also send in parts.
fn plain(content: &Value) -> Result<String, Error> {
    let wrong = || Error::Refused("only text is supported in messages".into());
    match content {
        Value::Null => Ok(String::new()),
        Value::String(text) => Ok(text.clone()),
        Value::Array(parts) => {
            let text = |p: &Value| if p["type"] == "text" { p["text"].as_str().map(String::from) } else { None };
            parts.iter().map(|p| text(p).ok_or_else(wrong)).collect()
        }
        _ => Err(wrong()),
    }
}

/// The tokenizer of a model, with the tokens that only tokenizer_config.json has.
fn tokenizer(dir: &Path) -> Result<Tokenizer, Error> {
    let path = dir.join("tokenizer.json");
    let unfit = |e: &dyn std::fmt::Display| Error::Unfit(format!("{}: {e}", path.display()));
    let text = std::fs::read_to_string(&path).map_err(|e| unfit(&e))?;
    let parse = |text: &str| tokenizers::from_str(text).map_err(|e| unfit(&e));
    let tk = parse(&text)?;
    let config = read_json(dir, "tokenizer_config.json")?;
    let mut named: Vec<(usize, &Value)> = config["added_tokens_decoder"]
        .as_object()
        .into_iter()
        .flatten()
        .filter_map(|(i, t)| Some((i.parse().ok()?, t)))
        .collect();
    named.sort_by_key(|n| n.0);
    let (size, mut more) = (tk.get_vocab_size(true), Vec::new());
    for (i, t) in named {
        // Each gets the next number, so none may be missing in between.
        if i == size + more.len() && t["content"].as_str().is_some_and(|c| tk.token_to_id(c).is_none()) {
            let flag = |name: &str, default| t[name].as_bool().unwrap_or(default);
            more.push(json!({
                "id": i, "content": t["content"], "special": flag("special", true), "normalized": flag("normalized", false),
                "lstrip": flag("lstrip", false), "rstrip": flag("rstrip", false), "single_word": flag("single_word", false),
            }));
        }
    }
    if more.is_empty() {
        return Ok(tk);
    }
    let mut whole: Value = serde_json::from_str(&text).map_err(|e| unfit(&e))?;
    match &mut whole["added_tokens"] {
        Value::Array(tokens) => tokens.extend(more),
        other => *other = more.into(),
    }
    parse(&whole.to_string())
}

pub struct ChatFormat {
    pub tk: Tokenizer,
    template: ChatTemplate,
    form: Form,
    /// Whether the form was read from the model's own template.
    derived: bool,
    /// What the model is told if there are no instructions.
    preface: String,
    default: String,
    /// Goes along with the first word of the user.
    before: &'static str,
    /// Some templates drop the spaces around what the user says: Qwen3.5's.
    trims: bool,
    pub eos: u32,
    pub bos: Vec<u32>,
    assistant: Vec<u32>,
    /// What goes before the user's first turn, and before those that follow an answer.
    pub user: Vec<u32>,
    pub next_user: Vec<u32>,
    /// All tokens that end an answer.
    pub stops: Vec<u32>,
    pub reasons: bool,
    /// Whether to add the start of the thoughts to what the model's template writes, as that of R1-0528 lacks it.
    opens: bool,
    /// How answers start, with thoughts and without.
    thoughts: [&'static str; 2],
}

fn encode(tk: &Tokenizer, text: &str) -> Vec<u32> {
    if text.is_empty() {
        return Vec::new();
    }
    let found = tk.encode(text, &EncodeOptions::no_specials()).wait();
    found.ok().and_then(|all| all.first().map(|e| e.ids().to_vec())).unwrap_or_default()
}

impl ChatFormat {
    pub fn load(dir: &Path) -> Result<Self, Error> {
        let (tk, template) = (tokenizer(dir)?, ChatTemplate::load(dir)?);
        let id = |token: &str| tk.token_to_id(token);
        let known = |f: &&[&str; 8]| {
            let text = f[..4].concat();
            let marks = marks(&text);
            // Phi-4 has marks of Qwen's.
            marks.iter().all(|m| id(m).is_some()) && !(marks.contains(&"<|im_end|>") && id("<|im_sep|>").is_some())
        };
        let own = template.source.as_str();
        let listed = FORMS.iter().find(known);
        let derived = listed.is_none();
        let mut form = match listed {
            Some(f) => {
                let [bos, eos, user, assistant, before, after, gap, lead] = f.map(String::from);
                Form { bos, eos, user, assistant, system: [before, after], gap, lead, ..Form::default() }
            }
            None if own.is_empty() => {
                let why = "no known chat format fits this tokenizer, and the model comes without a template";
                return Err(Error::Unfit(why.into()));
            }
            None => {
                let marks: Vec<String> = tk.get_added_vocabulary().get_added_tokens_decoder().map(|t| t.1.content).collect();
                derive(&template, &marks)?
            }
        };
        let mut preface = String::new();
        if derived && !form.gap.is_empty() && form.user != form.gap && form.user.ends_with(&form.gap) {
            preface = form.user[..form.user.len() - form.gap.len()].into();
            form.user.clone_from(&form.gap);
        }
        let eos =
            id(&form.eos).ok_or_else(|| Error::Unfit(format!("the tokenizer does not know {}, which ends answers", form.eos)))?;
        let mut before = "";
        if derived && form.user.ends_with(' ') && form.gap.ends_with(' ') {
            form.user.pop();
            form.gap.pop();
            // Some tokenizers put a space in front of whatever they are given.
            let spaced = encode(&tk, "a").first().and_then(|i| tk.id_to_token(*i)).is_some_and(|t| t.starts_with('▁'));
            before = if spaced { "" } else { " " };
        }
        let more = &read_json(dir, "generation_config.json")?["eos_token_id"];
        let more = more.as_array().cloned().unwrap_or_else(|| vec![more.clone()]);
        let more = more.iter().filter_map(|i| u32::try_from(i.as_u64()?).ok()).filter(|i| *i != eos);
        let mut reasons = id("<think>").is_some() && (own.contains("think>") || (!derived && own.is_empty()));
        let (mut opens, mut thoughts) = (false, ["<think>\n", "<think>\n\n</think>\n\n"]);
        if form.user == "<｜User｜>" && !own.is_empty() {
            if own.contains("<｜Assistant｜></think>") {
                (form.lead, thoughts) = ("</think>".into(), ["<think>", "</think>"]); // V3.1, which writes this in earlier turns as well
            } else if !own.contains("<think>") && own.contains("think>") && reasons {
                opens = true;
            } else if !own.contains("think>") {
                reasons = false; // V3, whose tokenizer knows the marks of R1
            }
        }
        if derived && reasons && form.starts[0] == form.starts[1] && form.starts[0].trim_end().ends_with("<think>") {
            (opens, thoughts) = (true, ["", "\n</think>\n\n"]); // MiniMax, whose template always starts them
            form.starts.iter_mut().zip(thoughts).for_each(|(s, t)| s.push_str(t));
        }
        let asks_nothing = Map::new();
        let trims = !own.is_empty()
            && !derived
            && !template.render(&[user(" (question) ")], false, true, &asks_nothing)?.contains(" (question)");
        let mut new = Self {
            eos,
            bos: encode(&tk, &form.bos),
            assistant: encode(&tk, &form.assistant),
            user: encode(&tk, &form.user),
            next_user: encode(&tk, &if derived { form.gap.clone() } else { form.gap.clone() + &form.user }),
            stops: std::iter::once(eos).chain(more).collect(),
            default: String::new(),
            tk,
            template,
            form,
            derived,
            preface,
            before,
            trims,
            reasons,
            opens,
            thoughts,
        };
        new.default = new.own_instructions().unwrap_or_default();
        Ok(new)
    }

    /// What the model's own template tells it if there are no instructions, as those of Qwen2.5 do.
    fn own_instructions(&self) -> Option<String> {
        let [before, after] = &self.form.system;
        if self.derived || before.is_empty() || after.is_empty() {
            return None;
        }
        // Some templates insist on one kind of message or another.
        let (said, none) = (user("(question)"), Map::new());
        let told = self.template.render(&[system("(told)"), said.clone()], false, true, &none).ok()?;
        let bare = self.template.render(&[said], false, true, &none).ok()?;
        let bare = bare.strip_prefix(&self.form.bos).unwrap_or(&bare);
        let found = bare.strip_prefix(before.as_str())?.split_once(after.as_str())?.0;
        told.contains(&format!("{before}(told){after}")).then(|| found.into())
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        encode(&self.tk, text)
    }

    /// special: whether to write special tokens as well.
    pub fn decode(&self, ids: &[u32], special: bool) -> String {
        let how = if special { DecodeOptions::keep_specials() } else { DecodeOptions::default() };
        self.tk.decode(ids, &how).unwrap_or_default()
    }

    /// What the user says, if `header` went before it.
    pub fn words(&self, text: &str, header: bool) -> Vec<u32> {
        if header && !self.before.is_empty() { self.encode(&[self.before, text].concat()) } else { self.encode(text) }
    }

    fn preamble(&self, told: &str) -> Vec<u32> {
        let [before, after] = &self.form.system;
        let told = if told.is_empty() { Vec::new() } else { self.encode(&[before, told, after].concat()) };
        [&self.bos[..], &told].concat()
    }

    /// How a conversation starts, and what goes before the first thing the user says.
    pub fn begin(&self, told: &str) -> Result<(Vec<u32>, Vec<u32>), Error> {
        if !self.derived {
            return Ok((self.preamble(if told.is_empty() { &self.default } else { told }), self.user.clone()));
        }
        if told.is_empty() {
            return Ok(([&self.bos[..], &self.encode(&self.preface)].concat(), self.user.clone()));
        }
        let said = "(what the user says)";
        let text = self.template.render(&[system(told), user(said)], false, true, &Map::new())?;
        let before = text.split_once(said).map_or(text.as_str(), |t| t.0);
        Ok(match before.strip_suffix(self.form.user.as_str()) {
            Some(start) => (self.encode(start), self.user.clone()),
            None => (self.encode(before), Vec::new()), // Gemma has the user say it
        })
    }

    /// The start of an answer. An empty think block makes reasoning models answer directly.
    pub fn opening(&self, thinking: bool) -> Vec<u32> {
        if self.derived {
            return self.encode(&self.form.starts[usize::from(!thinking)]);
        }
        let thought = if self.reasons { self.thoughts[usize::from(!thinking)] } else { "" };
        [&self.assistant[..], &self.encode(thought)].concat()
    }

    /// A whole conversation up to the start of the next answer.
    pub fn render(&self, messages: &[Value], thinking: bool, options: &Map<String, Value>) -> Result<Vec<u32>, Error> {
        let role = |m: &Value| match m["role"].as_str() {
            Some("developer") => Ok("system".into()),
            Some(role) => Ok(role.to_string()),
            None => Err(Error::Refused("a message needs a role".into())),
        };
        if messages.iter().any(|m| m["role"] == "tool" || m["tool_calls"].as_array().is_some_and(|c| !c.is_empty())) {
            return Err(Error::Refused("calls of functions are not supported yet".into()));
        }
        let texts = messages.iter().map(|m| Ok((role(m)?, plain(&m["content"])?))).collect::<Result<Vec<_>, Error>>()?;
        if self.derived {
            let mut messages = messages.to_vec();
            for (m, (role, text)) in messages.iter_mut().zip(texts) {
                m["role"] = role.into();
                m["content"] = text.into();
            }
            let mut text = self.template.render(&messages, thinking, true, options)?;
            if self.opens {
                text += self.thoughts[usize::from(!thinking)];
            }
            return Ok([self.encode(&text), self.encode(&self.form.more)].concat());
        }
        let mut ids = Vec::new();
        if texts.first().is_none_or(|t| t.0 != "system") {
            ids = self.preamble(&self.default);
        }
        let mut answered = false;
        for (i, (role, text)) in texts.iter().enumerate() {
            match role.as_str() {
                "system" if i == 0 => ids = self.preamble(text),
                "system" => ids.extend(self.encode(&[self.form.system[0].as_str(), text, &self.form.system[1]].concat())),
                "user" => {
                    ids.extend(if answered { &self.next_user } else { &self.user });
                    ids.extend(self.encode(if self.trims { text.trim() } else { text }));
                }
                "assistant" => {
                    let lead = self.form.lead.as_str();
                    let said = text.rsplit("</think>").next().unwrap_or_default();
                    ids.extend(&self.assistant);
                    ids.extend(self.encode(&[lead, said.strip_prefix(lead).unwrap_or(said)].concat()));
                    ids.push(self.eos);
                }
                other => return Err(Error::Refused(format!("unsupported role {other:?}"))),
            }
            answered = role == "assistant";
        }
        ids.extend(self.opening(thinking));
        Ok(ids)
    }
}

/// Turns tokens into text as they come, without ever giving half a character.
#[derive(Clone, Default)]
pub struct Words {
    /// Decoded together, because the text of a token depends on its left neighbours...
    ids: Vec<u32>,
    /// ...and so many characters of that text are out already.
    sent: usize,
}

impl Words {
    /// A stream that never completes a character is not worth waiting for longer than so many tokens.
    const WINDOW: usize = 16;

    pub fn push(&mut self, format: &ChatFormat, token: u32, last: bool) -> String {
        self.ids.push(token);
        let mut text = format.decode(&self.ids, false);
        if text.ends_with('\u{fffd}') && !last && self.ids.len() < Self::WINDOW {
            text.pop();
            let new = text.chars().skip(self.sent).collect();
            self.sent = self.sent.max(text.chars().count());
            return new;
        }
        let new = text.chars().skip(self.sent).collect();
        if self.ids.len() > 4 {
            self.ids.drain(..self.ids.len() - 2); // keep some context, drop the rest
            text = format.decode(&self.ids, false);
        }
        self.sent = text.chars().count();
        new
    }
}

/// How many of the last bytes might be the start of one of the marks.
pub fn held<'a>(text: &str, marks: impl IntoIterator<Item = &'a str>) -> usize {
    let starts = |m: &'a str| m.char_indices().skip(1).map(move |(i, _)| &m[..i]);
    marks.into_iter().flat_map(starts).filter(|s| text.ends_with(s)).map(str::len).max().unwrap_or(0)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Part {
    Start,
    Thinking,
    Gap,
    Answer,
}

/// Tells the reasoning from the answer.
pub struct Reasoning {
    part: Part,
    text: String,
    fresh: bool,
}

impl Reasoning {
    const START: &str = "<think>";
    const END: &str = "</think>";

    /// begun: whether the prompt has started the reasoning already.
    pub fn new(begun: bool) -> Self {
        Self { part: if begun { Part::Thinking } else { Part::Start }, text: String::new(), fresh: true }
    }

    /// Whether a prompt that ends like this has started the reasoning.
    pub fn begins(prompt: &str) -> bool {
        prompt.trim_end().ends_with(Self::START)
    }

    pub fn thinking(&self) -> bool {
        matches!(self.part, Part::Start | Part::Thinking)
    }

    /// Returns what is certain by now: more reasoning, and more of the answer.
    pub fn push(&mut self, text: &str, last: bool) -> (String, String) {
        let mut text = std::mem::take(&mut self.text) + text;
        let mut thought = String::new();
        if self.part == Part::Start {
            let begun = text.trim_start();
            if let Some(rest) = begun.strip_prefix(Self::START) {
                self.part = Part::Thinking;
                text = rest.into();
            } else if Self::START.starts_with(begun) && !last {
                self.text = text;
                return Default::default();
            } else {
                self.part = Part::Answer;
            }
        }
        if self.part == Part::Thinking {
            if self.fresh {
                text = text.trim_start_matches('\n').into();
            }
            self.fresh = text.is_empty();
            let Some((before, after)) = text.split_once(Self::END) else {
                let keep = if last { 0 } else { held(&text, [Self::END]) };
                self.text = text.split_off(text.len() - keep);
                return (text, String::new());
            };
            (thought, text) = (before.into(), after.into());
            self.part = Part::Gap;
        }
        if self.part == Part::Gap {
            text = text.trim_start_matches('\n').into(); // empty lines between the two
            if !text.is_empty() {
                self.part = Part::Answer;
            }
        }
        (thought, text)
    }
}

/// Cuts text at the first stop string, holding back text that might be the start of one.
pub struct StopStrings {
    stops: Vec<String>,
    held: String,
    pub hit: bool,
}

impl StopStrings {
    pub fn new(stops: Vec<String>) -> Self {
        Self { stops, held: String::new(), hit: false }
    }

    pub fn push(&mut self, text: &str, last: bool) -> String {
        let mut text = std::mem::take(&mut self.held) + text;
        if let Some(cut) = self.stops.iter().filter_map(|s| text.find(s)).min() {
            self.hit = true;
            text.truncate(cut);
            return text;
        }
        let keep = if last { 0 } else { held(&text, self.stops.iter().map(String::as_str)) };
        self.held = text.split_off(text.len() - keep);
        text
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_strings_across_pieces() {
        let mut s = StopStrings::new(vec!["END".into(), "\n\n".into()]);
        let out = ["abE", "Nx", "y\n", "z", "E", "N", "Dtail"].map(|t| s.push(t, false));
        assert_eq!(out, ["ab", "ENx", "y", "\nz", "", "", ""]);
        assert!(s.hit);
        assert_eq!(StopStrings::new(vec!["END".into()]).push("abE", true), "abE");
    }

    #[test]
    fn reasoning_and_answer() {
        for (begun, text) in [(false, " <think>\nwhy</think>\n\nyes"), (true, "\nwhy</think>\n\nyes")] {
            for size in 1..30 {
                let (mut r, mut got) = (Reasoning::new(begun), (String::new(), String::new()));
                let letters: Vec<char> = text.chars().collect();
                for piece in letters.chunks(size) {
                    let (a, b) = r.push(&piece.iter().collect::<String>(), false);
                    got = (got.0 + &a, got.1 + &b);
                }
                let (a, b) = r.push("", true);
                assert_eq!((got.0 + &a, got.1 + &b), ("why".into(), "yes".into()), "{size}");
            }
        }
        assert_eq!(Reasoning::new(false).push("no", false), (String::new(), "no".into()));
        assert_eq!(Reasoning::new(true).push("cut </th", true), ("cut </th".into(), String::new()));
    }

    #[test]
    fn marks_in_a_text() {
        assert_eq!(marks("<|a|>x<｜b▁c｜>\n<|d"), ["<|a|>", "<｜b▁c｜>"]);
    }
}
