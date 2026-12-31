//! What Prometheus reads, as text.
use std::collections::BTreeMap;
use std::fmt::Write;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde_json::{Map, Value};

use crate::engine::Event;
use crate::service::lock;

const BUCKETS: [f64; 11] = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0];

#[derive(Default)]
struct Histogram {
    /// One more than there are limits, for what is above all of them.
    counts: [u64; BUCKETS.len() + 1],
    sum: f64,
}

#[derive(Default)]
pub struct Metrics {
    /// By what was measured, and through which interface.
    spans: BTreeMap<(&'static str, &'static str), Histogram>,
    /// By interface, and why an answer ended.
    finished: BTreeMap<(&'static str, &'static str), u64>,
}

impl Metrics {
    fn observe(&mut self, name: &'static str, api: &'static str, seconds: f64) {
        let h = self.spans.entry((name, api)).or_default();
        h.counts[BUCKETS.partition_point(|&b| b < seconds)] += 1;
        h.sum += seconds;
    }

    pub fn render(&self, engine: &Map<String, Value>) -> String {
        let mut out = String::new();
        self.write(engine, &mut out).expect("a string has room");
        out
    }

    fn write(&self, engine: &Map<String, Value>, out: &mut String) -> std::fmt::Result {
        for (k, v) in engine.iter().collect::<BTreeMap<_, _>>() {
            let gauge = k == "sessions" || k.starts_with("kv_");
            let (kind, end) = if gauge { ("gauge", "") } else { ("counter", "_total") };
            writeln!(out, "# TYPE duplex_{k}{end} {kind}\nduplex_{k}{end} {v}")?;
        }
        let mut last = "";
        for ((name, api), h) in &self.spans {
            if *name != last {
                writeln!(out, "# TYPE duplex_{name}_seconds histogram")?;
                last = name;
            }
            let mut running = 0;
            let limits = BUCKETS.iter().map(f64::to_string).chain(["+Inf".into()]);
            for (limit, n) in limits.zip(h.counts) {
                running += n;
                writeln!(out, "duplex_{name}_seconds_bucket{{api=\"{api}\",le=\"{limit}\"}} {running}")?;
            }
            writeln!(out, "duplex_{name}_seconds_sum{{api=\"{api}\"}} {}", h.sum)?;
            writeln!(out, "duplex_{name}_seconds_count{{api=\"{api}\"}} {running}")?;
        }
        writeln!(out, "# TYPE duplex_responses_total counter")?;
        for ((api, reason), n) in &self.finished {
            writeln!(out, "duplex_responses_total{{api=\"{api}\",reason=\"{reason}\"}} {n}")?;
        }
        Ok(())
    }
}

/// Follows one stream of answers.
pub struct Timer {
    metrics: Arc<Mutex<Metrics>>,
    api: &'static str,
    waiting: Option<Instant>,
    last: Option<Instant>,
}

impl Timer {
    pub fn new(metrics: Arc<Mutex<Metrics>>, api: &'static str) -> Self {
        Self { metrics, api, waiting: None, last: None }
    }

    /// The user begins to wait.
    pub fn start(&mut self) {
        self.waiting = Some(Instant::now());
    }

    pub fn hear(&mut self, e: &Event) {
        let now = Instant::now();
        let mut metrics = lock(&self.metrics);
        if e.token.is_some() {
            if let Some(since) = self.waiting.take() {
                metrics.observe("time_to_first_token", self.api, (now - since).as_secs_f64());
            } else if let Some(last) = self.last {
                metrics.observe("inter_token_latency", self.api, (now - last).as_secs_f64());
            }
            self.last = Some(now);
        }
        if let Some(finish) = e.finish {
            let reason = finish.name().split(':').next().unwrap_or_default();
            *metrics.finished.entry((self.api, reason)).or_default() += 1;
            self.last = None;
        }
    }
}
