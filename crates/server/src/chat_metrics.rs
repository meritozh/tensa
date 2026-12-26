//! Prometheus samples are composed before formatting. Only counters and
//! disjoint resource counts have a meaningful family sum.

use std::{collections::BTreeMap, fmt::Write};

use crate::chat_catalog::{ChatCatalog, ChatEntry};

pub(crate) enum Sample {
    Counter(u64),
    Micros(u64),
    Gauge(u64),
    Observation(String),
    #[cfg(feature = "qwen4")]
    ProcessCounter(u64),
}

impl Sample {
    fn kind(&self) -> &'static str {
        match self {
            Self::Observation(_) | Self::Gauge(_) => "gauge",
            _ => "counter",
        }
    }

    fn value(&self) -> String {
        match self {
            Self::Observation(value) => value.clone(),
            Self::Micros(n) => seconds(u128::from(*n)),
            Self::Gauge(n) | Self::Counter(n) => n.to_string(),
            #[cfg(feature = "qwen4")]
            Self::ProcessCounter(n) => n.to_string(),
        }
    }
}

fn seconds(us: u128) -> String {
    format!("{}.{:06}", us / 1_000_000, us % 1_000_000)
}

pub(crate) type Samples = Vec<(&'static str, Sample)>;

pub(crate) fn single(family: &str, samples: Samples) -> String {
    let mut out = String::new();
    for (key, sample) in samples {
        let _ = writeln!(out, "# TYPE {family}_{key} {}", sample.kind());
        let _ = writeln!(out, "{family}_{key} {}", sample.value());
    }
    out
}

fn escape(value: &str) -> String {
    value
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}

pub(crate) fn multiple(catalog: &ChatCatalog) -> String {
    render(catalog.entries.iter().filter_map(|(id, entry)| {
        let (family, samples) = match entry {
            #[cfg(feature = "qwen4")]
            ChatEntry::Qwen4(qwen) => ("qwen4", qwen.metrics.samples()),
            #[cfg(feature = "gemma4")]
            ChatEntry::Gemma4(gemma) => ("gemma4", gemma.metrics.samples()),
            #[cfg(feature = "train")]
            ChatEntry::CausalLm(_) => return None,
        };
        Some((id.as_str(), family, samples))
    }))
}

fn render<'a>(checkpoints: impl Iterator<Item = (&'a str, &'static str, Samples)>) -> String {
    let mut groups = BTreeMap::<_, Vec<_>>::new();
    for (id, family, samples) in checkpoints {
        let labels = format!("model=\"{}\",family=\"{}\"", escape(id), escape(family));
        for (key, sample) in samples {
            groups
                .entry((family, key))
                .or_default()
                .push((labels.clone(), sample));
        }
    }
    let mut out = String::new();
    for ((family, key), samples) in groups {
        let Some((_, first)) = samples.first() else {
            continue;
        };
        let kind = first.kind();
        let _ = writeln!(out, "# TYPE {family}_{key} {kind}");
        #[cfg(feature = "qwen4")]
        if let Sample::ProcessCounter(value) = first {
            // The NVMe counter is process-wide, even with several engines.
            let _ = writeln!(out, "{family}_{key} {value}");
            continue;
        }
        let mut sum = None;
        for (labels, sample) in &samples {
            let _ = writeln!(out, "{family}_{key}{{{labels}}} {}", sample.value());
            if let Sample::Counter(n) | Sample::Micros(n) | Sample::Gauge(n) = sample {
                *sum.get_or_insert(0_u128) += u128::from(*n);
            }
        }
        // Separate names keep a sum() over checkpoint series from double counting.
        if let Some(sum) = sum {
            let total = if matches!(first, Sample::Micros(_)) {
                seconds(sum)
            } else {
                sum.to_string()
            };
            let _ = writeln!(out, "# TYPE tensa_{family}_{key} {kind}");
            let _ = writeln!(out, "tensa_{family}_{key} {total}");
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{Sample, render};

    #[test]
    fn sums_only_additive_samples_and_escapes_label_values() {
        let samples = [("a", 1), ("b", 2)].into_iter().map(|(id, value)| {
            (
                id,
                "fixture",
                vec![
                    ("requests_total", Sample::Counter(value)),
                    ("in_flight_requests", Sample::Gauge(value)),
                    ("decode_seconds_total", Sample::Micros(value)),
                    ("active_gpu_bytes", Sample::Observation(value.to_string())),
                ],
            )
        });
        let text = render(samples);
        assert!(text.contains("tensa_fixture_requests_total 3\n"));
        assert!(text.contains("tensa_fixture_in_flight_requests 3\n"));
        assert!(text.contains("tensa_fixture_decode_seconds_total 0.000003\n"));
        assert!(!text.contains("tensa_fixture_active_gpu_bytes"));
        assert_eq!(text.matches("fixture_active_gpu_bytes{").count(), 2);
        assert_eq!(super::escape("a\nb"), "a\\nb");
    }
}
