// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use axum::extract::Query;
use axum::http::{StatusCode, Uri};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use tokio::sync::watch;

use dynamo_mocker::common::protocols::MockEngineArgs;
use dynamo_mocker::scheduler::{MockerMetrics, SchedulerHandle};
use dynamo_runtime::DistributedRuntime;
use dynamo_runtime::system_routes::{SystemRouteCallback, SystemRouteResponse};

pub(crate) const LOADS_ROUTE_PATH: &str = "/v1/loads";

const VALID_INCLUDE_SECTIONS: [&str; 7] =
    ["all", "core", "disagg", "lora", "memory", "queues", "spec"];

#[derive(Debug, Deserialize)]
struct LoadsQuery {
    include: Option<String>,
    dp_rank: Option<i64>,
    format: Option<String>,
}

pub(crate) struct SglangLoadsHandler {
    metrics: Vec<watch::Receiver<MockerMetrics>>,
    block_size: u64,
    max_running_requests: u64,
    is_prefill: bool,
    version: String,
}

impl SglangLoadsHandler {
    fn from_schedulers(schedulers: &[Box<dyn SchedulerHandle>], args: &MockEngineArgs) -> Self {
        let version = match (&args.aic_backend, &args.aic_backend_version) {
            (Some(backend), Some(version)) if backend == "sglang" => version.clone(),
            _ => env!("CARGO_PKG_VERSION").to_string(),
        };
        Self {
            metrics: schedulers
                .iter()
                .map(|scheduler| scheduler.metrics_receiver())
                .collect(),
            block_size: args.block_size as u64,
            max_running_requests: (args.max_num_seqs.unwrap_or(usize::MAX) as u64)
                .min(i64::MAX as u64),
            is_prefill: args.is_prefill(),
            version,
        }
    }

    fn handle(&self, query: Option<&str>) -> SystemRouteResponse {
        let query = match parse_query(query) {
            Ok(query) => query,
            Err(response) => return response,
        };

        if let Some(include) = query.include.as_deref().filter(|s| !s.is_empty()) {
            let sections: Vec<&str> = include.split(',').map(str::trim).collect();
            let invalid: Vec<&&str> = sections
                .iter()
                .filter(|section| !VALID_INCLUDE_SECTIONS.contains(*section))
                .collect();
            if !invalid.is_empty() {
                let invalid = invalid
                    .iter()
                    .map(|section| format!("'{section}'"))
                    .collect::<Vec<_>>()
                    .join(", ");
                let valid = VALID_INCLUDE_SECTIONS
                    .iter()
                    .map(|section| format!("'{section}'"))
                    .collect::<Vec<_>>()
                    .join(", ");
                return SystemRouteResponse::json(
                    StatusCode::BAD_REQUEST,
                    json!({
                        "detail": format!(
                            "Invalid include sections: {{{invalid}}}. Valid options: [{valid}]"
                        )
                    }),
                );
            }
        }

        let dp_ranks: Vec<u32> = match query.dp_rank {
            Some(rank) if rank < 0 || rank >= self.metrics.len() as i64 => Vec::new(),
            Some(rank) => vec![rank as u32],
            None => (0..self.metrics.len() as u32).collect(),
        };
        let loads: Vec<Map<String, Value>> = dp_ranks
            .into_iter()
            .map(|rank| self.load_dict(&self.metrics[rank as usize].borrow()))
            .collect();

        if query.format.as_deref() == Some("prometheus") {
            return SystemRouteResponse::text(
                StatusCode::OK,
                "text/plain; version=0.0.4; charset=utf-8",
                render_prometheus(&loads),
            );
        }

        SystemRouteResponse::json(
            StatusCode::OK,
            json!({
                "timestamp": chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Micros, true),
                "version": self.version,
                "loads": loads,
            }),
        )
    }

    fn load_dict(&self, metrics: &MockerMetrics) -> Map<String, Value> {
        let token_usage = round4(metrics.gpu_cache_usage_perc);
        let cache_hit_rate = if metrics.sglang_cache_total_tokens > 0 {
            round4(
                metrics.sglang_cache_hit_tokens as f64 / metrics.sglang_cache_total_tokens as f64,
            )
        } else {
            0.0
        };
        let utilization = if self.is_prefill {
            -1.0
        } else {
            round4(token_usage / 0.9)
        };
        json!({
            "dp_rank": metrics.dp_rank,
            "num_running_reqs": metrics.running_requests,
            "num_waiting_reqs": metrics.waiting_requests,
            "num_waiting_uncached_tokens": metrics.num_waiting_uncached_tokens,
            "num_used_tokens": metrics.num_used_tokens,
            "num_total_tokens": metrics.num_total_tokens,
            "max_total_num_tokens": metrics.total_blocks * self.block_size,
            "max_running_requests": self.max_running_requests,
            "token_usage": token_usage,
            "gen_throughput": round2(metrics.gen_throughput),
            "cache_hit_rate": cache_hit_rate,
            "utilization": utilization,
        })
        .as_object()
        .expect("load dict must be a JSON object")
        .clone()
    }
}

fn parse_query(query: Option<&str>) -> Result<LoadsQuery, SystemRouteResponse> {
    let uri: Uri = format!("{LOADS_ROUTE_PATH}?{}", query.unwrap_or_default())
        .parse()
        .map_err(|error| {
            SystemRouteResponse::json(
                StatusCode::BAD_REQUEST,
                json!({"detail": format!("Invalid query string: {error}")}),
            )
        })?;
    Query::<LoadsQuery>::try_from_uri(&uri)
        .map(|Query(query)| query)
        .map_err(|error| {
            SystemRouteResponse::json(
                StatusCode::UNPROCESSABLE_ENTITY,
                json!({"detail": error.body_text()}),
            )
        })
}

fn round4(value: f64) -> f64 {
    (value * 1e4).round() / 1e4
}

fn round2(value: f64) -> f64 {
    (value * 1e2).round() / 1e2
}

fn render_prometheus(loads: &[Map<String, Value>]) -> String {
    fn push_sample<'a>(
        metrics: &mut Vec<(String, Vec<(u64, &'a Value)>)>,
        name: String,
        dp_rank: u64,
        value: &'a Value,
    ) {
        match metrics.iter_mut().find(|(metric, _)| *metric == name) {
            Some((_, samples)) => samples.push((dp_rank, value)),
            None => metrics.push((name, vec![(dp_rank, value)])),
        }
    }

    let mut metrics: Vec<(String, Vec<(u64, &Value)>)> = Vec::new();
    for load in loads {
        let Some(dp_rank) = load.get("dp_rank").and_then(Value::as_u64) else {
            continue;
        };
        for (key, value) in load {
            if key != "dp_rank" && value.is_number() {
                push_sample(&mut metrics, format!("sglang_{key}"), dp_rank, value);
            }
        }
    }

    let mut out = String::new();
    for (name, samples) in metrics {
        out.push_str(&format!("# TYPE {name} gauge\n"));
        for (dp_rank, value) in samples {
            out.push_str(&format!("{name}{{dp_rank=\"{dp_rank}\"}} {value}\n"));
        }
    }
    out
}

pub(crate) fn register_sglang_loads_route(
    drt: &DistributedRuntime,
    schedulers: &[Box<dyn SchedulerHandle>],
    args: &MockEngineArgs,
) {
    let handler = Arc::new(SglangLoadsHandler::from_schedulers(schedulers, args));
    let dp_size = handler.metrics.len();
    let callback: SystemRouteCallback = Arc::new(move |query| {
        let handler = handler.clone();
        Box::pin(async move { Ok(handler.handle(query.as_deref())) })
    });
    drt.system_routes().register(LOADS_ROUTE_PATH, callback);
    tracing::info!(
        dp_size,
        "Registered {LOADS_ROUTE_PATH} on the system HTTP server (DYN_SYSTEM_PORT)"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_mocker::common::protocols::WorkerType;

    fn handler(
        snapshots: Vec<MockerMetrics>,
        worker_type: WorkerType,
        max_num_seqs: Option<usize>,
    ) -> SglangLoadsHandler {
        let mut args = MockEngineArgs::builder()
            .engine_type(dynamo_mocker::common::protocols::EngineType::Sglang)
            .num_gpu_blocks(1024)
            .block_size(16)
            .worker_type(worker_type)
            .build()
            .unwrap()
            .normalized()
            .unwrap();
        args.max_num_seqs = max_num_seqs;
        let metrics = snapshots
            .into_iter()
            .map(|snapshot| watch::channel(snapshot).1)
            .collect();
        SglangLoadsHandler {
            metrics,
            block_size: args.block_size as u64,
            max_running_requests: (args.max_num_seqs.unwrap_or(usize::MAX) as u64)
                .min(i64::MAX as u64),
            is_prefill: args.is_prefill(),
            version: "test".to_string(),
        }
    }

    fn snapshot(dp_rank: u32) -> MockerMetrics {
        let mut metrics = MockerMetrics::from_parts(dp_rank, 32, 128, 3, 5, 0, 40, 100);
        metrics.num_waiting_uncached_tokens = 512;
        metrics.num_used_tokens = 32 * 16;
        metrics.num_total_tokens = 32 * 16 + 512;
        metrics.gen_throughput = 123.456;
        metrics
    }

    fn body_json(response: &SystemRouteResponse) -> serde_json::Value {
        serde_json::from_str(&response.body).unwrap()
    }

    #[test]
    fn default_request_returns_all_ranks_in_sglang_shape() {
        let handler = handler(
            vec![snapshot(0), snapshot(1)],
            WorkerType::Aggregated,
            Some(256),
        );
        let response = handler.handle(None);
        assert_eq!(response.status, StatusCode::OK);
        assert_eq!(response.content_type, "application/json");

        let body = body_json(&response);
        assert!(body["timestamp"].is_string());
        assert_eq!(body["version"], "test");
        let loads = body["loads"].as_array().unwrap();
        assert_eq!(loads.len(), 2);
        assert_eq!(
            loads[0],
            json!({
                "dp_rank": 0,
                "num_running_reqs": 3,
                "num_waiting_reqs": 5,
                "num_waiting_uncached_tokens": 512,
                "num_used_tokens": 512,
                "num_total_tokens": 1024,
                "max_total_num_tokens": 128 * 16,
                "max_running_requests": 256,
                "token_usage": 0.25,
                "gen_throughput": 123.46,
                "cache_hit_rate": 0.4,
                "utilization": 0.2778,
            })
        );
    }

    #[test]
    fn include_core_is_accepted_and_all_sections_validate() {
        let handler = handler(vec![snapshot(0)], WorkerType::Aggregated, Some(1));
        for include in [
            "core",
            "all",
            "core,memory,spec,lora,disagg,queues,all",
            "%20memory%20%2C%20queues%20",
        ] {
            let response = handler.handle(Some(&format!("include={include}")));
            assert_eq!(
                response.status,
                StatusCode::OK,
                "include={include} should be accepted"
            );
        }
    }

    #[test]
    fn empty_include_is_treated_as_absent() {
        let handler = handler(vec![snapshot(0)], WorkerType::Aggregated, Some(1));
        let response = handler.handle(Some("include="));
        assert_eq!(response.status, StatusCode::OK);
        assert_eq!(body_json(&response)["loads"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn invalid_include_section_is_rejected() {
        let handler = handler(vec![snapshot(0)], WorkerType::Aggregated, Some(1));
        let response = handler.handle(Some("include=core,bogus"));
        assert_eq!(response.status, StatusCode::BAD_REQUEST);
        let detail = body_json(&response)["detail"].as_str().unwrap().to_string();
        assert!(
            detail.contains("'bogus'"),
            "detail should name the invalid section: {detail}"
        );
        assert!(
            detail.contains("'core'"),
            "detail should list valid options: {detail}"
        );
    }

    #[test]
    fn dp_rank_filter_selects_and_out_of_range_returns_empty() {
        let handler = handler(
            vec![snapshot(0), snapshot(1)],
            WorkerType::Aggregated,
            Some(1),
        );
        let response = handler.handle(Some("dp_rank=1"));
        let body = body_json(&response);
        let loads = body["loads"].as_array().unwrap();
        assert_eq!(loads.len(), 1);
        assert_eq!(loads[0]["dp_rank"], 1);

        for query in ["dp_rank=2", "dp_rank=-1"] {
            let response = handler.handle(Some(query));
            assert_eq!(response.status, StatusCode::OK);
            assert_eq!(body_json(&response)["loads"].as_array().unwrap().len(), 0);
        }
    }

    #[test]
    fn malformed_dp_rank_is_unprocessable() {
        let handler = handler(vec![snapshot(0)], WorkerType::Aggregated, Some(1));
        let response = handler.handle(Some("dp_rank=abc"));
        assert_eq!(response.status, StatusCode::UNPROCESSABLE_ENTITY);
    }

    #[test]
    fn prefill_worker_reports_negative_utilization() {
        let handler = handler(vec![snapshot(0)], WorkerType::Prefill, Some(1));
        let response = handler.handle(None);
        assert_eq!(body_json(&response)["loads"][0]["utilization"], -1.0);
    }

    #[test]
    fn idle_rank_reports_zero_cache_hit_rate() {
        let mut idle = snapshot(0);
        idle.sglang_cache_hit_tokens = 0;
        idle.sglang_cache_total_tokens = 0;
        let handler = handler(vec![idle], WorkerType::Aggregated, Some(1));
        let response = handler.handle(None);
        assert_eq!(body_json(&response)["loads"][0]["cache_hit_rate"], 0.0);
    }

    #[test]
    fn prometheus_format_renders_core_metrics_with_dp_rank_labels() {
        let handler = handler(
            vec![snapshot(0), snapshot(1)],
            WorkerType::Aggregated,
            Some(256),
        );
        let response = handler.handle(Some("format=prometheus"));
        assert_eq!(response.status, StatusCode::OK);
        assert_eq!(
            response.content_type,
            "text/plain; version=0.0.4; charset=utf-8"
        );
        let body = response.body;
        assert!(body.contains("# TYPE sglang_num_running_reqs gauge\n"));
        assert!(body.contains("sglang_num_running_reqs{dp_rank=\"0\"} 3\n"));
        assert!(body.contains("sglang_num_running_reqs{dp_rank=\"1\"} 3\n"));
        assert!(body.contains("sglang_num_total_tokens{dp_rank=\"0\"} 1024\n"));
        assert!(body.contains("sglang_token_usage{dp_rank=\"1\"} 0.25\n"));
        assert!(body.ends_with('\n'));
        assert!(!body.contains("sglang_dp_rank"));
    }

    #[test]
    fn live_snapshot_updates_are_visible_between_polls() {
        let (tx, rx) = watch::channel(snapshot(0));
        let mut handler = handler(vec![], WorkerType::Aggregated, Some(1));
        handler.metrics = vec![rx];

        let mut updated = snapshot(0);
        updated.running_requests = 42;
        tx.send(updated).unwrap();

        let response = handler.handle(Some("include=core"));
        assert_eq!(body_json(&response)["loads"][0]["num_running_reqs"], 42);
    }
}
