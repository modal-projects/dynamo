// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! HTTP request plane server.
//!
//! Serves `POST /dynamo_rpc/{instance_id:x}/{endpoint_name}`: the body is the
//! same two-part envelope the TCP transport carries, and the response body
//! streams the worker's response frames back with the same `TwoPartCodec`
//! framing (prologue first). This lets every cross-container hop ride
//! ordinary HTTP infrastructure (e.g. Modal's edge routing, which pins the
//! target container via the `modal-flash-upstream` header) instead of
//! requiring direct container-to-container TCP.
//!
//! Admission control mirrors the TCP ingress: requests are rejected with the
//! same "Server overloaded:" marker once `DYN_ENGINE_REQUEST_LIMIT` (or the
//! worker-pool default) in-flight requests are already being handled.

use super::unified_server::RequestPlaneServer;
use super::*;
use crate::SystemHealth;
use crate::pipeline::network::codec::{TwoPartCodec, TwoPartMessage};
use crate::pipeline::network::{DEFAULT_SEND_BUFFER_COUNT, StreamSender};
use anyhow::Result;
use async_trait::async_trait;
use axum::body::Body;
use axum::extract::{Path, Request, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::{Router, routing::post};
use dashmap::DashMap;
use futures::StreamExt;
use parking_lot::Mutex;
use std::net::SocketAddr;
use std::sync::Arc;
use tokio_util::sync::CancellationToken;

const RPC_PORT_ENV: &str = "DYN_HTTP_RPC_PORT";
const RPC_HOST_ENV: &str = "DYN_HTTP_RPC_HOST";
const DEFAULT_RPC_PORT: u16 = 8080;

struct EndpointHandler {
    service_handler: Arc<dyn PushWorkHandler>,
    endpoint_name: String,
}

pub struct HttpRpcServer {
    bind_addr: SocketAddr,
    handlers: DashMap<String, Arc<EndpointHandler>>,
    engine_slots: Arc<tokio::sync::Semaphore>,
    cancel_token: CancellationToken,
    actual_addr: tokio::sync::OnceCell<SocketAddr>,
}

impl HttpRpcServer {
    pub fn from_env(cancel_token: CancellationToken) -> Self {
        let host = std::env::var(RPC_HOST_ENV).unwrap_or_else(|_| "0.0.0.0".to_string());
        let port = std::env::var(RPC_PORT_ENV)
            .ok()
            .and_then(|p| p.parse::<u16>().ok())
            .unwrap_or(DEFAULT_RPC_PORT);
        let bind_addr = format!("{host}:{port}")
            .parse()
            .expect("invalid DYN_HTTP_RPC_HOST/DYN_HTTP_RPC_PORT");
        Self::new(bind_addr, cancel_token)
    }

    pub fn new(bind_addr: SocketAddr, cancel_token: CancellationToken) -> Self {
        let pool_size = std::env::var("DYN_ENGINE_REQUEST_LIMIT")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(10_000)
            .max(1);
        Self {
            bind_addr,
            handlers: DashMap::new(),
            engine_slots: Arc::new(tokio::sync::Semaphore::new(pool_size)),
            cancel_token,
            actual_addr: tokio::sync::OnceCell::new(),
        }
    }

    pub async fn bind_and_start(self: Arc<Self>) -> Result<SocketAddr> {
        let app = Router::new()
            .route("/dynamo_rpc/{*endpoint_path}", post(Self::handle_rpc))
            .route(
                "/health",
                axum::routing::get(|| async { (StatusCode::OK, "ok") }),
            )
            .with_state(self.clone());

        let listener = tokio::net::TcpListener::bind(self.bind_addr).await?;
        let actual_addr = listener.local_addr()?;
        self.actual_addr
            .set(actual_addr)
            .map_err(|_| anyhow::anyhow!("HTTP RPC server address already set"))?;
        tracing::info!(%actual_addr, "HTTP request plane server started");

        let cancel_token = self.cancel_token.clone();
        tokio::spawn(async move {
            if let Err(e) = axum::serve(listener, app)
                .with_graceful_shutdown(cancel_token.cancelled_owned())
                .await
            {
                tracing::error!(error = %e, "HTTP request plane server exited");
            }
        });
        Ok(actual_addr)
    }

    async fn handle_rpc(
        State(server): State<Arc<Self>>,
        Path(endpoint_path): Path<String>,
        request: Request,
    ) -> Response {
        let Some(handler) = server.handlers.get(&endpoint_path).map(|h| h.clone()) else {
            return (
                StatusCode::NOT_FOUND,
                format!("Server unavailable: unknown endpoint: {endpoint_path}"),
            )
                .into_response();
        };

        let Ok(slot) = server.engine_slots.clone().try_acquire_owned() else {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                "Server overloaded: worker at capacity".to_string(),
            )
                .into_response();
        };

        let request_id = request
            .headers()
            .get("request-id")
            .and_then(|v| v.to_str().ok())
            .map(str::to_string);
        let body = match axum::body::to_bytes(request.into_body(), usize::MAX).await {
            Ok(body) => body,
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    format!("failed to read request body: {e}"),
                )
                    .into_response();
            }
        };

        let (tx, rx) = tokio::sync::mpsc::channel::<TwoPartMessage>(DEFAULT_SEND_BUFFER_COUNT);
        let publisher = StreamSender::channel_backed(tx);
        tokio::spawn(async move {
            let _slot = slot;
            if let Err(e) = handler
                .service_handler
                .handle_payload_with_publisher(body, request_id, publisher)
                .await
            {
                tracing::warn!(
                    endpoint = %handler.endpoint_name,
                    error = %e,
                    "HTTP request plane handler failed"
                );
            }
        });

        let frame_stream = tokio_stream::wrappers::ReceiverStream::new(rx).map(|msg| {
            TwoPartCodec::default()
                .encode_message(msg)
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
        });
        Response::builder()
            .status(StatusCode::OK)
            .header(axum::http::header::CONTENT_TYPE, "application/octet-stream")
            .body(Body::from_stream(frame_stream))
            .expect("response builder failed")
    }
}

#[async_trait]
impl RequestPlaneServer for HttpRpcServer {
    async fn register_endpoint(
        &self,
        endpoint_name: String,
        service_handler: Arc<dyn PushWorkHandler>,
        instance_id: u64,
        namespace: String,
        component_name: String,
        system_health: Arc<Mutex<SystemHealth>>,
    ) -> Result<()> {
        let endpoint_path = format!("{instance_id:x}/{endpoint_name}");
        self.handlers.insert(
            endpoint_path.clone(),
            Arc::new(EndpointHandler {
                service_handler,
                endpoint_name: endpoint_name.clone(),
            }),
        );
        system_health.lock().set_endpoint_registered(&endpoint_name);
        tracing::info!(
            endpoint_path = %endpoint_path,
            "Registered endpoint '{namespace}.{component_name}.{endpoint_name}' with HTTP request plane server on {}",
            self.address(),
        );
        Ok(())
    }

    async fn unregister_endpoint(&self, endpoint_name: &str) -> Result<()> {
        let suffix = format!("/{endpoint_name}");
        self.handlers.retain(|path, _| !path.ends_with(&suffix));
        Ok(())
    }

    fn address(&self) -> String {
        let addr = self.actual_addr.get().copied().unwrap_or(self.bind_addr);
        format!("http://{addr}")
    }

    fn transport_name(&self) -> &'static str {
        "http"
    }

    fn is_healthy(&self) -> bool {
        self.actual_addr.get().is_some()
    }
}
