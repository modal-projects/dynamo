// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! HTTP request plane client.
//!
//! Dispatches the two-part request envelope as the body of an HTTP POST to a
//! static fleet URL, pinning the exact worker container with the
//! `modal-flash-upstream` header (the instance address's `host:port` half).
//!
//! Response streaming: the worker frames its response stream onto the HTTP
//! response body with the same `TwoPartCodec` framing the TCP transport uses
//! after the call-home handshake. This client bridges the response body onto
//! a loopback connection to the local `TcpStreamServer` (performing the
//! handshake on the worker's behalf), so all response-plane machinery
//! (prologue, tombstones, stream decoding) is shared with the TCP transport.

use super::unified_client::{Headers, RequestPlaneClient};
use crate::error::{DynamoError, ErrorType};
use crate::pipeline::network::RequestControlMessage;
use crate::pipeline::network::StreamType;
use crate::pipeline::network::codec::{TwoPartCodec, TwoPartMessage, TwoPartMessageType};
use crate::pipeline::network::tcp::{CallHomeHandshake, TcpStreamConnectionInfo};
use anyhow::{Context as _, Result};
use async_trait::async_trait;
use bytes::Bytes;
use futures::StreamExt;
use tokio::io::AsyncWriteExt;

const FLEET_URL_ENV: &str = "DYN_MODAL_FLEET_URL";
const UPSTREAM_HEADER: &str = "modal-flash-upstream";
const RPC_PATH_PREFIX: &str = "/dynamo_rpc";

pub struct HttpRequestClient {
    http: reqwest::Client,
    fleet_url: String,
}

impl HttpRequestClient {
    pub fn from_env() -> Result<Self> {
        let fleet_url = std::env::var(FLEET_URL_ENV)
            .ok()
            .filter(|url| !url.is_empty())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "HTTP request plane requires {FLEET_URL_ENV} to point at the worker fleet's web URL"
                )
            })?;
        Ok(Self {
            http: reqwest::Client::builder()
                .connect_timeout(std::time::Duration::from_secs(10))
                .build()?,
            fleet_url: fleet_url.trim_end_matches('/').to_string(),
        })
    }

    fn response_connection_info(payload: &Bytes) -> Result<TcpStreamConnectionInfo> {
        let msg = TwoPartCodec::default()
            .decode_message(payload.clone())?
            .into_message_type();
        let header = match msg {
            TwoPartMessageType::HeaderAndData(header, _) => header,
            TwoPartMessageType::HeaderOnly(_) => {
                anyhow::bail!("HTTP request plane does not support bidirectional request streams")
            }
            _ => anyhow::bail!("unexpected message type in request envelope"),
        };
        let control: RequestControlMessage = serde_json::from_slice(&header)
            .context("failed to deserialize request control message")?;
        if control.request_stream_connection_info.is_some() {
            anyhow::bail!("HTTP request plane does not support bidirectional request streams");
        }
        TcpStreamConnectionInfo::try_from(control.connection_info)
    }

    /// Dial the local response-stream server, perform the call-home handshake
    /// the worker would have performed, and pump the HTTP response body into
    /// the socket. If the server closes the socket (e.g. the caller cancelled
    /// the request), the HTTP response is dropped, which fails the worker's
    /// body writes and stops generation there.
    async fn bridge_response_body(resp: reqwest::Response, info: TcpStreamConnectionInfo) {
        let result = async {
            let stream = tokio::net::TcpStream::connect(&info.address).await?;
            let (mut read_half, mut write_half) = tokio::io::split(stream);

            let handshake = CallHomeHandshake {
                subject: info.subject.clone(),
                stream_type: StreamType::Response,
            };
            let handshake_frame = TwoPartCodec::default()
                .encode_message(TwoPartMessage::from_header(
                    serde_json::to_vec(&handshake)?.into(),
                ))
                .map_err(|e| anyhow::anyhow!("failed to encode call-home handshake: {e}"))?;
            write_half.write_all(&handshake_frame).await?;

            let mut body = resp.bytes_stream();
            let mut discard = [0u8; 4096];
            loop {
                tokio::select! {
                    chunk = body.next() => {
                        match chunk {
                            Some(Ok(bytes)) => write_half.write_all(&bytes).await?,
                            Some(Err(e)) => {
                                tracing::warn!(error = %e, "HTTP response body stream failed");
                                break;
                            }
                            None => break,
                        }
                    }
                    read = tokio::io::AsyncReadExt::read(&mut read_half, &mut discard) => {
                        match read {
                            Ok(0) | Err(_) => break,
                            Ok(_) => {}
                        }
                    }
                }
            }
            Ok::<(), anyhow::Error>(())
        }
        .await;
        if let Err(e) = result {
            tracing::debug!(
                subject = %info.subject,
                error = %e,
                "response body bridge ended"
            );
        }
    }
}

#[async_trait]
impl RequestPlaneClient for HttpRequestClient {
    async fn send_request(
        &self,
        address: String,
        payload: Bytes,
        headers: Headers,
    ) -> Result<Bytes> {
        let (upstream, endpoint_path) = address
            .split_once('/')
            .map(|(upstream, path)| (upstream, Some(path)))
            .unwrap_or((address.as_str(), None));

        let response_info = Self::response_connection_info(&payload)?;

        let url = match endpoint_path {
            Some(path) => format!("{}{RPC_PATH_PREFIX}/{path}", self.fleet_url),
            None => format!("{}{RPC_PATH_PREFIX}/", self.fleet_url),
        };

        let mut request = self
            .http
            .post(&url)
            .header(UPSTREAM_HEADER, upstream)
            .header(reqwest::header::CONTENT_TYPE, "application/octet-stream")
            .body(payload);
        for (key, value) in &headers {
            request = request.header(key, value);
        }

        let resp = request.send().await.map_err(|e| {
            anyhow::anyhow!(
                DynamoError::builder()
                    .error_type(ErrorType::CannotConnect)
                    .message(format!("HTTP request to worker fleet failed: {e}"))
                    .build()
            )
        })?;

        // Rejections (unknown endpoint, overload) arrive as a non-2xx status
        // with the rejection marker as the whole body; surface it as the
        // request-plane ACK so the router's rejection detection applies.
        if !resp.status().is_success() {
            return Ok(resp.bytes().await?);
        }

        tokio::spawn(Self::bridge_response_body(resp, response_info));
        Ok(Bytes::new())
    }

    fn transport_name(&self) -> &'static str {
        "http"
    }

    fn is_healthy(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::AsyncEngineContextProvider;
    use crate::pipeline::Context;
    use crate::pipeline::PipelineError;
    use crate::pipeline::network::ingress::http_server::HttpRpcServer;
    use crate::pipeline::network::ingress::unified_server::RequestPlaneServer;
    use crate::pipeline::network::tcp::server::{ServerOptions, TcpStreamServer};
    use crate::pipeline::network::{PushWorkHandler, StreamSender};
    use crate::pipeline::network::{
        RequestType, ResponseService, ResponseType, StreamOptions, TwoPartMessageType,
    };
    use crate::{SystemHealth, logging};
    use parking_lot::Mutex;
    use std::collections::HashMap;
    use std::sync::Arc;

    struct EchoHandler;

    #[async_trait]
    impl PushWorkHandler for EchoHandler {
        async fn handle_payload(
            &self,
            _payload: Bytes,
            _request_id: Option<String>,
        ) -> Result<(), PipelineError> {
            unimplemented!("HTTP request plane only uses handle_payload_with_publisher")
        }

        async fn handle_payload_with_publisher(
            &self,
            _payload: Bytes,
            _request_id: Option<String>,
            mut publisher: StreamSender,
        ) -> Result<(), PipelineError> {
            publisher.send_prologue(None).await.unwrap();
            publisher
                .send(Bytes::from_static(b"hello-response"))
                .await
                .unwrap();
            Ok(())
        }

        fn add_metrics(
            &self,
            _endpoint: &crate::component::Endpoint,
            _metrics_labels: Option<&[(&str, &str)]>,
        ) -> Result<()> {
            Ok(())
        }
    }

    #[tokio::test]
    async fn test_http_request_plane_round_trip() {
        logging::init();

        let stream_server = TcpStreamServer::new(ServerOptions {
            port: 0,
            interface: Some("127.0.0.1".to_string()),
        })
        .await
        .unwrap();

        let engine_context = Context::new(());
        let pending = stream_server
            .register(
                StreamOptions::builder()
                    .context(engine_context.context())
                    .enable_request_stream(false)
                    .enable_response_stream(true)
                    .build()
                    .unwrap(),
            )
            .await;
        let recv_registered = pending.recv_stream.unwrap();
        let connection_info = recv_registered.connection_info.clone();

        let rpc_server = Arc::new(HttpRpcServer::new(
            "127.0.0.1:0".parse().unwrap(),
            tokio_util::sync::CancellationToken::new(),
        ));
        let rpc_addr = rpc_server.clone().bind_and_start().await.unwrap();
        rpc_server
            .register_endpoint(
                "generate".to_string(),
                Arc::new(EchoHandler),
                0xabc,
                "dynamo".to_string(),
                "backend".to_string(),
                Arc::new(Mutex::new(SystemHealth::new(
                    crate::HealthStatus::Ready,
                    Vec::new(),
                    false,
                    "/health".to_string(),
                    "/live".to_string(),
                ))),
            )
            .await
            .unwrap();

        let control = RequestControlMessage {
            id: engine_context.id().to_string(),
            request_type: RequestType::SingleIn,
            response_type: ResponseType::ManyOut,
            payload_codec: Default::default(),
            connection_info,
            metadata: Default::default(),
            frontend_send_ts_ns: None,
            request_stream_connection_info: None,
        };
        let envelope = TwoPartCodec::default()
            .encode_message(TwoPartMessage::from_parts(
                serde_json::to_vec(&control).unwrap().into(),
                Bytes::from_static(b"{}"),
            ))
            .unwrap();

        let client = HttpRequestClient {
            http: reqwest::Client::new(),
            fleet_url: format!("http://{rpc_addr}"),
        };
        let ack = client
            .send_request(
                "127.0.0.1:1/abc/generate".to_string(),
                envelope,
                HashMap::new(),
            )
            .await
            .unwrap();
        assert!(ack.is_empty());

        let (_info, provider) = recv_registered.into_parts();
        let mut recv = tokio::time::timeout(std::time::Duration::from_secs(10), provider)
            .await
            .expect("response stream was not established in time")
            .unwrap()
            .unwrap();
        let frame = tokio::time::timeout(std::time::Duration::from_secs(10), recv.rx.recv())
            .await
            .expect("no response frame received")
            .expect("response stream closed before the data frame");
        assert_eq!(&frame[..], b"hello-response");
    }

    #[test]
    fn test_response_connection_info_rejects_bidirectional() {
        let control = RequestControlMessage {
            id: "req-1".to_string(),
            request_type: RequestType::ManyIn,
            response_type: ResponseType::ManyOut,
            payload_codec: Default::default(),
            connection_info: crate::pipeline::network::ConnectionInfo {
                transport: "tcp_server".to_string(),
                info: "{}".to_string(),
            },
            metadata: Default::default(),
            frontend_send_ts_ns: None,
            request_stream_connection_info: Some(crate::pipeline::network::ConnectionInfo {
                transport: "tcp_server".to_string(),
                info: "{}".to_string(),
            }),
        };
        let envelope = TwoPartCodec::default()
            .encode_message(TwoPartMessage::from_header(
                serde_json::to_vec(&control).unwrap().into(),
            ))
            .unwrap();
        let msg = TwoPartCodec::default()
            .decode_message(envelope)
            .unwrap()
            .into_message_type();
        assert!(matches!(msg, TwoPartMessageType::HeaderOnly(_)));
        assert!(
            HttpRequestClient::response_connection_info(&{
                TwoPartCodec::default()
                    .encode_message(TwoPartMessage::from_header(
                        serde_json::to_vec(&control).unwrap().into(),
                    ))
                    .unwrap()
            })
            .is_err()
        );
    }
}
