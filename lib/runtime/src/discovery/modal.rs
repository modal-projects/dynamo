// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Modal container-registry discovery backend.
//!
//! Modal containers cannot be dialed directly and do not know their own
//! public `host:port`, so self-registration (etcd/file KV style) cannot
//! produce routable addresses. Instead a small registry service running on
//! Modal owns two data sources:
//!
//! - the app's container list from the Modal API (`task_id` -> `host:port`),
//! - endpoint and model registrations pushed by workers over HTTP
//!   (`POST /register_endpoint`, `POST /register_model`).
//!
//! This backend pushes this worker's registrations to that service and polls
//! it for the joined, pruned instance set (`GET /endpoints`, `GET /models`).
//! Event channels are not stored: the NATS event plane derives subjects
//! deterministically from namespace/component/topic.

use super::{
    Discovery, DiscoveryEvent, DiscoveryInstance, DiscoveryInstanceId, DiscoveryQuery,
    DiscoverySpec, DiscoveryStream,
};
use crate::component::{Instance, TransportType};
use anyhow::{Context, Result};
use async_trait::async_trait;
use std::collections::HashMap;
use std::time::Duration;
use tokio_util::sync::CancellationToken;

const REGISTRY_URL_ENV: &str = "DYN_MODAL_REGISTRY_URL";
const TASK_ID_ENV: &str = "MODAL_TASK_ID";
const POLL_INTERVAL: Duration = Duration::from_secs(2);
const INSTANCE_ID_MASK: u64 = 0x001F_FFFF_FFFF_FFFF;

pub fn modal_instance_id(task_id: &str) -> u64 {
    let hash = blake3::hash(task_id.as_bytes());
    u64::from_le_bytes(hash.as_bytes()[..8].try_into().unwrap()) & INSTANCE_ID_MASK
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct EndpointRegistration {
    namespace: String,
    component: String,
    endpoint: String,
    instance_id: u64,
    host: String,
    port: u16,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct ModelRegistration {
    namespace: String,
    component: String,
    endpoint: String,
    instance_id: u64,
    card_json: serde_json::Value,
    model_suffix: Option<String>,
}

#[derive(serde::Serialize)]
struct RegisterEndpointBody<'a> {
    task_id: &'a str,
    instance_id: u64,
    namespace: &'a str,
    component: &'a str,
    endpoint: &'a str,
}

#[derive(serde::Serialize)]
struct RegisterModelBody<'a> {
    task_id: &'a str,
    instance_id: u64,
    namespace: &'a str,
    component: &'a str,
    endpoint: &'a str,
    card_json: &'a serde_json::Value,
    model_suffix: Option<&'a str>,
}

#[derive(serde::Serialize)]
struct UnregisterBody<'a> {
    instance_id: u64,
    namespace: &'a str,
    component: &'a str,
    endpoint: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    model_suffix: Option<&'a str>,
}

#[derive(Clone)]
pub struct ModalDiscovery {
    registry_url: String,
    http: reqwest::Client,
    instance_id: u64,
    task_id: Option<String>,
    cancel_token: CancellationToken,
    /// This process's own registrations, unioned into list results. The
    /// registry prunes registrations whose container is not yet in Modal's
    /// container list, but discovery semantics (etcd et al.) guarantee a
    /// process always sees its own writes — and startup ordering depends on
    /// it (the mocker engine waits for its own endpoint registration before
    /// starting, which is in turn what makes the container routable).
    self_registered: std::sync::Arc<tokio::sync::RwLock<HashMap<DiscoveryInstanceId, DiscoveryInstance>>>,
}

impl ModalDiscovery {
    pub fn from_env(cancel_token: CancellationToken) -> Result<Self> {
        let registry_url = std::env::var(REGISTRY_URL_ENV)
            .ok()
            .filter(|url| !url.is_empty())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Modal discovery backend requires {REGISTRY_URL_ENV} to point at the registry service"
                )
            })?;
        Ok(Self::new(registry_url, cancel_token))
    }

    pub fn new(registry_url: String, cancel_token: CancellationToken) -> Self {
        let task_id = std::env::var(TASK_ID_ENV).ok().filter(|id| !id.is_empty());
        let instance_id = match &task_id {
            Some(task_id) => modal_instance_id(task_id),
            None => {
                let id = rand::random::<u64>() & INSTANCE_ID_MASK;
                tracing::warn!(
                    instance_id = id,
                    "{TASK_ID_ENV} not set; using a random discovery instance id. \
                     This process cannot be routed to as a worker."
                );
                id
            }
        };
        Self {
            registry_url: registry_url.trim_end_matches('/').to_string(),
            http: reqwest::Client::builder()
                .connect_timeout(Duration::from_secs(10))
                // Overall request deadline: a wedged registry that accepts
                // but never answers must fail the poll so the watch loop
                // retries, not hang it forever.
                .timeout(Duration::from_secs(15))
                .build()
                .expect("failed to build reqwest client"),
            instance_id,
            task_id,
            cancel_token,
            self_registered: std::sync::Arc::new(tokio::sync::RwLock::new(HashMap::new())),
        }
    }

    async fn post<T: serde::Serialize + ?Sized>(&self, path: &str, body: &T) -> Result<()> {
        let url = format!("{}{}", self.registry_url, path);
        let mut attempt = 0u32;
        loop {
            attempt += 1;
            match self.http.post(&url).json(body).send().await {
                Ok(resp) if resp.status().is_success() => return Ok(()),
                result => {
                    if attempt >= 5 {
                        match result {
                            Ok(resp) => {
                                let status = resp.status();
                                let body = resp.text().await.unwrap_or_default();
                                anyhow::bail!("registry POST {path} failed with {status}: {body}");
                            }
                            Err(err) => {
                                return Err(err).context(format!("registry POST {path} failed"));
                            }
                        }
                    }
                    tokio::time::sleep(Duration::from_millis(200 * u64::from(attempt))).await;
                }
            }
        }
    }

    async fn get<T: serde::de::DeserializeOwned>(&self, path: &str) -> Result<T> {
        let url = format!("{}{}", self.registry_url, path);
        let resp = self
            .http
            .get(&url)
            .send()
            .await
            .with_context(|| format!("registry GET {path} failed"))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            anyhow::bail!("registry GET {path} failed with {status}: {body}");
        }
        resp.json::<T>()
            .await
            .with_context(|| format!("registry GET {path} returned invalid JSON"))
    }

    fn endpoint_instance(reg: &EndpointRegistration) -> DiscoveryInstance {
        DiscoveryInstance::Endpoint(Instance {
            namespace: reg.namespace.clone(),
            component: reg.component.clone(),
            endpoint: reg.endpoint.clone(),
            instance_id: reg.instance_id,
            transport: TransportType::Tcp(format!(
                "{}:{}/{:x}/{}",
                reg.host, reg.port, reg.instance_id, reg.endpoint
            )),
            device_type: None,
        })
    }

    fn model_instance(reg: &ModelRegistration) -> DiscoveryInstance {
        DiscoveryInstance::Model {
            namespace: reg.namespace.clone(),
            component: reg.component.clone(),
            endpoint: reg.endpoint.clone(),
            instance_id: reg.instance_id,
            card_json: reg.card_json.clone(),
            model_suffix: reg.model_suffix.clone(),
        }
    }

    async fn list_instances(&self, query: &DiscoveryQuery) -> Result<Vec<DiscoveryInstance>> {
        let mut instances = match query {
            DiscoveryQuery::AllEndpoints
            | DiscoveryQuery::NamespacedEndpoints { .. }
            | DiscoveryQuery::ComponentEndpoints { .. }
            | DiscoveryQuery::Endpoint { .. } => {
                let registrations: Vec<EndpointRegistration> = self.get("/endpoints").await?;
                registrations
                    .iter()
                    .map(Self::endpoint_instance)
                    .collect::<Vec<_>>()
            }
            DiscoveryQuery::AllModels
            | DiscoveryQuery::NamespacedModels { .. }
            | DiscoveryQuery::ComponentModels { .. }
            | DiscoveryQuery::EndpointModels { .. } => {
                let registrations: Vec<ModelRegistration> = self.get("/models").await?;
                registrations
                    .iter()
                    .map(Self::model_instance)
                    .collect::<Vec<_>>()
            }
            DiscoveryQuery::EventChannels(_) => Vec::new(),
        };
        // Union in this process's own registrations (registry versions win:
        // they carry the routable host:port from the container list).
        let self_registered = self.self_registered.read().await;
        for (id, instance) in self_registered.iter() {
            if !instances.iter().any(|existing| existing.id() == *id) {
                instances.push(instance.clone());
            }
        }
        drop(self_registered);
        Ok(instances
            .into_iter()
            .filter(|instance| matches_query(instance, query))
            .collect())
    }

    /// Push a registration to the registry service.
    async fn push_registration(&self, spec: &DiscoverySpec) -> Result<()> {
        let task_id = self.task_id.as_deref().ok_or_else(|| {
            anyhow::anyhow!("{TASK_ID_ENV} not set; cannot register with the Modal registry")
        });
        match spec {
            DiscoverySpec::Endpoint {
                namespace,
                component,
                endpoint,
                ..
            } => {
                self.post(
                    "/register_endpoint",
                    &RegisterEndpointBody {
                        task_id: task_id?,
                        instance_id: self.instance_id,
                        namespace,
                        component,
                        endpoint,
                    },
                )
                .await?;
            }
            DiscoverySpec::Model {
                namespace,
                component,
                endpoint,
                card_json,
                model_suffix,
            } => {
                self.post(
                    "/register_model",
                    &RegisterModelBody {
                        task_id: task_id?,
                        instance_id: self.instance_id,
                        namespace,
                        component,
                        endpoint,
                        card_json,
                        model_suffix: model_suffix.as_deref(),
                    },
                )
                .await?;
            }
            DiscoverySpec::EventChannel { .. } => {}
        }
        Ok(())
    }
}

fn matches_query(instance: &DiscoveryInstance, query: &DiscoveryQuery) -> bool {
    match (instance, query) {
        (DiscoveryInstance::Endpoint(_), DiscoveryQuery::AllEndpoints) => true,
        (DiscoveryInstance::Endpoint(inst), DiscoveryQuery::NamespacedEndpoints { namespace }) => {
            &inst.namespace == namespace
        }
        (
            DiscoveryInstance::Endpoint(inst),
            DiscoveryQuery::ComponentEndpoints {
                namespace,
                component,
            },
        ) => &inst.namespace == namespace && &inst.component == component,
        (
            DiscoveryInstance::Endpoint(inst),
            DiscoveryQuery::Endpoint {
                namespace,
                component,
                endpoint,
            },
        ) => {
            &inst.namespace == namespace
                && &inst.component == component
                && &inst.endpoint == endpoint
        }
        (DiscoveryInstance::Model { .. }, DiscoveryQuery::AllModels) => true,
        (
            DiscoveryInstance::Model { namespace, .. },
            DiscoveryQuery::NamespacedModels {
                namespace: query_ns,
            },
        ) => namespace == query_ns,
        (
            DiscoveryInstance::Model {
                namespace,
                component,
                ..
            },
            DiscoveryQuery::ComponentModels {
                namespace: query_ns,
                component: query_comp,
            },
        ) => namespace == query_ns && component == query_comp,
        (
            DiscoveryInstance::Model {
                namespace,
                component,
                endpoint,
                ..
            },
            DiscoveryQuery::EndpointModels {
                namespace: query_ns,
                component: query_comp,
                endpoint: query_ep,
            },
        ) => namespace == query_ns && component == query_comp && endpoint == query_ep,
        _ => false,
    }
}

#[async_trait]
impl Discovery for ModalDiscovery {
    fn instance_id(&self) -> u64 {
        self.instance_id
    }

    async fn register_internal(&self, spec: DiscoverySpec) -> Result<DiscoveryInstance> {
        let instance = spec.clone().into_instance(self.instance_id);
        self.push_registration(&spec).await?;
        self.self_registered
            .write()
            .await
            .insert(instance.id(), instance.clone());
        Ok(instance)
    }

    async fn unregister(&self, instance: DiscoveryInstance) -> Result<()> {
        self.self_registered.write().await.remove(&instance.id());
        match &instance {
            DiscoveryInstance::Endpoint(inst) => {
                self.post(
                    "/unregister_endpoint",
                    &UnregisterBody {
                        instance_id: inst.instance_id,
                        namespace: &inst.namespace,
                        component: &inst.component,
                        endpoint: &inst.endpoint,
                        model_suffix: None,
                    },
                )
                .await?;
            }
            DiscoveryInstance::Model {
                namespace,
                component,
                endpoint,
                instance_id,
                model_suffix,
                ..
            } => {
                self.post(
                    "/unregister_model",
                    &UnregisterBody {
                        instance_id: *instance_id,
                        namespace,
                        component,
                        endpoint,
                        model_suffix: model_suffix.as_deref(),
                    },
                )
                .await?;
            }
            DiscoveryInstance::EventChannel { .. } => {}
        }
        Ok(())
    }

    async fn list(&self, query: DiscoveryQuery) -> Result<Vec<DiscoveryInstance>> {
        self.list_instances(&query).await
    }

    async fn list_and_watch(
        &self,
        query: DiscoveryQuery,
        cancel_token: Option<CancellationToken>,
    ) -> Result<DiscoveryStream> {
        let this = self.clone();
        let cancel_token = cancel_token.unwrap_or_else(|| this.cancel_token.clone());
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<DiscoveryEvent>>(64);
        tokio::spawn(async move {
            let mut known: HashMap<DiscoveryInstanceId, DiscoveryInstance> = HashMap::new();
            loop {
                let instances = match this.list_instances(&query).await {
                    Ok(instances) => instances,
                    Err(err) => {
                        tracing::warn!(error = %err, "modal discovery poll failed");
                        if cancel_token
                            .run_until_cancelled(tokio::time::sleep(POLL_INTERVAL))
                            .await
                            .is_none()
                        {
                            return;
                        }
                        continue;
                    }
                };
                let mut current = HashMap::with_capacity(instances.len());
                for instance in instances {
                    current.insert(instance.id(), instance);
                }
                for (id, instance) in &current {
                    if !known.contains_key(id)
                        && tx
                            .send(Ok(DiscoveryEvent::Added(instance.clone())))
                            .await
                            .is_err()
                    {
                        return;
                    }
                }
                for id in known.keys() {
                    if !current.contains_key(id)
                        && tx
                            .send(Ok(DiscoveryEvent::Removed(id.clone())))
                            .await
                            .is_err()
                    {
                        return;
                    }
                }
                known = current;
                if cancel_token
                    .run_until_cancelled(tokio::time::sleep(POLL_INTERVAL))
                    .await
                    .is_none()
                {
                    return;
                }
            }
        });
        Ok(Box::pin(tokio_stream::wrappers::ReceiverStream::new(rx)))
    }
}
