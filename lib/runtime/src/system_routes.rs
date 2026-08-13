// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, RwLock};

use axum::http::StatusCode;

pub struct SystemRouteResponse {
    pub status: StatusCode,
    pub content_type: String,
    pub body: String,
}

impl SystemRouteResponse {
    pub fn json(status: StatusCode, body: serde_json::Value) -> Self {
        Self {
            status,
            content_type: "application/json".to_string(),
            body: body.to_string(),
        }
    }

    pub fn text(status: StatusCode, content_type: impl Into<String>, body: String) -> Self {
        Self {
            status,
            content_type: content_type.into(),
            body,
        }
    }
}

pub type SystemRouteCallback = Arc<
    dyn Fn(
            Option<String>,
        ) -> Pin<Box<dyn Future<Output = anyhow::Result<SystemRouteResponse>> + Send>>
        + Send
        + Sync,
>;

#[derive(Clone, Default)]
pub struct SystemRouteRegistry {
    routes: Arc<RwLock<HashMap<String, SystemRouteCallback>>>,
}

impl SystemRouteRegistry {
    pub fn new() -> Self {
        Self {
            routes: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    pub fn register(&self, path: &str, callback: SystemRouteCallback) {
        debug_assert!(
            path.starts_with('/'),
            "system route paths must start with '/', got '{path}'"
        );
        let mut routes = self.routes.write().unwrap();
        if routes.insert(path.to_string(), callback).is_some() {
            tracing::warn!("Overwriting already-registered system route: {path}");
        }
    }

    pub fn get(&self, path: &str) -> Option<SystemRouteCallback> {
        let routes = self.routes.read().unwrap();
        routes.get(path).cloned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ok_callback() -> SystemRouteCallback {
        Arc::new(|query| {
            Box::pin(async move {
                Ok(SystemRouteResponse::json(
                    StatusCode::OK,
                    serde_json::json!({"query": query}),
                ))
            })
        })
    }

    #[tokio::test]
    async fn test_registry_basic() {
        let registry = SystemRouteRegistry::new();
        registry.register("/v1/loads", ok_callback());

        assert!(registry.get("/v1/loads").is_some());
        assert!(registry.get("/v1/other").is_none());
    }

    #[tokio::test]
    async fn test_callback_receives_query() {
        let registry = SystemRouteRegistry::new();
        registry.register("/v1/loads", ok_callback());

        let callback = registry.get("/v1/loads").unwrap();
        let response = callback(Some("include=core".to_string())).await.unwrap();
        assert_eq!(response.status, StatusCode::OK);
        assert_eq!(response.content_type, "application/json");
        assert!(response.body.contains("include=core"));

        let response = callback(None).await.unwrap();
        assert!(response.body.contains("null"));
    }

    #[tokio::test]
    async fn test_clone_shares_routes() {
        let registry = SystemRouteRegistry::new();
        registry.register("/v1/loads", ok_callback());

        let cloned = registry.clone();
        assert!(cloned.get("/v1/loads").is_some());

        cloned.register("/v1/other", ok_callback());
        assert!(registry.get("/v1/other").is_some());
    }
}
