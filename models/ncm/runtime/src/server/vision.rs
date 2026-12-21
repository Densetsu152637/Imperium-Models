use std::sync::Arc;

use axum::extract::{DefaultBodyLimit, State, rejection::JsonRejection};
use axum::http::StatusCode;
use axum::routing::post;
use axum::{Json, Router};
use serde::Deserialize;

use super::AppState;
use crate::api::ApiError;
use crate::vision::{Observation, observe};

const MAX_LABEL_BODY_BYTES: usize = 24 * 1024 * 1024;

pub(super) fn routes() -> Router<Arc<AppState>> {
    Router::new()
        .route("/v1/images/labels", post(labels))
        .layer(DefaultBodyLimit::max(MAX_LABEL_BODY_BYTES))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LabelRequest {
    image_url: String,
}

async fn labels(
    State(state): State<Arc<AppState>>,
    body: Result<Json<LabelRequest>, JsonRejection>,
) -> Result<Json<Observation>, ApiError> {
    let Json(request) = body.map_err(|error| {
        let status = error.status();
        let message = if status == StatusCode::PAYLOAD_TOO_LARGE {
            "the image label request exceeds 24 MiB"
        } else {
            "expected a JSON object with an image_url string"
        };
        ApiError::new(status, "invalid_request_error", message)
    })?;
    observe(&state.vision, request.image_url).await.map(Json).map_err(ApiError::invalid)
}
