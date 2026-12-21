use std::sync::Arc;

use axum::extract::{DefaultBodyLimit, FromRequest, Request, State, rejection::JsonRejection};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::OwnedSemaphorePermit;
use tokio::task::{self, JoinError};

use super::{AppState, Prepared, prepare, prepare_for};
use crate::api::{ApiError, parse_chat_request};
use crate::chat;
use crate::engine::Backend;
use crate::vision::chat::{preprocess, validation_view};
use crate::vision::{Observation, observe};

pub(super) const MAX_REQUEST_BYTES: usize = 24 * 1024 * 1024;
pub(super) const MAX_CONCURRENT_REQUESTS: usize = 2;

pub(super) fn routes() -> Router<Arc<AppState>> {
    Router::new()
        .route("/v1/images/labels", post(labels))
        .layer(DefaultBodyLimit::max(MAX_REQUEST_BYTES))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LabelRequest {
    image_url: String,
}

async fn labels(
    State(state): State<Arc<AppState>>,
    request: Request,
) -> Result<Json<Observation>, ApiError> {
    let _permit = admit(&state)?;
    let Json(body) = Json::<LabelRequest>::from_request(request, &state)
        .await
        .map_err(|error| body_error(error, "expected a JSON object with an image_url string"))?;
    observe(&state.vision, body.image_url).await.map(Json).map_err(ApiError::invalid)
}

pub(super) async fn apply_template(
    State(state): State<Arc<AppState>>,
    request: Request,
) -> Result<Json<Value>, Response> {
    let limited = state.vision.enabled();
    let _permit =
        limited.then(|| admit(&state)).transpose().map_err(IntoResponse::into_response)?;
    let Json(mut body) = Json::<Value>::from_request(request, &state).await.map_err(|error| {
        if limited {
            body_error(error, "expected a JSON chat request").into_response()
        } else {
            error.into_response()
        }
    })?;
    state.backend().map_err(IntoResponse::into_response)?;
    if let Some(view) = validation_view(&state.vision, &body).map_err(invalid_response)? {
        let name = image_model(&view).map_err(IntoResponse::into_response)?;
        state.backend_of(name).map_err(IntoResponse::into_response)?;
        parse_chat_request(&view, &state.defaults).map_err(IntoResponse::into_response)?;
        preprocess(&state.vision, &mut body).await.map_err(invalid_response)?;
    }
    let request = parse_chat_request(&body, &state.defaults).map_err(IntoResponse::into_response)?;
    let prompt = chat::render(&request.messages, &request.tools, true);
    Ok(Json(json!({ "prompt": prompt })))
}

pub(super) async fn prepare_chat(
    state: &Arc<AppState>,
    request: Request,
) -> Result<(Arc<dyn Backend>, Prepared), ApiError> {
    let limited = state.vision.enabled();
    let permit = limited.then(|| admit(state)).transpose()?.map(Arc::new);
    let Json(mut body) = Json::<Value>::from_request(request, state).await.map_err(|error| {
        if limited {
            body_error(error, "expected a JSON chat request")
        } else {
            ApiError::invalid(error.body_text())
        }
    })?;
    if let Some(view) = validation_view(&state.vision, &body).map_err(ApiError::invalid)? {
        let validation_state = state.clone();
        let validation_permit = permit.clone();
        task::spawn_blocking(move || {
            let _permit = validation_permit;
            let name = image_model(&view)?;
            let backend = validation_state.backend_of(name)?;
            let (entry, _) = validation_state.resolve(name)?;
            prepare_for(&view, &validation_state.defaults, backend.as_ref(), entry.clone())
                .map(|_| ())
        })
        .await
        .map_err(join_error)??;
        preprocess(&state.vision, &mut body).await.map_err(ApiError::invalid)?;
    }
    // Keep admission until the blocking task drops the body, including on client cancellation.
    let state = state.clone();
    task::spawn_blocking(move || {
        let prepared = prepare(&state, &body);
        drop(body);
        drop(permit);
        prepared
    })
    .await
    .map_err(join_error)?
}

fn admit(state: &AppState) -> Result<OwnedSemaphorePermit, ApiError> {
    state
        .image_requests
        .clone()
        .try_acquire_owned()
        .map_err(|_| ApiError::unavailable("image request capacity is busy"))
}

fn image_model(body: &Value) -> Result<Option<&str>, ApiError> {
    match body.get("model") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(name)) => Ok(Some(name)),
        _ => Err(ApiError::invalid("model must be a string")),
    }
}

fn body_error(error: JsonRejection, message: &'static str) -> ApiError {
    let status = error.status();
    let message = if status == StatusCode::PAYLOAD_TOO_LARGE {
        "the image request exceeds 24 MiB"
    } else {
        message
    };
    ApiError::new(status, "invalid_request_error", message)
}

fn invalid_response(message: String) -> Response {
    ApiError::invalid(message).into_response()
}

fn join_error(error: JoinError) -> ApiError {
    ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "server_error", error.to_string())
}
