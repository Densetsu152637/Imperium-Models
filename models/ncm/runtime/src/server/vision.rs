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
use crate::vision::{CAPACITY_BUSY, Observation, observe};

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
    observe(&state.vision, body.image_url).await.map(Json).map_err(observation_error)
}

pub(super) async fn apply_template(
    State(state): State<Arc<AppState>>,
    request: Request,
) -> Response {
    let limited = state.vision.enabled();
    let permit = match limited.then(|| admit(&state)).transpose() {
        Ok(permit) => permit,
        Err(error) => return error.into_response(),
    };
    let Json(body) = match Json::<Value>::from_request(request, &state).await {
        Ok(body) => body,
        Err(error) if limited => {
            return body_error(error, "expected a JSON chat request").into_response();
        }
        Err(error) => return error.into_response(),
    };
    template_prompt(&state, body, permit).await.map(Json).into_response()
}

async fn template_prompt(
    state: &Arc<AppState>,
    body: Value,
    permit: Option<OwnedSemaphorePermit>,
) -> Result<Value, ApiError> {
    let validation_state = state.clone();
    let (prompt, mut body, permit) = task::spawn_blocking(move || -> Result<_, ApiError> {
        validation_state.backend()?;
        let view = validation_view(&validation_state.vision, &body).map_err(ApiError::invalid)?;
        let prompt = match view {
            Some(view) => {
                validation_state.backend_of(image_model(&view)?)?;
                parse_chat_request(&view, &validation_state.defaults)?;
                None
            }
            None => Some(render_prompt(&validation_state, &body)?),
        };
        Ok((prompt, body, permit))
    })
    .await
    .map_err(join_error)??;
    if let Some(prompt) = prompt {
        return Ok(prompt);
    }
    preprocess(&state.vision, &mut body).await.map_err(observation_error)?;
    let state = state.clone();
    task::spawn_blocking(move || {
        let prompt = render_prompt(&state, &body);
        drop(body);
        drop(permit);
        prompt
    })
    .await
    .map_err(join_error)?
}

fn render_prompt(state: &AppState, body: &Value) -> Result<Value, ApiError> {
    let request = parse_chat_request(body, &state.defaults)?;
    let prompt = chat::render(&request.messages, &request.tools, true);
    Ok(json!({ "prompt": prompt }))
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
        preprocess(&state.vision, &mut body).await.map_err(observation_error)?;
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

fn observation_error(message: String) -> ApiError {
    if message == CAPACITY_BUSY {
        ApiError::unavailable(message)
    } else {
        ApiError::invalid(message)
    }
}

fn join_error(error: JoinError) -> ApiError {
    ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "server_error", error.to_string())
}
