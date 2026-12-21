mod cognition;
mod inference;
mod inspection;
mod ipc;
mod lab;
mod lifecycle;

use ipc::CoreProcess;

use lifecycle::{CoreLifecycle, LifecyclePhase};

use serde::{de::DeserializeOwned, Deserialize, Serialize};

use serde_json::{json, Value};

use std::io;
use std::path::PathBuf;
use std::time::Duration;

use tauri::{AppHandle, Emitter, Manager, RunEvent, WindowEvent};

const IPC_TIMEOUT: Duration = Duration::from_secs(5);

const STARTUP_TIMEOUT: Duration = Duration::from_secs(60);

#[derive(Debug, Serialize, Deserialize)]
struct CoreHealth {
    status: String,
    protocol_version: u64,
}

#[derive(Debug, Serialize, Deserialize)]
struct UserSummary {
    id: String,
    display_name: String,
    is_admin: bool,
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum SetupState {
    InitialSetupRequired,
    AdminRecoveryRequired,
    Ready,
}

#[derive(Debug, Serialize, Deserialize)]
struct ApplicationStatus {
    setup_state: SetupState,
    active_user: Option<UserSummary>,
}

#[derive(Debug, Serialize, Deserialize)]
struct UsersResponse {
    users: Vec<UserSummary>,
}

#[derive(Debug, Serialize, Deserialize)]
struct UserResponse {
    user: UserSummary,
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum ChatRole {
    User,
    Assistant,
}

#[derive(Debug, Serialize, Deserialize)]
struct ChatMessage {
    id: i64,
    role: ChatRole,
    content: String,
    created_at: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct ChatHistoryResponse {
    user_id: String,
    messages: Vec<ChatMessage>,
}

#[derive(Debug, Serialize, Deserialize)]
struct ChatResponse {
    user_id: String,
    response: String,
}

fn validate_response_user(expected_user_id: &str, response_user_id: &str) -> Result<(), String> {
    if expected_user_id != response_user_id {
        return Err("Response user does not match expected user".into());
    }

    Ok(())
}

fn resolve_core_dir() -> io::Result<PathBuf> {
    if let Some(path) = std::env::var_os("CELESTE_CORE_DIR") {
        return Ok(PathBuf::from(path));
    }

    if cfg!(debug_assertions) {
        return Ok(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../core"));
    }

    Err(io::Error::other(
        "CELESTE_CORE_DIR is required outside development",
    ))
}

fn validate_core_health(health: CoreHealth) -> Result<CoreHealth, String> {
    if health.status != "ok" || health.protocol_version != 1 {
        return Err("Unsupported or invalid IPC protocol".into());
    }

    Ok(health)
}

fn read_core_health(core: &mut CoreProcess) -> Result<CoreHealth, String> {
    let response = core
        .request("system.health", json!({}), STARTUP_TIMEOUT)
        .map_err(|error| format!("Core health check failed: {error:?}"))?;

    let health: CoreHealth = serde_json::from_value(response)
        .map_err(|error| format!("Invalid core health response: {error}"))?;

    validate_core_health(health)
}

async fn request_core<T>(
    app: AppHandle,
    method: &'static str,
    params: Value,
    timeout: Option<Duration>,
) -> Result<T, String>
where
    T: DeserializeOwned + Send + 'static,
{
    tauri::async_runtime::spawn_blocking(move || {
        let lifecycle = app.state::<CoreLifecycle>();

        lifecycle.execute(|core| {
            let response = match timeout {
                Some(timeout) => core.request(method, params, timeout),

                None => core.request_until_response(method, params),
            }
            .map_err(|error| format!("Core request failed: {error:?}"))?;

            serde_json::from_value(response)
                .map_err(|error| format!("Invalid core response: {error}"))
        })
    })
    .await
    .map_err(|error| format!("Core request task failed: {error}"))?
}

#[tauri::command]
async fn core_health(app: AppHandle) -> Result<CoreHealth, String> {
    let health = request_core(app, "system.health", json!({}), Some(IPC_TIMEOUT)).await?;

    validate_core_health(health)
}

#[tauri::command]
async fn application_status(app: AppHandle) -> Result<ApplicationStatus, String> {
    request_core(app, "application.status", json!({}), None).await
}

#[tauri::command]
async fn users_list(app: AppHandle) -> Result<UsersResponse, String> {
    request_core(app, "users.list", json!({}), None).await
}

#[tauri::command]
async fn users_select(app: AppHandle, user_id: String) -> Result<UserResponse, String> {
    request_core(
        app,
        "users.select",
        json!({
            "user_id": user_id,
        }),
        None,
    )
    .await
}

#[tauri::command]
async fn users_register_initial_admin(
    app: AppHandle,
    display_name: String,
) -> Result<UserResponse, String> {
    request_core(
        app,
        "users.register_initial_admin",
        json!({
            "display_name": display_name,
        }),
        None,
    )
    .await
}

#[tauri::command]
async fn users_register(app: AppHandle, display_name: String) -> Result<UserResponse, String> {
    request_core(
        app,
        "users.register",
        json!({
            "display_name": display_name,
        }),
        None,
    )
    .await
}

#[tauri::command]
async fn chat_history(
    app: AppHandle,
    user_id: String,
    limit: u32,
) -> Result<ChatHistoryResponse, String> {
    let response: ChatHistoryResponse = request_core(
        app,
        "chat.history",
        json!({
            "user_id": &user_id,
            "limit": limit,
        }),
        None,
    )
    .await?;

    validate_response_user(&user_id, &response.user_id)?;

    Ok(response)
}

#[tauri::command]
async fn chat_respond(
    app: AppHandle,
    user_id: String,
    message: String,
) -> Result<ChatResponse, String> {
    let response: ChatResponse = request_core(
        app,
        "chat.respond",
        json!({
            "user_id": &user_id,
            "message": message,
        }),
        None,
    )
    .await?;

    validate_response_user(&user_id, &response.user_id)?;

    Ok(response)
}

#[tauri::command]
fn greet(name: &str) -> String {
    format!("Hello, {}! You've been greeted from Rust!", name)
}

fn begin_shutdown(app: &AppHandle) {
    let lifecycle = app.state::<CoreLifecycle>();

    if !lifecycle.begin_shutdown() {
        return;
    }

    eprintln!("[Celeste] Graceful shutdown requested...");

    let _ = app.emit("core-lifecycle", "closing");

    let app = app.clone();

    tauri::async_runtime::spawn(async move {
        let worker_app = app.clone();

        let result = tauri::async_runtime::spawn_blocking(move || {
            let lifecycle = worker_app.state::<CoreLifecycle>();

            lifecycle.finish_shutdown()
        })
        .await;

        match result {
            Ok(Ok(())) => {
                eprintln!("[Celeste] Python core stopped");

                let _ = app.emit("core-lifecycle", "closed");

                app.exit(0);
            }

            Ok(Err(error)) => {
                eprintln!("[Celeste] {error}");

                let _ = app.emit("core-lifecycle", "running");

                let _ = app.emit("core-shutdown-error", error);
            }

            Err(error) => {
                let lifecycle = app.state::<CoreLifecycle>();

                lifecycle.cancel_shutdown();

                eprintln!("[Celeste] Shutdown task failed: {error}");

                let _ = app.emit("core-lifecycle", "running");

                let _ = app.emit("core-shutdown-error", "Shutdown task failed");
            }
        }
    });
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .setup(|app| {
            let core_dir = resolve_core_dir()?;

            eprintln!("[Celeste] Starting Python core...");

            let mut core = CoreProcess::start(&core_dir)
                .map_err(|error| io::Error::other(format!("Core startup failed: {error:?}")))?;

            let health = read_core_health(&mut core).map_err(io::Error::other)?;

            eprintln!("[Celeste] Core ready: {:?}", health);

            let response = core
                .request("application.status", json!({}), STARTUP_TIMEOUT)
                .map_err(|error| {
                    io::Error::other(format!("Application status check failed: {error:?}"))
                })?;

            let status: ApplicationStatus =
                serde_json::from_value(response).map_err(io::Error::other)?;

            eprintln!(
                "[Celeste] Application setup state: {:?}",
                status.setup_state
            );

            app.manage(CoreLifecycle::new(core));

            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            greet,
            core_health,
            application_status,
            users_list,
            users_select,
            users_register_initial_admin,
            users_register,
            chat_history,
            chat_respond,
            inspection::memory_episodic_list,
            inspection::memory_semantic_list,
            inspection::memory_semantic_evidence,
            cognition::cognition_turns_list,
            cognition::cognition_turns_get,
            inference::inference_settings_get,
            inference::inference_settings_update,
            inference::inference_models_list,
            lab::lab_experiments_run,
            lab::lab_experiments_get,
            lab::lab_experiments_list,
        ])
        .build(tauri::generate_context!())
        .expect("error while building tauri application");

    app.run(|app_handle, event| match event {
        RunEvent::WindowEvent {
            label,
            event: WindowEvent::CloseRequested { api, .. },
            ..
        } if label == "main" => {
            let lifecycle = app_handle.state::<CoreLifecycle>();

            if lifecycle.phase() != LifecyclePhase::Closed {
                api.prevent_close();

                begin_shutdown(app_handle);
            }
        }

        RunEvent::ExitRequested { api, .. } => {
            let lifecycle = app_handle.state::<CoreLifecycle>();

            if lifecycle.phase() != LifecyclePhase::Closed {
                api.prevent_exit();

                begin_shutdown(app_handle);
            }
        }

        _ => {}
    });
}

#[cfg(test)]
mod tests {

    use super::*;

    #[test]
    fn deserializes_application_status_with_active_user() {
        let status: ApplicationStatus = serde_json::from_value(json!({
            "setup_state": "ready",
            "active_user": {
                "id": "test-user",
                "display_name": "Nico",
                "is_admin": true,
            },
        }))
        .unwrap();

        assert_eq!(status.setup_state, SetupState::Ready);

        let user = status.active_user.unwrap();

        assert_eq!(user.id, "test-user");
        assert_eq!(user.display_name, "Nico");
        assert!(user.is_admin);
    }

    #[test]
    fn rejects_unknown_application_setup_state() {
        let result = serde_json::from_value::<ApplicationStatus>(json!({
            "setup_state": "unknown",
            "active_user": null,
        }));

        assert!(result.is_err());
    }

    #[test]
    fn deserializes_chat_history_response() {
        let history: ChatHistoryResponse = serde_json::from_value(json!({
            "user_id": "test-user",
            "messages": [
                {
                    "id": 17,
                    "role": "user",
                    "content": "Hola",
                    "created_at": "2026-12-18T15:00:00+00:00",
                },
                {
                    "id": 18,
                    "role": "assistant",
                    "content": "Hola, Nico",
                    "created_at": "2026-12-18T15:00:01+00:00",
                },
            ],
        }))
        .unwrap();

        assert_eq!(history.user_id, "test-user");
        assert_eq!(history.messages.len(), 2);

        assert_eq!(history.messages[0].role, ChatRole::User,);

        assert_eq!(history.messages[1].role, ChatRole::Assistant,);

        assert_eq!(history.messages[0].id, 17);
    }

    #[test]
    fn rejects_invalid_chat_message_role() {
        let result = serde_json::from_value::<ChatMessage>(json!({
            "id": 1,
            "role": "unknown",
            "content": "Test",
            "created_at": "2026-12-18T15:00:00+00:00",
        }));

        assert!(result.is_err());
    }

    #[test]
    fn rejects_chat_response_for_different_user() {
        let result = validate_response_user("nico", "pablo");

        assert!(result.is_err());

        assert!(validate_response_user("nico", "nico").is_ok());
    }
}
