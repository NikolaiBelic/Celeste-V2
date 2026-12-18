mod ipc;

use ipc::CoreProcess;

use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::{json, Value};

use std::io;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::Duration;

use tauri::{AppHandle, Manager, RunEvent};

type CoreState = Mutex<Option<CoreProcess>>;

const IPC_TIMEOUT: Duration = Duration::from_secs(5);

const APPLICATION_TIMEOUT: Duration = Duration::from_secs(60);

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
        .request("system.health", json!({}), IPC_TIMEOUT)
        .map_err(|error| format!("Core health check failed: {error:?}"))?;

    let health: CoreHealth = serde_json::from_value(response)
        .map_err(|error| format!("Invalid core health response: {error}"))?;

    validate_core_health(health)
}

async fn request_core<T>(
    app: AppHandle,
    method: &'static str,
    params: Value,
    timeout: Duration,
) -> Result<T, String>
where
    T: DeserializeOwned + Send + 'static,
{
    tauri::async_runtime::spawn_blocking(move || {
        let state = app.state::<CoreState>();

        let mut guard = state
            .lock()
            .map_err(|_| "Core state lock is poisoned".to_string())?;

        let core = guard
            .as_mut()
            .ok_or_else(|| "Python core is not running".to_string())?;

        let response = core
            .request(method, params, timeout)
            .map_err(|error| format!("Core request failed: {error:?}"))?;

        serde_json::from_value(response).map_err(|error| format!("Invalid core response: {error}"))
    })
    .await
    .map_err(|error| format!("Core request task failed: {error}"))?
}

#[tauri::command]
async fn core_health(app: AppHandle) -> Result<CoreHealth, String> {
    let health = request_core(app, "system.health", json!({}), IPC_TIMEOUT).await?;

    validate_core_health(health)
}

#[tauri::command]
async fn application_status(app: AppHandle) -> Result<ApplicationStatus, String> {
    request_core(app, "application.status", json!({}), APPLICATION_TIMEOUT).await
}

#[tauri::command]
async fn users_list(app: AppHandle) -> Result<UsersResponse, String> {
    request_core(app, "users.list", json!({}), APPLICATION_TIMEOUT).await
}

#[tauri::command]
async fn users_select(app: AppHandle, user_id: String) -> Result<UserResponse, String> {
    request_core(
        app,
        "users.select",
        json!({
            "user_id": user_id,
        }),
        APPLICATION_TIMEOUT,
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
        APPLICATION_TIMEOUT,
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
        APPLICATION_TIMEOUT,
    )
    .await
}

#[tauri::command]
fn greet(name: &str) -> String {
    format!("Hello, {}! You've been greeted from Rust!", name)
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
                .request("application.status", json!({}), APPLICATION_TIMEOUT)
                .map_err(|error| {
                    io::Error::other(format!("Application status check failed: {error:?}"))
                })?;

            let status: ApplicationStatus =
                serde_json::from_value(response).map_err(io::Error::other)?;

            eprintln!(
                "[Celeste] Application setup state: {:?}",
                status.setup_state
            );

            app.manage(CoreState::new(Some(core)));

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
        ])
        .build(tauri::generate_context!())
        .expect("error while building tauri application");

    app.run(|app_handle, event| {
        if let RunEvent::Exit = event {
            let state = app_handle.state::<CoreState>();

            let core = {
                let mut guard = state.lock().unwrap_or_else(|error| error.into_inner());

                guard.take()
            };

            if let Some(mut core) = core {
                eprintln!("[Celeste] Shutting down Python core...");

                match core.shutdown(IPC_TIMEOUT) {
                    Ok(()) => {
                        eprintln!("[Celeste] Python core stopped");
                    }

                    Err(error) => {
                        eprintln!("[Celeste] Core shutdown failed: {error:?}");
                    }
                }
            }
        }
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
}
