mod ipc;

use ipc::CoreProcess;
use serde::{Deserialize, Serialize};
use serde_json::json;

use std::io;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::Duration;

use tauri::{AppHandle, Manager, RunEvent};

type CoreState = Mutex<Option<CoreProcess>>;

const IPC_TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Debug, Serialize, Deserialize)]
struct CoreHealth {
    status: String,
    protocol_version: u64,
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

fn read_core_health(core: &mut CoreProcess) -> Result<CoreHealth, String> {
    let response = core
        .request("system.health", json!({}), IPC_TIMEOUT)
        .map_err(|error| format!("Core health check failed: {error:?}"))?;

    let health: CoreHealth = serde_json::from_value(response)
        .map_err(|error| format!("Invalid core health response: {error}"))?;

    if health.status != "ok" || health.protocol_version != 1 {
        return Err("Unsupported or invalid IPC protocol".into());
    }

    Ok(health)
}

#[tauri::command]
async fn core_health(app: AppHandle) -> Result<CoreHealth, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let state = app.state::<CoreState>();

        let mut guard = state
            .lock()
            .map_err(|_| "Core state lock is poisoned".to_string())?;

        let core = guard
            .as_mut()
            .ok_or_else(|| "Python core is not running".to_string())?;

        read_core_health(core)
    })
    .await
    .map_err(|error| format!("Core health task failed: {error}"))?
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

            app.manage(CoreState::new(Some(core)));

            Ok(())
        })
        .invoke_handler(tauri::generate_handler![greet, core_health])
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
