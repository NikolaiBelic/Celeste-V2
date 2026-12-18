mod ipc;

use ipc::CoreProcess;
use serde_json::json;

use std::io;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::Duration;

use tauri::{Manager, RunEvent};

type CoreState = Mutex<Option<CoreProcess>>;

const IPC_TIMEOUT: Duration = Duration::from_secs(5);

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

            let health = core
                .request("system.health", json!({}), IPC_TIMEOUT)
                .map_err(|error| {
                    io::Error::other(format!("Core health check failed: {error:?}"))
                })?;

            if health.get("status").and_then(serde_json::Value::as_str) != Some("ok")
                || health
                    .get("protocol_version")
                    .and_then(serde_json::Value::as_u64)
                    != Some(1)
            {
                return Err(io::Error::other("Unsupported or invalid IPC protocol").into());
            }

            eprintln!("[Celeste] Core ready: {}", health);

            app.manage(CoreState::new(Some(core)));

            Ok(())
        })
        .invoke_handler(tauri::generate_handler![greet])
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
