use serde_json::{json, Value};

use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Debug, PartialEq, Eq)]
pub enum IpcError {
    Transport(String),
    Protocol(String),
    Timeout,
    Remote { code: String, message: String },
}

pub struct CoreProcess {
    child: Child,
    stdin: Option<ChildStdin>,
    responses: Receiver<Result<String, String>>,
    next_request_id: u64,
}

impl CoreProcess {
    pub fn start(core_dir: &Path) -> Result<Self, IpcError> {
        Self::start_module(core_dir, "celeste.ipc.desktop")
    }

    #[cfg(test)]
    pub(crate) fn start_test_transport(core_dir: &Path) -> Result<Self, IpcError> {
        Self::start_module(core_dir, "celeste.ipc.server")
    }

    fn start_module(core_dir: &Path, module: &str) -> Result<Self, IpcError> {
        let core_dir = core_dir
            .canonicalize()
            .map_err(|error| IpcError::Transport(error.to_string()))?;

        let python = if cfg!(windows) {
            core_dir.join(".venv/Scripts/python.exe")
        } else {
            core_dir.join(".venv/bin/python")
        };

        let mut command = Command::new(python);

        command.current_dir(&core_dir).arg("-m").arg(module);

        Self::spawn(command)
    }

    fn spawn(mut command: Command) -> Result<Self, IpcError> {
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|error| IpcError::Transport(error.to_string()))?;

        let (Some(stdin), Some(stdout)) = (child.stdin.take(), child.stdout.take()) else {
            let _ = child.kill();
            let _ = child.wait();

            return Err(IpcError::Transport(
                "Could not open Python IPC streams".into(),
            ));
        };

        let (sender, responses) = mpsc::channel();

        let reader = thread::Builder::new()
            .name("celeste-ipc-reader".into())
            .spawn(move || {
                let reader = BufReader::new(stdout);

                for line in reader.lines() {
                    let response = line.map_err(|error| error.to_string());

                    let failed = response.is_err();

                    if sender.send(response).is_err() || failed {
                        break;
                    }
                }
            });

        if let Err(error) = reader {
            let _ = child.kill();
            let _ = child.wait();

            return Err(IpcError::Transport(error.to_string()));
        }

        Ok(Self {
            child,
            stdin: Some(stdin),
            responses,
            next_request_id: 1,
        })
    }

    pub fn request(
        &mut self,
        method: &str,
        params: Value,
        timeout: Duration,
    ) -> Result<Value, IpcError> {
        self.request_with_wait(method, params, Some(timeout))
    }

    pub fn request_until_response(
        &mut self,
        method: &str,
        params: Value,
    ) -> Result<Value, IpcError> {
        self.request_with_wait(method, params, None)
    }

    fn request_with_wait(
        &mut self,
        method: &str,
        params: Value,
        timeout: Option<Duration>,
    ) -> Result<Value, IpcError> {
        let result = self.request_inner(method, params, timeout);

        match &result {
            Ok(_) | Err(IpcError::Remote { .. }) => {}
            Err(_) => self.force_stop(),
        }

        result
    }

    fn request_inner(
        &mut self,
        method: &str,
        params: Value,
        timeout: Option<Duration>,
    ) -> Result<Value, IpcError> {
        let request_id = self.next_request_id.to_string();

        self.next_request_id += 1;

        let request = json!({
            "id": request_id,
            "method": method,
            "params": params,
        });

        let stdin = self
            .stdin
            .as_mut()
            .ok_or_else(|| IpcError::Transport("Python IPC stream is closed".into()))?;

        let line = format!("{}\n", request);

        stdin
            .write_all(line.as_bytes())
            .and_then(|_| stdin.flush())
            .map_err(|error| IpcError::Transport(error.to_string()))?;

        let received = match timeout {
            Some(timeout) => self.responses.recv_timeout(timeout),

            None => self
                .responses
                .recv()
                .map_err(|_| mpsc::RecvTimeoutError::Disconnected),
        };

        let response = match received {
            Ok(Ok(line)) => line,

            Ok(Err(error)) => {
                return Err(IpcError::Transport(error));
            }

            Err(mpsc::RecvTimeoutError::Timeout) => {
                return Err(IpcError::Timeout);
            }

            Err(mpsc::RecvTimeoutError::Disconnected) => {
                return Err(IpcError::Transport(
                    "Python IPC process disconnected".into(),
                ));
            }
        };

        let response: Value = serde_json::from_str(&response)
            .map_err(|error| IpcError::Protocol(error.to_string()))?;

        if response.get("id").and_then(Value::as_str) != Some(request_id.as_str()) {
            return Err(IpcError::Protocol(
                "Response request id does not match".into(),
            ));
        }

        match (response.get("result"), response.get("error")) {
            (Some(result), None) => Ok(result.clone()),

            (None, Some(error)) => {
                let code = error.get("code").and_then(Value::as_str);

                let message = error.get("message").and_then(Value::as_str);

                match (code, message) {
                    (Some(code), Some(message)) => Err(IpcError::Remote {
                        code: code.into(),
                        message: message.into(),
                    }),

                    _ => Err(IpcError::Protocol("Invalid error response".into())),
                }
            }

            _ => Err(IpcError::Protocol(
                "Response must contain result or error".into(),
            )),
        }
    }

    pub fn shutdown(&mut self, timeout: Duration) -> Result<(), IpcError> {
        self.shutdown_with_wait(Some(timeout))
    }

    pub fn shutdown_gracefully(&mut self) -> Result<(), IpcError> {
        self.shutdown_with_wait(None)
    }

    fn shutdown_with_wait(&mut self, timeout: Option<Duration>) -> Result<(), IpcError> {
        if let Some(status) = self
            .child
            .try_wait()
            .map_err(|error| IpcError::Transport(error.to_string()))?
        {
            self.stdin.take();

            if !status.success() {
                eprintln!("[Celeste] Python had already exited: {status}");
            }

            return Ok(());
        }

        let deadline = timeout.map(|duration| Instant::now() + duration);

        let response = self.request_with_wait("system.shutdown", json!({}), timeout);

        match response {
            Ok(result) if result.get("status").and_then(Value::as_str) == Some("shutting_down") => {
            }

            Ok(_) => {
                self.force_stop();

                return Err(IpcError::Protocol("Invalid shutdown response".into()));
            }

            Err(error) => {
                if timeout.is_some() {
                    self.force_stop();
                }

                return Err(error);
            }
        }

        self.stdin.take();

        loop {
            match self.child.try_wait() {
                Ok(Some(status)) if status.success() => {
                    return Ok(());
                }

                Ok(Some(status)) => {
                    return Err(IpcError::Transport(format!(
                        "Python exited with status: {status}"
                    )));
                }

                Ok(None) => {}

                Err(error) => {
                    return Err(IpcError::Transport(error.to_string()));
                }
            }

            if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
                self.force_stop();

                return Err(IpcError::Timeout);
            }

            thread::sleep(Duration::from_millis(10));
        }
    }

    fn force_stop(&mut self) {
        self.stdin.take();

        if !matches!(self.child.try_wait(), Ok(Some(_))) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

impl Drop for CoreProcess {
    fn drop(&mut self) {
        self.force_stop();
    }
}

#[cfg(test)]
mod tests {

    use super::*;
    use std::path::PathBuf;

    const TIMEOUT: Duration = Duration::from_secs(5);

    fn core_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../core")
            .canonicalize()
            .expect("Core directory not found")
    }

    fn start_core() -> CoreProcess {
        CoreProcess::start_module(&core_dir(), "celeste.ipc.server")
            .expect("Could not start Celeste Core")
    }

    fn start_script(script: &str) -> CoreProcess {
        let python = if cfg!(windows) {
            core_dir().join(".venv/Scripts/python.exe")
        } else {
            core_dir().join(".venv/bin/python")
        };

        let mut command = Command::new(python);

        command.arg("-c").arg(script);

        CoreProcess::spawn(command).expect("Could not start test process")
    }

    #[test]
    fn communicates_with_persistent_python_process() {
        let mut core = start_core();

        let first = core.request("system.health", json!({}), TIMEOUT).unwrap();

        let second = core.request("system.health", json!({}), TIMEOUT).unwrap();

        assert_eq!(
            first,
            json!({
                "status": "ok",
                "protocol_version": 1,
            })
        );

        assert_eq!(first, second);

        assert_eq!(core.next_request_id, 3);

        core.shutdown(TIMEOUT).unwrap();

        assert!(core.child.try_wait().unwrap().is_some());
    }

    #[test]
    fn remote_error_does_not_stop_process() {
        let mut core = start_core();

        let error = core
            .request("unknown.method", json!({}), TIMEOUT)
            .unwrap_err();

        assert_eq!(
            error,
            IpcError::Remote {
                code: "METHOD_NOT_FOUND".into(),
                message: "Unknown method: unknown.method".into(),
            }
        );

        let health = core.request("system.health", json!({}), TIMEOUT).unwrap();

        assert_eq!(health["status"], json!("ok"));

        core.shutdown(TIMEOUT).unwrap();
    }

    #[test]
    fn handles_invalid_json_response() {
        let mut core = start_script("input(); print('not-json', flush=True)");

        let result = core.request("system.health", json!({}), TIMEOUT);

        assert!(matches!(result, Err(IpcError::Protocol(_))));
    }

    #[test]
    fn handles_unexpected_process_exit() {
        let mut core = start_script("input(); raise SystemExit(1)");

        let result = core.request("system.health", json!({}), TIMEOUT);

        assert!(matches!(result, Err(IpcError::Transport(_))));
    }

    #[test]
    fn timeout_terminates_unresponsive_process() {
        let mut core = start_script("import time; input(); time.sleep(60)");

        let result = core.request("system.health", json!({}), Duration::from_millis(500));

        assert_eq!(result, Err(IpcError::Timeout));

        assert!(core.child.try_wait().unwrap().is_some());
    }

    #[test]
    fn waits_for_response_without_ipc_timeout() {
        let mut core = start_script(
            "import json, time; request = json.loads(input()); time.sleep(0.2); print(json.dumps({'id': request['id'], 'result': {'status': 'ok'}}), flush=True)"
        );

        let result = core.request_until_response("test.slow", json!({})).unwrap();

        assert_eq!(result, json!({"status": "ok"}));
    }

    #[test]
    fn graceful_shutdown_waits_for_process_exit() {
        let mut core = start_script(
            "import json, time; request = json.loads(input()); time.sleep(0.2); print(json.dumps({'id': request['id'], 'result': {'status': 'shutting_down'}}), flush=True); time.sleep(0.2)"
        );

        core.shutdown_gracefully().unwrap();

        assert!(core.child.try_wait().unwrap().is_some());
    }

    #[test]
    fn graceful_shutdown_can_retry_remote_failure() {
        let mut core = start_script(
            "import json; request = json.loads(input()); print(json.dumps({'id': request['id'], 'error': {'code': 'CLOSE_FAILED', 'message': 'Close failed'}}), flush=True); request = json.loads(input()); print(json.dumps({'id': request['id'], 'result': {'status': 'shutting_down'}}), flush=True)"
        );

        let result = core.shutdown_gracefully();

        assert_eq!(
            result,
            Err(IpcError::Remote {
                code: "CLOSE_FAILED".into(),
                message: "Close failed".into(),
            })
        );

        assert!(core.child.try_wait().unwrap().is_none());

        core.shutdown_gracefully().unwrap();

        assert!(core.child.try_wait().unwrap().is_some());
    }
}
