use crate::ipc::CoreProcess;

use std::sync::atomic::{AtomicU8, Ordering};

use std::sync::Mutex;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum LifecyclePhase {
    Running = 0,
    Closing = 1,
    Closed = 2,
}

pub struct CoreLifecycle {
    phase: AtomicU8,

    process: Mutex<Option<CoreProcess>>,
}

impl CoreLifecycle {
    pub fn new(process: CoreProcess) -> Self {
        Self {
            phase: AtomicU8::new(LifecyclePhase::Running as u8),

            process: Mutex::new(Some(process)),
        }
    }

    pub fn phase(&self) -> LifecyclePhase {
        match self.phase.load(Ordering::Acquire) {
            0 => LifecyclePhase::Running,

            1 => LifecyclePhase::Closing,

            2 => LifecyclePhase::Closed,

            _ => unreachable!("Invalid core lifecycle phase"),
        }
    }

    pub fn execute<T>(
        &self,
        operation: impl FnOnce(&mut CoreProcess) -> Result<T, String>,
    ) -> Result<T, String> {
        if self.phase() != LifecyclePhase::Running {
            return Err("Core is closing or closed".into());
        }

        let mut guard = self
            .process
            .lock()
            .map_err(|_| "Core state lock is poisoned".to_string())?;

        if self.phase() != LifecyclePhase::Running {
            return Err("Core is closing or closed".into());
        }

        let core = guard
            .as_mut()
            .ok_or_else(|| "Python core is not running".to_string())?;

        operation(core)
    }

    pub fn begin_shutdown(&self) -> bool {
        self.phase
            .compare_exchange(
                LifecyclePhase::Running as u8,
                LifecyclePhase::Closing as u8,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
    }

    pub fn finish_shutdown(&self) -> Result<(), String> {
        if self.phase() != LifecyclePhase::Closing {
            return Err("Core shutdown has not been requested".into());
        }

        let mut guard = self
            .process
            .lock()
            .unwrap_or_else(|error| error.into_inner());

        if let Some(core) = guard.as_mut() {
            if let Err(error) = core.shutdown_gracefully() {
                self.cancel_shutdown();

                return Err(format!("Core shutdown failed: {error:?}"));
            }
        }

        guard.take();

        self.phase
            .store(LifecyclePhase::Closed as u8, Ordering::Release);

        Ok(())
    }

    pub fn cancel_shutdown(&self) {
        let _ = self.phase.compare_exchange(
            LifecyclePhase::Closing as u8,
            LifecyclePhase::Running as u8,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }
}

#[cfg(test)]
mod tests {

    use super::*;

    use serde_json::json;

    use std::path::PathBuf;
    use std::sync::{mpsc, Arc};
    use std::thread;
    use std::time::Duration;

    fn start_lifecycle() -> CoreLifecycle {
        let core_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../core");

        let process =
            CoreProcess::start_test_transport(&core_dir).expect("Could not start test core");

        CoreLifecycle::new(process)
    }

    #[test]
    fn lifecycle_transitions_to_closed() {
        let lifecycle = start_lifecycle();

        assert_eq!(lifecycle.phase(), LifecyclePhase::Running,);

        assert!(lifecycle.begin_shutdown());

        assert_eq!(lifecycle.phase(), LifecyclePhase::Closing,);

        lifecycle.finish_shutdown().unwrap();

        assert_eq!(lifecycle.phase(), LifecyclePhase::Closed,);
    }

    #[test]
    fn lifecycle_prevents_duplicate_shutdown_requests() {
        let lifecycle = start_lifecycle();

        assert!(lifecycle.begin_shutdown());

        assert!(!lifecycle.begin_shutdown());

        lifecycle.finish_shutdown().unwrap();

        assert!(!lifecycle.begin_shutdown());
    }

    #[test]
    fn lifecycle_rejects_operations_during_shutdown() {
        let lifecycle = start_lifecycle();

        lifecycle.begin_shutdown();

        let result = lifecycle.execute(|_| {
            panic!("Operation must not execute while closing");
        });

        let result: Result<(), String> = result;

        assert!(result.is_err());

        lifecycle.finish_shutdown().unwrap();
    }

    #[test]
    fn lifecycle_waits_for_active_operation_before_shutdown() {
        let lifecycle = Arc::new(start_lifecycle());

        let (entered_tx, entered_rx) = mpsc::channel();

        let (release_tx, release_rx) = mpsc::channel();

        let operation_lifecycle = Arc::clone(&lifecycle);

        let operation = thread::spawn(move || {
            operation_lifecycle.execute(|core| {
                entered_tx.send(()).unwrap();

                release_rx
                    .recv_timeout(Duration::from_secs(5))
                    .map_err(|error| error.to_string())?;

                core.request_until_response("system.health", json!({}))
                    .map_err(|error| format!("{error:?}"))
            })
        });

        entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();

        assert!(lifecycle.begin_shutdown());

        let closing_lifecycle = Arc::clone(&lifecycle);

        let closing = thread::spawn(move || closing_lifecycle.finish_shutdown());

        assert_eq!(lifecycle.phase(), LifecyclePhase::Closing,);

        assert!(lifecycle.execute(|_| Ok(())).is_err());

        release_tx.send(()).unwrap();

        let response = operation.join().unwrap().unwrap();

        assert_eq!(response["status"], json!("ok"),);

        closing.join().unwrap().unwrap();

        assert_eq!(lifecycle.phase(), LifecyclePhase::Closed,);
    }

    #[test]
    fn lifecycle_rejects_operations_after_shutdown() {
        let lifecycle = start_lifecycle();

        lifecycle.begin_shutdown();

        lifecycle.finish_shutdown().unwrap();

        let result = lifecycle.execute(|_| Ok(()));

        assert!(result.is_err());
    }
}
