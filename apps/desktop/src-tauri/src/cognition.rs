use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use tauri::AppHandle;

use super::{request_core, validate_response_user};

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum CognitiveTurnStatus {
    Incomplete,
    Completed,
    Failed,
    Cancelled,
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum CognitiveLearningStatus {
    Unknown,
    Pending,
    Disabled,
    Learned,
    Skipped,
    Completed,
    Failed,
    Cancelled,
}

#[derive(Debug, Serialize, Deserialize)]
struct CognitiveTurnSummary {
    turn_id: String,
    run_id: String,
    first_event_at: String,
    started_at: Option<String>,
    message_preview: Option<String>,
    status: CognitiveTurnStatus,
    learning_status: CognitiveLearningStatus,
    user_message_id: Option<i64>,
    assistant_message_id: Option<i64>,
    event_count: u64,
    duration_ms: Option<f64>,
    error_type: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct CognitiveTurnPage {
    user_id: String,
    total: u64,
    turns: Vec<CognitiveTurnSummary>,
    next_before_turn_id: Option<String>,
    integrity_issues: u64,
}

#[derive(Debug, Serialize, Deserialize)]
struct CognitiveRecord {
    schema_version: u32,
    run_id: String,
    turn_id: String,
    user_id: String,
    sequence: u64,
    timestamp: String,
    event: String,
    payload: Map<String, Value>,

    #[serde(flatten)]
    extra: Map<String, Value>,
}

#[derive(Debug, Serialize, Deserialize)]
struct CognitiveEvent {
    index: u64,
    record: CognitiveRecord,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct CognitiveEventPage {
    user_id: String,
    turn_id: String,
    total: u64,
    events: Vec<CognitiveEvent>,
    next_after_index: Option<u64>,
    integrity_issues: u64,
}

fn validate_event_page(
    expected_user_id: &str,
    expected_turn_id: &str,
    response: &CognitiveEventPage,
) -> Result<(), String> {
    validate_response_user(expected_user_id, &response.user_id)?;

    if response.turn_id != expected_turn_id {
        return Err("Response turn does not match expected turn".into());
    }

    for event in &response.events {
        validate_response_user(expected_user_id, &event.record.user_id)?;

        if event.record.turn_id != expected_turn_id {
            return Err("Event turn does not match expected turn".into());
        }

        if event.record.schema_version != 1 {
            return Err("Unsupported cognitive trace schema".into());
        }
    }

    Ok(())
}

#[tauri::command]
pub async fn cognition_turns_list(
    app: AppHandle,
    user_id: String,
    limit: u32,
    before_turn_id: Option<String>,
) -> Result<CognitiveTurnPage, String> {
    let response: CognitiveTurnPage = request_core(
        app,
        "cognition.turns.list",
        json!({
            "user_id": &user_id,
            "limit": limit,
            "before_turn_id": before_turn_id,
        }),
        None,
    )
    .await?;

    validate_response_user(&user_id, &response.user_id)?;

    Ok(response)
}

#[tauri::command]
pub async fn cognition_turns_get(
    app: AppHandle,
    user_id: String,
    turn_id: String,
    limit: u32,
    after_index: u64,
) -> Result<CognitiveEventPage, String> {
    let response: CognitiveEventPage = request_core(
        app,
        "cognition.turns.get",
        json!({
            "user_id": &user_id,
            "turn_id": &turn_id,
            "limit": limit,
            "after_index": after_index,
        }),
        None,
    )
    .await?;

    validate_event_page(&user_id, &turn_id, &response)?;

    Ok(response)
}

#[cfg(test)]
mod tests {

    use super::*;

    fn example_event_page() -> Value {
        json!({
            "user_id": "nico",
            "turn_id": "turn-1",
            "total": 2,
            "events": [
                {
                    "index": 1,
                    "record": {
                        "schema_version": 1,
                        "run_id": "run-1",
                        "turn_id": "turn-1",
                        "user_id": "nico",
                        "sequence": 12,
                        "timestamp": "2026-12-20T18:00:00+00:00",
                        "event": "turn.started",
                        "payload": {
                            "message": "Me llamo Nico."
                        }
                    }
                }
            ],
            "next_after_index": 1,
            "integrity_issues": 0
        })
    }

    #[test]
    fn deserializes_cognitive_turn_page() {
        let source = json!({
            "user_id": "nico",
            "total": 1,
            "turns": [
                {
                    "turn_id": "turn-1",
                    "run_id": "run-1",
                    "first_event_at": "2026-12-20T18:00:00+00:00",
                    "started_at": "2026-12-20T18:00:00+00:00",
                    "message_preview": "Me llamo Nico.",
                    "status": "completed",
                    "learning_status": "learned",
                    "user_message_id": 45,
                    "assistant_message_id": 46,
                    "event_count": 62,
                    "duration_ms": 1500.5,
                    "error_type": null
                }
            ],
            "next_before_turn_id": null,
            "integrity_issues": 0
        });

        let response: CognitiveTurnPage = serde_json::from_value(source).unwrap();

        assert_eq!(response.user_id, "nico");

        assert_eq!(response.total, 1);

        assert_eq!(response.turns[0].status, CognitiveTurnStatus::Completed,);

        assert_eq!(
            response.turns[0].learning_status,
            CognitiveLearningStatus::Learned,
        );

        assert_eq!(response.turns[0].user_message_id, Some(45),);

        assert_eq!(response.turns[0].event_count, 62,);
    }

    #[test]
    fn deserializes_failed_turn_without_messages() {
        let source = json!({
            "user_id": "nico",
            "total": 1,
            "turns": [
                {
                    "turn_id": "turn-1",
                    "run_id": "run-1",
                    "first_event_at": "2026-12-20T18:00:00+00:00",
                    "started_at": "2026-12-20T18:00:00+00:00",
                    "message_preview": "Hola",
                    "status": "failed",
                    "learning_status": "unknown",
                    "user_message_id": null,
                    "assistant_message_id": null,
                    "event_count": 4,
                    "duration_ms": null,
                    "error_type": "RuntimeError"
                }
            ],
            "next_before_turn_id": null,
            "integrity_issues": 0
        });

        let page: CognitiveTurnPage = serde_json::from_value(source).unwrap();

        let turn = &page.turns[0];

        assert_eq!(turn.status, CognitiveTurnStatus::Failed,);

        assert!(turn.user_message_id.is_none());

        assert!(turn.assistant_message_id.is_none());

        assert_eq!(turn.error_type.as_deref(), Some("RuntimeError"),);
    }

    #[test]
    fn deserializes_empty_turn_page() {
        let source = json!({
            "user_id": "nico",
            "total": 0,
            "turns": [],
            "next_before_turn_id": null,
            "integrity_issues": 0
        });

        let page: CognitiveTurnPage = serde_json::from_value(source).unwrap();

        assert!(page.turns.is_empty());

        assert_eq!(page.total, 0);
    }

    #[test]
    fn deserializes_cognitive_event_page() {
        let page: CognitiveEventPage = serde_json::from_value(example_event_page()).unwrap();

        assert_eq!(page.total, 2);

        assert_eq!(page.events[0].index, 1);

        assert_eq!(page.events[0].record.event, "turn.started",);

        assert_eq!(page.next_after_index, Some(1),);

        assert!(validate_event_page("nico", "turn-1", &page,).is_ok());
    }

    #[test]
    fn preserves_dynamic_event_payload_and_metadata() {
        let mut source = example_event_page();

        let record = &mut source["events"][0]["record"];

        record["event"] = json!("future.experimental.event");

        record["payload"] = json!({
            "vectors": [[0.1, 0.2, 0.3]],
            "decision": "accepted",
            "nested": {
                "score": 0.95
            }
        });

        record["future_metadata"] = json!({
            "version": 2
        });

        let page: CognitiveEventPage = serde_json::from_value(source.clone()).unwrap();

        let serialized = serde_json::to_value(page).unwrap();

        assert_eq!(serialized, source,);
    }

    #[test]
    fn rejects_event_page_for_another_user() {
        let page: CognitiveEventPage = serde_json::from_value(example_event_page()).unwrap();

        assert!(validate_event_page("pablo", "turn-1", &page,).is_err());
    }

    #[test]
    fn rejects_event_page_for_another_turn() {
        let page: CognitiveEventPage = serde_json::from_value(example_event_page()).unwrap();

        assert!(validate_event_page("nico", "turn-2", &page,).is_err());
    }

    #[test]
    fn rejects_nested_event_for_another_user() {
        let mut source = example_event_page();

        source["events"][0]["record"]["user_id"] = json!("pablo");

        let page: CognitiveEventPage = serde_json::from_value(source).unwrap();

        assert!(validate_event_page("nico", "turn-1", &page,).is_err());
    }

    #[test]
    fn rejects_nested_event_for_another_turn() {
        let mut source = example_event_page();

        source["events"][0]["record"]["turn_id"] = json!("turn-2");

        let page: CognitiveEventPage = serde_json::from_value(source).unwrap();

        assert!(validate_event_page("nico", "turn-1", &page,).is_err());
    }

    #[test]
    fn rejects_unsupported_trace_schema() {
        let mut source = example_event_page();

        source["events"][0]["record"]["schema_version"] = json!(99);

        let page: CognitiveEventPage = serde_json::from_value(source).unwrap();

        assert!(validate_event_page("nico", "turn-1", &page,).is_err());
    }
}
