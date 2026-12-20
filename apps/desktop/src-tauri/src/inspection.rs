use serde::{Deserialize, Serialize};
use serde_json::json;

use tauri::AppHandle;

use super::{request_core, validate_response_user, ChatRole};

#[derive(Debug, Serialize, Deserialize)]
struct EmbeddingMetadata {
    model: String,
    dimensions: u32,
    created_at: String,
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
enum LearningOutcome {
    Learned,
    Skipped,
}

#[derive(Debug, Serialize, Deserialize)]
struct LearningMetadata {
    outcome: LearningOutcome,
    observation_id: Option<i64>,
    processed_at: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct EpisodicInspectionEntry {
    id: i64,
    role: ChatRole,
    content: String,
    created_at: String,
    embeddings: Vec<EmbeddingMetadata>,
    learning: Option<LearningMetadata>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct EpisodicInspectionPage {
    user_id: String,
    total: u64,
    messages: Vec<EpisodicInspectionEntry>,
    next_before_id: Option<i64>,
}

#[tauri::command]
pub async fn memory_episodic_list(
    app: AppHandle,
    user_id: String,
    limit: u32,
    before_id: Option<i64>,
    role: Option<ChatRole>,
) -> Result<EpisodicInspectionPage, String> {
    let response: EpisodicInspectionPage = request_core(
        app,
        "memory.episodic.list",
        json!({
            "user_id": &user_id,
            "limit": limit,
            "before_id": before_id,
            "role": role,
        }),
        None,
    )
    .await?;

    validate_response_user(&user_id, &response.user_id)?;

    Ok(response)
}

use super::ChatMessage;

#[derive(Debug, Serialize, Deserialize)]
struct LearningSource {
    message_id: i64,
    processed_at: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct SemanticInspectionEntry {
    id: i64,
    content: String,
    created_at: String,
    embeddings: Vec<EmbeddingMetadata>,
    evidence_count: u64,
    learning_source: Option<LearningSource>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct SemanticInspectionPage {
    user_id: String,
    total: u64,
    observations: Vec<SemanticInspectionEntry>,
    next_before_id: Option<i64>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct EvidencePage {
    user_id: String,
    observation_id: i64,
    total: u64,
    messages: Vec<ChatMessage>,
    next_after_id: Option<i64>,
}

fn validate_evidence_response(
    expected_user_id: &str,
    expected_observation_id: i64,
    response: &EvidencePage,
) -> Result<(), String> {
    validate_response_user(expected_user_id, &response.user_id)?;

    if response.observation_id != expected_observation_id {
        return Err("Response observation does not match expected observation".into());
    }

    Ok(())
}

#[tauri::command]
pub async fn memory_semantic_list(
    app: AppHandle,
    user_id: String,
    limit: u32,
    before_id: Option<i64>,
) -> Result<SemanticInspectionPage, String> {
    let response: SemanticInspectionPage = request_core(
        app,
        "memory.semantic.list",
        json!({
            "user_id": &user_id,
            "limit": limit,
            "before_id": before_id,
        }),
        None,
    )
    .await?;

    validate_response_user(&user_id, &response.user_id)?;

    Ok(response)
}

#[tauri::command]
pub async fn memory_semantic_evidence(
    app: AppHandle,
    user_id: String,
    observation_id: i64,
    limit: u32,
    after_id: Option<i64>,
) -> Result<EvidencePage, String> {
    let response: EvidencePage = request_core(
        app,
        "memory.semantic.evidence",
        json!({
            "user_id": &user_id,
            "observation_id": observation_id,
            "limit": limit,
            "after_id": after_id,
        }),
        None,
    )
    .await?;

    validate_evidence_response(&user_id, observation_id, &response)?;

    Ok(response)
}

#[cfg(test)]
mod tests {

    use super::*;

    #[test]
    fn deserializes_episodic_inspection_page() {
        let page: EpisodicInspectionPage = serde_json::from_value(json!({
            "user_id": "test-user",
            "total": 2,
            "messages": [
                {
                    "id": 20,
                    "role": "user",
                    "content": "Mi perra se llama Kenya.",
                    "created_at": "2026-12-19T20:00:00+00:00",
                    "embeddings": [
                        {
                            "model": "bge-m3",
                            "dimensions": 1024,
                            "created_at": "2026-12-19T20:00:01+00:00"
                        }
                    ],
                    "learning": {
                        "outcome": "LEARNED",
                        "observation_id": 7,
                        "processed_at": "2026-12-19T20:00:05+00:00"
                    }
                }
            ],
            "next_before_id": 20,
        }))
        .unwrap();

        assert_eq!(page.user_id, "test-user");
        assert_eq!(page.total, 2);
        assert_eq!(page.next_before_id, Some(20));
        assert_eq!(page.messages.len(), 1);

        let message = &page.messages[0];

        assert_eq!(message.id, 20);
        assert_eq!(message.role, ChatRole::User);

        assert_eq!(message.embeddings.len(), 1);
        assert_eq!(message.embeddings[0].model, "bge-m3");
        assert_eq!(message.embeddings[0].dimensions, 1024);

        let learning = message.learning.as_ref().unwrap();

        assert_eq!(learning.outcome, LearningOutcome::Learned);
        assert_eq!(learning.observation_id, Some(7));
    }

    #[test]
    fn deserializes_message_without_learning_or_embeddings() {
        let message: EpisodicInspectionEntry = serde_json::from_value(json!({
            "id": 1,
            "role": "assistant",
            "content": "Hola Nico.",
            "created_at": "2026-12-19T20:00:00+00:00",
            "embeddings": [],
            "learning": null,
        }))
        .unwrap();

        assert_eq!(message.role, ChatRole::Assistant);
        assert!(message.embeddings.is_empty());
        assert!(message.learning.is_none());
    }

    #[test]
    fn deserializes_skipped_learning_result() {
        let learning: LearningMetadata = serde_json::from_value(json!({
            "outcome": "SKIPPED",
            "observation_id": null,
            "processed_at": "2026-12-19T20:00:00+00:00",
        }))
        .unwrap();

        assert_eq!(learning.outcome, LearningOutcome::Skipped);
        assert!(learning.observation_id.is_none());
    }

    #[test]
    fn rejects_unknown_learning_outcome() {
        let result = serde_json::from_value::<LearningMetadata>(json!({
            "outcome": "UNKNOWN",
            "observation_id": null,
            "processed_at": "2026-12-19T20:00:00+00:00",
        }));

        assert!(result.is_err());
    }

    #[test]
    fn deserializes_empty_inspection_page() {
        let page: EpisodicInspectionPage = serde_json::from_value(json!({
            "user_id": "test-user",
            "total": 0,
            "messages": [],
            "next_before_id": null,
        }))
        .unwrap();

        assert_eq!(page.total, 0);
        assert!(page.messages.is_empty());
        assert!(page.next_before_id.is_none());
    }
}

#[cfg(test)]
mod semantic_tests {

    use super::*;

    #[test]
    fn deserializes_semantic_inspection_page() {
        let page: SemanticInspectionPage = serde_json::from_value(json!({
            "user_id": "nico",
            "total": 1,
            "observations": [
                {
                    "id": 6,
                    "content": "El usuario se llama Álvaro.",
                    "created_at": "2026-12-19T20:00:00+00:00",
                    "embeddings": [
                        {
                            "model": "bge-m3",
                            "dimensions": 1024,
                            "created_at": "2026-12-19T20:00:01+00:00"
                        }
                    ],
                    "evidence_count": 1,
                    "learning_source": {
                        "message_id": 19,
                        "processed_at": "2026-12-19T20:00:00+00:00"
                    }
                }
            ],
            "next_before_id": null
        }))
        .unwrap();

        assert_eq!(page.user_id, "nico");
        assert_eq!(page.total, 1);
        assert!(page.next_before_id.is_none());

        let observation = &page.observations[0];

        assert_eq!(observation.id, 6);
        assert_eq!(observation.evidence_count, 1);
        assert_eq!(observation.embeddings[0].dimensions, 1024);

        let source = observation.learning_source.as_ref().unwrap();

        assert_eq!(source.message_id, 19);
    }

    #[test]
    fn deserializes_observation_without_learning_source() {
        let observation: SemanticInspectionEntry = serde_json::from_value(json!({
            "id": 1,
            "content": "Test observation",
            "created_at": "2026-12-19T20:00:00+00:00",
            "embeddings": [],
            "evidence_count": 0,
            "learning_source": null
        }))
        .unwrap();

        assert!(observation.learning_source.is_none());
        assert!(observation.embeddings.is_empty());
        assert_eq!(observation.evidence_count, 0);
    }

    fn example_evidence_page() -> EvidencePage {
        serde_json::from_value(json!({
            "user_id": "nico",
            "observation_id": 6,
            "total": 2,
            "messages": [
                {
                    "id": 19,
                    "role": "user",
                    "content": "Me llamo Álvaro.",
                    "created_at": "2026-12-19T20:00:00+00:00"
                }
            ],
            "next_after_id": 19
        }))
        .unwrap()
    }

    #[test]
    fn deserializes_evidence_page() {
        let page = example_evidence_page();

        assert_eq!(page.user_id, "nico");
        assert_eq!(page.observation_id, 6);
        assert_eq!(page.total, 2);
        assert_eq!(page.next_after_id, Some(19));

        let message = &page.messages[0];

        assert_eq!(message.id, 19);
        assert_eq!(message.role, ChatRole::User);
        assert_eq!(message.content, "Me llamo Álvaro.");
    }

    #[test]
    fn validates_evidence_response_identity() {
        let page = example_evidence_page();

        assert!(validate_evidence_response("nico", 6, &page,).is_ok());
    }

    #[test]
    fn rejects_evidence_response_for_different_user() {
        let page = example_evidence_page();

        assert!(validate_evidence_response("pablo", 6, &page,).is_err());
    }

    #[test]
    fn rejects_evidence_response_for_different_observation() {
        let page = example_evidence_page();

        assert!(validate_evidence_response("nico", 7, &page,).is_err());
    }
}
