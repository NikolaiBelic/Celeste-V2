use serde_json::{json, Value};

use super::inference::ThinkingControl;
use std::collections::HashMap;
use tauri::AppHandle;

use super::{request_core, validate_response_user};

fn validate_user(response: &Value, user_id: &str) -> Result<(), String> {
    let actual = response["user_id"]
        .as_str()
        .ok_or("Missing experiment user")?;

    validate_response_user(user_id, actual)
}

fn validate_document(response: &Value, user_id: &str, experiment_id: &str) -> Result<(), String> {
    validate_user(response, user_id)?;

    if response["schema_version"].as_u64() != Some(1) {
        return Err("Unsupported experiment schema".into());
    }

    if response["experiment_id"].as_str() != Some(experiment_id) {
        return Err("Experiment identity mismatch".into());
    }

    let source = &response["source"];

    validate_user(source, user_id)?;

    let results = response["results"]
        .as_array()
        .ok_or("Missing experiment results")?;

    if results.is_empty() {
        return Err("Empty experiment results".into());
    }

    for result in results {
        validate_user(result, user_id)?;

        for field in ["run_id", "turn_id", "call_id"] {
            let expected = source[field].as_str().ok_or("Missing source identity")?;

            if result[field].as_str() != Some(expected) {
                return Err("Experiment result identity mismatch".into());
            }
        }

        match result["status"].as_str() {
            Some("completed") | Some("failed") => {}
            _ => return Err("Invalid experiment result status".into()),
        }
    }

    Ok(())
}

#[tauri::command]
pub async fn lab_experiments_run(
    app: AppHandle,
    user_id: String,
    run_id: String,
    turn_id: String,
    call_id: String,
    models: Vec<String>,
    thinking_by_model: Option<HashMap<String, ThinkingControl>>,
) -> Result<Value, String> {
    let mut params = json!({
        "user_id": &user_id,
        "run_id": run_id,
        "turn_id": turn_id,
        "call_id": call_id,
        "models": models,
    });

    if let Some(thinking) = thinking_by_model {
        params["thinking_by_model"] =
            serde_json::to_value(thinking).map_err(|error| error.to_string())?;
    }

    let response: Value = request_core(app, "lab.experiments.run", params, None).await?;

    validate_user(&response, &user_id)?;

    if response["experiment_id"].as_str().is_none() {
        return Err("Missing experiment identifier".into());
    }

    if response["completed_count"].as_u64().is_none() || response["failed_count"].as_u64().is_none()
    {
        return Err("Invalid comparison counts".into());
    }

    Ok(response)
}

#[tauri::command]
pub async fn lab_experiments_get(
    app: AppHandle,
    user_id: String,
    experiment_id: String,
) -> Result<Value, String> {
    let response: Value = request_core(
        app,
        "lab.experiments.get",
        json!({
            "user_id": &user_id,
            "experiment_id": &experiment_id,
        }),
        None,
    )
    .await?;

    validate_document(&response, &user_id, &experiment_id)?;

    Ok(response)
}

#[tauri::command]
pub async fn lab_experiments_list(
    app: AppHandle,
    user_id: String,
    limit: u32,
    before_experiment_id: Option<String>,
) -> Result<Value, String> {
    let response: Value = request_core(
        app,
        "lab.experiments.list",
        json!({
            "user_id": &user_id,
            "limit": limit,
            "before_experiment_id": before_experiment_id,
        }),
        None,
    )
    .await?;

    validate_user(&response, &user_id)?;

    if response["experiments"].as_array().is_none() || response["total_count"].as_u64().is_none() {
        return Err("Invalid experiment page".into());
    }

    Ok(response)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn document() -> Value {
        json!({
            "schema_version": 1,
            "user_id": "nico",
            "experiment_id": "experiment",
            "source": {
                "user_id": "nico",
                "run_id": "run",
                "turn_id": "turn",
                "call_id": "call"
            },
            "results": [{
                "user_id": "nico",
                "run_id": "run",
                "turn_id": "turn",
                "call_id": "call",
                "status": "completed"
            }]
        })
    }

    #[test]
    fn validates_experiment_document() {
        assert!(validate_document(&document(), "nico", "experiment").is_ok());
    }

    #[test]
    fn rejects_different_user() {
        let mut value = document();

        value["results"][0]["user_id"] = json!("pablo");

        assert!(validate_document(&value, "nico", "experiment").is_err());
    }

    #[test]
    fn rejects_different_source_call() {
        let mut value = document();

        value["results"][0]["call_id"] = json!("other");

        assert!(validate_document(&value, "nico", "experiment").is_err());
    }

    #[test]
    fn rejects_unknown_schema() {
        let mut value = document();

        value["schema_version"] = json!(2);

        assert!(validate_document(&value, "nico", "experiment").is_err());
    }
}
