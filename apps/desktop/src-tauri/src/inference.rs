use serde::{Deserialize, Serialize};
use serde_json::json;

use std::collections::HashSet;

use tauri::AppHandle;

use super::request_core;

const SCHEMA_VERSION: u32 = 1;

const MAX_SAFE_INTEGER: u64 = 9_007_199_254_740_991;

#[derive(Debug, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum ThinkingControl {
    Boolean(bool),
    Level(String),
    Default(()),
}

impl ThinkingControl {
    fn is_valid(&self) -> bool {
        match self {
            Self::Level(value) => {
                matches!(value.as_str(), "low" | "medium" | "high")
            }
            _ => true,
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct ThinkingCapabilities {
    values: Vec<ThinkingControl>,
    default: ThinkingControl,
}

#[derive(Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "provider", rename_all = "snake_case", deny_unknown_fields)]
pub enum InferenceConfig {
    Ollama {
        schema_version: u32,
        model: String,
        host: String,
        think: ThinkingControl,
        num_ctx: u64,
        keep_alive: String,
        conversation_temperature: f64,
        learning_temperature: f64,
        learning_num_predict: u64,
    },
    Gemini {
        schema_version: u32,
        model: String,
        conversation_temperature: f64,
        learning_temperature: f64,
    },
}

#[derive(Debug, Serialize, Deserialize)]
pub struct InferenceSettingsStatus {
    active: InferenceConfig,
    saved: InferenceConfig,
    restart_required: bool,
}

#[derive(Debug, Serialize, Deserialize)]
struct InstalledModel {
    name: String,
    size_bytes: Option<u64>,
    parameter_size: Option<String>,
    quantization: Option<String>,
    capabilities: Vec<String>,
    selectable: bool,
    thinking: Option<ThinkingCapabilities>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ModelCatalog {
    provider: String,
    host: String,
    models: Vec<InstalledModel>,
}

fn validate_config(config: &InferenceConfig) -> Result<(), String> {
    let (version, model) = match config {
        InferenceConfig::Ollama {
            schema_version,
            model,
            think,
            num_ctx,
            learning_num_predict,
            ..
        } => {
            if !think.is_valid() {
                return Err("Invalid thinking configuration".into());
            }

            if *num_ctx == 0
                || *num_ctx > MAX_SAFE_INTEGER
                || *learning_num_predict == 0
                || *learning_num_predict > MAX_SAFE_INTEGER
            {
                return Err("Invalid inference token limits".into());
            }

            (*schema_version, model)
        }

        InferenceConfig::Gemini {
            schema_version,
            model,
            ..
        } => (*schema_version, model),
    };

    if version != SCHEMA_VERSION {
        return Err("Unsupported inference configuration schema".into());
    }

    if model.trim().is_empty() {
        return Err("Inference model identifier is empty".into());
    }

    Ok(())
}

fn validate_settings(response: &InferenceSettingsStatus) -> Result<(), String> {
    validate_config(&response.active)?;
    validate_config(&response.saved)?;

    let expected_restart = response.active != response.saved;

    if response.restart_required != expected_restart {
        return Err("Inconsistent inference restart status".into());
    }

    Ok(())
}

fn validate_catalog(response: &ModelCatalog) -> Result<(), String> {
    if response.provider != "ollama" {
        return Err("Unsupported model catalog provider".into());
    }

    if response.host.trim().is_empty() {
        return Err("Model catalog host is empty".into());
    }

    let mut names = HashSet::new();

    for model in &response.models {
        if model.name.trim().is_empty() {
            return Err("Invalid model identifier".into());
        }

        if !names.insert(model.name.as_str()) {
            return Err("Duplicate model in catalog".into());
        }

        if let Some(size) = model.size_bytes {
            if size > MAX_SAFE_INTEGER {
                return Err("Model size exceeds supported range".into());
            }
        }

        if let Some(thinking) = &model.thinking {
            if thinking.values.is_empty()
                || !thinking.values.contains(&thinking.default)
                || thinking
                    .values
                    .iter()
                    .any(|value| !value.is_valid() || matches!(value, ThinkingControl::Default(_)))
                || thinking
                    .values
                    .iter()
                    .enumerate()
                    .any(|(index, value)| thinking.values[..index].contains(value))
            {
                return Err("Invalid model thinking metadata".into());
            }
        }

        if model.selectable && !model.capabilities.iter().any(|value| value == "completion") {
            return Err("Non-conversational model is selectable".into());
        }
    }

    Ok(())
}

#[tauri::command]
pub async fn inference_settings_get(
    app: AppHandle,
    user_id: String,
) -> Result<InferenceSettingsStatus, String> {
    let response: InferenceSettingsStatus = request_core(
        app,
        "inference.settings.get",
        json!({
            "user_id": user_id,
        }),
        None,
    )
    .await?;

    validate_settings(&response)?;

    Ok(response)
}

#[tauri::command]
pub async fn inference_settings_update(
    app: AppHandle,
    user_id: String,
    config: InferenceConfig,
) -> Result<InferenceSettingsStatus, String> {
    validate_config(&config)?;

    let response: InferenceSettingsStatus = request_core(
        app,
        "inference.settings.update",
        json!({
            "user_id": user_id,
            "config": &config,
        }),
        None,
    )
    .await?;

    validate_settings(&response)?;

    if response.saved != config {
        return Err("Saved configuration does not match request".into());
    }

    Ok(response)
}

#[tauri::command]
pub async fn inference_models_list(
    app: AppHandle,
    user_id: String,
) -> Result<ModelCatalog, String> {
    let response: ModelCatalog = request_core(
        app,
        "inference.models.list",
        json!({
            "user_id": user_id,
        }),
        None,
    )
    .await?;

    validate_catalog(&response)?;

    Ok(response)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn example_config() -> Value {
        json!({
            "schema_version": 1,
            "provider": "ollama",
            "model": "gemma4:12b",
            "host": "http://localhost:11434",
            "think": false,
            "num_ctx": 8192,
            "keep_alive": "10m",
            "conversation_temperature": 0.7,
            "learning_temperature": 0.0,
            "learning_num_predict": 2048,
        })
    }

    fn example_catalog() -> Value {
        json!({
            "provider": "ollama",
            "host": "http://localhost:11434",
            "models": [
                {
                    "name": "gemma4:12b",
                    "size_bytes": 8021618941_u64,
                    "parameter_size": "11.9B",
                    "quantization": "Q4_K_M",
                    "capabilities": [
                        "completion",
                        "thinking"
                    ],
                    "selectable": true
                },
                {
                    "name": "bge-m3:latest",
                    "size_bytes": 1157672605_u64,
                    "parameter_size": "566.70M",
                    "quantization": "F16",
                    "capabilities": ["embedding"],
                    "selectable": false
                }
            ]
        })
    }

    #[test]
    fn deserializes_ollama_configuration() {
        let config: InferenceConfig = serde_json::from_value(example_config()).unwrap();

        assert!(validate_config(&config).is_ok());

        let serialized = serde_json::to_value(config).unwrap();

        assert_eq!(serialized, example_config());
    }

    #[test]
    fn deserializes_gemini_configuration() {
        let config: InferenceConfig = serde_json::from_value(json!({
            "schema_version": 1,
            "provider": "gemini",
            "model": "custom-model",
            "conversation_temperature": 0.7,
            "learning_temperature": 0.0
        }))
        .unwrap();

        assert!(validate_config(&config).is_ok());
    }

    #[test]
    fn rejects_unknown_provider() {
        let mut source = example_config();

        source["provider"] = json!("unknown");

        let result = serde_json::from_value::<InferenceConfig>(source);

        assert!(result.is_err());
    }

    #[test]
    fn rejects_unsupported_configuration_schema() {
        let mut source = example_config();

        source["schema_version"] = json!(2);

        let config: InferenceConfig = serde_json::from_value(source).unwrap();

        assert!(validate_config(&config).is_err());
    }

    #[test]
    fn rejects_unknown_configuration_fields() {
        let mut source = example_config();

        source["api_key"] = json!("unexpected");

        let result = serde_json::from_value::<InferenceConfig>(source);

        assert!(result.is_err());
    }

    #[test]
    fn validates_pending_restart() {
        let active = example_config();

        let mut saved = example_config();

        saved["model"] = json!("qwen3:14b");

        let response: InferenceSettingsStatus = serde_json::from_value(json!({
            "active": active,
            "saved": saved,
            "restart_required": true
        }))
        .unwrap();

        assert!(validate_settings(&response).is_ok());
    }

    #[test]
    fn rejects_inconsistent_restart_status() {
        let response: InferenceSettingsStatus = serde_json::from_value(json!({
            "active": example_config(),
            "saved": example_config(),
            "restart_required": true
        }))
        .unwrap();

        assert!(validate_settings(&response).is_err());
    }

    #[test]
    fn deserializes_model_catalog() {
        let catalog: ModelCatalog = serde_json::from_value(example_catalog()).unwrap();

        assert!(validate_catalog(&catalog).is_ok());

        assert_eq!(catalog.models.len(), 2);

        assert!(catalog.models[0].selectable);

        assert!(!catalog.models[1].selectable);
    }

    #[test]
    fn deserializes_unknown_model_size() {
        let mut source = example_catalog();

        source["models"][0]["size_bytes"] = Value::Null;

        let catalog: ModelCatalog = serde_json::from_value(source).unwrap();

        assert!(validate_catalog(&catalog).is_ok());

        assert_eq!(catalog.models[0].size_bytes, None);
    }

    #[test]
    fn rejects_selectable_embedding_model() {
        let mut source = example_catalog();

        source["models"][1]["selectable"] = json!(true);

        let catalog: ModelCatalog = serde_json::from_value(source).unwrap();

        assert!(validate_catalog(&catalog).is_err());
    }

    #[test]
    fn rejects_duplicate_model_names() {
        let mut source = example_catalog();

        source["models"][1]["name"] = json!("gemma4:12b");

        let catalog: ModelCatalog = serde_json::from_value(source).unwrap();

        assert!(validate_catalog(&catalog).is_err());
    }

    #[test]
    fn rejects_unsafe_javascript_integer() {
        let mut source = example_config();

        source["num_ctx"] = json!(MAX_SAFE_INTEGER + 1);

        let config: InferenceConfig = serde_json::from_value(source).unwrap();

        assert!(validate_config(&config).is_err());
    }
}
