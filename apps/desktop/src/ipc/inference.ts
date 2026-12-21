import { invoke } from "@tauri-apps/api/core";

export type ThinkingLevel =
  | "low"
  | "medium"
  | "high";

export type ThinkingControl =
  | boolean
  | ThinkingLevel
  | null;

export type ThinkingCapabilities = {
  values: (boolean | ThinkingLevel)[];
  default: boolean | ThinkingLevel;
};

export type OllamaInferenceConfig = {
  schema_version: 1;
  provider: "ollama";
  model: string;
  host: string;
  think: ThinkingControl;
  num_ctx: number;
  keep_alive: string;
  conversation_temperature: number;
  learning_temperature: number;
  learning_num_predict: number;
};

export type GeminiInferenceConfig = {
  schema_version: 1;
  provider: "gemini";
  model: string;
  conversation_temperature: number;
  learning_temperature: number;
};

export type InferenceConfig =
  | OllamaInferenceConfig
  | GeminiInferenceConfig;

export type InferenceSettingsStatus = {
  active: InferenceConfig;
  saved: InferenceConfig;
  restart_required: boolean;
};

export type InstalledModel = {
  name: string;
  size_bytes: number | null;
  parameter_size: string | null;
  quantization: string | null;
  capabilities: string[];
  selectable: boolean;
  thinking?: ThinkingCapabilities | null;
};

export type ModelCatalog = {
  provider: "ollama";
  host: string;
  models: InstalledModel[];
};

export async function getInferenceSettings(
  userId: string,
): Promise<InferenceSettingsStatus> {

  return invoke<InferenceSettingsStatus>(
    "inference_settings_get",
    { userId },
  );
}

export async function updateInferenceSettings(
  userId: string,
  config: InferenceConfig,
): Promise<InferenceSettingsStatus> {

  return invoke<InferenceSettingsStatus>(
    "inference_settings_update",
    {
      userId,
      config,
    },
  );
}

export async function listInferenceModels(
  userId: string,
): Promise<ModelCatalog> {

  return invoke<ModelCatalog>(
    "inference_models_list",
    { userId },
  );
}
