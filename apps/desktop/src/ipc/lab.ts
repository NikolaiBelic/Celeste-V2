import { invoke } from "@tauri-apps/api/core";

import type {
  ThinkingControl,
  ModelCatalog,
} from "./inference";

export type ExperimentSource = {
  run_id: string;
  turn_id: string;
  call_id: string;
  model: string;
  purpose: string;
  think: unknown;
};

export type LabEvent = {
  event: string;
  payload: Record<string, unknown>;
};

export type LabResult = {
  provider: string;
  model: string;
  purpose: string;
  status: "completed" | "failed";
  error_type: string | null;
  events: LabEvent[];
};

export type ExperimentSummary = {
  experiment_id: string;
  saved_at: string;
  user_message: string | null;
  original_model: string;
  purpose: string;
  models: {
    model: string;
    status: string;
  }[];
  completed_count: number;
  failed_count: number;
};

export type ExperimentPage = {
  user_id: string;
  total_count: number;
  experiments: ExperimentSummary[];
  next_before_experiment_id: string | null;
};

export type Experiment = {
  schema_version: number;
  experiment_id: string;
  user_id: string;
  saved_at: string;
  source: {
    request: {
      payload: Record<string, unknown>;
    };
    terminal: LabEvent | null;
  };
  results: LabResult[];
};

export type CognitiveTurn = {
  turn_id: string;
  run_id: string;
  message_preview: string | null;
  first_event_at: string;
};

export async function listExperiments(
  userId: string,
  beforeExperimentId: string | null = null,
) {
  return invoke<ExperimentPage>(
    "lab_experiments_list",
    {
      userId,
      limit: 20,
      beforeExperimentId,
    },
  );
}

export async function getExperiment(
  userId: string,
  experimentId: string,
) {
  return invoke<Experiment>(
    "lab_experiments_get",
    { userId, experimentId },
  );
}

export async function runExperiment(
  userId: string,
  source: ExperimentSource,
  models: string[],
  thinkingByModel: Record<string, ThinkingControl>,
) {
  return invoke<{
    user_id: string;
    experiment_id: string;
    completed_count: number;
    failed_count: number;
  }>("lab_experiments_run", {
    userId,
    runId: source.run_id,
    turnId: source.turn_id,
    callId: source.call_id,
    models,
    thinkingByModel,
  });
}

export async function listLabTurns(
  userId: string,
  beforeTurnId: string | null = null,
) {
  return invoke<{
    turns: CognitiveTurn[];
    next_before_turn_id: string | null;
  }>("cognition_turns_list", {
    userId,
    limit: 20,
    beforeTurnId,
  });
}

export async function listLabModels(userId: string) {
  const catalog = await invoke<ModelCatalog>(
    "inference_models_list",
    { userId },
  );

  return catalog.models.filter(
    (model) => model.selectable,
  );
}

export async function listReplaySources(
  userId: string,
  turnId: string,
): Promise<ExperimentSource[]> {
  const sources: ExperimentSource[] = [];

  let afterIndex = 0;

  while (true) {
    const page = await invoke<{
      next_after_index: number | null;
      events: {
        record: {
          run_id: string;
          turn_id: string;
          event: string;
          payload: Record<string, unknown>;
        };
      }[];
    }>("cognition_turns_get", {
      userId,
      turnId,
      limit: 10,
      afterIndex,
    });

    for (const { record } of page.events) {
      const payload = record.payload;

      if (
        record.event === "llm.request" &&
        payload.provider === "ollama" &&
        typeof payload.call_id === "string" &&
        typeof payload.purpose === "string" &&
        typeof payload.model === "string"
      ) {
        sources.push({
          run_id: record.run_id,
          turn_id: record.turn_id,
          call_id: payload.call_id,
          purpose: payload.purpose,
          model: payload.model,
          think: payload.think,
        });
      }
    }

    if (page.next_after_index === null) break;

    if (page.next_after_index <= afterIndex) {
      throw new Error("Invalid cognitive pagination");
    }

    afterIndex = page.next_after_index;
  }

  return sources;
}
