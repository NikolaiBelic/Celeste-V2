import { invoke } from "@tauri-apps/api/core";


export type CognitiveTurnStatus =
  | "incomplete"
  | "completed"
  | "failed"
  | "cancelled";


export type CognitiveLearningStatus =
  | "unknown"
  | "pending"
  | "disabled"
  | "learned"
  | "skipped"
  | "completed"
  | "failed"
  | "cancelled";


export type CognitiveTurnSummary = {
  turn_id: string;
  run_id: string;
  first_event_at: string;
  started_at: string | null;
  message_preview: string | null;
  status: CognitiveTurnStatus;
  learning_status: CognitiveLearningStatus;
  user_message_id: number | null;
  assistant_message_id: number | null;
  event_count: number;
  duration_ms: number | null;
  error_type: string | null;
};


export type CognitiveTurnPage = {
  user_id: string;
  total: number;
  turns: CognitiveTurnSummary[];
  next_before_turn_id: string | null;
  integrity_issues: number;
};


export type CognitiveRecord = {
  schema_version: number;
  run_id: string;
  turn_id: string;
  user_id: string;
  sequence: number;
  timestamp: string;
  event: string;
  payload: Record<string, unknown>;

  [key: string]: unknown;
};


export type CognitiveEvent = {
  index: number;
  record: CognitiveRecord;
};


export type CognitiveEventPage = {
  user_id: string;
  turn_id: string;
  total: number;
  events: CognitiveEvent[];
  next_after_index: number | null;
  integrity_issues: number;
};


export async function getCognitiveTurns(
  userId: string,
  limit = 20,
  beforeTurnId: string | null = null,
): Promise<CognitiveTurnPage> {

  const response = await invoke<CognitiveTurnPage>(
    "cognition_turns_list",
    {
      userId,
      limit,
      beforeTurnId,
    },
  );

  if (response.user_id !== userId) {

    throw new Error(
      "Cognitive response does not match expected user",
    );
  }

  return response;
}


export async function getCognitiveEvents(
  userId: string,
  turnId: string,
  limit = 10,
  afterIndex = 0,
): Promise<CognitiveEventPage> {

  const response = await invoke<CognitiveEventPage>(
    "cognition_turns_get",
    {
      userId,
      turnId,
      limit,
      afterIndex,
    },
  );

  if (
    response.user_id !== userId
    || response.turn_id !== turnId
  ) {

    throw new Error(
      "Cognitive response does not match expected identity",
    );
  }

  for (const event of response.events) {

    if (
      event.record.user_id !== userId
      || event.record.turn_id !== turnId
    ) {

      throw new Error(
        "Cognitive event does not match expected identity",
      );
    }
  }

  return response;
}