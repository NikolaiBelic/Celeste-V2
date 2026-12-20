import { invoke } from "@tauri-apps/api/core";

import type { ChatRole } from "./chat";


export type LearningOutcome =
  | "LEARNED"
  | "SKIPPED";


export type EmbeddingMetadata = {
  model: string;
  dimensions: number;
  created_at: string;
};


export type LearningMetadata = {
  outcome: LearningOutcome;
  observation_id: number | null;
  processed_at: string;
};


export type EpisodicInspectionEntry = {
  id: number;
  role: ChatRole;
  content: string;
  created_at: string;
  embeddings: EmbeddingMetadata[];
  learning: LearningMetadata | null;
};


export type EpisodicInspectionPage = {
  user_id: string;
  total: number;
  messages: EpisodicInspectionEntry[];
  next_before_id: number | null;
};


export type EpisodicInspectionOptions = {
  limit?: number;
  beforeId?: number | null;
  role?: ChatRole | null;
};


export async function getEpisodicMemory(
  userId: string,
  options: EpisodicInspectionOptions = {},
): Promise<EpisodicInspectionPage> {

  const response = await invoke<EpisodicInspectionPage>(
    "memory_episodic_list",
    {
      userId,
      limit: options.limit ?? 50,
      beforeId: options.beforeId ?? null,
      role: options.role ?? null,
    },
  );

  if (response.user_id !== userId) {
    throw new Error(
      "Inspection response does not match expected user",
    );
  }

  return response;
}