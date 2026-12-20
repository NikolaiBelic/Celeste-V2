import { invoke } from "@tauri-apps/api/core";

import type {
  ChatRole,
  ChatMessage,
} from "./chat";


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

export type LearningSource = {
  message_id: number;
  processed_at: string;
};


export type SemanticInspectionEntry = {
  id: number;
  content: string;
  created_at: string;
  embeddings: EmbeddingMetadata[];
  evidence_count: number;
  learning_source: LearningSource | null;
};


export type SemanticInspectionPage = {
  user_id: string;
  total: number;
  observations: SemanticInspectionEntry[];
  next_before_id: number | null;
};


export type EvidencePage = {
  user_id: string;
  observation_id: number;
  total: number;
  messages: ChatMessage[];
  next_after_id: number | null;
};


export async function getSemanticMemory(
  userId: string,
  limit = 25,
  beforeId: number | null = null,
): Promise<SemanticInspectionPage> {

  const response = await invoke<SemanticInspectionPage>(
    "memory_semantic_list",
    {
      userId,
      limit,
      beforeId,
    },
  );

  if (response.user_id !== userId) {
    throw new Error(
      "Semantic response does not match expected user",
    );
  }

  return response;
}


export async function getSemanticEvidence(
  userId: string,
  observationId: number,
  limit = 25,
  afterId: number | null = null,
): Promise<EvidencePage> {

  const response = await invoke<EvidencePage>(
    "memory_semantic_evidence",
    {
      userId,
      observationId,
      limit,
      afterId,
    },
  );

  if (
    response.user_id !== userId
    || response.observation_id !== observationId
  ) {
    throw new Error(
      "Evidence response does not match expected identity",
    );
  }

  return response;
}