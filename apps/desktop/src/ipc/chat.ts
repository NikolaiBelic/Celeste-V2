import { invoke } from "@tauri-apps/api/core";


export type ChatRole =
  | "user"
  | "assistant";


export type ChatMessage = {
  id: number;
  role: ChatRole;
  content: string;
  created_at: string;
};


export type ChatHistoryResponse = {
  user_id: string;
  messages: ChatMessage[];
};


export type ChatResponse = {
  user_id: string;
  response: string;
};


export async function getChatHistory(
  userId: string,
  limit = 50,
): Promise<ChatHistoryResponse> {

  return invoke<ChatHistoryResponse>(
    "chat_history",
    {
      userId,
      limit,
    },
  );
}


export async function sendChatMessage(
  userId: string,
  message: string,
): Promise<ChatResponse> {

  return invoke<ChatResponse>(
    "chat_respond",
    {
      userId,
      message,
    },
  );
}