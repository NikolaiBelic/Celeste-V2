import {
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";

import {
  getChatHistory,
  sendChatMessage,
  type ChatMessage,
} from "../ipc/chat";


export type ChatState = {
  userId: string;
  status: "loading" | "ready" | "sending" | "error";
  messages: ChatMessage[];
  pendingMessage?: string;
  error?: string;
};


export function useChat(
  userId: string | null,
) {

  const [storedState, setStoredState] =
    useState<ChatState | null>(null);

  const generation = useRef(0);

  const inFlight = useRef(false);


  const execute = useCallback(
    async (message?: string): Promise<void> => {

      if (!userId || inFlight.current) {
        return;
      }

      inFlight.current = true;

      const currentGeneration = ++generation.current;

      setStoredState((previous) => ({
        userId,
        status: message === undefined
          ? "loading"
          : "sending",
        messages: previous?.userId === userId
          ? previous.messages
          : [],
        pendingMessage: message,
      }));

      try {

        if (message !== undefined) {

          const response = await sendChatMessage(
            userId,
            message,
          );

          if (response.user_id !== userId) {

            throw new Error(
              "Unexpected chat response user"
            );
          }
        }

        if (generation.current !== currentGeneration) {
          return;
        }

        const history = await getChatHistory(userId);

        if (history.user_id !== userId) {

          throw new Error(
            "Unexpected chat history user"
          );
        }

        if (generation.current === currentGeneration) {

          setStoredState({
            userId,
            status: "ready",
            messages: history.messages,
          });
        }

      } catch (error) {

        if (generation.current === currentGeneration) {

          setStoredState((previous) => ({
            userId,
            status: "error",
            messages: previous?.userId === userId
              ? previous.messages
              : [],
            pendingMessage: message,
            error: String(error),
          }));
        }

      } finally {

        if (generation.current === currentGeneration) {

          inFlight.current = false;
        }
      }
    },
    [userId],
  );


  const state =
    storedState?.userId === userId
      ? storedState
      : null;


  const refresh = useCallback(
    () => execute(),
    [execute],
  );


  const canSend =
    userId !== null
    && state?.status === "ready";


  const send = useCallback(
    (message: string) => {

      const normalized = message.trim();

      if (!normalized || !canSend) {
        return Promise.resolve();
      }

      return execute(normalized);
    },
    [execute, canSend],
  );


  useEffect(() => {

    if (userId) {

      void refresh();

    } else {

      setStoredState(null);
    }

    return () => {

      generation.current += 1;

      inFlight.current = false;
    };

  }, [userId, refresh]);


  return {
    state,
    canSend,
    isSending: state?.status === "sending",
    refresh,
    send,
  };
}


export type ChatController = ReturnType<typeof useChat>;