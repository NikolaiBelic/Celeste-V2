import {
  useEffect,
  useRef,
  useState,
  type FormEvent,
} from "react";

import type {
  ChatController,
} from "../../application/useChat";

import type {
  UserSummary,
} from "../../ipc/application";

import "./ChatPanel.css";
import { MarkdownContent } from "../markdown/MarkdownContent";

type ChatPanelProps = {
  chat: ChatController;
  user: UserSummary | null;
  disabled: boolean;
  isActive: boolean;
};

export function ChatPanel({
  chat,
  user,
  disabled,
  isActive,
}: ChatPanelProps) {

  const [draft, setDraft] = useState("");

  const bottomRef = useRef<HTMLDivElement>(null);

  const { state } = chat;

useEffect(() => {

  if (!isActive) {
    return;
  }

  bottomRef.current?.scrollIntoView({
    block: "end",
    inline: "nearest",
  });

}, [state, isActive]);

  function handleSubmit(
    event: FormEvent<HTMLFormElement>,
  ) {

    event.preventDefault();

    const message = draft.trim();

    if (
      disabled
      || !chat.canSend
      || !message
    ) {
      return;
    }

    setDraft("");

    void chat.send(message);
  }


  if (!user) {

    return (
      <section className="chat-panel">
        <p className="chat-empty">
          Select a user in the System tab to start chatting.
        </p>
      </section>
    );
  }


  return (
    <section className="chat-panel">

      <header className="chat-header">

        <div>

          <h3>Conversation</h3>

          <span className="chat-user">
            {user.display_name}
          </span>

        </div>

        <button
          type="button"
          className="chat-refresh"
          disabled={
            disabled
            || state?.status === "loading"
            || state?.status === "sending"
          }
          onClick={() => void chat.refresh()}
        >
          Refresh
        </button>

      </header>

      <div className="chat-messages">

        {(!state || state.status === "loading") && (

          <p className="chat-empty" role="status">
            Loading conversation...
          </p>

        )}

        {state?.status === "ready"
          && state.messages.length === 0 && (

            <p className="chat-empty">
              No messages yet.
            </p>

          )}

        {state?.messages.map((message) => (

          <article
            className={`chat-message ${message.role}`}
            key={message.id}
          >

            <span className="chat-message-author">
              {message.role === "user"
                ? user.display_name
                : "Celeste"}
            </span>

            <div className="chat-message-content">

              {message.role === "assistant" ? (
                <MarkdownContent content={message.content} />
              ) : (
                <p className="chat-plain-text">
                  {message.content}
                </p>
              )}

            </div>

          </article>

        ))}

        {state?.pendingMessage && (

          <article className="chat-message user pending">

            <span className="chat-message-author">
              {state.status === "error"
                ? "Unconfirmed message"
                : user.display_name}
            </span>

            <div className="chat-message-content">
              <p className="chat-plain-text">
                {state.pendingMessage}
              </p>
            </div>

          </article>

        )}

        {state?.status === "sending" && (

          <p className="chat-thinking" role="status">
            Celeste is thinking...
          </p>

        )}

        {state?.status === "error" && (

          <div className="chat-error" role="alert">

            <strong>Conversation status unavailable</strong>

            <p>{state.error}</p>

            <p>Refresh the history before sending again.</p>

          </div>

        )}

        <div ref={bottomRef} />

      </div>


      <form
        className="chat-composer"
        onSubmit={handleSubmit}
      >

        <textarea
          aria-label="Message to Celeste"
          placeholder="Write to Celeste..."
          value={draft}
          disabled={disabled || !chat.canSend}
          onChange={(event) => {
            setDraft(event.target.value);
          }}
          rows={3}
        />

        <button
          type="submit"
          disabled={
            disabled
            || !chat.canSend
            || !draft.trim()
          }
        >
          Send
        </button>

      </form>

    </section>
  );
}