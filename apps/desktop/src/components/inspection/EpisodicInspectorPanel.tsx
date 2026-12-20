import { useEpisodicInspection } from
  "../../application/useEpisodicInspection";

import type { UserSummary } from
  "../../ipc/application";

import type { EpisodicInspectionEntry } from
  "../../ipc/inspection";

import "./EpisodicInspectorPanel.css";


type EpisodicInspectorPanelProps = {
  user: UserSummary | null;
  disabled: boolean;
};


function formatDate(value: string): string {

  const date = new Date(value);

  if (Number.isNaN(date.getTime())) {
    return value;
  }

  return date.toLocaleString();
}


function EpisodicEntry({
  entry,
}: {
  entry: EpisodicInspectionEntry;
}) {

  return (
    <article className="inspection-entry">

      <header className="inspection-entry-header">

        <span className={`inspection-role ${entry.role}`}>
          #{entry.id} · {entry.role}
        </span>

        <time dateTime={entry.created_at}>
          {formatDate(entry.created_at)}
        </time>

      </header>

      <p className="inspection-entry-content">
        {entry.content}
      </p>

      <div className="inspection-metadata">

        {entry.embeddings.length === 0 ? (

          <span className="inspection-badge warning">
            No embeddings
          </span>

        ) : (

          entry.embeddings.map((embedding) => (

            <span
              className="inspection-badge indexed"
              key={embedding.model}
              title={formatDate(embedding.created_at)}
            >
              {embedding.model} · {embedding.dimensions}d
            </span>

          ))

        )}

      </div>

      <div className="inspection-learning">

        {entry.role === "assistant" ? (

          <span>Learning not applicable</span>

        ) : entry.learning === null ? (

          <span>No learning result recorded</span>

        ) : (

          <>

            <span
              className={`inspection-badge ${
                entry.learning.outcome.toLowerCase()
              }`}
            >
              {entry.learning.outcome}
            </span>

            {entry.learning.observation_id !== null && (

              <span>
                Observation #{entry.learning.observation_id}
              </span>

            )}

            <time dateTime={entry.learning.processed_at}>
              {formatDate(entry.learning.processed_at)}
            </time>

          </>

        )}

      </div>

    </article>
  );
}


export function EpisodicInspectorPanel({
  user,
  disabled,
}: EpisodicInspectorPanelProps) {

  const inspector = useEpisodicInspection(
    user?.id ?? null,
    !disabled,
  );

  const { state } = inspector;

  const loading = state.status === "loading";


  if (!user) {

    return (
      <section className="inspection-panel">
        <p className="inspection-notice">
          Select a user to inspect their memory.
        </p>
      </section>
    );
  }


  return (
    <section className="inspection-panel">

      <header className="inspection-header">

        <div>

          <h3>Episodic Memory</h3>

          <span className="inspection-user">
            {user.display_name}
          </span>

        </div>

        <button
          type="button"
          disabled={disabled || loading}
          onClick={inspector.refresh}
        >
          Refresh
        </button>

      </header>


      <div className="inspection-toolbar">

        <label>

          Role

          <select
            value={inspector.role ?? "all"}
            disabled={disabled || loading}
            onChange={(event) => {

              const role = event.target.value;

              inspector.selectRole(
                role === "user" || role === "assistant"
                  ? role
                  : null,
              );
            }}
          >
            <option value="all">All messages</option>
            <option value="user">User</option>
            <option value="assistant">Assistant</option>
          </select>

        </label>

        {state.status === "ready" && (

          <span className="inspection-total">
            {state.page.total} messages
          </span>

        )}

      </div>


      <div className="inspection-results">

        {state.status === "loading" && (

          <p className="inspection-notice" role="status">
            Loading episodic memory...
          </p>

        )}

        {state.status === "blocked" && (

          <p className="inspection-notice" role="status">
            Waiting for the core to finish its operation...
          </p>

        )}

        {state.status === "error" && (

          <p className="inspection-error" role="alert">
            {state.message}
          </p>

        )}

        {state.status === "ready" && (

          <>

            {state.page.messages.length === 0 && (

              <p className="inspection-notice">
                No messages found.
              </p>

            )}

            {state.page.messages.map((entry) => (

              <EpisodicEntry
                key={entry.id}
                entry={entry}
              />

            ))}

          </>

        )}

      </div>


      <footer className="inspection-pagination">

        <button
          type="button"
          disabled={
            disabled
            || loading
            || !inspector.canLoadNewer
          }
          onClick={inspector.loadNewer}
        >
          ‹ Newer
        </button>

        <span>Page {inspector.pageNumber}</span>

        <button
          type="button"
          disabled={
            disabled
            || loading
            || !inspector.canLoadOlder
          }
          onClick={inspector.loadOlder}
        >
          Older ›
        </button>

      </footer>

    </section>
  );
}