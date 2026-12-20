import { useCallback, useState } from "react";

import type { UserSummary } from
  "../../ipc/application";

import {
  getSemanticMemory,
  type SemanticInspectionEntry,
  type SemanticInspectionPage,
} from "../../ipc/inspection";

import { useInspectionPagination } from
  "../../application/useInspectionPagination";

import { SemanticEvidencePanel } from
  "./SemanticEvidencePanel";


type SemanticInspectorPanelProps = {
  user: UserSummary | null;
  disabled: boolean;
};


function readNextCursor(
  page: SemanticInspectionPage,
) {

  return page.next_before_id;
}


export function SemanticInspectorPanel({
  user,
  disabled,
}: SemanticInspectorPanelProps) {

  const userId = user?.id ?? null;

  const [selected, setSelected] =
    useState<SemanticInspectionEntry | null>(null);


  const loader = useCallback(
    (cursor: number | null) => {

      if (!userId) {

        return Promise.reject(
          new Error("No active user"),
        );
      }

      return getSemanticMemory(
        userId,
        25,
        cursor,
      );
    },
    [userId],
  );

  const inspector = useInspectionPagination(
    userId ? loader : null,
    readNextCursor,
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


  if (selected) {

    return (
      <SemanticEvidencePanel
        key={selected.id}
        userId={user.id}
        observation={selected}
        disabled={disabled}
        onBack={() => setSelected(null)}
      />
    );
  }


  return (
    <section className="inspection-panel">

      <header className="inspection-header">

        <div>
          <h3>Semantic Memory</h3>

          <span className="inspection-user">
            {user.display_name}
          </span>
        </div>

        <button
          type="button"
          disabled={loading || disabled}
          onClick={inspector.refresh}
        >
          Refresh
        </button>

      </header>

      {state.status === "ready" && (

        <span className="inspection-total">
          {state.page.total} observations
        </span>

      )}


      <div className="inspection-results">

        {loading && (

          <p className="inspection-notice" role="status">
            Loading semantic memory...
          </p>

        )}

        {state.status === "blocked" && (

          <p className="inspection-notice">
            Waiting for the core...
          </p>

        )}

        {state.status === "error" && (

          <p className="inspection-error" role="alert">
            {state.message}
          </p>

        )}

        {state.status === "ready" && (

          <>

            {state.page.observations.length === 0 && (

              <p className="inspection-notice">
                No observations recorded.
              </p>

            )}

            {state.page.observations.map((observation) => (

              <article
                className="inspection-entry"
                key={observation.id}
              >

                <header className="inspection-entry-header">

                  <span className="semantic-observation-id">
                    Observation #{observation.id}
                  </span>

                  <time dateTime={observation.created_at}>
                    {new Date(
                      observation.created_at,
                    ).toLocaleString()}
                  </time>

                </header>

                <p className="inspection-entry-content">
                  {observation.content}
                </p>

                <div className="inspection-metadata">

                  {observation.embeddings.length === 0
                    ? (
                      <span className="inspection-badge warning">
                        No embeddings
                      </span>
                    )
                    : observation.embeddings.map((embedding) => (

                      <span
                        className="inspection-badge indexed"
                        key={embedding.model}
                      >
                        {embedding.model} · {embedding.dimensions}d
                      </span>

                    ))}

                </div>

                <div className="inspection-learning">

                  {observation.learning_source ? (

                    <span>
                      Learned from message #
                      {observation.learning_source.message_id}
                    </span>

                  ) : (

                    <span>
                      No learning source recorded
                    </span>

                  )}

                </div>


                <button
                  className="semantic-evidence-button"
                  type="button"
                  disabled={disabled}
                  onClick={() => setSelected(observation)}
                >
                  View evidence ({observation.evidence_count}) ›
                </button>

              </article>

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
            || !inspector.canPrevious
          }
          onClick={inspector.previous}
        >
          ‹ Newer
        </button>

        <span>Page {inspector.pageNumber}</span>

        <button
          type="button"
          disabled={
            disabled
            || loading
            || !inspector.canNext
          }
          onClick={inspector.next}
        >
          Older ›
        </button>

      </footer>

    </section>
  );
}