import { useCallback } from "react";

import { useInspectionPagination } from
  "../../application/useInspectionPagination";

import {
  getSemanticEvidence,
  type EvidencePage,
  type SemanticInspectionEntry,
} from "../../ipc/inspection";


type SemanticEvidencePanelProps = {
  userId: string;
  observation: SemanticInspectionEntry;
  disabled: boolean;
  onBack: () => void;
};


function readNextCursor(page: EvidencePage) {

  return page.next_after_id;
}


export function SemanticEvidencePanel({
  userId,
  observation,
  disabled,
  onBack,
}: SemanticEvidencePanelProps) {

  const observationId = observation.id;

  const loader = useCallback(
    (cursor: number | null) => (
      getSemanticEvidence(
        userId,
        observationId,
        25,
        cursor,
      )
    ),
    [userId, observationId],
  );

  const inspector = useInspectionPagination(
    loader,
    readNextCursor,
    !disabled,
  );

  const { state } = inspector;

  const loading = state.status === "loading";


  return (
    <section className="inspection-panel">

      <header className="inspection-header">

        <div>
          <h3>Observation #{observation.id}</h3>
          <span className="inspection-user">
            Original evidence
          </span>
        </div>

        <button type="button" onClick={onBack}>
          Back
        </button>

      </header>

      <div className="semantic-observation-summary">

        <p>{observation.content}</p>

        {state.status === "ready" && (
          <span className="inspection-total">
            {state.page.total} linked messages
          </span>
        )}

      </div>


      <div className="inspection-results">

        {loading && (
          <p className="inspection-notice" role="status">
            Loading evidence...
          </p>
        )}

        {state.status === "blocked" && (
          <p className="inspection-notice">
            Waiting for the core...
          </p>
        )}

        {state.status === "error" && (
          <>
            <p className="inspection-error" role="alert">
              {state.message}
            </p>

            <button type="button" onClick={inspector.refresh}>
              Retry
            </button>
          </>
        )}

        {state.status === "ready" && (

          <>

            {state.page.messages.length === 0 && (
              <p className="inspection-notice">
                No evidence recorded.
              </p>
            )}

            {state.page.messages.map((message) => (

              <article
                className="inspection-entry"
                key={message.id}
              >

                <header className="inspection-entry-header">

                  <span className={`inspection-role ${message.role}`}>
                    #{message.id} · {message.role}
                  </span>

                  <time dateTime={message.created_at}>
                    {new Date(message.created_at).toLocaleString()}
                  </time>

                </header>

                <p className="inspection-entry-content">
                  {message.content}
                </p>

                {observation.learning_source?.message_id ===
                  message.id && (

                    <span className="inspection-badge learned">
                      Learning trigger
                    </span>
                  )}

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
          ‹ Earlier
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
          Later ›
        </button>

      </footer>

    </section>
  );
}