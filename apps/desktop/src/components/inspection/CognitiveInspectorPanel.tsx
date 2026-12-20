import {
  useEffect,
  useRef,
  useState,
} from "react";

import type {
  UserSummary,
} from "../../ipc/application";

import type {
  CognitiveEvent,
  CognitiveTurnSummary,
} from "../../ipc/cognition";

import {
  useCognitiveTurns,
  useCognitiveEvents,
} from "../../application/useCognitiveInspection";

import "./EpisodicInspectorPanel.css";
import "./CognitiveInspectorPanel.css";


type Props = {
  user: UserSummary | null;
  disabled: boolean;
};


function formatDate(value: string) {

  const date = new Date(value);

  return Number.isNaN(date.getTime())
    ? value
    : date.toLocaleString();
}


function formatDuration(
  milliseconds: number | null,
) {

  if (milliseconds === null) {
    return null;
  }

  return `${(milliseconds / 1000).toFixed(2)} s`;
}


function statusClass(status: string) {

  if (
    status === "completed"
    || status === "learned"
  ) {
    return "positive";
  }

  if (
    status === "failed"
    || status === "cancelled"
  ) {
    return "negative";
  }

  if (
    status === "pending"
    || status === "incomplete"
  ) {
    return "warning";
  }

  return "";
}


function StatusBadge({
  status,
}: {
  status: string;
}) {

  return (
    <span
      className={
        `cognitive-status ${statusClass(status)}`
      }
    >
      {status}
    </span>
  );
}


function IntegrityNotice({
  count,
}: {
  count: number;
}) {

  if (!count) {
    return null;
  }

  return (
    <p
      className="cognitive-integrity"
      role="status"
    >
      {count} trace integrity {count === 1
        ? "issue"
        : "issues"} detected.
      Invalid records are excluded.
    </p>
  );
}


type PaginationProps = {
  page: number;
  canPrevious: boolean;
  canNext: boolean;
  disabled: boolean;
  onPrevious: () => void;
  onNext: () => void;
  previousLabel?: string;
  nextLabel?: string;
};


function Pagination({
  page,
  canPrevious,
  canNext,
  disabled,
  onPrevious,
  onNext,
  previousLabel = "Previous",
  nextLabel = "Next",
}: PaginationProps) {

  return (
    <footer className="inspection-pagination">

      <button
        type="button"
        disabled={disabled || !canPrevious}
        onClick={onPrevious}
      >
        ‹ {previousLabel}
      </button>

      <span>Page {page}</span>

      <button
        type="button"
        disabled={disabled || !canNext}
        onClick={onNext}
      >
        {nextLabel} ›
      </button>

    </footer>
  );
}


function TurnCard({
  turn,
  disabled,
  onSelect,
}: {
  turn: CognitiveTurnSummary;
  disabled: boolean;
  onSelect: () => void;
}) {

  const duration = formatDuration(
    turn.duration_ms,
  );

  return (
    <article className="cognitive-card">

      <div className="cognitive-card-heading">

        <StatusBadge status={turn.status} />

        <time
          dateTime={turn.first_event_at}
        >
          {formatDate(turn.first_event_at)}
        </time>

      </div>

      <p className="cognitive-message">

        {turn.message_preview
          ?? "Original message unavailable"}

      </p>

      <div className="cognitive-metadata">

        <span>
          {turn.event_count} events
        </span>

        {duration && (
          <span>{duration}</span>
        )}

        {turn.user_message_id !== null && (
          <span>
            Message #{turn.user_message_id}
          </span>
        )}

      </div>

      <div className="cognitive-learning">

        <span>Learning</span>

        <StatusBadge
          status={turn.learning_status}
        />

      </div>

      {turn.error_type && (
        <p className="inspection-error">
          {turn.error_type}
        </p>
      )}

      <button
        className="cognitive-open-turn"
        type="button"
        disabled={disabled}
        onClick={onSelect}
      >
        Inspect turn ›
      </button>

    </article>
  );
}


function EventCard({
  event,
}: {
  event: CognitiveEvent;
}) {

  const [expanded, setExpanded] =
    useState(false);

  const { record } = event;

  const payload = record.payload;

  const duration =
    typeof payload.duration_ms === "number"
      ? formatDuration(payload.duration_ms)
      : null;

  const category = record.event.split(".")[0];


  const metadata = [
    payload.provider,
    payload.model,
    payload.purpose,
    payload.outcome,
    duration,
  ].filter(
    (value): value is string =>
      typeof value === "string",
  );


  return (
    <article
      className={`cognitive-event category-${category}`}
    >

      <button
        className="cognitive-event-toggle"
        type="button"
        aria-expanded={expanded}
        onClick={() => setExpanded(!expanded)}
      >

        <span className="cognitive-event-index">
          #{event.index}
        </span>

        <span className="cognitive-event-name">
          {record.event}
        </span>

        <span aria-hidden="true">
          {expanded ? "−" : "+"}
        </span>

      </button>

      {metadata.length > 0 && (

        <div className="cognitive-event-metadata">

          {metadata.map((value, index) => (

            <span key={index}>
              {value}
            </span>

          ))}

        </div>

      )}

      {expanded && (

        <div className="cognitive-event-details">

          <time dateTime={record.timestamp}>
            {formatDate(record.timestamp)}
          </time>

          {[
            "message",
            "response",
            "content",
            "raw",
            "observation",
            "error",
          ].map((key) => {

            const value = payload[key];

            if (typeof value !== "string") {
              return null;
            }

            return (
              <div
                className="cognitive-text-section"
                key={key}
              >

                <h4>{key}</h4>

                <div className="cognitive-readable-text">
                  {value}
                </div>

              </div>
            );
          })}

          <h4>Complete event record</h4>

          <pre className="cognitive-json">
            {JSON.stringify(record, null, 2)}
          </pre>

        </div>

      )}

    </article>
  );
}


function CognitiveTurnDetails({
  user,
  turn,
  disabled,
  onBack,
}: {
  user: UserSummary;
  turn: CognitiveTurnSummary;
  disabled: boolean;
  onBack: () => void;
}) {

  const inspection = useCognitiveEvents(
    user.id,
    turn.turn_id,
    !disabled,
  );

  const resultsRef =
    useRef<HTMLDivElement>(null);

  const { state } = inspection;

  const page =
    state.status === "ready"
      ? state.page
      : null;


  useEffect(() => {

    resultsRef.current?.scrollTo({
      top: 0,
    });

  }, [page]);


  return (
    <section className="inspection-panel">

      <header className="inspection-header">

        <button
          type="button"
          onClick={onBack}
        >
          ‹ Turns
        </button>

        <h3>Cognitive turn</h3>

        <button
          type="button"
          disabled={
            disabled
            || state.status === "loading"
          }
          onClick={inspection.refresh}
        >
          Refresh
        </button>

      </header>

      <div className="cognitive-turn-introduction">

        <p className="cognitive-message">
          {turn.message_preview
            ?? "Original message unavailable"}
        </p>

        <div className="cognitive-metadata">

          <span>
            {page?.total
              ?? turn.event_count} events
          </span>

          <span>
            {formatDate(turn.first_event_at)}
          </span>

        </div>

      </div>

      {page && (

        <IntegrityNotice
          count={page.integrity_issues}
        />

      )}

      <div
        ref={resultsRef}
        className="inspection-results"
      >

        {state.status === "loading" && (

          <p
            className="inspection-notice"
            role="status"
          >
            Loading cognitive events...
          </p>

        )}

        {state.status === "blocked" && (

          <p className="inspection-notice">
            Waiting for the core...
          </p>

        )}

        {state.status === "error" && (

          <p
            className="inspection-error"
            role="alert"
          >
            {state.message}
          </p>

        )}

        {page?.events.map((event) => (

          <EventCard
            key={
              `${event.record.run_id}:${event.record.sequence}`
            }
            event={event}
          />

        ))}

      </div>

      <Pagination
        page={inspection.pageNumber}
        canPrevious={inspection.canPrevious}
        canNext={inspection.canNext}
        disabled={
          disabled
          || state.status !== "ready"
        }
        onPrevious={inspection.previous}
        onNext={inspection.next}
      />

    </section>
  );
}


export function CognitiveInspectorPanel({
  user,
  disabled,
}: Props) {

  const [selectedTurn, setSelectedTurn] =
    useState<CognitiveTurnSummary | null>(
      null,
    );

  const inspection = useCognitiveTurns(
    user?.id ?? null,
    !disabled,
  );

  const { state } = inspection;

  const resultsRef =
    useRef<HTMLDivElement>(null);

  const page =
    state.status === "ready"
      ? state.page
      : null;


  useEffect(() => {

    resultsRef.current?.scrollTo({
      top: 0,
    });

  }, [page]);


  if (!user) {

    return (
      <section className="inspection-panel">

        <p className="inspection-notice">
          Select a user in the System tab.
        </p>

      </section>
    );
  }


  if (selectedTurn) {

    return (
      <CognitiveTurnDetails
        key={selectedTurn.turn_id}
        user={user}
        turn={selectedTurn}
        disabled={disabled}
        onBack={() => setSelectedTurn(null)}
      />
    );
  }


  return (
    <section className="inspection-panel">

      <header className="inspection-header">

        <div>

          <h3>Cognitive Inspector</h3>

          <span className="inspection-user">
            {user.display_name}
          </span>

        </div>

        <button
          type="button"
          disabled={
            disabled
            || state.status === "loading"
          }
          onClick={inspection.refresh}
        >
          Refresh
        </button>

      </header>

      {page && (

        <>

          <span className="inspection-total">
            {page.total} cognitive turns
          </span>

          <IntegrityNotice
            count={page.integrity_issues}
          />

        </>

      )}

      <div
        ref={resultsRef}
        className="inspection-results"
      >

        {state.status === "loading" && (

          <p
            className="inspection-notice"
            role="status"
          >
            Loading cognitive turns...
          </p>

        )}

        {state.status === "blocked" && (

          <p className="inspection-notice">
            Waiting for the core...
          </p>

        )}

        {state.status === "error" && (

          <p
            className="inspection-error"
            role="alert"
          >
            {state.message}
          </p>

        )}

        {page && page.total === 0 && (

          <p className="inspection-notice">
            No cognitive traces recorded.
          </p>

        )}

        {page?.turns.map((turn) => (

          <TurnCard
            key={turn.turn_id}
            turn={turn}
            disabled={disabled}
            onSelect={() => setSelectedTurn(turn)}
          />

        ))}

      </div>

      <Pagination
        page={inspection.pageNumber}
        canPrevious={inspection.canPrevious}
        canNext={inspection.canNext}
        disabled={
          disabled
          || state.status !== "ready"
        }
        previousLabel="Newer"
        nextLabel="Older"
        onPrevious={inspection.previous}
        onNext={inspection.next}
      />

    </section>
  );
}