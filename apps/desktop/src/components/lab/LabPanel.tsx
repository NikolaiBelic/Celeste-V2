import { useEffect, useRef, useState } from "react";

import type { UserSummary } from "../../ipc/application";

import type {
  InstalledModel,
  ThinkingControl,
} from "../../ipc/inference";

import {
  listExperiments,
  getExperiment,
  runExperiment,
  listLabModels,
  listLabTurns,
  listReplaySources,
  type Experiment,
  type ExperimentPage,
  type ExperimentSource,
  type CognitiveTurn,
} from "../../ipc/lab";

import "./LabPanel.css";

function thinkingLabel(value: unknown): string {

  if (value === null) return "Model default";
  if (value === false) return "Disabled";
  if (value === true) return "Enabled";
  if (typeof value === "string") {
    return value.charAt(0).toUpperCase() + value.slice(1);
  }

  return "Unknown";
}

type Props = {
  user: UserSummary | null;
  disabled: boolean;
  onBusyChange: (busy: boolean) => void;
};

export function LabPanel(props: Props) {
  if (!props.user?.is_admin) {
    return <p>Administrator access required.</p>;
  }

  return (
    <LabContent
      key={props.user.id}
      userId={props.user.id}
      disabled={props.disabled}
      onBusyChange={props.onBusyChange}
    />
  );
}

function LabContent({
  userId,
  disabled,
  onBusyChange,
}: {
  userId: string;
  disabled: boolean;
  onBusyChange: (busy: boolean) => void;
}) {
  const [mode, setMode] = useState<"new" | "history">("new");
  const [turns, setTurns] = useState<CognitiveTurn[]>([]);
  const [nextTurn, setNextTurn] = useState<string | null>(null);
  const [turnId, setTurnId] = useState("");
  const [sources, setSources] = useState<ExperimentSource[]>([]);
  const [callId, setCallId] = useState("");
  const [models, setModels] = useState<InstalledModel[]>([]);

  const [thinking, setThinking] =
    useState<Record<string, string>>({});
  const [selected, setSelected] = useState<string[]>([]);
  const [history, setHistory] = useState<ExperimentPage | null>(null);
  const [result, setResult] = useState<Experiment | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const pending = useRef(false);

  useEffect(() => {
    let active = true;

    void Promise.allSettled([
      listLabTurns(userId),
      listLabModels(userId),
      listExperiments(userId),
    ]).then(([turnPage, catalog, experiments]) => {
      if (!active) return;

      if (turnPage.status === "fulfilled") {
        setTurns(turnPage.value.turns);
        setNextTurn(turnPage.value.next_before_turn_id);
      } else {
        setError(String(turnPage.reason));
      }

      if (catalog.status === "fulfilled") {
        setModels(catalog.value);
      } else {
        setError(String(catalog.reason));
      }

      if (experiments.status === "fulfilled") {
        setHistory(experiments.value);
      } else {
        setError(String(experiments.reason));
      }
    });

    return () => { active = false; };
  }, [userId]);

  useEffect(() => {
    let active = true;

    setSources([]);
    setCallId("");

    if (turnId) {
      void listReplaySources(userId, turnId)
        .then((items) => {
          if (active) setSources(items);
        })
        .catch((reason) => {
          if (active) setError(String(reason));
        });
    }

    return () => { active = false; };
  }, [userId, turnId]);

  const source = sources.find(
    (item) => item.call_id === callId,
  );

  const locked = disabled || busy;

  const ready =
    selected.length > 0
    && selected.every((name) => {
      const model = models.find((item) => item.name === name);

      if (!model) return false;

      const allowed = [
        null,
        ...(model.thinking?.values ?? []),
      ];

      return allowed.some(
        (value) => JSON.stringify(value) === thinking[name],
      );
    });

  async function execute() {
    if (!source || !ready || locked || pending.current) {
      return;
    }

    pending.current = true;
    setBusy(true);
    onBusyChange(true);
    setResult(null);
    setError("");

    try {
      const execution = await runExperiment(
        userId,
        source,
        selected,
        Object.fromEntries(
          selected.map((name) => [
            name,
            JSON.parse(thinking[name]) as ThinkingControl,
          ]),
        ),
      );

      setResult(await getExperiment(
        userId,
        execution.experiment_id,
      ));

      setHistory(await listExperiments(userId));

    } catch (reason) {
      setError(String(reason));

    } finally {
      pending.current = false;
      setBusy(false);
      onBusyChange(false);
    }
  }

  async function openExperiment(id: string) {
    if (locked) return;

    try {
      setError("");
      setResult(await getExperiment(userId, id));
    } catch (reason) {
      setError(String(reason));
    }
  }

  async function refreshHistory() {
    try {
      setError("");
      setHistory(await listExperiments(userId));
    } catch (reason) {
      setError(String(reason));
    }
  }

  async function olderExperiments() {
    if (!history?.next_before_experiment_id) return;

    try {
      const page = await listExperiments(
        userId,
        history.next_before_experiment_id,
      );

      setHistory({
        ...page,
        experiments: [
          ...history.experiments,
          ...page.experiments,
        ],
      });
    } catch (reason) {
      setError(String(reason));
    }
  }

  async function olderTurns() {
    if (!nextTurn) return;

    try {
      const page = await listLabTurns(userId, nextTurn);
      setTurns((previous) => [
        ...previous,
        ...page.turns.filter(
          (item) => !previous.some(
            (old) => old.turn_id === item.turn_id,
          ),
        ),
      ]);
      setNextTurn(page.next_before_turn_id);
    } catch (reason) {
      setError(String(reason));
    }
  }

  return (
    <section className="lab-panel">
      <header>
        <h3>Model Laboratory</h3>

        <div className="lab-tabs">
          <button
            disabled={locked}
            className={mode === "new" ? "active" : ""}
            onClick={() => { setMode("new"); setResult(null); }}
          >
            New experiment
          </button>

          <button
            disabled={locked}
            className={mode === "history" ? "active" : ""}
            onClick={() => { setMode("history"); setResult(null); }}
          >
            History
          </button>
        </div>
      </header>

      {error && <p className="lab-error" role="alert">{error}</p>}

      {mode === "new" && (
        <>
          <label>
            Conversation turn
            <select
              value={turnId}
              disabled={locked}
              onChange={(event) => {
                setTurnId(event.target.value);
                setCallId("");
                setResult(null);
              }}
            >
              <option value="">Select a turn</option>

              {turns.map((turn) => (
                <option key={turn.turn_id} value={turn.turn_id}>
                  {turn.message_preview ?? turn.first_event_at}
                </option>
              ))}
            </select>
          </label>

          {nextTurn && (
            <button disabled={locked} onClick={() => void olderTurns()}>
              Load older turns
            </button>
          )}

          <label>
            Inference
            <select
              value={callId}
              disabled={locked || sources.length === 0}
              onChange={(event) => {
                setCallId(event.target.value);
                setResult(null);
              }}
            >
              <option value="">Select an inference</option>
              {sources.map((item) => (
                <option key={item.call_id} value={item.call_id}>
                  {item.purpose} · {item.model}
                </option>
              ))}
            </select>
          </label>

          {source && (
            <small>
              Original thinking: {thinkingLabel(source.think)}
            </small>
          )}

          <fieldset>
            <legend>Models</legend>
            {models.map((model) => (

              <div className="lab-model-config" key={model.name}>

                <label className="lab-model">

                  <input
                    type="checkbox"
                    checked={selected.includes(model.name)}
                    disabled={locked}
                    onChange={(event) => {
                      setSelected((previous) =>
                        event.target.checked
                          ? [...previous, model.name]
                          : previous.filter(
                              (item) => item !== model.name,
                            ),
                      );
                    }}
                  />

                  {model.name}

                </label>

                <select
                  aria-label={`Thinking for ${model.name}`}
                  disabled={
                    locked || !selected.includes(model.name)
                  }
                  value={thinking[model.name] ?? ""}
                  onChange={(event) => {
                    const value = event.target.value;

                    setThinking((previous) => ({
                      ...previous,
                      [model.name]: value,
                    }));
                  }}
                >

                  <option value="">
                    Select thinking
                  </option>

                  <option value="null">
                    {model.thinking
                      ? `Model default (${thinkingLabel(model.thinking.default)})`
                      : "Model default"}
                  </option>

                  {model.thinking?.values.map((value) => (
                    <option
                      key={JSON.stringify(value)}
                      value={JSON.stringify(value)}
                    >
                      {thinkingLabel(value)}
                    </option>
                  ))}

                </select>

              </div>

            ))}
          </fieldset>

          <button
            className="lab-primary"
            disabled={locked || !source || !ready}
            onClick={() => void execute()}
          >
            {busy ? "Running experiment..." : "Run experiment"}
          </button>

          {busy && (
            <p role="status">
              Models are being executed sequentially.
              Please wait.
            </p>
          )}
        </>
      )}

      {mode === "history" && (
        <>
          <button disabled={locked} onClick={() => void refreshHistory()}>
            Refresh history
          </button>

          <small>{history?.total_count ?? 0} experiments</small>

          {history?.experiments.map((experiment) => (
            <article key={experiment.experiment_id} className="lab-card">
              <strong>{experiment.purpose}</strong>

              <small>
                {new Date(experiment.saved_at).toLocaleString()}
              </small>

              <p>{experiment.user_message}</p>

              <small>
                {experiment.models.map((model) => model.model).join(" · ")}
              </small>

              <button
                disabled={locked}
                onClick={() => void openExperiment(experiment.experiment_id)}
              >
                View results
              </button>
            </article>
          ))}

          {history?.next_before_experiment_id && (
            <button disabled={locked} onClick={() => void olderExperiments()}>
              Load older experiments
            </button>
          )}
        </>
      )}

      {result && (
        <section className="lab-results">
          <h3>Experiment results</h3>

          <details className="lab-card">
            <summary>Original inference</summary>
            <pre>{JSON.stringify(result.source, null, 2)}</pre>
          </details>

          {result.results.map((item, index) => {
            const response = item.events.find(
              (event) => event.event === "llm.response",
            )?.payload;

            const metrics = response?.metrics as
              Record<string, unknown> | undefined;

            return (
              <article className="lab-card" key={`${item.model}-${index}`}>
                <strong>{item.model}</strong>
                <small className={`lab-status ${item.status}`}>
                  {item.status}
                </small>

                <small>
                  Thinking: {thinkingLabel(
                    item.events.find(
                      (event) => event.event === "llm.request",
                    )?.payload.think,
                  )}
                </small>

                {item.error_type && <p>{item.error_type}</p>}

                {typeof response?.content === "string" && (
                  <pre>{response.content}</pre>
                )}

                {metrics && (
                  <dl className="lab-metrics">
                    <dt>Output tokens</dt>
                    <dd>{String(metrics.generated_tokens ?? "—")}</dd>

                    <dt>Tokens/s</dt>
                    <dd>
                      {typeof metrics.generation_tokens_per_second === "number"
                        ? metrics.generation_tokens_per_second.toFixed(2)
                        : "—"}
                    </dd>

                    <dt>Duration</dt>
                    <dd>
                      {typeof response?.duration_ms === "number"
                        ? `${(response.duration_ms / 1000).toFixed(2)} s`
                        : "—"}
                    </dd>
                  </dl>
                )}

                <details>
                  <summary>Complete inference events</summary>
                  <pre>{JSON.stringify(item.events, null, 2)}</pre>
                </details>
              </article>
            );
          })}
        </section>
      )}
    </section>
  );
}
