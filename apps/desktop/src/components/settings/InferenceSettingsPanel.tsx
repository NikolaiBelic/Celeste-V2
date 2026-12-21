import {
  useState,
  type FormEvent,
} from "react";

import type {
  UserSummary,
} from "../../ipc/application";

import type {
  ModelCatalog,
  OllamaInferenceConfig,
  ThinkingControl,
} from "../../ipc/inference";

import {
  useInferenceSettings,
} from "../../application/useInferenceSettings";

import "./InferenceSettingsPanel.css";


type PanelProps = {
  user: UserSummary | null;
  disabled: boolean;
};


type EditorProps = {
  config: OllamaInferenceConfig;
  catalog: ModelCatalog;
  disabled: boolean;
  onSave: (
    config: OllamaInferenceConfig,
  ) => void;
};


function formatSize(
  bytes: number | null,
): string {

  if (bytes === null) {
    return "Unknown size";
  }

  return `${(bytes / 1e9).toFixed(1)} GB`;
}


function thinkingLabel(
  value: ThinkingControl,
): string {

  if (value === null) return "Model default";
  if (value === false) return "Disabled";
  if (value === true) return "Enabled";

  return value.charAt(0).toUpperCase() + value.slice(1);
}


function InferenceEditor({
  config,
  catalog,
  disabled,
  onSave,
}: EditorProps) {

  const [model, setModel] = useState(
    config.model,
  );

  const [context, setContext] = useState(
    String(config.num_ctx),
  );

  const [keepAlive, setKeepAlive] = useState(
    config.keep_alive,
  );

  const [conversationTemperature, setConversationTemperature] =
    useState(String(config.conversation_temperature));

  const [learningTemperature, setLearningTemperature] =
    useState(String(config.learning_temperature));

  const [learningLimit, setLearningLimit] =
    useState(String(config.learning_num_predict));

  const [think, setThink] = useState(
    config.think,
  );


  const models = catalog.models.filter(
    (item) => item.selectable,
  );

  const selectedModel = models.find(
    (item) => item.name === model,
  );


  const thinking = selectedModel?.thinking;

  const thinkingChoices: ThinkingControl[] = [
    null,
    ...(thinking?.values ?? []),
  ];

  const legacyThinking =
    !thinkingChoices.includes(think);

  const validThinking =
    !legacyThinking
    || (
      !thinking
      && model === config.model
      && think === config.think
    );


  const draft: OllamaInferenceConfig = {
    ...config,
    model,
    num_ctx: Number(context),
    keep_alive: keepAlive.trim(),
    conversation_temperature:
      Number(conversationTemperature),
    learning_temperature:
      Number(learningTemperature),
    learning_num_predict:
      Number(learningLimit),
    think,
  };


  const valid =
    selectedModel !== undefined
    && validThinking
    && context.trim() !== ""
    && learningLimit.trim() !== ""
    && conversationTemperature.trim() !== ""
    && learningTemperature.trim() !== ""
    && Number.isSafeInteger(draft.num_ctx)
    && draft.num_ctx > 0
    && Number.isSafeInteger(draft.learning_num_predict)
    && draft.learning_num_predict > 0
    && Number.isFinite(draft.conversation_temperature)
    && draft.conversation_temperature >= 0
    && Number.isFinite(draft.learning_temperature)
    && draft.learning_temperature >= 0
    && draft.keep_alive.length > 0;

  const dirty =
    JSON.stringify(draft)
    !== JSON.stringify(config);


  function handleSubmit(
    event: FormEvent<HTMLFormElement>,
  ) {

    event.preventDefault();

    if (disabled || !valid || !dirty) {
      return;
    }

    onSave(draft);
  }


  return (

    <form
      className="inference-form"
      onSubmit={handleSubmit}
    >

      <fieldset disabled={disabled}>

        <label>
          Provider
          <input value="Ollama" readOnly />
        </label>

        <label>
          Server
          <input value={config.host} readOnly />
        </label>

        <label>
          Model

          <select
            value={model}
            onChange={(event) => {
              const nextModel = event.target.value;

              const nextThinking = models.find(
                (item) => item.name === nextModel,
              )?.thinking;

              setModel(nextModel);

              setThink((previous) => {

                if (previous === null) return null;

                if (!nextThinking) return null;

                if (nextThinking.values.includes(previous)) {
                  return previous;
                }

                if (
                  previous === false
                  && nextThinking.values.includes("low")
                ) {
                  return "low";
                }

                if (nextThinking.values.includes(false)) {
                  return false;
                }

                return nextThinking.default;
              });
            }}
          >

            {!selectedModel && (

              <option value={model} disabled>
                {model} — unavailable
              </option>

            )}

            {models.map((item) => (

              <option
                key={item.name}
                value={item.name}
              >
                {item.name}
              </option>

            ))}

          </select>

        </label>


        {selectedModel && (

          <div className="inference-model-info">

            <div className="inference-model-meta">

              <span>
                {formatSize(selectedModel.size_bytes)}
              </span>

              {selectedModel.parameter_size && (

                <span>
                  {selectedModel.parameter_size}
                </span>

              )}

              {selectedModel.quantization && (

                <span>
                  {selectedModel.quantization}
                </span>

              )}

            </div>

            <div className="inference-capabilities">

              {selectedModel.capabilities.map(
                (capability) => (

                  <span key={capability}>
                    {capability}
                  </span>

                ),
              )}

            </div>

          </div>

        )}


        <label>
          Context size

          <input
            type="number"
            min={1}
            step={1}
            value={context}
            onChange={(event) => {
              setContext(event.target.value);
            }}
            required
          />

        </label>

        <label>
          Keep alive

          <input
            value={keepAlive}
            onChange={(event) => {
              setKeepAlive(event.target.value);
            }}
            required
          />

        </label>

        <label>
          Conversation temperature

          <input
            type="number"
            min={0}
            step="any"
            value={conversationTemperature}
            onChange={(event) => {
              setConversationTemperature(
                event.target.value,
              );
            }}
            required
          />

        </label>

        <label>
          Learning temperature

          <input
            type="number"
            min={0}
            step="any"
            value={learningTemperature}
            onChange={(event) => {
              setLearningTemperature(
                event.target.value,
              );
            }}
            required
          />

        </label>

        <label>
          Learning output limit

          <input
            type="number"
            min={1}
            step={1}
            value={learningLimit}
            onChange={(event) => {
              setLearningLimit(event.target.value);
            }}
            required
          />

        </label>

        <label>

          Thinking

          <select
            value={JSON.stringify(think)}
            onChange={(event) => {

              const choice = thinkingChoices.find(
                (value) =>
                  JSON.stringify(value) === event.target.value,
              );

              if (choice !== undefined) {
                setThink(choice);
              }

            }}
          >

            {legacyThinking && (
              <option
                value={JSON.stringify(think)}
                disabled
              >
                {thinkingLabel(think)} (previous setting)
              </option>
            )}

            {thinkingChoices.map((value) => (
              <option
                key={JSON.stringify(value)}
                value={JSON.stringify(value)}
              >
                {value === null && thinking
                  ? `Model default (${thinkingLabel(thinking.default)})`
                  : thinkingLabel(value)}
              </option>
            ))}

          </select>

          {!validThinking && (
            <small>
              Select a supported thinking option.
            </small>
          )}

          {!thinking && (
            <small>
              Thinking options not reported by the model.
            </small>
          )}

        </label>

        <button
          className="inference-save"
          type="submit"
          disabled={!valid || !dirty || disabled}
        >
          Save configuration
        </button>

      </fieldset>

      {dirty && (

        <p className="inference-notice">
          Unsaved changes
        </p>

      )}

    </form>
  );
}


function AdministratorSettings({
  userId,
  disabled,
}: {
  userId: string;
  disabled: boolean;
}) {

  const controller = useInferenceSettings(
    userId,
    disabled,
  );

  const { state } = controller;

  const busy =
    state.status === "loading"
    || (
      state.status === "ready"
      && state.saving
    );


  return (

    <section className="inference-panel">

      <header className="inference-header">

        <h3>Inference settings</h3>

        <button
          type="button"
          className="inference-refresh"
          disabled={disabled || busy}
          onClick={controller.refresh}
        >
          Refresh
        </button>

      </header>


      {state.status === "loading" && (

        <p
          className="inference-notice"
          role="status"
        >
          {disabled
            ? "Settings temporarily unavailable."
            : "Loading inference settings..."}
        </p>

      )}


      {state.status === "error" && (

        <div
          className="inference-error"
          role="alert"
        >

          <strong>Settings unavailable</strong>

          <p>{state.error}</p>

          <p>
            Refresh to verify the saved configuration.
          </p>

        </div>

      )}


      {state.status === "ready" && (

        <>

          <div className="inference-status">

            <div>

              <span>Active model</span>

              <strong>
                {state.settings.active.model}
              </strong>

            </div>

            <div>

              <span>Saved model</span>

              <strong>
                {state.settings.saved.model}
              </strong>

            </div>

          </div>


          <p
            className={
              state.settings.restart_required
                ? "inference-restart"
                : "inference-notice"
            }
            role="status"
          >

            {state.settings.restart_required

              ? "Restart required. The active configuration remains unchanged."

              : "Active configuration matches saved configuration."}

          </p>


          {state.catalogError && (

            <div
              className="inference-error"
              role="alert"
            >
              <p>Model catalog unavailable.</p>
              <p>{state.catalogError}</p>
            </div>

          )}


          {state.settings.saved.provider !== "ollama" && (

            <p className="inference-error">
              This provider is not enabled for desktop settings.
            </p>

          )}


          {state.catalog
            && state.settings.saved.provider === "ollama"
            && state.settings.saved.host !== state.catalog.host
            && (

              <p className="inference-error">
                The saved server differs from the active model catalog.
                Restart before editing this configuration.
              </p>

            )}


          {state.catalog
            && state.settings.saved.provider === "ollama"
            && state.settings.saved.host === state.catalog.host
            && (

              <InferenceEditor
                key={JSON.stringify(state.settings.saved)}
                config={state.settings.saved}
                catalog={state.catalog}
                disabled={disabled || state.saving}
                onSave={(config) => {
                  void controller.save(config);
                }}
              />

            )}

          {state.saving && (

            <p
              className="inference-notice"
              role="status"
            >
              Saving configuration...
            </p>

          )}

        </>
      )}

    </section>
  );
}


export function InferenceSettingsPanel({
  user,
  disabled,
}: PanelProps) {

  if (!user || !user.is_admin) {

    return (

      <section className="inference-panel">

        <h3>Inference settings</h3>

        <p className="inference-notice">
          Select an administrator to manage inference settings.
        </p>

      </section>
    );
  }

  return (

    <AdministratorSettings
      key={user.id}
      userId={user.id}
      disabled={disabled}
    />

  );
}
