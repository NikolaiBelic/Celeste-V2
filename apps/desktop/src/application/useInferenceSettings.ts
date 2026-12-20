import {
  useEffect,
  useRef,
  useState,
} from "react";

import {
  getInferenceSettings,
  listInferenceModels,
  updateInferenceSettings,
  type InferenceConfig,
  type InferenceSettingsStatus,
  type ModelCatalog,
} from "../ipc/inference";


type InferenceSettingsState =
  | {
      status: "loading";
    }
  | {
      status: "ready";
      settings: InferenceSettingsStatus;
      catalog: ModelCatalog | null;
      catalogError: string | null;
      saving: boolean;
    }
  | {
      status: "error";
      error: string;
    };


export function useInferenceSettings(
  userId: string,
  disabled: boolean,
) {

  const [state, setState] =
    useState<InferenceSettingsState>({
      status: "loading",
    });

  const [revision, setRevision] = useState(0);

  const generation = useRef(0);

  const pending = useRef(false);


  useEffect(() => {

    const requestId = ++generation.current;

    pending.current = false;

    if (!disabled) {

      setState({
        status: "loading",
      });

      async function load() {

        const [settings, catalog] =
          await Promise.allSettled([
            getInferenceSettings(userId),
            listInferenceModels(userId),
          ]);

        if (generation.current !== requestId) {
          return;
        }

        if (settings.status === "rejected") {

          setState({
            status: "error",
            error: String(settings.reason),
          });

          return;
        }

        setState({
          status: "ready",
          settings: settings.value,
          catalog:
            catalog.status === "fulfilled"
              ? catalog.value
              : null,
          catalogError:
            catalog.status === "rejected"
              ? String(catalog.reason)
              : null,
          saving: false,
        });
      }

      void load();
    }

    return () => {
      generation.current++;
    };

  }, [userId, disabled, revision]);


  function refresh() {

    if (
      disabled
      || pending.current
      || state.status === "loading"
    ) {
      return;
    }

    setRevision((value) => value + 1);
  }


  async function save(
    config: InferenceConfig,
  ) {

    if (
      disabled
      || pending.current
      || state.status !== "ready"
    ) {
      return;
    }

    const requestId = generation.current;

    pending.current = true;

    setState({
      ...state,
      saving: true,
    });

    try {

      const settings =
        await updateInferenceSettings(
          userId,
          config,
        );

      if (generation.current === requestId) {

        setState({
          ...state,
          settings,
          saving: false,
        });
      }

    } catch (error) {

      if (generation.current === requestId) {

        setState({
          status: "error",
          error: String(error),
        });
      }

    } finally {

      if (generation.current === requestId) {

        pending.current = false;
      }
    }
  }


  return {
    state,
    refresh,
    save,
  };
}