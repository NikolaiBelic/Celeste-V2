import { useEffect, useState } from "react";

import {
  listen,
  type UnlistenFn,
} from "@tauri-apps/api/event";


type CorePhase =
  | "running"
  | "closing"
  | "closed";


export function useCoreLifecycle() {

  const [phase, setPhase] =
    useState<CorePhase>("running");

  const [error, setError] =
    useState<string | null>(null);


  useEffect(() => {

    let disposed = false;

    const subscriptions: UnlistenFn[] = [];


    function subscribe(
      subscription: Promise<UnlistenFn>,
    ) {

      void subscription.then((unlisten) => {

        if (disposed) {

          unlisten();

        } else {

          subscriptions.push(unlisten);
        }

      }).catch((error) => {

        if (!disposed) {

          console.error(
            "Lifecycle subscription failed",
            error,
          );
        }
      });
    }


    subscribe(
      listen<string>(
        "core-lifecycle",
        (event) => {

          if (disposed) {
            return;
          }

          if (
            event.payload === "running"
            || event.payload === "closing"
            || event.payload === "closed"
          ) {

            setPhase(event.payload);

            if (event.payload === "closing") {
              setError(null);
            }
          }
        },
      )
    );


    subscribe(
      listen<string>(
        "core-shutdown-error",
        (event) => {

          if (!disposed) {

            setError(event.payload);
          }
        },
      )
    );


    return () => {

      disposed = true;

      for (const unlisten of subscriptions) {

        unlisten();
      }
    };

  }, []);


  return {
    phase,
    error,
    isClosing: phase !== "running",
  };
}