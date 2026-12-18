import { useEffect, useState } from "react";

import "./App.css";

import type { CelesteState } from "./visualizers/types";
import { getVisualizer } from "./visualizers/registry";

import {
  getCoreHealth,
  type CoreHealth,
} from "./ipc/core";


type DebugEvent = {
  id: number;
  type: "system" | "state";
  message: string;
};


type CoreConnection =
  | { status: "checking" }
  | { status: "connected"; health: CoreHealth }
  | { status: "error"; message: string };


const stateLabels: Record<CelesteState, string> = {
  idle: "IDLE",
  listening: "LISTENING",
  thinking: "THINKING",
  speaking: "SPEAKING",
};


function App() {

  const [celesteState] = useState<CelesteState>("idle");

  const [debugOpen, setDebugOpen] = useState(false);

  const [coreConnection, setCoreConnection] =
    useState<CoreConnection>({
      status: "checking",
    });


  useEffect(() => {

    let cancelled = false;

    async function checkConnection() {

      setCoreConnection({
        status: "checking",
      });

      try {

        const health = await getCoreHealth();

        if (!cancelled) {
          setCoreConnection({
            status: "connected",
            health,
          });
        }

      } catch (error) {

        if (!cancelled) {
          setCoreConnection({
            status: "error",
            message: String(error),
          });
        }
      }
    }

    void checkConnection();

    return () => {
      cancelled = true;
    };

  }, [debugOpen]);


  const visualizer = getVisualizer("crystal");
  const ActiveVisualizer = visualizer.component;


  const connectionMessage =
    coreConnection.status === "connected"
      ? `Python IPC operational · Protocol v${coreConnection.health.protocol_version}`
      : coreConnection.status === "error"
        ? `Python IPC error: ${coreConnection.message}`
        : "Checking Python IPC connection...";


  const connectionLabel =
    coreConnection.status === "connected"
      ? "IPC CONNECTED"
      : coreConnection.status === "error"
        ? "IPC ERROR"
        : "IPC CHECKING";


  const connectionColor =
    coreConnection.status === "connected"
      ? "#22c55e"
      : coreConnection.status === "error"
        ? "#ef4444"
        : "#f59e0b";


  const debugEvents: DebugEvent[] = [
    {
      id: 1,
      type: "system",
      message: "Celeste Desktop initialized",
    },
    {
      id: 2,
      type: "state",
      message: stateLabels[celesteState],
    },
    {
      id: 3,
      type: "system",
      message: connectionMessage,
    },
  ];


  return (
    <main className={`celeste-app ${debugOpen ? "debug-open" : ""}`}>
      <section className="celeste-stage">

        <div className="ambient ambient-one" />
        <div className="ambient ambient-two" />

        {/* Capa 3D: ocupa todo el stage */}
        <div className="visualizer-container">
          <ActiveVisualizer
            state={celesteState}
            audioLevel={0}
            accentColor="#ff7a18"
          />
        </div>

        {/* Interfaz superpuesta al mundo 3D */}
        <div className="celeste-presence">

          <span className="celeste-name">CELESTE</span>

          <div className="state-indicator">
            <span className="state-dot" />
            <span>{stateLabels[celesteState]}</span>
          </div>

        </div>

        <button
          className="settings-button"
          type="button"
          aria-label="Ajustes"
          title="Ajustes — próximamente"
        >
          ⚙
        </button>

        {!debugOpen && (
          <button
            className="debug-trigger"
            type="button"
            onClick={() => setDebugOpen(true)}
          >
            <span>DEBUG</span>
            <span className="debug-arrow">‹</span>
          </button>
        )}

      </section>

      <aside className={`debug-panel ${debugOpen ? "open" : ""}`}>

        <header className="debug-header">

          <div>
            <span className="debug-eyebrow">CELESTE</span>
            <h2>Development</h2>
          </div>

          <button
            className="debug-close"
            type="button"
            onClick={() => setDebugOpen(false)}
            aria-label="Cerrar panel"
          >
            ×
          </button>

        </header>

        <nav className="debug-tabs" aria-label="Debug">

          <button className="active" type="button">
            ALL
          </button>

          <button type="button">CHAT</button>
          <button type="button">EVENTS</button>
          <button type="button">SYSTEM</button>

        </nav>

        <div className="debug-content">

          {debugEvents.map((event) => (
            <article className="debug-event" key={event.id}>

              <span className={`event-type ${event.type}`}>
                {event.type}
              </span>

              <p>{event.message}</p>

            </article>
          ))}

        </div>

        <footer className="debug-footer">

          <span
            className="connection-dot"
            style={{
              backgroundColor: connectionColor,
              boxShadow: `0 0 8px ${connectionColor}`,
            }}
          />

          <span>{connectionLabel}</span>

        </footer>

      </aside>

    </main>
  );
}


export default App;