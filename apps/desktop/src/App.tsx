import { useEffect, useState } from "react";

import "./App.css";

import type { CelesteState } from "./visualizers/types";
import { getVisualizer } from "./visualizers/registry";

import {
  getCoreHealth,
  type CoreHealth,
} from "./ipc/core";

import { useSession } from "./application/useSession";
import { useChat } from "./application/useChat";
import { useCoreLifecycle } from "./application/useCoreLifecycle";

import { SessionPanel } from "./components/session/SessionPanel";
import { InferenceSettingsPanel } from "./components/settings/InferenceSettingsPanel";
import { ChatPanel } from "./components/chat/ChatPanel";
import { MemoryInspectorPanel } from "./components/inspection/MemoryInspectorPanel";
import { CognitiveInspectorPanel } from "./components/inspection/CognitiveInspectorPanel";
import { LabPanel } from "./components/lab/LabPanel";


type DebugEvent = {
  id: number;
  type: "system" | "state";
  message: string;
};


type DebugTab = "all" | "system" | "chat" | "memory" | "cognition" | "lab";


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

  const [debugOpen, setDebugOpen] = useState(false);
  const [labBusy, setLabBusy] = useState(false);

  const [debugTab, setDebugTab] = useState<DebugTab>("all");

  const [coreConnection, setCoreConnection] =
    useState<CoreConnection>({
      status: "checking",
    });


  const session = useSession();

  const activeUser =
    session.state.status === "ready"
      ? session.state.snapshot.application.active_user
      : null;

  const chat = useChat(activeUser?.id ?? null);

  const lifecycle = useCoreLifecycle();


  const celesteState: CelesteState =
    chat.isSending ? "thinking" : "idle";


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
    lifecycle.isClosing
      ? "SHUTTING DOWN"
      : coreConnection.status === "connected"
        ? "IPC CONNECTED"
        : coreConnection.status === "error"
          ? "IPC ERROR"
          : "IPC CHECKING";


  const connectionColor =
    lifecycle.isClosing
      ? "#f59e0b"
      : coreConnection.status === "connected"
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


  const visibleEvents = debugEvents.filter(
    (event) => (
      debugTab === "all" || event.type === "system"
    ),
  );


  return (
    <main className={`celeste-app ${debugOpen ? "debug-open" : ""}`}>

      <section className="celeste-stage">

        <div className="ambient ambient-one" />
        <div className="ambient ambient-two" />

        <div className="visualizer-container">
          <ActiveVisualizer
            state={celesteState}
            audioLevel={0}
            accentColor="#ff7a18"
          />
        </div>

        <div className="celeste-presence">

          <span className="celeste-name">CELESTE</span>

          <div className="state-indicator">
            <span className="state-dot" />
            <span>{stateLabels[celesteState]}</span>
          </div>

        </div>

        {lifecycle.isClosing && (

          <div className="lifecycle-notice" role="status">
            Finishing pending operations before shutdown...
          </div>

        )}

        {!lifecycle.isClosing && lifecycle.error && (

          <div className="lifecycle-notice error" role="alert">
            Shutdown failed. Close the window to retry.
          </div>

        )}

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

      <aside
        className={`debug-panel ${debugOpen ? "open" : ""}`}
        inert={!debugOpen}
      >

        <header className="debug-header">

          <div>
            <span className="debug-eyebrow">CELESTE</span>
            <h2>Development</h2>
          </div>

          <button
            className="debug-close"
            type="button"
            disabled={labBusy}
            onClick={() => setDebugOpen(false)}
            aria-label="Cerrar panel"
          >
            ×
          </button>

        </header>

        <nav className="debug-tabs" aria-label="Debug">

          <button
            className={debugTab === "all" ? "active" : ""}
            type="button"
            aria-pressed={debugTab === "all"}
            disabled={labBusy}
            onClick={() => setDebugTab("all")}
          >
            ALL
          </button>

          <button
            className={debugTab === "chat" ? "active" : ""}
            type="button"
            aria-pressed={debugTab === "chat"}
            disabled={labBusy}
            onClick={() => setDebugTab("chat")}
          >
            CHAT
          </button>

          <button
            className={debugTab === "memory" ? "active" : ""}
            type="button"
            aria-pressed={debugTab === "memory"}
            disabled={labBusy}
            onClick={() => setDebugTab("memory")}
          >
            MEMORY
          </button>

          <button
            className={debugTab === "cognition" ? "active" : ""}
            type="button"
            aria-pressed={debugTab === "cognition"}
            disabled={labBusy}
            onClick={() => setDebugTab("cognition")}
          >
            COGNITION
          </button>

          <button
            className={debugTab === "lab" ? "active" : ""}
            type="button"
            aria-pressed={debugTab === "lab"}
            disabled={labBusy}
            onClick={() => setDebugTab("lab")}
          >
            LAB
          </button>

          <button
            className={debugTab === "system" ? "active" : ""}
            type="button"
            aria-pressed={debugTab === "system"}
            disabled={labBusy}
            onClick={() => setDebugTab("system")}
          >
            SYSTEM
          </button>

        </nav>

        <div className="debug-content">

          <div
            className="debug-chat-container"
            hidden={debugTab !== "chat"}
          >

            <ChatPanel
              key={activeUser?.id ?? "no-user"}
              chat={chat}
              user={activeUser}
              disabled={lifecycle.isClosing || labBusy}
              isActive={debugOpen && debugTab === "chat"}
            />

          </div>

          {debugOpen && debugTab === "memory" && (

            <MemoryInspectorPanel
              key={activeUser?.id ?? "no-user"}
              user={activeUser}
              disabled={lifecycle.isClosing || chat.isSending || labBusy}
            />

          )}

          {debugOpen && debugTab === "cognition" && (

            <CognitiveInspectorPanel
              key={activeUser?.id ?? "no-user"}
              user={activeUser}
              disabled={lifecycle.isClosing || chat.isSending || labBusy}
            />

          )}

          {debugOpen && debugTab === "lab" && (
            <LabPanel
              key={activeUser?.id ?? "no-user"}
              user={activeUser}
              disabled={lifecycle.isClosing || chat.isSending}
              onBusyChange={setLabBusy}
            />
          )}

          {debugTab !== "chat"
            && debugTab !== "lab"
            && debugTab !== "memory"
            && debugTab !== "cognition" && (

            <>
              <SessionPanel
                session={session}
                disabled={
                  lifecycle.isClosing || chat.isSending || labBusy
                }
              />

              {debugOpen && debugTab === "system" && (

                <InferenceSettingsPanel
                  key={activeUser?.id ?? "no-user"}
                  user={activeUser}
                  disabled={lifecycle.isClosing || chat.isSending || labBusy}
                />

              )}

              {visibleEvents.map((event) => (

                <article className="debug-event" key={event.id}>

                  <span className={`event-type ${event.type}`}>
                    {event.type}
                  </span>

                  <p>{event.message}</p>

                </article>

              ))}
            </>
          )}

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
