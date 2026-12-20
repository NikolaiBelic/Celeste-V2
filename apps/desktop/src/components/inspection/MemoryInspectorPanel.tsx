import { useState } from "react";

import type { UserSummary } from
  "../../ipc/application";

import { EpisodicInspectorPanel } from
  "./EpisodicInspectorPanel";

import { SemanticInspectorPanel } from
  "./SemanticInspectorPanel";

import "./MemoryInspectorPanel.css";


type MemoryTab = "episodic" | "semantic";


type MemoryInspectorPanelProps = {
  user: UserSummary | null;
  disabled: boolean;
};


export function MemoryInspectorPanel({
  user,
  disabled,
}: MemoryInspectorPanelProps) {

  const [tab, setTab] =
    useState<MemoryTab>("episodic");


  return (
    <section className="memory-inspector">

      <nav
        className="memory-inspector-tabs"
        aria-label="Memory type"
      >

        <button
          type="button"
          aria-pressed={tab === "episodic"}
          className={tab === "episodic" ? "active" : ""}
          onClick={() => setTab("episodic")}
        >
          Episodic
        </button>

        <button
          type="button"
          aria-pressed={tab === "semantic"}
          className={tab === "semantic" ? "active" : ""}
          onClick={() => setTab("semantic")}
        >
          Semantic
        </button>

      </nav>


      <div className="memory-inspector-content">

        {tab === "episodic" ? (

          <EpisodicInspectorPanel
            key={user?.id ?? "no-user"}
            user={user}
            disabled={disabled}
          />

        ) : (

          <SemanticInspectorPanel
            key={user?.id ?? "no-user"}
            user={user}
            disabled={disabled}
          />

        )}

      </div>

    </section>
  );
}