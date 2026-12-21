import {
  useState,
  type FormEvent,
} from "react";

import type {
  SessionController,
} from "../../application/useSession";

import "./SessionPanel.css";


type SessionPanelProps = {
  session: SessionController;
  disabled?: boolean;
};


export function SessionPanel({
  session,
  disabled = false,
}: SessionPanelProps) {

  const [displayName, setDisplayName] = useState("");
  const [newUserName, setNewUserName] = useState("");

  const { state } = session;


  function handleAdminRegistration(
    event: FormEvent<HTMLFormElement>,
  ) {

    event.preventDefault();

    const name = displayName.trim();

    if (disabled || !name) {
      return;
    }

    void session.registerAdmin(name);
  }


  async function handleUserRegistration(
    event: FormEvent<HTMLFormElement>,
  ) {

    event.preventDefault();

    const name = newUserName.trim();

    if (
      disabled
      || !name
      || state.status !== "ready"
      || state.snapshot.application.setup_state !== "ready"
      || !state.snapshot.application.active_user?.is_admin
    ) {
      return;
    }

    const registered = await session.register(name);

    if (registered) {
      setNewUserName("");
    }
  }


  return (
    <section className="session-panel">

      <header className="session-header">

        <h3>User session</h3>

        <button
          type="button"
          className="session-refresh"
          disabled={disabled || state.status === "loading"}
          onClick={() => void session.refresh()}
        >
          Refresh
        </button>

      </header>

      {state.status === "loading" && (
        <p
          className="session-message"
          role="status"
        >
          Loading application session...
        </p>
      )}

      {state.status === "error" && (
        <div
          className="session-error"
          role="alert"
        >
          <strong>Session status unavailable</strong>
          <p>{state.message}</p>
        </div>
      )}

      {state.status === "ready" && (

        <>
          {state.snapshot.application.setup_state ===
            "initial_setup_required" && (

            <form
              className="session-setup"
              onSubmit={handleAdminRegistration}
            >

              <p className="session-message">
                Register the initial administrator.
              </p>

              <label htmlFor="admin-name">
                Display name
              </label>

              <input
                id="admin-name"
                value={displayName}
                onChange={(event) => {
                  setDisplayName(event.target.value);
                }}
                disabled={disabled}
                required
                autoComplete="off"
              />

              <button
                type="submit"
                className="session-primary"
                disabled={disabled || !displayName.trim()}
              >
                Create administrator
              </button>

            </form>
          )}

          {state.snapshot.application.setup_state ===
            "admin_recovery_required" && (

            <div className="session-error" role="alert">
              Administrator recovery is required.
            </div>
          )}

          {state.snapshot.application.setup_state ===
            "ready" && (

            <>
              <div className="session-active-user">

                <span className="session-label">
                  Active user
                </span>

                <strong>
                  {state.snapshot.application.active_user
                    ?.display_name ?? "No user selected"}
                </strong>

              </div>

              <div className="session-users">

                <span className="session-label">
                  Available users
                </span>

                {state.snapshot.users.map((user) => {

                  const active =
                    state.snapshot.application.active_user?.id
                    === user.id;

                  return (

                    <button
                      key={user.id}
                      type="button"
                      className={
                        `session-user ${active ? "active" : ""}`
                      }
                      disabled={disabled || active}
                      aria-pressed={active}
                      onClick={() => {
                        void session.select(user.id);
                      }}
                    >

                      <span className="session-avatar">
                        {user.display_name
                          .slice(0, 1)
                          .toUpperCase()}
                      </span>

                      <span className="session-user-details">

                        <strong>
                          {user.display_name}
                        </strong>

                        <span>
                          {user.is_admin
                            ? "Administrator"
                            : "User"}
                        </span>

                      </span>

                      {active && (

                        <span className="session-selected">
                          Active
                        </span>

                      )}

                    </button>
                  );
                })}

              </div>

              {state.snapshot.application.active_user?.is_admin && (

                <form
                  className="session-setup session-create-user"
                  onSubmit={handleUserRegistration}
                >

                  <label htmlFor="new-user-name">
                    New user display name
                  </label>

                  <input
                    id="new-user-name"
                    value={newUserName}
                    onChange={(event) => {
                      setNewUserName(event.target.value);
                    }}
                    disabled={disabled}
                    required
                    autoComplete="off"
                  />

                  <button
                    type="submit"
                    className="session-primary"
                    disabled={disabled || !newUserName.trim()}
                  >
                    Create user
                  </button>

                </form>
              )}
            </>
          )}
        </>
      )}

    </section>
  );
}