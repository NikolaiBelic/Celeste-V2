import {
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";

import {
  getApplicationStatus,
  listUsers,
  selectUser,
  registerInitialAdmin,
  registerUser,
  type ApplicationStatus,
  type UserSummary,
} from "../ipc/application";


export type SessionSnapshot = {
  application: ApplicationStatus;
  users: UserSummary[];
};


export type SessionState =
  | {
      status: "loading";
    }
  | {
      status: "ready";
      snapshot: SessionSnapshot;
    }
  | {
      status: "error";
      message: string;
    };


async function readSession(): Promise<SessionSnapshot> {

  const application = await getApplicationStatus();

  const users = await listUsers();

  return {
    application,
    users,
  };
}


export function useSession() {

  const [state, setState] = useState<SessionState>({
    status: "loading",
  });

  const inFlight = useRef(false);

  const generation = useRef(0);


  const run = useCallback(
    async (
      operation: () => Promise<SessionSnapshot>,
    ): Promise<boolean> => {

      if (inFlight.current) {
        return false;
      }

      inFlight.current = true;

      const currentGeneration = ++generation.current;

      setState({
        status: "loading",
      });

      try {

        const snapshot = await operation();

        if (generation.current === currentGeneration) {

          setState({
            status: "ready",
            snapshot,
          });

          return true;
        }

        return false;

      } catch (error) {

        if (generation.current === currentGeneration) {

          setState({
            status: "error",
            message: String(error),
          });
        }

        return false;

      } finally {

        if (generation.current === currentGeneration) {

          inFlight.current = false;
        }
      }
    },
    [],
  );


  const refresh = useCallback(
    () => run(readSession),
    [run],
  );


  const select = useCallback(
    (userId: string) => run(async () => {

      await selectUser(userId);

      return readSession();
    }),
    [run],
  );


  const registerAdmin = useCallback(
    (displayName: string) => run(async () => {

      await registerInitialAdmin(displayName);

      return readSession();
    }),
    [run],
  );


  const register = useCallback(
    (displayName: string) => run(async () => {

      await registerUser(displayName);

      return readSession();
    }),
    [run],
  );


  useEffect(() => {

    void refresh();

    return () => {

      generation.current += 1;

      inFlight.current = false;
    };

  }, [refresh]);


  return {
    state,
    refresh,
    select,
    registerAdmin,
    register,
  };
}


export type SessionController = ReturnType<typeof useSession>;