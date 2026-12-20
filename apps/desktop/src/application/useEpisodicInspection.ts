import { useEffect, useState } from "react";

import type { ChatRole } from "../ipc/chat";

import {
  getEpisodicMemory,
  type EpisodicInspectionPage,
} from "../ipc/inspection";


const PAGE_SIZE = 25;


type InspectionQuery = {
  role: ChatRole | null;
  cursors: (number | null)[];
};


type InspectionState =
  | { status: "idle" }
  | { status: "blocked" }
  | { status: "loading" }
  | { status: "ready"; page: EpisodicInspectionPage }
  | { status: "error"; message: string };


type StoredResult = {
  userId: string;
  query: InspectionQuery;
  state: InspectionState;
};


export function useEpisodicInspection(
  userId: string | null,
  enabled: boolean,
) {

  const [query, setQuery] = useState<InspectionQuery>({
    role: null,
    cursors: [null],
  });

  const [storedResult, setStoredResult] =
    useState<StoredResult | null>(null);


  useEffect(() => {

    if (!userId || !enabled) {
      return;
    }

    let cancelled = false;

    setStoredResult(null);

    async function loadPage(id: string) {

      try {

        const page = await getEpisodicMemory(
          id,
          {
            limit: PAGE_SIZE,
            role: query.role,
            beforeId:
              query.cursors[query.cursors.length - 1],
          },
        );

        if (!cancelled) {

          setStoredResult({
            userId: id,
            query,
            state: {
              status: "ready",
              page,
            },
          });
        }

      } catch (error) {

        if (!cancelled) {

          setStoredResult({
            userId: id,
            query,
            state: {
              status: "error",
              message: String(error),
            },
          });
        }
      }
    }

    void loadPage(userId);

    return () => {
      cancelled = true;
    };

  }, [userId, enabled, query]);


  const state: InspectionState =
    !userId
      ? { status: "idle" }
      : !enabled
        ? { status: "blocked" }
        : storedResult?.userId === userId
          && storedResult.query === query
            ? storedResult.state
            : { status: "loading" };


  function selectRole(role: ChatRole | null) {

    if (!enabled) {
      return;
    }

    setQuery({
      role,
      cursors: [null],
    });
  }


  function refresh() {

    if (!enabled) {
      return;
    }

    setQuery({
      role: query.role,
      cursors: [null],
    });
  }


  function loadOlder() {

    if (
      !enabled
      || state.status !== "ready"
      || state.page.next_before_id === null
    ) {
      return;
    }

    const cursor = state.page.next_before_id;

    setQuery((previous) => (
      previous === query
        ? {
            ...previous,
            cursors: [
              ...previous.cursors,
              cursor,
            ],
          }
        : previous
    ));
  }


  function loadNewer() {

    if (!enabled || query.cursors.length <= 1) {
      return;
    }

    setQuery((previous) => (
      previous === query
        ? {
            ...previous,
            cursors: previous.cursors.slice(0, -1),
          }
        : previous
    ));
  }


  return {
    state,
    role: query.role,
    pageNumber: query.cursors.length,
    canLoadNewer: query.cursors.length > 1,
    canLoadOlder:
      state.status === "ready"
      && state.page.next_before_id !== null,
    selectRole,
    refresh,
    loadOlder,
    loadNewer,
  };
}


export type EpisodicInspectionController =
  ReturnType<typeof useEpisodicInspection>;