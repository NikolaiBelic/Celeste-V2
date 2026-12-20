import { useEffect, useState } from "react";


type Cursor = string | number;

type PageLoader<T, C extends Cursor> = (
  cursor: C | null,
) => Promise<T>;

type CursorReader<T, C extends Cursor> = (
  page: T,
) => C | null;


type InspectionState<T> =
  | { status: "idle" }
  | { status: "blocked" }
  | { status: "loading" }
  | { status: "ready"; page: T }
  | { status: "error"; message: string };


type StoredResult<T, C extends Cursor> = {
  loader: PageLoader<T, C>;
  cursors: (C | null)[];
  state: InspectionState<T>;
};


export function useInspectionPagination<
  T,
  C extends Cursor = number
>(
  loader: PageLoader<T, C> | null,
  readNextCursor: CursorReader<T, C>,
  enabled: boolean,
) {

  const [cursors, setCursors] =
    useState<(C | null)[]>([null]);

  const [stored, setStored] =
    useState<StoredResult<T, C> | null>(null);


  useEffect(() => {

    if (!loader || !enabled) {
      return;
    }

    let cancelled = false;

    setStored(null);

    async function load(
      currentLoader: PageLoader<T, C>,
    ) {

      try {

        const page = await currentLoader(
          cursors[cursors.length - 1],
        );

        if (!cancelled) {

          setStored({
            loader: currentLoader,
            cursors,
            state: {
              status: "ready",
              page,
            },
          });
        }

      } catch (error) {

        if (!cancelled) {

          setStored({
            loader: currentLoader,
            cursors,
            state: {
              status: "error",
              message: String(error),
            },
          });
        }
      }
    }

    void load(loader);

    return () => {
      cancelled = true;
    };

  }, [loader, enabled, cursors]);


  const state: InspectionState<T> =
    !loader
      ? { status: "idle" }
      : !enabled
        ? { status: "blocked" }
        : stored?.loader === loader
          && stored.cursors === cursors
            ? stored.state
            : { status: "loading" };


  const nextCursor =
    state.status === "ready"
      ? readNextCursor(state.page)
      : null;


  function refresh() {

    if (enabled && loader) {
      setCursors([null]);
    }
  }


  function next() {

    if (!enabled || nextCursor === null) {
      return;
    }

    setCursors((previous) => (
      previous === cursors
        ? [...previous, nextCursor]
        : previous
    ));
  }


  function previous() {

    if (!enabled || cursors.length <= 1) {
      return;
    }

    setCursors((current) => (
      current === cursors
        ? current.slice(0, -1)
        : current
    ));
  }


  return {
    state,
    pageNumber: cursors.length,
    canNext: nextCursor !== null,
    canPrevious: cursors.length > 1,
    refresh,
    next,
    previous,
  };
}