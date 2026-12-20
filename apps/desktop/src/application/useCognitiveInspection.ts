import { useMemo } from "react";

import {
  getCognitiveTurns,
  getCognitiveEvents,
  type CognitiveTurnPage,
  type CognitiveEventPage,
} from "../ipc/cognition";

import {
  useInspectionPagination,
} from "./useInspectionPagination";


const TURN_PAGE_SIZE = 15;

const EVENT_PAGE_SIZE = 10;


export function useCognitiveTurns(
  userId: string | null,
  enabled: boolean,
) {

  const loader = useMemo(() => {

    if (!userId) {
      return null;
    }

    return (cursor: string | null) => (
      getCognitiveTurns(
        userId,
        TURN_PAGE_SIZE,
        cursor,
      )
    );

  }, [userId]);


  return useInspectionPagination<
    CognitiveTurnPage,
    string
  >(
    loader,
    (page) => page.next_before_turn_id,
    enabled,
  );
}


export function useCognitiveEvents(
  userId: string,
  turnId: string,
  enabled: boolean,
) {

  const loader = useMemo(() => (

    (cursor: number | null) => (
      getCognitiveEvents(
        userId,
        turnId,
        EVENT_PAGE_SIZE,
        cursor ?? 0,
      )
    )

  ), [userId, turnId]);


  return useInspectionPagination<
    CognitiveEventPage
  >(
    loader,
    (page) => page.next_after_index,
    enabled,
  );
}