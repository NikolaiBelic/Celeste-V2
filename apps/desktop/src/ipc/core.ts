import { invoke } from "@tauri-apps/api/core";

export type CoreHealth = {
  status: "ok";
  protocol_version: number;
};

export async function getCoreHealth(): Promise<CoreHealth> {
  return invoke<CoreHealth>("core_health");
}