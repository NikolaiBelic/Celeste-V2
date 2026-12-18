import { invoke } from "@tauri-apps/api/core";


export type UserSummary = {
  id: string;
  display_name: string;
  is_admin: boolean;
};


export type SetupState =
  | "initial_setup_required"
  | "admin_recovery_required"
  | "ready";


export type ApplicationStatus = {
  setup_state: SetupState;
  active_user: UserSummary | null;
};


type UsersResponse = {
  users: UserSummary[];
};


type UserResponse = {
  user: UserSummary;
};


export async function getApplicationStatus(): Promise<ApplicationStatus> {

  return invoke<ApplicationStatus>(
    "application_status"
  );
}


export async function listUsers(): Promise<UserSummary[]> {

  const response = await invoke<UsersResponse>(
    "users_list"
  );

  return response.users;
}


export async function selectUser(
  userId: string,
): Promise<UserSummary> {

  const response = await invoke<UserResponse>(
    "users_select",
    {
      userId,
    },
  );

  return response.user;
}


export async function registerInitialAdmin(
  displayName: string,
): Promise<UserSummary> {

  const response = await invoke<UserResponse>(
    "users_register_initial_admin",
    {
      displayName,
    },
  );

  return response.user;
}


export async function registerUser(
  displayName: string,
): Promise<UserSummary> {

  const response = await invoke<UserResponse>(
    "users_register",
    {
      displayName,
    },
  );

  return response.user;
}