from dataclasses import dataclass
from enum import Enum


@dataclass(frozen=True, slots=True)
class User:

    id: int
    display_name: str
    is_admin: bool
    created_at: str
    updated_at: str


class UserSetupState(Enum):

    INITIAL_SETUP_REQUIRED = "initial_setup_required"

    ADMIN_RECOVERY_REQUIRED = "admin_recovery_required"

    READY = "ready"