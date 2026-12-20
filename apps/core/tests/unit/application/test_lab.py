import asyncio

from unittest.mock import Mock, AsyncMock
from uuid import uuid4

import pytest

from celeste.application.runtime import (
    ApplicationRuntime,
    NoActiveUserError,
    SessionMismatchError,
    LabPermissionError,
    create_runtime,
)

from celeste.config.settings import Settings

from celeste.lab.replay import ReplayUnavailableError

from celeste.users.models import UserSetupState


@pytest.fixture
def components(monkeypatch):

    admin = Mock(
        id=str(uuid4()),
        is_admin=True,
    )

    regular = Mock(
        id=str(uuid4()),
        is_admin=False,
    )

    user_service = Mock()

    user_service.get_setup_state.return_value = (
        UserSetupState.READY
    )

    users = {
        admin.id: admin,
        regular.id: regular,
    }

    user_service.get_user.side_effect = users.get

    assistant = Mock(
        user_id=admin.id
    )

    assistant.flush_learning = AsyncMock()

    assistant.respond = AsyncMock(
        return_value="Response"
    )

    regular_assistant = Mock(
        user_id=regular.id
    )

    regular_assistant.flush_learning = AsyncMock()

    assistants = {
        admin.id: assistant,
        regular.id: regular_assistant,
    }

    factory = Mock(
        side_effect=lambda user: assistants[user.id]
    )

    trace_reader = Mock()

    source_reader = Mock()

    source = Mock()

    source_reader.get.return_value = source

    monkeypatch.setattr(
        "celeste.application.runtime.ReplaySourceReader",
        Mock(return_value=source_reader),
    )

    service = Mock()

    service.compare = AsyncMock()

    service.get_experiment.return_value = {
        "experiment_id": "experiment",
        "user_id": admin.id,
    }

    runtime = ApplicationRuntime(
        user_service=user_service,
        assistant_factory=factory,
        trace_reader=trace_reader,
        comparison_service=service,
    )

    return (
        runtime,
        admin,
        regular,
        assistant,
        service,
        source_reader,
        source,
    )


@pytest.mark.asyncio
async def test_requires_active_user(components):

    runtime, admin, _, _, service, _, _ = components

    with pytest.raises(NoActiveUserError):

        await runtime.run_comparison(
            admin.id,
            "run",
            "turn",
            "call",
            ["gemma4:12b"],
        )

    service.compare.assert_not_awaited()


@pytest.mark.asyncio
async def test_rejects_session_mismatch(components):

    runtime, admin, regular, _, service, _, _ = components

    await runtime.select_user(admin.id)

    with pytest.raises(SessionMismatchError):

        await runtime.run_comparison(
            regular.id,
            "run",
            "turn",
            "call",
            ["gemma4:12b"],
        )

    service.compare.assert_not_awaited()


@pytest.mark.asyncio
async def test_requires_administrator(components):

    runtime, _, regular, _, service, _, _ = components

    await runtime.select_user(regular.id)

    with pytest.raises(LabPermissionError):

        await runtime.run_comparison(
            regular.id,
            "run",
            "turn",
            "call",
            ["gemma4:12b"],
        )

    service.compare.assert_not_awaited()


@pytest.mark.asyncio
async def test_reads_source_for_active_user(components):

    (
        runtime,
        admin,
        _,
        assistant,
        service,
        source_reader,
        source,
    ) = components

    await runtime.select_user(admin.id)

    result = await runtime.run_comparison(
        admin.id,
        "run",
        "turn",
        "call",
        ["gemma4:12b"],
    )

    source_reader.get.assert_called_once_with(
        admin.id,
        "run",
        "turn",
        "call",
    )

    assistant.flush_learning.assert_awaited_once()

    service.compare.assert_awaited_once_with(
        source,
        ["gemma4:12b"],
    )

    assert result is service.compare.return_value


@pytest.mark.asyncio
async def test_flushes_learning_before_comparison(
    components,
):

    runtime, admin, _, assistant, service, _, _ = components

    order = []

    async def flush():

        order.append("flush")

    async def compare(*args):

        order.append("compare")

    assistant.flush_learning.side_effect = flush

    service.compare.side_effect = compare

    await runtime.select_user(admin.id)

    await runtime.run_comparison(
        admin.id,
        "run",
        "turn",
        "call",
        ["gemma4:12b"],
    )

    assert order == [
        "flush",
        "compare",
    ]


@pytest.mark.asyncio
async def test_chat_waits_for_experiment(components):

    runtime, admin, _, assistant, service, _, _ = components

    started = asyncio.Event()
    release = asyncio.Event()

    async def compare(*args):

        started.set()

        await release.wait()

    service.compare.side_effect = compare

    await runtime.select_user(admin.id)

    experiment = asyncio.create_task(
        runtime.run_comparison(
            admin.id,
            "run",
            "turn",
            "call",
            ["gemma4:12b"],
        )
    )

    await asyncio.wait_for(
        started.wait(),
        timeout=1,
    )

    chat = asyncio.create_task(
        runtime.respond(
            "Hola",
            expected_user_id=admin.id,
        )
    )

    try:

        await asyncio.sleep(0)

        assistant.respond.assert_not_awaited()

        assert not chat.done()

    finally:

        release.set()

        await asyncio.gather(
            experiment,
            chat,
        )

    assistant.respond.assert_awaited_once_with(
        "Hola"
    )


@pytest.mark.asyncio
async def test_user_change_waits_for_experiment(
    components,
):

    runtime, admin, regular, _, service, _, _ = components

    started = asyncio.Event()
    release = asyncio.Event()

    async def compare(*args):

        started.set()

        await release.wait()

    service.compare.side_effect = compare

    await runtime.select_user(admin.id)

    experiment = asyncio.create_task(
        runtime.run_comparison(
            admin.id,
            "run",
            "turn",
            "call",
            ["gemma4:12b"],
        )
    )

    await asyncio.wait_for(
        started.wait(),
        timeout=1,
    )

    selection = asyncio.create_task(
        runtime.select_user(regular.id)
    )

    try:

        await asyncio.sleep(0)

        assert not selection.done()

        assert runtime.active_user == admin

    finally:

        release.set()

        await asyncio.gather(
            experiment,
            selection,
        )

    assert runtime.active_user == regular


@pytest.mark.asyncio
async def test_reads_saved_experiment(components):

    runtime, admin, _, _, service, _, _ = components

    await runtime.select_user(admin.id)

    experiment = await runtime.get_experiment(
        admin.id,
        "experiment",
    )

    service.get_experiment.assert_called_once_with(
        admin.id,
        "experiment",
    )

    assert experiment["user_id"] == admin.id


@pytest.mark.asyncio
async def test_non_admin_cannot_read_experiments(
    components,
):

    runtime, _, regular, _, service, _, _ = components

    await runtime.select_user(regular.id)

    with pytest.raises(LabPermissionError):

        await runtime.get_experiment(
            regular.id,
            "experiment",
        )

    service.get_experiment.assert_not_called()


@pytest.mark.asyncio
async def test_unavailable_lab(components):

    runtime, admin, _, _, _, _, _ = components

    runtime._comparison_service = None

    await runtime.select_user(admin.id)

    with pytest.raises(ReplayUnavailableError):

        await runtime.run_comparison(
            admin.id,
            "run",
            "turn",
            "call",
            ["gemma4:12b"],
        )


def test_rejects_lab_in_prod_before_storage(tmp_path):

    settings = Settings(
        environment="prod",
        data_dir=tmp_path / "prod",
    )

    with pytest.raises(
        ValueError,
        match="only enabled in DEV",
    ):

        create_runtime(
            settings,
            Mock(),
            Mock(),
            comparison_service=Mock(),
        )

    assert not settings.data_dir.exists()

@pytest.mark.asyncio
async def test_lists_experiments_for_active_admin(
    components,
):

    runtime, admin, _, _, service, _, _ = components

    service.list_experiments.return_value = {
        "user_id": admin.id,
        "experiments": [],
    }

    await runtime.select_user(admin.id)

    page = await runtime.list_experiments(
        admin.id,
        limit=10,
        before_experiment_id=None,
    )

    service.list_experiments.assert_called_once_with(
        admin.id,
        limit=10,
        before_experiment_id=None,
    )

    assert page["user_id"] == admin.id


@pytest.mark.asyncio
async def test_non_admin_cannot_list_experiments(
    components,
):

    runtime, _, regular, _, service, _, _ = components

    await runtime.select_user(regular.id)

    with pytest.raises(LabPermissionError):

        await runtime.list_experiments(
            regular.id
        )

    service.list_experiments.assert_not_called()