import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from flwr.common import ParametersRecord, MetricsRecord
from fl_server.app import (
    configure_mlflow,
    load_model_and_data,
    execute_training_loop,
    get_serverapp,
)
from fl_server import config
from fl_server.schemas.task import TaskRead


@pytest.fixture
def task():
    return TaskRead(
        num_synthetic_samples=25,
        user_id="user_id",
        use_case="use_case",
        model_name="model_name",
        model_version=1,
        num_global_iterations=2,
        id=1,
        status="pending",
        created_at="2021-08-01T00:00:00",
        run_name="run_name",
        experiment_name="experiment_name",
    )


@pytest.fixture
def node_ids():
    return [1, 2, 3]


@pytest.fixture
def driver(node_ids):
    mock = MagicMock()
    mock.get_node_ids.return_value = node_ids
    return mock


@pytest.fixture
def parameters():
    return ParametersRecord()


@pytest.fixture
def metrics():
    return MetricsRecord()


@pytest.mark.asyncio
async def test_configure_mlflow(task, driver, node_ids):
    with (
        patch("fl_server.app.mlflow_utils.create_mlflow_runs") as mock_create_runs,
        patch("fl_server.app.mlflow_client.set_current_config") as mock_set_config,
        patch("fl_server.app.requires.set_run_config") as mock_set_run_config,
    ):
        mock_create_runs.return_value = (
            "experiment_id",
            "parent_run_id",
            "child_run_id",
        )
        await configure_mlflow(task, driver, node_ids)

        mock_create_runs.assert_called_once_with(task.run_name, task.experiment_name, task.id)
        mock_set_config.assert_called_once()
        mock_set_run_config.assert_called_once()


@pytest.mark.asyncio
async def test_load_model_and_data(task, driver, node_ids):
    with (
        patch("fl_server.app.stages.load_model") as mock_load_model,
        patch("fl_server.app.requires.load_data") as mock_load_data,
        patch("fl_server.app.requires.execute_step_zero") as mock_step_zero,
        patch("fl_server.app.requires.prepare_data") as mock_prepare_data,
        patch.dict(config.global_vars, {"aggregator": "agg"}),
    ):
        await load_model_and_data(task, driver, node_ids)

        mock_load_model.assert_called_once()
        mock_load_data.assert_called_once_with(
            driver, node_ids, task.use_case, config.global_vars.get("metadata_documents"), node_names=None
        )
        mock_step_zero.assert_called_once_with(driver, node_ids, config.global_vars)
        mock_prepare_data.assert_called_once_with(driver, node_ids)


@pytest.mark.asyncio
async def test_execute_training_loop(driver, node_ids, parameters):
    n_global_iter = 5
    with (
        patch("fl_server.app.requires.train_model") as mock_train,
        patch("fl_server.app.stages.aggregate_parameters") as mock_aggregate_params,
        patch("fl_server.app.stages.aggregate_metrics") as mock_aggregate_metrics,
        patch("fl_server.app.mlflow_client.log_metrics") as mock_log_metrics,
        patch("fl_server.app.requires.set_parameters") as mock_set_params,
        patch("fl_server.app.requires.evaluate_model", return_value=[]) as mock_evaluate,
    ):
        mock_train.return_value = [(parameters, {}) for _ in range(n_global_iter)]
        mock_aggregate_params.return_value = parameters
        mock_aggregate_metrics.return_value = MetricsRecord({"accuracy": 0.9})

        assert await execute_training_loop(driver, node_ids, parameters, n_global_iter) is parameters

        assert mock_train.call_args_list[0].kwargs == {"current_global_iter": 0, "max_round": 5}
        assert mock_train.call_args_list[-1].kwargs == {"current_global_iter": 4, "max_round": 5}
        assert mock_log_metrics.call_args_list[-1].args[0] == {
            "accuracy": 0.9, "fl/current_round": 5, "fl/max_round": 5}
        assert mock_train.call_count == n_global_iter
        assert mock_aggregate_params.call_count == n_global_iter
        assert mock_log_metrics.call_count == n_global_iter
        assert mock_set_params.call_count == n_global_iter
        assert mock_evaluate.call_count == n_global_iter
        assert mock_evaluate.call_args.kwargs == {"current_global_iter": 4, "max_round": 5}



def test_federated_server_app(task, driver, node_ids, parameters):
    """Tests that the `FederatedServerApp` executes correctly."""
    context = MagicMock()
    filtered_node_ids = [2, 3]

    with (
        patch(
            "fl_server.app.requires.filter_clients", autospec=True
        ) as mock_filter_clients,
        patch("fl_server.app.configure_mlflow", autospec=True) as mock_mlflow_config,
        patch(
            "fl_server.app.load_model_and_data", autospec=True
        ) as mock_model_and_data,
        patch(
            "fl_server.app.requires.get_parameters_from_one_node", autospec=True
        ) as mock_get_parameters,
        patch(
            "fl_server.app.requires.set_parameters", autospec=True
        ) as mock_set_parameters,
        patch(
            "fl_server.app.execute_training_loop", autospec=True
        ) as mock_training_loop,
        patch(
            "fl_server.app.requires.upload_model", autospec=True
        ) as mock_upload_model,
        patch("fl_server.app.requires.generate_synthetic_data", autospec=True) as mock_generate,
        patch("fl_server.app.requires.collect_privacy_budgets", return_value={
            'complete': False, 'reported_nodes': 0, 'total_nodes': 2}),
        patch("fl_server.app.mlflow_client.log_metrics"),
        patch("fl_server.app.set_SMPC_enabled", new_callable=AsyncMock),
        patch("fl_server.app.set_dp_config", new_callable=AsyncMock),
        patch("fl_server.app.requires.start_P2P_server"),
        patch("fl_server.app.requires.discover_peers", return_value=[["peer3"], ["peer2"]]),
        patch("fl_server.app.requires.connect_peers"),
        patch(
            "fl_server.app.mlflow_client.clean_current_config", autospec=True
        ) as mock_clean_mlflow,
        patch(
            "fl_server.app.requires.clean_config", autospec=True
        ) as mock_clean_config,
        patch(
            "fl_server.app.mlflow_client.mlflow.active_run", return_value=False
        ),  # ✅ Mock MLflow correctly
    ):
        mock_filter_clients.return_value = filtered_node_ids
        mock_get_parameters.return_value = parameters
        mock_training_loop.return_value = parameters

        rabbitmq = AsyncMock()
        rabbitmq.publish_message = AsyncMock()

        app = get_serverapp(task, rabbitmq)

        assert hasattr(app, "_main"), "FederatedServerApp must define `_main`"
        assert callable(app._main), "FederatedServerApp._main should be callable"

        app._main(driver, context)

        mock_filter_clients.assert_called_once_with(driver, node_ids, task.use_case, task.selected_nodes, {})
        mock_mlflow_config.assert_called_once_with(task, driver, filtered_node_ids)
        mock_model_and_data.assert_called_once_with(task, driver, filtered_node_ids, {})
        mock_get_parameters.assert_called_once_with(driver, filtered_node_ids)
        mock_set_parameters.assert_called_once()
        mock_training_loop.assert_called_once_with(
            driver, filtered_node_ids, parameters, task.num_global_iterations, None
        )
        mock_upload_model.assert_called_once_with(driver, filtered_node_ids, parameters)
        mock_clean_mlflow.assert_called_once()
        mock_clean_config.assert_called_once_with(driver, filtered_node_ids)
        mock_generate.assert_called_once_with(
            driver, filtered_node_ids, task.num_synthetic_samples, task.use_case, task.model_name,
            node_names={}
        )


@pytest.mark.asyncio
async def test_custom_metadata_is_automatic_and_precedes_preparation(task, driver, node_ids):
    events = []
    with (
        patch('fl_server.app.stages.load_model'),
        patch('fl_server.app.requires.load_data'),
        patch('fl_server.app.requires.execute_step_zero', side_effect=lambda *a: events.append('step_zero')),
        patch('fl_server.app.requires.exchange_custom_metadata', side_effect=lambda *a: events.append('custom_metadata')),
        patch('fl_server.app.requires.prepare_data', side_effect=lambda *a: events.append('prepare_data')),
    ):
        await load_model_and_data(task, driver, node_ids)
    assert events == ['step_zero', 'custom_metadata', 'prepare_data']


@pytest.mark.asyncio
async def test_round_evaluation_uses_updated_parameters_and_logs_separately(driver, node_ids):
    initial, updated = ParametersRecord(), ParametersRecord()
    events = []
    with (
        patch('fl_server.app.requires.train_model', return_value=[(initial, MetricsRecord())]),
        patch('fl_server.app.stages.aggregate_parameters', return_value=updated),
        patch('fl_server.app.stages.aggregate_metrics', side_effect=lambda records, state: records[0]),
        patch('fl_server.app.requires.set_parameters', side_effect=lambda *a: events.append('broadcast')),
        patch('fl_server.app.requires.evaluate_model', side_effect=lambda *a, **kw:
              events.append('evaluate') or [MetricsRecord({'loss': 0.25})]) as evaluate,
        patch('fl_server.app.mlflow_client.log_metrics') as log,
    ):
        await execute_training_loop(driver, node_ids, initial, 1)
    assert events == ['broadcast', 'evaluate']
    assert evaluate.call_args.args[2] is updated
    log.assert_any_call({'eval/loss': 0.25}, step=0)
