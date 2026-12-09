import asyncio
import argparse
from collections import deque
from datetime import datetime, timezone
from threading import Lock
import structlog
from fl_server import config
from fl_server.app import get_serverapp
from fl_server.utils.app_utils import run_server_app
from fl_server.interfaces import rabbitmq_client, mlflow_client
from fl_server.schemas.task import TaskRead, TaskStatus, Status, TrainingEvent

logger = structlog.get_logger()


async def configure() -> dict[str, rabbitmq_client.AsyncRabbitMQClient]:
    """
    Configures MLflow and initializes RabbitMQ for dispatch and status updates.
    Returns a dictionary containing RabbitMQ clients.
    """
    mlflow_client.setup_mlflow(config.MLFLOW_URL, is_central_node=True)

    rabbitmq_clients = {
        "rabbitmq_dispatch": rabbitmq_client.setup_rabbitmq(
            user=config.RABBIT_USERNAME,
            password=config.RABBIT_PASSWORD,
            host=config.RABBIT_HOST,
            port=int(config.RABBIT_PORT),
            heartbeat=30,
            topic="dispatch",
            declare=True,
        ),
        "rabbitmq_status": rabbitmq_client.setup_rabbitmq(
            user=config.RABBIT_USERNAME,
            password=config.RABBIT_PASSWORD,
            host=config.RABBIT_HOST,
            port=int(config.RABBIT_PORT),
            heartbeat=30,
            topic="status",
            declare=True,
        ),
    }

    await rabbitmq_clients["rabbitmq_dispatch"]._connect()
    await rabbitmq_clients["rabbitmq_status"]._connect()

    return rabbitmq_clients


async def _parse_message(message_body: str) -> TaskRead | None:
    """Parses JSON message body into a `TaskRead` object."""
    try:
        task = TaskRead.model_validate_json(message_body)
        return task
    except Exception as e:
        logger.error("Invalid task message received", error=str(e))
        return None


async def _process_task(
    task: TaskRead,
    superlink_url: str,
    rabbitmq_dispatch: rabbitmq_client.AsyncRabbitMQClient,
    rabbitmq_status: rabbitmq_client.AsyncRabbitMQClient,
) -> None:
    """Handles the execution of a federated learning task."""
    events: deque[TrainingEvent] = deque(maxlen=100)
    event_lock = Lock()

    def report_event(message: str) -> None:
        with event_lock:
            events.append(TrainingEvent(timestamp=datetime.now(timezone.utc), message=message))

    def snapshot() -> list[TrainingEvent]:
        with event_lock:
            return list(events)

    try:
        logger.info("Processing task", task_id=task.id)
        report_event("Training task started.")
        app = get_serverapp(task, rabbitmq_dispatch, report_event)
        published = snapshot()
        task_status = TaskStatus(id=task.id, status=Status.RUNNING, training_events=published)
        await rabbitmq_status.publish_message(task_status.model_dump_json())

        worker = asyncio.create_task(asyncio.to_thread(run_server_app, app, superlink_url))
        while not worker.done():
            done, _ = await asyncio.wait({worker}, timeout=5)
            current = snapshot()
            if not done and current != published:
                update = TaskStatus(id=task.id, training_events=current)
                try:
                    await asyncio.wait_for(rabbitmq_status.publish_message(update.model_dump_json()), timeout=3)
                    published = current
                except Exception:
                    logger.warning("Could not publish training progress", task_id=task.id)
        await worker

        report_event("Training task completed successfully.")
        task_status = TaskStatus(id=task.id, status=Status.SUCCESS, training_events=snapshot())
        await rabbitmq_status.publish_message(task_status.model_dump_json())

        logger.info("Task completed successfully", task_id=task.id)

    except Exception as e:
        logger.exception("Error processing task", task_id=task.id)
        phase = getattr(e, "training_phase", "Starting the training task")
        failure_reason = f"{phase} failed ({type(e).__name__})."
        report_event(failure_reason)
        task_status = TaskStatus(
            id=task.id,
            status=Status.FAILED,
            failure_reason=failure_reason,
            training_events=snapshot(),
        )
        await rabbitmq_status.publish_message(task_status.model_dump_json())


async def event_handler(
    message_body: str,
    superlink_url: str,
    rabbitmq_dispatch: rabbitmq_client.AsyncRabbitMQClient,
    rabbitmq_status: rabbitmq_client.AsyncRabbitMQClient,
) -> None:
    """Handles an incoming RabbitMQ message by parsing and processing the task."""
    task = await _parse_message(message_body)
    if task is None:
        logger.warning("Dropping invalid task message")
        return

    await _process_task(task, superlink_url, rabbitmq_dispatch, rabbitmq_status)


async def main(superlink_url: str) -> None:
    """
    Main entry point for the FL server.
    Subscribes to the 'dispatch' queue and processes tasks indefinitely.
    """
    rabbitmq_clients = await configure()
    dispatch_client = rabbitmq_clients["rabbitmq_dispatch"]
    status_client = rabbitmq_clients["rabbitmq_status"]

    if not dispatch_client._connection or not status_client._connection:
        raise RuntimeError("RabbitMQ connections are not established.")

    logger.info("Starting FL server dispatch consumer...", superlink_url=superlink_url)

    async def dispatch_callback(body: str) -> None:
        """Callback for each 'dispatch' message."""
        await event_handler(body, superlink_url, dispatch_client, status_client)

    # Listen forever on the 'dispatch' queue
    while True:
        try:
            await dispatch_client.listen_forever(dispatch_callback)
        except asyncio.CancelledError:
            logger.info("FL server main loop cancelled.")
            return
        except Exception as e:
            logger.error(f"Dispatch consumer error: {e}")
            await asyncio.sleep(5)  # Retry after a delay


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Start the FL server")
    parser.add_argument(
        "--superlink", type=str, default="0.0.0.0:9091", help="Superlink URL"
    )
    args = parser.parse_args()

    logger.info("Starting FL server", superlink_url=args.superlink)

    try:
        asyncio.run(main(args.superlink))
    except KeyboardInterrupt:
        logger.info("FL server shutting down gracefully")
