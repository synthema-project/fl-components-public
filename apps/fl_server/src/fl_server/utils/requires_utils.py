from flwr.common import Message


class ClientReplyError(RuntimeError):
    def __init__(self, node_id: int, summary: str, details: str) -> None:
        super().__init__(details)
        self.node_id = node_id
        self.summary = summary


def check_success_clients(messages: list[Message]) -> None:
    """Fail at the original stage instead of treating error replies as data."""
    for msg in messages:
        node = msg.metadata.src_node_id
        if msg.has_error():
            raise ClientReplyError(
                node, "reported a Flower error",
                f"Client {node} raised error {msg.error.code}: {msg.error.reason}",
            )
        if not msg.has_content():
            raise ClientReplyError(node, "returned no content", f"Client {node} returned no content")
        config = msg.content.configs_records.get("config", None)
        if config is None:
            raise ClientReplyError(node, "returned no status record", f"Client {node} returned no status record")
        success = config.get("success", None)
        if not isinstance(success, bool):
            raise TypeError(f"Client {node}: success must be boolean, got {type(success)}")
        if not success:
            raise ClientReplyError(
                node, "reported a failure",
                f"Client {node} failed: {config.get('message', 'unspecified failure')}",
            )
        print(f"Client {node} {config.get('message', 'completed successfully')}")
