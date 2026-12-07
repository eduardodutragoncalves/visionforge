import asyncio
import json
import logging
from typing import List, Dict, Any
from fastapi import WebSocket

logger = logging.getLogger("VisionForge.Events")

SEND_TIMEOUT_SECONDS = 5.0

class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
        logger.info(f"Client connected. Active connections: {len(self.active_connections)}")

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
            logger.info("Client disconnected")

    @staticmethod
    def _encode(event: str, payload: Dict[str, Any]) -> str:
        """Format: {"event": str, "data": dict}"""
        return json.dumps({"event": event, "data": payload})

    async def _send(self, connection: WebSocket, json_msg: str) -> None:
        try:
            await asyncio.wait_for(connection.send_text(json_msg), timeout=SEND_TIMEOUT_SECONDS)
        except Exception as e:
            logger.error(f"Error sending to websocket: {e!r}")
            self.disconnect(connection)

    async def send_to(self, websocket: WebSocket, event: str, payload: Dict[str, Any]):
        await self._send(websocket, self._encode(event, payload))

    async def broadcast(self, event: str, payload: Dict[str, Any]):
        """Broadcast to all connected clients concurrently.

        Sends used to be awaited one client at a time, so a single stalled client
        held up every broadcaster -- including the training log reader, which then
        stopped draining the runner's pipe. Each send is now bounded by a timeout,
        and a client that times out is dropped.
        """
        json_msg = self._encode(event, payload)
        # Iterate over a copy: a failed send disconnects (mutates) during iteration.
        connections = list(self.active_connections)
        if connections:
            await asyncio.gather(*(self._send(connection, json_msg) for connection in connections))


manager = ConnectionManager()
