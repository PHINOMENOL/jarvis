"""
core/events.py — Async event bus for JARVIS.

Allows components to communicate without direct dependencies.
Any component can emit events; any other can subscribe to them.

Event flow example:
    Voice → "user.input" → Intent → "intent.classified"
    → Planner → "plan.created" → Agent → "step.done"
    → Memory → "memory.saved" → "response.ready"

Usage:
    from core.events import bus

    # Subscribe
    @bus.on("user.input")
    async def handle_input(data):
        print(data["text"])

    # Emit
    await bus.emit("user.input", {"text": "Hello JARVIS"})
"""

import asyncio
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Awaitable

from core.logger import get_logger

logger = get_logger(__name__)

# Type alias for async event handler
Handler = Callable[[dict], Awaitable[None]]


# ──────────────────────────────────────────────
# Event
# ──────────────────────────────────────────────

@dataclass
class Event:
    """
    A single event in the JARVIS event bus.

    Attributes:
        name:      Dot-separated event name (e.g. "user.input").
        data:      Arbitrary payload dict.
        timestamp: ISO timestamp of emission.
        source:    Name of the emitting component.
    """
    name:      str
    data:      dict[str, Any]  = field(default_factory=dict)
    timestamp: str             = ""
    source:    str             = ""

    def __post_init__(self) -> None:
        if not self.timestamp:
            self.timestamp = datetime.utcnow().isoformat()


# ──────────────────────────────────────────────
# Event Bus
# ──────────────────────────────────────────────

class EventBus:
    """
    Async publish/subscribe event bus.

    Components subscribe to named events and are called
    asynchronously when those events are emitted.

    Features:
      - Wildcard subscriptions (e.g. "user.*")
      - One-time handlers (auto-unsubscribe after first call)
      - Event history for debugging
      - Error isolation (one bad handler won't break others)
    """

    def __init__(self, history_size: int = 100) -> None:
        self._handlers:     dict[str, list[Handler]] = defaultdict(list)
        self._once_handlers: dict[str, list[Handler]] = defaultdict(list)
        self._history:      list[Event]              = []
        self._history_size  = history_size
        logger.debug("EventBus initialised")

    # ──────────────────────────────────────────
    # Subscribe
    # ──────────────────────────────────────────

    def on(self, event_name: str) -> Callable:
        """
        Decorator to subscribe a handler to an event.

        Supports wildcard suffix (e.g. "step.*" matches
        "step.done", "step.failed", etc.)

        Args:
            event_name: Event name or wildcard pattern.

        Usage:
            @bus.on("user.input")
            async def handle(data): ...
        """
        def decorator(fn: Handler) -> Handler:
            self._handlers[event_name].append(fn)
            logger.debug(f"EventBus: subscribed {fn.__name__!r} → '{event_name}'")
            return fn
        return decorator

    def once(self, event_name: str) -> Callable:
        """
        Decorator to subscribe a one-time handler.

        The handler is automatically removed after first call.

        Args:
            event_name: Event name to listen for once.
        """
        def decorator(fn: Handler) -> Handler:
            self._once_handlers[event_name].append(fn)
            logger.debug(f"EventBus: once-subscribed {fn.__name__!r} → '{event_name}'")
            return fn
        return decorator

    def subscribe(self, event_name: str, handler: Handler) -> None:
        """
        Subscribe a handler programmatically (without decorator).

        Args:
            event_name: Event name to listen for.
            handler:    Async callable to invoke.
        """
        self._handlers[event_name].append(handler)
        logger.debug(f"EventBus: subscribed {handler.__name__!r} → '{event_name}'")

    def unsubscribe(self, event_name: str, handler: Handler) -> None:
        """
        Remove a handler from an event.

        Args:
            event_name: Event name.
            handler:    The handler to remove.
        """
        if handler in self._handlers[event_name]:
            self._handlers[event_name].remove(handler)
            logger.debug(f"EventBus: unsubscribed {handler.__name__!r} from '{event_name}'")

    # ──────────────────────────────────────────
    # Emit
    # ──────────────────────────────────────────

    async def emit(
        self,
        event_name: str,
        data: dict | None = None,
        source: str = "",
    ) -> int:
        """
        Emit an event to all matching subscribers.

        Calls handlers concurrently using asyncio.gather.
        Errors in individual handlers are logged but don't
        propagate to other handlers or the caller.

        Args:
            event_name: The event to emit.
            data:       Payload dict.
            source:     Name of the emitting component.

        Returns:
            Number of handlers called.
        """
        event = Event(
            name=event_name,
            data=data or {},
            source=source,
        )

        # Store in history
        self._history.append(event)
        if len(self._history) > self._history_size:
            self._history.pop(0)

        # Collect matching handlers
        handlers = self._collect_handlers(event_name)
        if not handlers:
            logger.debug(f"EventBus: emit '{event_name}' — no subscribers")
            return 0

        logger.debug(
            f"EventBus: emit '{event_name}' → {len(handlers)} handler(s) | "
            f"source={source!r}"
        )

        # Run all handlers concurrently, isolate errors
        results = await asyncio.gather(
            *[self._safe_call(h, event.data) for h in handlers],
            return_exceptions=True,
        )

        errors = [r for r in results if isinstance(r, Exception)]
        if errors:
            for err in errors:
                logger.error(f"EventBus handler error on '{event_name}': {err}")

        # Fire one-time handlers and remove them
        await self._fire_once_handlers(event_name, event.data)

        return len(handlers)

    def emit_sync(self, event_name: str, data: dict | None = None, source: str = "") -> None:
        """
        Fire-and-forget emit for use in sync contexts.

        Creates a task on the running event loop.
        Falls back silently if no loop is running.
        """
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                loop.create_task(self.emit(event_name, data, source))
        except RuntimeError:
            pass

    # ──────────────────────────────────────────
    # History & Introspection
    # ──────────────────────────────────────────

    def history(self, event_name: str | None = None, limit: int = 20) -> list[Event]:
        """
        Return recent event history.

        Args:
            event_name: Filter by event name (optional).
            limit:      Maximum number of events to return.

        Returns:
            List of recent Event objects.
        """
        events = self._history
        if event_name:
            events = [e for e in events if e.name == event_name]
        return events[-limit:]

    def subscribers(self, event_name: str) -> list[str]:
        """Return names of all handlers subscribed to an event."""
        return [h.__name__ for h in self._handlers.get(event_name, [])]

    def clear(self) -> None:
        """Remove all subscriptions and clear history."""
        self._handlers.clear()
        self._once_handlers.clear()
        self._history.clear()
        logger.info("EventBus cleared.")

    # ──────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────

    def _collect_handlers(self, event_name: str) -> list[Handler]:
        """Collect all handlers matching the event name (including wildcards)."""
        handlers: list[Handler] = []

        # Exact match
        handlers.extend(self._handlers.get(event_name, []))

        # Wildcard matches (e.g. "step.*" matches "step.done")
        prefix = event_name.rsplit(".", 1)[0] if "." in event_name else ""
        if prefix:
            wildcard = f"{prefix}.*"
            handlers.extend(self._handlers.get(wildcard, []))

        # Global wildcard "*"
        handlers.extend(self._handlers.get("*", []))

        return handlers

    async def _fire_once_handlers(self, event_name: str, data: dict) -> None:
        """Fire and remove one-time handlers."""
        once = self._once_handlers.pop(event_name, [])
        if once:
            await asyncio.gather(
                *[self._safe_call(h, data) for h in once],
                return_exceptions=True,
            )

    @staticmethod
    async def _safe_call(handler: Handler, data: dict) -> None:
        """Call a handler, catching and logging any exception."""
        try:
            await handler(data)
        except Exception as e:
            logger.error(f"Handler '{handler.__name__}' raised: {e}")
            raise


# ──────────────────────────────────────────────
# Built-in event name constants
# ──────────────────────────────────────────────

class Events:
    """Namespace for standard JARVIS event names."""

    # User interaction
    USER_INPUT          = "user.input"
    USER_VOICE          = "user.voice"

    # Intent
    INTENT_CLASSIFIED   = "intent.classified"

    # Planning
    PLAN_CREATED        = "plan.created"
    PLAN_COMPLETE       = "plan.complete"

    # Agent / steps
    STEP_STARTED        = "step.started"
    STEP_DONE           = "step.done"
    STEP_FAILED         = "step.failed"
    STEP_SKIPPED        = "step.skipped"

    # Memory
    MEMORY_SAVED        = "memory.saved"
    MEMORY_RETRIEVED    = "memory.retrieved"

    # Response
    RESPONSE_READY      = "response.ready"
    RESPONSE_SPOKEN     = "response.spoken"

    # System
    JARVIS_STARTED      = "jarvis.started"
    JARVIS_SHUTDOWN     = "jarvis.shutdown"
    TOOL_EXECUTED       = "tool.executed"
    ERROR_OCCURRED      = "error.occurred"


# ──────────────────────────────────────────────
# Singleton
# ──────────────────────────────────────────────

bus = EventBus()
