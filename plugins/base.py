"""
plugins/base.py — Plugin system base for JARVIS.
"""

import importlib
import inspect
import pkgutil
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Awaitable

from core.logger import get_logger

logger = get_logger(__name__)


@dataclass
class PluginAction:
    name:        str
    description: str
    handler:     Callable[[dict], Awaitable[str]]
    intents:     list[str] = field(default_factory=list)

    async def execute(self, params: dict) -> str:
        return await self.handler(params)


class BasePlugin(ABC):
    name:        str  = ""
    description: str  = ""
    version:     str  = "1.0.0"
    author:      str  = ""
    enabled:     bool = True

    def __init__(self) -> None:
        self._actions: list[PluginAction] = []

    @abstractmethod
    def register(self) -> list[PluginAction]: ...

    async def on_startup(self) -> None: pass
    async def on_shutdown(self) -> None: pass

    def get_actions(self) -> list[PluginAction]:
        if not self._actions:
            self._actions = self.register()
        return self._actions

    def info(self) -> dict:
        return {
            "name":        self.name,
            "description": self.description,
            "version":     self.version,
            "author":      self.author,
            "enabled":     self.enabled,
            "actions":     [a.name for a in self.get_actions()],
        }


class PluginLoader:
    def __init__(self, plugins_dir: Path | None = None) -> None:
        self._dir     = plugins_dir or Path(__file__).parent
        self._plugins: dict[str, BasePlugin] = {}
        logger.info(f"PluginLoader ready | dir={self._dir}")

    def load_all(self) -> int:
        loaded = 0
        for module_info in pkgutil.iter_modules([str(self._dir)]):
            name = module_info.name
            if name.startswith("_") or name == "base":
                continue
            try:
                plugins = self._load_module(name)
                for plugin in plugins:
                    self._plugins[plugin.name] = plugin
                    loaded += 1
            except Exception as e:
                logger.warning(f"Failed to load plugin '{name}': {e}")
        logger.info(f"PluginLoader: {loaded} plugins loaded")
        return loaded

    def load(self, plugin: BasePlugin) -> None:
        self._plugins[plugin.name] = plugin

    def get(self, name: str) -> BasePlugin | None:
        return self._plugins.get(name)

    def get_plugins(self) -> list[BasePlugin]:
        return list(self._plugins.values())

    def get_enabled(self) -> list[BasePlugin]:
        return [p for p in self._plugins.values() if p.enabled]

    def get_all_actions(self) -> list[PluginAction]:
        actions = []
        for plugin in self.get_enabled():
            try:
                actions.extend(plugin.get_actions())
            except Exception as e:
                logger.warning(f"Error getting actions from {plugin.name}: {e}")
        return actions

    async def startup_all(self) -> None:
        for plugin in self.get_enabled():
            try:
                await plugin.on_startup()
            except Exception as e:
                logger.warning(f"Plugin {plugin.name} startup error: {e}")

    async def shutdown_all(self) -> None:
        for plugin in self.get_enabled():
            try:
                await plugin.on_shutdown()
            except Exception as e:
                logger.warning(f"Plugin {plugin.name} shutdown error: {e}")

    def list_info(self) -> list[dict]:
        return [p.info() for p in self._plugins.values()]

    def _load_module(self, module_name: str) -> list:
        full_module = f"plugins.{module_name}"
        found = []
        try:
            module = importlib.import_module(full_module)
        except ImportError as e:
            logger.warning(f"Could not import {full_module}: {e}")
            return found
        for _, obj in inspect.getmembers(module, inspect.isclass):
            if (issubclass(obj, BasePlugin)
                    and obj is not BasePlugin
                    and obj.__module__ == full_module
                    and obj.name):
                try:
                    instance = obj()
                    logger.info(f"Plugin loaded: {instance.name} v{instance.version}")
                    found.append(instance)
                except Exception as e:
                    logger.warning(f"Could not instantiate {obj.__name__}: {e}")
        return found


plugin_loader = PluginLoader()
