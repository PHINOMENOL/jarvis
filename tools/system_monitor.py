"""
tools/system_monitor.py — System statistics monitor for JARVIS.

Collects CPU, RAM, disk, battery, temperature, network,
uptime, and process information using psutil.

Requirements:
    pip install psutil

Usage:
    monitor = SystemMonitor()
    result = await monitor.get_status()
    print(result.to_string())
"""

import asyncio
import platform
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from core.logger import get_logger

logger = get_logger(__name__)


# ──────────────────────────────────────────────
# Result dataclass
# ──────────────────────────────────────────────

@dataclass
class SystemStatus:
    """
    Complete system status snapshot.

    Attributes:
        cpu_percent:    CPU usage percentage.
        cpu_cores:      Number of logical CPU cores.
        cpu_freq_mhz:   Current CPU frequency in MHz.
        ram_total_gb:   Total RAM in GB.
        ram_used_gb:    Used RAM in GB.
        ram_percent:    RAM usage percentage.
        disk_total_gb:  Total disk space in GB.
        disk_used_gb:   Used disk space in GB.
        disk_percent:   Disk usage percentage.
        battery_percent: Battery charge percentage (None if desktop).
        battery_plugged: Whether charger is connected.
        temperatures:   Dict of sensor → temperature °C.
        uptime_seconds: System uptime in seconds.
        network_sent_mb:  Total MB sent since boot.
        network_recv_mb:  Total MB received since boot.
        top_processes:  List of top CPU-consuming processes.
        hostname:       Machine hostname.
        os_info:        OS name and version string.
        timestamp:      ISO timestamp of snapshot.
        error:          Error message if collection failed.
        success:        Whether collection succeeded.
    """
    cpu_percent:     float          = 0.0
    cpu_cores:       int            = 0
    cpu_freq_mhz:    float          = 0.0
    ram_total_gb:    float          = 0.0
    ram_used_gb:     float          = 0.0
    ram_percent:     float          = 0.0
    disk_total_gb:   float          = 0.0
    disk_used_gb:    float          = 0.0
    disk_percent:    float          = 0.0
    battery_percent: float | None   = None
    battery_plugged: bool | None    = None
    temperatures:    dict           = field(default_factory=dict)
    uptime_seconds:  float          = 0.0
    network_sent_mb: float          = 0.0
    network_recv_mb: float          = 0.0
    top_processes:   list[dict]     = field(default_factory=list)
    hostname:        str            = ""
    os_info:         str            = ""
    timestamp:       str            = ""
    error:           str            = ""
    success:         bool           = True

    def uptime_str(self) -> str:
        """Return uptime as a human-readable string."""
        td = timedelta(seconds=int(self.uptime_seconds))
        days    = td.days
        hours   = td.seconds // 3600
        minutes = (td.seconds % 3600) // 60
        if days:
            return f"{days}d {hours}h {minutes}m"
        if hours:
            return f"{hours}h {minutes}m"
        return f"{minutes}m"

    def to_string(self) -> str:
        """Format status as a rich human-readable report."""
        if not self.success:
            return f"❌ System monitor error: {self.error}"

        lines = [
            f"🖥️  System Status — {self.hostname}",
            f"   OS:      {self.os_info}",
            f"   Uptime:  {self.uptime_str()}",
            f"   Time:    {self.timestamp[:19]}",
            "",
            f"⚡ CPU:    {self.cpu_percent:.1f}% "
            f"({self.cpu_cores} cores @ {self.cpu_freq_mhz:.0f} MHz)",
            f"🧠 RAM:    {self.ram_used_gb:.1f} / {self.ram_total_gb:.1f} GB "
            f"({self.ram_percent:.1f}%)",
            f"💾 Disk:   {self.disk_used_gb:.1f} / {self.disk_total_gb:.1f} GB "
            f"({self.disk_percent:.1f}%)",
        ]

        # Battery
        if self.battery_percent is not None:
            plug = "🔌 Charging" if self.battery_plugged else "🔋 On battery"
            lines.append(f"🔋 Battery: {self.battery_percent:.0f}% — {plug}")

        # Temperature
        if self.temperatures:
            temps = ", ".join(
                f"{k}: {v:.0f}°C"
                for k, v in list(self.temperatures.items())[:3]
            )
            lines.append(f"🌡️  Temp:    {temps}")

        # Network
        lines.append(
            f"🌐 Network: ↑ {self.network_sent_mb:.1f} MB  "
            f"↓ {self.network_recv_mb:.1f} MB"
        )

        # Top processes
        if self.top_processes:
            lines.append("")
            lines.append("📊 Top Processes:")
            for proc in self.top_processes[:5]:
                lines.append(
                    f"   {proc['name']:<20} CPU: {proc['cpu']:.1f}%  "
                    f"RAM: {proc['ram']:.1f}%"
                )

        return "\n".join(lines)


# ──────────────────────────────────────────────
# System Monitor
# ──────────────────────────────────────────────

class SystemMonitor:
    """
    Collects system statistics using psutil.

    All collection runs in a thread executor to avoid
    blocking the async event loop (psutil is sync).
    """

    async def get_status(self) -> SystemStatus:
        """
        Collect a full system status snapshot.

        Returns:
            SystemStatus with all available metrics.
        """
        try:
            return await asyncio.get_event_loop().run_in_executor(
                None, self._collect
            )
        except Exception as e:
            logger.error(f"System monitor error: {e}")
            return SystemStatus(success=False, error=str(e))

    async def get_cpu(self) -> float:
        """Return current CPU usage percentage."""
        try:
            import psutil
            return await asyncio.get_event_loop().run_in_executor(
                None, lambda: psutil.cpu_percent(interval=0.5)
            )
        except Exception:
            return 0.0

    async def get_ram(self) -> dict:
        """Return RAM usage info."""
        try:
            import psutil
            mem = psutil.virtual_memory()
            return {
                "total_gb":  round(mem.total / 1e9, 2),
                "used_gb":   round(mem.used  / 1e9, 2),
                "percent":   mem.percent,
            }
        except Exception:
            return {}

    async def get_disk(self, path: str = "/") -> dict:
        """Return disk usage for a given path."""
        try:
            import psutil
            disk = psutil.disk_usage(path)
            return {
                "total_gb": round(disk.total / 1e9, 2),
                "used_gb":  round(disk.used  / 1e9, 2),
                "percent":  disk.percent,
            }
        except Exception:
            return {}

    async def get_processes(self, limit: int = 10) -> list[dict]:
        """Return top CPU-consuming processes."""
        try:
            return await asyncio.get_event_loop().run_in_executor(
                None, lambda: self._top_processes(limit)
            )
        except Exception:
            return []

    # ──────────────────────────────────────────
    # Sync collection (runs in executor)
    # ──────────────────────────────────────────

    def _collect(self) -> SystemStatus:
        """Synchronous system stats collection."""
        try:
            import psutil
        except ImportError:
            return SystemStatus(
                success=False,
                error="psutil not installed. Run: pip install psutil",
            )

        status = SystemStatus(timestamp=datetime.utcnow().isoformat())

        # ── CPU ───────────────────────────────
        try:
            status.cpu_percent  = psutil.cpu_percent(interval=0.5)
            status.cpu_cores    = psutil.cpu_count(logical=True) or 0
            freq = psutil.cpu_freq()
            status.cpu_freq_mhz = freq.current if freq else 0.0
        except Exception as e:
            logger.debug(f"CPU stats error: {e}")

        # ── RAM ───────────────────────────────
        try:
            mem = psutil.virtual_memory()
            status.ram_total_gb = round(mem.total / 1e9, 2)
            status.ram_used_gb  = round(mem.used  / 1e9, 2)
            status.ram_percent  = mem.percent
        except Exception as e:
            logger.debug(f"RAM stats error: {e}")

        # ── Disk ──────────────────────────────
        try:
            disk = psutil.disk_usage("/")
            status.disk_total_gb = round(disk.total / 1e9, 2)
            status.disk_used_gb  = round(disk.used  / 1e9, 2)
            status.disk_percent  = disk.percent
        except Exception as e:
            logger.debug(f"Disk stats error: {e}")

        # ── Battery ───────────────────────────
        try:
            battery = psutil.sensors_battery()
            if battery:
                status.battery_percent = battery.percent
                status.battery_plugged = battery.power_plugged
        except Exception as e:
            logger.debug(f"Battery stats error: {e}")

        # ── Temperature ───────────────────────
        try:
            if hasattr(psutil, "sensors_temperatures"):
                temps = psutil.sensors_temperatures()
                if temps:
                    status.temperatures = {
                        label: readings[0].current
                        for label, readings in temps.items()
                        if readings
                    }
        except Exception as e:
            logger.debug(f"Temperature stats error: {e}")

        # ── Uptime ────────────────────────────
        try:
            status.uptime_seconds = (
                datetime.now() - datetime.fromtimestamp(psutil.boot_time())
            ).total_seconds()
        except Exception as e:
            logger.debug(f"Uptime error: {e}")

        # ── Network ───────────────────────────
        try:
            net = psutil.net_io_counters()
            status.network_sent_mb = round(net.bytes_sent / 1e6, 2)
            status.network_recv_mb = round(net.bytes_recv / 1e6, 2)
        except Exception as e:
            logger.debug(f"Network stats error: {e}")

        # ── Top processes ─────────────────────
        try:
            status.top_processes = self._top_processes(5)
        except Exception as e:
            logger.debug(f"Process stats error: {e}")

        # ── System info ───────────────────────
        try:
            status.hostname = platform.node()
            status.os_info  = f"{platform.system()} {platform.release()}"
        except Exception as e:
            logger.debug(f"OS info error: {e}")

        return status

    def _top_processes(self, limit: int = 5) -> list[dict]:
        """Return top processes by CPU usage."""
        import psutil
        procs = []
        for proc in psutil.process_iter(["name", "cpu_percent", "memory_percent"]):
            try:
                info = proc.info
                if info["cpu_percent"] is not None:
                    procs.append({
                        "name": info["name"] or "unknown",
                        "cpu":  info["cpu_percent"],
                        "ram":  info["memory_percent"] or 0.0,
                    })
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue

        return sorted(procs, key=lambda p: p["cpu"], reverse=True)[:limit]


# ──────────────────────────────────────────────
# Reporting
# ──────────────────────────────────────────────

def format_system_status(status: SystemStatus, operation: str = "full") -> str:
    """
    Render a collected snapshot for the requested reading.

    Args:
        status:    A snapshot returned by SystemMonitor.get_status().
        operation: One of "full", "disk", "memory", "cpu".

    Returns:
        A report containing only measured values — never an estimate.
    """
    header = f"Machine: {status.hostname or 'unknown'} — OS: {status.os_info or 'unknown'}"

    if operation == "disk":
        free_gb = max(status.disk_total_gb - status.disk_used_gb, 0.0)
        return (
            f"{header}\n"
            f"💾 Disk: {status.disk_used_gb:.1f} GB used / {free_gb:.1f} GB free "
            f"of {status.disk_total_gb:.1f} GB total ({status.disk_percent:.1f}% used)"
        )

    if operation == "memory":
        free_gb = max(status.ram_total_gb - status.ram_used_gb, 0.0)
        return (
            f"{header}\n"
            f"🧠 RAM: {status.ram_used_gb:.1f} GB used / {free_gb:.1f} GB available "
            f"of {status.ram_total_gb:.1f} GB total ({status.ram_percent:.1f}% used)"
        )

    if operation == "cpu":
        return (
            f"{header}\n"
            f"⚡ CPU: {status.cpu_percent:.1f}% across {status.cpu_cores} logical cores "
            f"@ {status.cpu_freq_mhz:.0f} MHz"
        )

    return status.to_string()
