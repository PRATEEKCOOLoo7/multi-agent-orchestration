import asyncio
import logging
import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Coroutine, Optional

log = logging.getLogger(__name__)


@dataclass
class HeartbeatConfig:
    agent_name: str
    interval_sec: float
    jitter_sec: float = 0.0
    backoff_factor: float = 1.0  # 1.0 = no backoff
    max_interval_sec: float = 3600.0
    cooldown_per_entity_sec: float = 0.0
    max_actions_per_cycle: int = 100


@dataclass
class HeartbeatStats:
    total_beats: int = 0
    total_actions: int = 0
    total_noops: int = 0
    total_errors: int = 0
    consecutive_noops: int = 0
    current_interval: float = 0.0
    last_beat_ts: float = 0.0


class HeartbeatScheduler:
    """Proactive agent scheduler.

    Each registered agent gets a heartbeat that fires on an interval.
    On each beat the agent evaluates its environment and decides
    whether to act. If it keeps finding nothing to do, the interval
    gradually increases (backoff). If it acts, the interval resets.
    """

    def __init__(self):
        self._configs: dict[str, HeartbeatConfig] = {}
        self._stats: dict[str, HeartbeatStats] = {}
        self._handlers: dict[str, Callable[[], Coroutine]] = {}
        self._running = False
        self._tasks: list[asyncio.Task] = []
        self._entity_cooldowns: dict[str, dict[str, float]] = {}

    def register(self, config: HeartbeatConfig,
                 handler: Callable[[], Coroutine]):
        self._configs[config.agent_name] = config
        self._stats[config.agent_name] = HeartbeatStats(
            current_interval=config.interval_sec
        )
        self._handlers[config.agent_name] = handler
        self._entity_cooldowns[config.agent_name] = {}
        log.info(
            f"heartbeat registered: {config.agent_name} "
            f"interval={config.interval_sec}s jitter={config.jitter_sec}s"
        )

    async def _beat_loop(self, name: str):
        cfg = self._configs[name]
        stats = self._stats[name]

        while self._running:
            jitter = random.uniform(0, cfg.jitter_sec) if cfg.jitter_sec > 0 else 0
            await asyncio.sleep(stats.current_interval + jitter)

            stats.total_beats += 1
            stats.last_beat_ts = time.monotonic()

            try:
                result = await self._handlers[name]()
                acted = result if isinstance(result, bool) else bool(result)

                if acted:
                    stats.total_actions += 1
                    stats.consecutive_noops = 0
                    # Reset interval on activity
                    stats.current_interval = cfg.interval_sec
                else:
                    stats.total_noops += 1
                    stats.consecutive_noops += 1
                    # Backoff if consistently idle
                    if cfg.backoff_factor > 1.0:
                        stats.current_interval = min(
                            stats.current_interval * cfg.backoff_factor,
                            cfg.max_interval_sec,
                        )

                log.debug(
                    f"[heartbeat:{name}] beat #{stats.total_beats} "
                    f"acted={acted} interval={stats.current_interval:.1f}s"
                )

            except Exception as e:
                stats.total_errors += 1
                log.error(f"[heartbeat:{name}] error on beat #{stats.total_beats}: {e}")

    def check_entity_cooldown(self, agent_name: str, entity_id: str) -> bool:
        """Check if an entity is still in cooldown for this agent."""
        cfg = self._configs.get(agent_name)
        if not cfg or cfg.cooldown_per_entity_sec <= 0:
            return False
        cooldowns = self._entity_cooldowns.get(agent_name, {})
        last_action = cooldowns.get(entity_id, 0)
        return (time.monotonic() - last_action) < cfg.cooldown_per_entity_sec

    def record_entity_action(self, agent_name: str, entity_id: str):
        """Record that an action was taken on an entity (for cooldown tracking)."""
        self._entity_cooldowns.setdefault(agent_name, {})[entity_id] = time.monotonic()

    def start(self):
        self._running = True
        for name in self._configs:
            task = asyncio.create_task(self._beat_loop(name))
            self._tasks.append(task)
        log.info(f"scheduler started with {len(self._tasks)} heartbeats")

    async def stop(self):
        self._running = False
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()
        log.info("scheduler stopped")

    @property
    def all_stats(self) -> dict[str, dict]:
        return {
            name: {
                "beats": s.total_beats,
                "actions": s.total_actions,
                "noops": s.total_noops,
                "errors": s.total_errors,
                "interval": round(s.current_interval, 1),
                "activity_rate": round(
                    s.total_actions / s.total_beats if s.total_beats else 0, 3
                ),
            }
            for name, s in self._stats.items()
        }
