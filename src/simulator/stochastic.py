"""
Stochastic Event Generator for Race Simulation.

Models random race events: Safety Car, Virtual Safety Car,
and Yellow Flags with configurable probabilities and durations.
"""

import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

import numpy as np

from src.utils.logger import get_logger
from src.utils.helpers import load_config

logger = get_logger("stochastic")


class EventType(Enum):
    """Types of stochastic race events."""
    NONE = "none"
    SAFETY_CAR = "safety_car"
    VSC = "virtual_safety_car"
    YELLOW_FLAG = "yellow_flag"


@dataclass
class RaceEvent:
    """Represents a single random race event."""
    event_type: EventType
    start_lap: int
    duration: int  # laps
    end_lap: int = 0

    def __post_init__(self):
        self.end_lap = self.start_lap + self.duration - 1


class StochasticEventGenerator:
    """
    Generates random race events based on configurable per-lap
    probabilities. Handles event conflicts and cooldowns.
    """

    def __init__(self, config: Dict = None):
        cfg = (config or load_config()).get("simulator", {}).get("stochastic", {})
        self.sc_prob = cfg.get("safety_car_prob", 0.03)
        self.sc_dur_min = cfg.get("safety_car_duration_min", 3)
        self.sc_dur_max = cfg.get("safety_car_duration_max", 6)
        self.vsc_prob = cfg.get("vsc_prob", 0.02)
        self.vsc_dur_min = cfg.get("vsc_duration_min", 2)
        self.vsc_dur_max = cfg.get("vsc_duration_max", 4)
        self.yellow_prob = cfg.get("yellow_flag_prob", 0.01)
        self.sc_lap_time = cfg.get("safety_car_lap_time", 120.0)

        # Internal state
        self._active_event: Optional[RaceEvent] = None
        self._event_history: List[RaceEvent] = []
        self._cooldown = 0  # Laps before next event can occur
        self._rng = np.random.default_rng()

    def reset(self, seed: int = None) -> None:
        """Reset event generator for a new simulation run."""
        self._active_event = None
        self._event_history = []
        self._cooldown = 0
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        else:
            self._rng = np.random.default_rng()

    def check_events(self, lap: int, total_laps: int) -> EventType:
        """
        Check for stochastic events on the given lap.

        Logic:
            - No events during cooldown
            - No events in first 3 or last 3 laps
            - If active event exists, check if it ends
            - Otherwise roll dice for new event

        Args:
            lap: Current lap number
            total_laps: Total race laps

        Returns:
            Active event type for this lap
        """
        # No events near race start/end
        if lap <= 3 or lap >= total_laps - 2:
            return EventType.NONE

        # Check if active event ends
        if self._active_event is not None:
            if lap <= self._active_event.end_lap:
                return self._active_event.event_type
            else:
                # Event just ended — start cooldown
                logger.debug(
                    "Event ended: %s (laps %d-%d)",
                    self._active_event.event_type.value,
                    self._active_event.start_lap,
                    self._active_event.end_lap,
                )
                self._active_event = None
                self._cooldown = 5  # 5-lap cooldown between events

        # Cooldown
        if self._cooldown > 0:
            self._cooldown -= 1
            return EventType.NONE

        # Roll for new events (priority: SC > VSC > Yellow)
        roll = self._rng.random()

        if roll < self.sc_prob:
            duration = self._rng.integers(self.sc_dur_min, self.sc_dur_max + 1)
            self._active_event = RaceEvent(EventType.SAFETY_CAR, lap, duration)
            self._event_history.append(self._active_event)
            logger.info("🚨 SAFETY CAR on lap %d (duration: %d laps)", lap, duration)
            return EventType.SAFETY_CAR

        elif roll < self.sc_prob + self.vsc_prob:
            duration = self._rng.integers(self.vsc_dur_min, self.vsc_dur_max + 1)
            self._active_event = RaceEvent(EventType.VSC, lap, duration)
            self._event_history.append(self._active_event)
            logger.info("⚠️  VSC on lap %d (duration: %d laps)", lap, duration)
            return EventType.VSC

        elif roll < self.sc_prob + self.vsc_prob + self.yellow_prob:
            self._active_event = RaceEvent(EventType.YELLOW_FLAG, lap, 1)
            self._event_history.append(self._active_event)
            logger.debug("🟡 Yellow flag on lap %d", lap)
            return EventType.YELLOW_FLAG

        return EventType.NONE

    def get_lap_time_modifier(
        self, event: EventType, base_lap_time: float
    ) -> float:
        """
        Compute modified lap time under an event.

        Safety Car: lap time becomes ~120s (neutralized)
        VSC: lap time increased by ~40% (delta speed)
        Yellow Flag: +2-5s (localized slowdown)

        Returns:
            Modified lap time in seconds
        """
        if event == EventType.SAFETY_CAR:
            return self.sc_lap_time

        elif event == EventType.VSC:
            return base_lap_time * 1.4

        elif event == EventType.YELLOW_FLAG:
            return base_lap_time + self._rng.uniform(2.0, 5.0)

        return base_lap_time

    def is_pit_window(self, event: EventType) -> bool:
        """
        Determine if the current event creates a favorable pit window.

        Safety car dramatically reduces pit loss; VSC also helps.
        """
        return event in (EventType.SAFETY_CAR, EventType.VSC)

    def get_pit_loss_modifier(self, event: EventType) -> float:
        """
        Return multiplier for pit stop time loss during events.

        Under SC: pit loss is reduced because the whole field is slow.
        Under VSC: partial reduction.
        """
        if event == EventType.SAFETY_CAR:
            return 0.3  # Only 30% of normal pit loss
        elif event == EventType.VSC:
            return 0.6  # 60% of normal pit loss
        return 1.0

    def get_event_history(self) -> List[Dict]:
        """Return history of all events in the simulation."""
        return [
            {
                "type": e.event_type.value,
                "start_lap": e.start_lap,
                "end_lap": e.end_lap,
                "duration": e.duration,
            }
            for e in self._event_history
        ]

    @property
    def active_event(self) -> Optional[EventType]:
        """Return currently active event type, or None."""
        if self._active_event is not None:
            return self._active_event.event_type
        return None
