"""Feature vector with explicit availability flags."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class FeatureVector:
    values: dict[str, float] = field(default_factory=dict)
    available: dict[str, bool] = field(default_factory=dict)

    def set(self, name: str, value: float, *, available: bool = True) -> None:
        self.values[name] = float(value)
        self.available[name] = available

    def get(self, name: str, default: float = 0.0) -> float:
        return float(self.values.get(name, default))

    def is_available(self, name: str) -> bool:
        return bool(self.available.get(name, False))

    def usable(self, name: str) -> float:
        """Value if available, otherwise 0. Does not pretend 0 means dissimilar."""
        if not self.is_available(name):
            return 0.0
        return self.get(name)

    def to_record(self) -> dict[str, object]:
        return {
            "values": dict(self.values),
            "unavailable": sorted(name for name, known in self.available.items() if not known),
        }

    @classmethod
    def from_record(cls, record: dict) -> "FeatureVector":
        unavailable = set(record["unavailable"])
        vector = cls()
        for name, value in record["values"].items():
            vector.set(name, value, available=name not in unavailable)
        return vector
