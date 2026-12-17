"""A frame-driven lifecycle shared by 2D and 3D trackers."""

from dataclasses import dataclass, field


@dataclass
class Lifecycle:
    max_age: int = 12
    min_hits: int = 1
    hits: int = field(default=0, init=False)
    misses: int = field(default=0, init=False)
    status: str = field(default="tentative", init=False)
    last_seen: int | None = field(default=None, init=False)
    recovered: bool = field(default=False, init=False)
    _frame: int | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if (
            type(self.max_age) is not int
            or type(self.min_hits) is not int
            or self.max_age < 0
            or self.min_hits < 1
        ):
            raise ValueError(
                "max_age and min_hits must be nonnegative and positive integers respectively"
            )

    def update(self, frame: int, matched: bool) -> str:
        if self.status == "deleted":
            raise ValueError("cannot reuse a deleted track")
        if (
            type(frame) is not int
            or frame < 0
            or (self._frame is not None and frame != self._frame + 1)
        ):
            raise ValueError("provide contiguous integer frames")
        if self._frame is None and not matched:
            raise ValueError("a new track requires a match")
        self._frame = frame
        self.recovered = bool(self.misses and matched)
        if matched:
            self.last_seen = frame
            self.hits += 1
            self.misses = 0
            self.status = "confirmed" if self.hits >= self.min_hits else "tentative"
        else:
            self.misses += 1
            self.status = "deleted" if self.misses > self.max_age else "lost"
        return self.status
