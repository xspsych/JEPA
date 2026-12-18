"""One observation per encounter, with confirmed changes and no votes from the live episode."""
from dataclasses import dataclass
import numpy as np


@dataclass
class LeaderSequence:
    """Use a distinct sentinel (e.g. 'absent') for no visible leader."""
    leader: str | None = None
    pending: str | None = None
    segment: int = -1
    claimed: bool = False

    def observe(self, leader):
        if leader is None:
            raise ValueError("Missing leader state")
        if self.segment < 0 or (self.pending == leader and leader != self.leader):
            self.leader = leader
            self.pending = None
            self.segment += 1
            self.claimed = False
        else:
            self.pending = None if leader == self.leader else leader
        return self.segment

    def claim(self, eligible):
        if self.segment < 0 or self.claimed or self.pending is not None or not eligible:
            return False
        self.claimed = True
        return True


def mature(previous, cutoff, reserve=4):
    """Each tuple contains the row, label completion, and confirmed change frame."""
    return [row for row, resolved, closed in previous
            if closed is not None and resolved is not None and max(resolved,closed) <= cutoff-reserve]
