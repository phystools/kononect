"""Time stamps and short messages between Kinects over their infrared projectors (`kononect.multikonnect.optical_time_bus`).

The optical sync of `kinect_sync` already lets a Kinect see when another one switches its projector on and off, to about
0.25-0.5 ms. This adds *which* cycle that was, like a slow I2C bus made of light:

- switching on is the clock: it happens exactly once per cycle,
- the time until switching off is the data: 2 bits per cycle, in steps of 2 ms,
- an extra long step marks the start of a message, an address says who talks, a checksum ends it,
- everybody talks in the own time slot only, so there are no collisions, and answers by acknowledging what was understood.

Pure logic: it computes projector windows for firmware `OP 0x1B` and reads measured edges. It sends nothing by itself and
never touches the projector's power, only when it is on. Design, limits and next steps: `docs/OPTICAL_TIME_BUS.md`.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import IntEnum

STEP_UFRAMES = 16           # 2 ms; USB microframes of 125 us
START = 5                   # steps by which the window is shortened to mark a start; data uses 0..3
_COUNTER_BITS = 14
_BITS = 3 + 2 + _COUNTER_BITS + 5                                # address, kind, counter, checksum
SYMBOLS = 1 + _BITS // 2


class Kind(IntEnum):
    TIME = 0                # "this message began in my cycle number N"
    ACK = 1                 # "I understood your N"
    BEGIN = 2               # "start recording at my cycle number N"
    END = 3


@dataclass(frozen=True)
class Message:
    address: int            # 0..7
    kind: Kind
    counter: int            # 0..16383; cycles of the sender

    def encode(self) -> list[int]:
        """Steps by which the projector goes off earlier, one per cycle."""
        v = (self.address & 7) << (2 + _COUNTER_BITS) | (int(self.kind) & 3) << _COUNTER_BITS | self.counter & ((1 << _COUNTER_BITS) - 1)
        v = v << 5 | _crc5(v, 5 + _COUNTER_BITS)
        return [START, *((v >> s) & 3 for s in range(_BITS - 2, -1, -2))]

    @classmethod
    def decode(cls, steps: list[int]) -> "Message | None":
        if len(steps) != SYMBOLS or steps[0] != START or any(not 0 <= s <= 3 for s in steps[1:]):
            return None
        v = 0
        for s in steps[1:]:
            v = v << 2 | s
        body = v >> 5
        if _crc5(body, 5 + _COUNTER_BITS) != v & 31:
            return None
        return cls(body >> (2 + _COUNTER_BITS), Kind(body >> _COUNTER_BITS & 3), body & ((1 << _COUNTER_BITS) - 1))


def _crc5(value: int, bits: int) -> int:
    c = 0x1F
    for i in range(bits - 1, -1, -1):
        c = (c << 1) ^ (0x05 if (c >> 4 ^ value >> i) & 1 else 0)
        c &= 0x1F
    return c ^ 0x1F


class Sender:
    """Turns a queue of messages into one projector window per cycle."""

    def __init__(self, address: int, window: tuple[int, int]) -> None:
        self.address, self.window = int(address), window
        if window[1] - window[0] < (START + 4) * STEP_UFRAMES:
            raise ValueError("the time slot is too short to carry data")
        self._queue: deque[tuple[Kind, int | None]] = deque()
        self._steps: deque[int] = deque()

    def put(self, kind: Kind, counter: int | None = None) -> None:
        """`counter=None`: the cycle in which the message begins, filled in when it does."""
        self._queue.append((kind, counter))

    def window_for(self, cycle: int) -> tuple[int, int]:
        """`(win_start, win_end)` for this cycle; must be set before the cycle's `win_end` comes up."""
        if not self._steps and self._queue:
            kind, n = self._queue.popleft()
            self._steps.extend(Message(self.address, kind, cycle if n is None else n).encode())
        shorter = self._steps.popleft() if self._steps else 0
        return self.window[0], self.window[1] - shorter * STEP_UFRAMES


class Receiver:
    """Reads messages from the edges that one camera sees of another Kinect's projector.

    Cameras look away between pictures, so edges go missing. A message repeated with the same content is pieced together.
    """

    def __init__(self, window: tuple[int, int], cycle_uframes: int) -> None:
        self.window, self.cycle = window, int(cycle_uframes)
        self._steps: deque[tuple[int, int | None]] = deque(maxlen=SYMBOLS)
        self._last: int | None = None
        self.messages = self.damaged = 0

    def edge(self, off_at_uframes: float, cycle_index: int) -> tuple[Message, int] | None:
        """`off_at_uframes`: when the projector went off, since the cycle began (it does at `window[0]` before "on").

        `cycle_index`: the receiver's own count of cycles. Returns a message and the receiver's index of its first cycle.
        """
        step = (self.window[1] - off_at_uframes) / STEP_UFRAMES
        s = round(step)
        ok = abs(step - s) < 0.45 and (0 <= s <= 3 or s == START)
        if self._last is not None:
            for missed in range(self._last + 1, min(cycle_index, self._last + 1 + SYMBOLS)):
                self._steps.append((missed, None))
        self._last = cycle_index
        self._steps.append((cycle_index, s if ok else None))
        if len(self._steps) < SYMBOLS or self._steps[0][1] != START:
            return None
        steps = [x[1] for x in self._steps]
        gaps = [i for i, x in enumerate(steps) if x is None]
        # One or two lost pictures can be filled in: the checksum tells which filling is right, if only one is
        if len(gaps) > 1:
            self.damaged += 1
            return None
        found = [m for m in (Message.decode([x if x is not None else f for x in steps]) for f in (range(4) if gaps else (0,))) if m is not None]
        if len(found) != 1:
            self.damaged += 1
            return None
        self.messages += 1
        return found[0], self._steps[0][0]


class CycleOffset:
    """Agreement between two devices about cycle numbers: `theirs = mine + offset`, accepted once two messages say the same."""

    def __init__(self) -> None:
        self.offset: int | None = None
        self._said: int | None = None

    def note(self, msg: Message, my_cycle: int) -> bool:
        if msg.kind is not Kind.TIME:
            return False
        o = (msg.counter - my_cycle) % (1 << _COUNTER_BITS)
        if o == self._said:
            self.offset = o
        self._said = o
        return self.offset == o


__all__ = ["CycleOffset", "Kind", "Message", "Receiver", "STEP_UFRAMES", "SYMBOLS", "Sender"]
