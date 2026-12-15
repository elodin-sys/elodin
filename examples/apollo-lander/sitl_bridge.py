"""Apollo lockstep UDP protocol. Both packets start with the physics tick."""

import logging
import math
import socket
import struct
import time

logger = logging.getLogger(__name__)

STATE = struct.Struct("<Q20d")
COMMAND = struct.Struct("<Q6d")
REPLY_TIMEOUT_S = 0.25


class SitlBridge:
    def __init__(self, state_port: int, command_port: int):
        self.destination = ("127.0.0.1", state_port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self.sock.bind(("127.0.0.1", command_port))
        except OSError:
            self.sock.close()
            raise
        self.attempts = 0
        self.replies = 0
        self.timeouts = 0

    def close(self) -> None:
        self.sock.close()

    def step(self, tick: int, state: dict) -> tuple[float, list[float], float] | None:
        world_vel = [float(x) for x in state["world_vel"]]
        world_pos = [float(x) for x in state["world_pos"]]
        payload = STATE.pack(
            tick,
            float(state["time_s"]),
            float(state["altitude"]),
            float(state["vertical_speed"]),
            world_vel[0],
            world_vel[1],
            world_vel[2],
            float(state["mass"]),
            float(state["ref_alt"]),
            float(state["ref_rate"]),
            float(state["gravity"]),
            float(state["max_thrust"]),
            float(state["thrust_scale"]),
            float(state["track_gain"]),
            float(state["vertical_gain"]),
            float(state["horizontal_gain"]),
            world_pos[0],
            world_pos[1],
            float(state["ref_downrange"]),
            float(state["ref_hspeed"]),
            float(state["ref_hdecel"]),
        )
        self.attempts += 1
        try:
            self.sock.sendto(payload, self.destination)
            deadline = time.monotonic() + REPLY_TIMEOUT_S
            while (remaining := deadline - time.monotonic()) > 0:
                self.sock.settimeout(remaining)
                raw, _ = self.sock.recvfrom(COMMAND.size + 1)
                if len(raw) != COMMAND.size:
                    continue
                reply_tick, *values = COMMAND.unpack(raw)
                if reply_tick == tick and all(math.isfinite(value) for value in values):
                    self.replies += 1
                    return values[0], values[1:5], values[5]
        except TimeoutError:
            pass
        except OSError as err:
            logger.warning("Apollo guidance exchange failed at tick %d: %s", tick, err)
            return None
        self.timeouts += 1
        return None
