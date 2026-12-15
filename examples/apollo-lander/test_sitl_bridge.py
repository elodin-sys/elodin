"""Exercise the UDP boundary and the command retained on a missed exchange."""

import socket
from collections import defaultdict
from contextlib import closing
from unittest.mock import Mock

import sitl_bridge
from sitl_bridge import COMMAND, STATE, SitlBridge


def state():
    return defaultdict(float, world_pos=[0.0] * 3, world_vel=[0.0] * 3)


def test_late_or_invalid_packet_cannot_answer_the_next_request(monkeypatch):
    monkeypatch.setattr(sitl_bridge, "REPLY_TIMEOUT_S", 0.02)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as controller:
        controller.bind(("127.0.0.1", 0))
        controller.settimeout(1)
        with closing(SitlBridge(controller.getsockname()[1], 0)) as bridge:
            assert bridge.step(5, state()) is None
            request, address = controller.recvfrom(1024)
            assert STATE.unpack(request)[0] == 5
            for packet in (
                COMMAND.pack(5, *([0.0] * 6)),
                b"short",
                COMMAND.pack(10, *([0.0] * 6)) + b"extra",
                COMMAND.pack(10, *([float("nan")] * 6)),
                COMMAND.pack(10, 0.8, 0, 0, 0, 1, 0.1),
            ):
                controller.sendto(packet, address)
            assert bridge.step(10, state()) == (0.8, [0, 0, 0, 1], 0.1)
            assert (bridge.attempts, bridge.replies, bridge.timeouts) == (2, 1, 1)


def test_send_error_is_an_unanswered_attempt(monkeypatch):
    with closing(SitlBridge(9013, 0)) as bridge:
        sock = Mock()
        sock.sendto.side_effect = OSError("send failed")
        with monkeypatch.context() as patch:
            patch.setattr(bridge, "sock", sock)
            assert bridge.step(5, state()) is None
        assert (bridge.attempts, bridge.replies, bridge.timeouts) == (1, 0, 0)
