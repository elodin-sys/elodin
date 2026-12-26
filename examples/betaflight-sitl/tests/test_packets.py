"""Tests for the Betaflight SITL UDP packet boundary."""

import struct

import numpy as np
import pytest

from comms import (
    BetaflightSyncBridge,
    FDMPacket,
    RCPacket,
    ServoPacket,
    ServoPacketRaw,
    build_fdm_from_components,
    pack_fdm_components,
)
from sensors import SensorDataBuffer


def test_servo_packet_golden_native_motor_order() -> None:
    """The normalized motor packet is four little-endian floats in BF order."""
    # Native Betaflight order: back-right, front-right, back-left, front-left.
    motors = np.array([0.125, 0.25, 0.5, 1.0])
    golden = bytes.fromhex("0000003e 0000803e 0000003f 0000803f")

    assert ServoPacket(motor_speed=motors).pack() == golden

    decoded = ServoPacket.from_bytes(golden)
    np.testing.assert_array_equal(decoded.motor_speed, motors)


def test_rc_packet_golden_channel_order() -> None:
    """The RC packet keeps its timestamp and 16 channels in AETR/AUX order."""
    # Roll, pitch, throttle, yaw, AUX1, followed by centered unused channels.
    channels = np.array([1600, 1400, 1000, 1550, 1800, *([1500] * 11)], dtype=np.uint16)
    golden = bytes.fromhex(
        "000000000000f83f "  # timestamp: 1.5 as a little-endian double
        "4006 7805 e803 0e06 0807 "
        "dc05 dc05 dc05 dc05 dc05 dc05 dc05 dc05 dc05 dc05 dc05"
    )

    assert RCPacket(timestamp=1.5, channels=channels).pack() == golden

    decoded = RCPacket.from_bytes(golden)
    assert decoded.timestamp == 1.5
    np.testing.assert_array_equal(decoded.channels, channels)


def test_fdm_packet_field_layout_and_round_trip() -> None:
    """The FDM packet contains 18 little-endian doubles in protocol order."""
    packet = FDMPacket(
        timestamp=1.0,
        imu_angular_velocity_rpy=np.array([2.0, 3.0, 4.0]),
        imu_linear_acceleration_xyz=np.array([5.0, 6.0, 7.0]),
        imu_orientation_quat=np.array([8.0, 9.0, 10.0, 11.0]),
        velocity_xyz=np.array([12.0, 13.0, 14.0]),
        position_xyz=np.array([15.0, 16.0, 17.0]),
        pressure=18.0,
    )

    packed = packet.pack()
    assert len(packed) == 144
    assert struct.unpack("<18d", packed) == tuple(float(value) for value in range(1, 19))

    decoded = FDMPacket.from_bytes(packed)
    assert decoded.timestamp == packet.timestamp
    np.testing.assert_array_equal(decoded.imu_angular_velocity_rpy, packet.imu_angular_velocity_rpy)
    np.testing.assert_array_equal(
        decoded.imu_linear_acceleration_xyz, packet.imu_linear_acceleration_xyz
    )
    np.testing.assert_array_equal(decoded.imu_orientation_quat, packet.imu_orientation_quat)
    np.testing.assert_array_equal(decoded.velocity_xyz, packet.velocity_xyz)
    np.testing.assert_array_equal(decoded.position_xyz, packet.position_xyz)
    assert decoded.pressure == packet.pressure


def test_raw_servo_packet_field_layout_and_round_trip() -> None:
    """The raw packet has an aligned count followed by 16 PWM floats."""
    pwm_output = np.arange(1000.0, 1160.0, 10.0)
    packet = ServoPacketRaw(motor_count=4, pwm_output=pwm_output)

    packed = packet.pack()
    assert len(packed) == 68
    assert struct.unpack("<Hxx16f", packed) == (4, *pwm_output)

    decoded = ServoPacketRaw.from_bytes(packed)
    assert decoded.motor_count == 4
    np.testing.assert_array_equal(decoded.pwm_output, pwm_output)


@pytest.mark.parametrize(
    ("packet_type", "valid_size"),
    [
        (FDMPacket, 144),
        (RCPacket, 40),
        (ServoPacket, 16),
        (ServoPacketRaw, 68),
    ],
)
def test_packet_decoder_rejects_short_datagram(packet_type, valid_size: int) -> None:
    """A truncated UDP datagram must not be interpreted as a complete packet."""
    with pytest.raises(ValueError, match=rf"Data too short: {valid_size - 1} < {valid_size}"):
        packet_type.from_bytes(bytes(valid_size - 1))


def test_pack_fdm_components_matches_build_fdm_from_components() -> None:
    """Direct FDM packing produces the exact same 144-byte payload as FDMPacket.pack()."""
    world_pos = np.array([0.1, -0.2, 0.3, 0.92736185, 1.5, -2.5, 12.0])
    world_vel = np.array([0.05, -0.04, 0.03, 4.0, -5.0, 6.0])
    accel = np.array([0.2, -0.3, 9.81])
    gyro = np.array([0.11, -0.22, 0.33])

    expected = build_fdm_from_components(world_pos, world_vel, accel, gyro, 2.5).pack()
    assert pack_fdm_components(world_pos, world_vel, accel, gyro, 2.5) == expected

    buf = SensorDataBuffer()
    buf.update(
        world_pos=world_pos,
        world_vel=world_vel,
        accel=accel,
        gyro=gyro,
        timestamp=2.5,
        copy=False,
    )
    assert buf.build_fdm().pack() == expected


def test_sync_bridge_recovers_from_delayed_connected_udp_connection_refused() -> None:
    """Delayed ICMP port-unreachable on connected FDM/RC UDP sockets must not abort lockstep."""
    servo_payload = ServoPacket(motor_speed=np.array([0.1, 0.2, 0.3, 0.4])).pack()

    class _FlakySendSocket:
        def __init__(self, fail_once: bool) -> None:
            self.fail_once = fail_once
            self.sent: list[bytes] = []

        def send(self, data: bytes) -> int:
            if self.fail_once:
                self.fail_once = False
                raise ConnectionRefusedError("delayed ICMP port unreachable")
            self.sent.append(data)
            return len(data)

    class _StubRecvSocket:
        def __init__(self, timeout_once: bool = False) -> None:
            self.timeout_once = timeout_once

        def settimeout(self, _timeout: float) -> None:
            pass

        def recv_into(self, buf: bytearray) -> int:
            if self.timeout_once:
                self.timeout_once = False
                raise TimeoutError("timed out")
            buf[: len(servo_payload)] = servo_payload
            return len(servo_payload)

    bridge = BetaflightSyncBridge(timeout_ms=10)
    bridge._started = True
    bridge._step_count = 5  # Simulate mid-run / post-step-0 lockstep.
    state_sock = _FlakySendSocket(fail_once=True)
    rc_sock = _FlakySendSocket(fail_once=True)
    bridge._state_socket = state_sock  # type: ignore[assignment]
    bridge._rc_socket = rc_sock  # type: ignore[assignment]
    bridge._pwm_socket = _StubRecvSocket()  # type: ignore[assignment]

    fdm = FDMPacket(timestamp=1.0)
    rc = RCPacket(timestamp=1.0)
    motors = bridge.step(fdm, rc)

    np.testing.assert_allclose(motors, [0.1, 0.2, 0.3, 0.4], atol=1e-6)
    assert len(state_sock.sent) == 1
    assert len(rc_sock.sent) == 1
    assert bridge._step_count == 6

    # If Betaflight truly stops responding after a refused send, step() raises TimeoutError.
    bridge._state_socket = _FlakySendSocket(fail_once=True)  # type: ignore[assignment]
    bridge._pwm_socket = _StubRecvSocket(timeout_once=True)  # type: ignore[assignment]
    with pytest.raises(TimeoutError):
        bridge.step(FDMPacket(timestamp=1.1), RCPacket(timestamp=1.1))
