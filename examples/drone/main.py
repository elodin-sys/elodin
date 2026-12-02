#!/usr/bin/env uv run

import sys

import numpy as np
import polars as pl
import util
from config import Config, Control, Frame
from sim import system, world

EDU_450_CONFIG = Config(
    control=Control(
        rate_pid_gains=np.array(
            [
                [0.40, 0.40, 2.50],  # P
                [0.02, 0.02, 0.02],  # I
                [0.05, 0.05, 0.01],  # D
            ]
        ),
        angle_p_gains=np.array([4.0, 4.0, 1.0]),
        motor_thrust_exponent=0.65,
        motor_thrust_hover=0.35,
        attitude_control_input_tc=0.1,
        pilot_yaw_rate_tc=0.1,
    ),
    mass=1.0,
    inertia_diagonal=np.array([0.1, 0.1, 0.2]),
    start_pos=np.array([0.0, 0.0, 2.0]),
    start_euler_angles=np.array([0.0, 0.0, 0.0]),
    motor_positions=util.motor_positions(np.pi * np.array([0.25, -0.75, 0.75, -0.25]), 0.24),
    motor_thrust_directions=np.array(
        [
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
        ]
    ),
    motor_thrust_curve_path="./motor_thrust_curve.csv",
    simulation_rate=300.0,
    frame=Frame.QUAD_X,
    fast_loop_time_step=(1.0 / 900.0),
    simulation_time=30.0,
    sensor_noise=True,
)

EDU_450_CONFIG.set_as_global()
args = sys.argv[1:]
world, drone = world()
if "--telemetry" in args:
    exec = world.build(
        system(only_rate_control=True), simulation_rate=Config.GLOBAL.simulation_rate
    )
    exec.run(Config.GLOBAL.total_sim_ticks)
    df = exec.history(["drone.body_ang_vel", "drone.motor_ang_vel"])
    print(df)
    df = df.select(
        pl.col("drone.body_ang_vel").arr.get(0).alias("body_ang_vel_x"),
        pl.col("drone.body_ang_vel").arr.get(1).alias("body_ang_vel_y"),
        pl.col("drone.body_ang_vel").arr.get(2).alias("body_ang_vel_z"),
        pl.col("drone.motor_ang_vel").arr.get(0).alias("motor_ang_vel_1"),
        pl.col("drone.motor_ang_vel").arr.get(1).alias("motor_ang_vel_2"),
        pl.col("drone.motor_ang_vel").arr.get(2).alias("motor_ang_vel_3"),
        pl.col("drone.motor_ang_vel").arr.get(3).alias("motor_ang_vel_4"),
    )
    df.write_csv("telemetry.csv")
else:
    world.run(
        system(),
        simulation_rate=Config.GLOBAL.simulation_rate,
        telemetry_rate=Config.GLOBAL.simulation_rate / 3.0,
        generate_real_time=True,
        max_ticks=int(Config.GLOBAL.total_sim_ticks or 1200),
        interactive=False,
    )
