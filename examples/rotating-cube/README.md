# Rotating Cube

A single rigid body spinning at a constant angular velocity about world +X, paired with an ENU geodetic origin and Editor gauge panels:

- `geo_position_gauge` (ENU to NED display)
- `component_monitor` on `cube.world_pos`
- `orientation_gauge` attitude gimbals in both NED and ECEF frames

## Run

```sh
elodin editor examples/rotating-cube/main.py
```

Or run headless:

```sh
elodin run examples/rotating-cube/main.py
```
