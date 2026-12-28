# nox-py (Elodin Python SDK)

The Python interface for Elodin - a platform for rapid design, testing, and simulation of aerospace control systems.

## Overview

nox-py provides a high-performance Python API for building aerospace simulations that leverage:
- **JAX Integration** - GPU-accelerated, differentiable physics simulations
- **Rust Performance** - Critical paths compiled through the NOX backend for maximum speed
- **Flexible Execution** - Multiple runtime modes from development to production
- **Real-Time Visualization** - Live 3D rendering and telemetry through the Elodin Editor
- **Distributed Systems** - Connect to hardware-in-the-loop testing and flight computers

## Architecture

```
┌─────────────────────────────────────────┐
│           Python User Code              │
│  (Systems, Components, World)           │
└────────────┬────────────────────────────┘
             │
┌────────────▼────────────────────────────┐
│          nox-py (PyO3 Bindings)         │
│  - Hierarchical Component System        │
│  - Graph-based Systems                  │
│  - Spatial Math (Quaternions, etc.)     │
└────────────┬────────────────────────────┘
             │
      ┌──────┴─────┬───────────────┐
      │            │               │
┌─────▼─────┐ ┌────▼────┐ ┌────────▼─────┐
│    NOX    │ │Cranelift│ │  Impeller   │
│  Compiler │ │   JAX   │ │  (Pub-Sub)   │
└───────────┘ └─────────┘ └───────┬──────┘
                                  │
                          ┌───────▼───────┐
                          │  Elodin-DB    │
                          │ (Time-Series) │
                          └───────────────┘
```

## Installation

### From Source
```bash
# Clone the repository
git clone https://github.com/elodin-sys/elodin
cd elodin

# Prefer the nix shell (venv is auto-active; no source needed)
nix develop
just install py
```

Without nix:

```bash
uv venv --python 3.13
uvx maturin develop --uv --manifest-path=libs/nox-py/Cargo.toml
.venv/bin/python -c "import elodin"
```

### Quick Start Examples
Once installed, try these examples:
```bash
# From repository root
elodin editor examples/three-body/main.py  # N-body orbital mechanics
elodin editor examples/cube-sat/main.py    # Satellite attitude control
elodin editor examples/rocket/main.py      # 6DOF rocket simulation
elodin editor examples/ball/main.py        # Physics with collisions
elodin editor examples/drone/main.py       # Quadcopter dynamics
```

## Execution Modes

nox-py supports multiple execution modes to fit different workflows:

### 1. Standard Python Script
Run simulations like any Python script:
```python
# sim.py
import elodin as el

w = el.World()
# ... build simulation ...
w.run(system, simulation_rate=120.0)
```

```bash
python sim.py
```

### 2. Elodin Editor (With GUI)
Launch with real-time 3D visualization and telemetry:
```bash
elodin editor sim.py
```

Features:
- Live 3D rendering with camera controls
- Real-time telemetry graphs
- Component inspector
- Simulation controls (play/pause/step)
- Hot-reload on file changes

### 3. Headless Mode
Run simulations without GUI (for CI/CD, batch processing):
```bash
elodin run sim.py
```

### 4. JAX-Only Mode (Pure Python)
Bypass the Rust NOX compiler for JAX-native execution:
```python
# Useful for JAXMarl integration and custom JAX transformations
sim = w.to_jax(system, simulation_rate=120.0)

# Step simulation
sim.step(100)

# Get/set component states
attitude = sim.get_state("attitude", "satellite")
sim.set_state("attitude", "satellite", new_quaternion)

# Pure counterparts take and return a state, for jax.jit, jax.vmap and jax.lax.scan
state = sim.set(sim.state, "attitude", "satellite", new_quaternion)
state = jax.jit(sim.step_fn)(state)
attitude = sim.get(state, "attitude", "satellite")
```
*See full JAX-only example: [../../examples/cube-sat-pysim/main.py](../../examples/cube-sat-pysim/main.py)*

### 5. Compiled Mode
Pre-compile for maximum performance:
```python
exec = w.build(system)              # Uses cranelift-mlir backend (default)
exec = w.build(system, backend="jax-cpu")  # Uses JAX backend for full compatibility
exec.run(1000)  # Run 1000 ticks
df = exec.history(["satellite.world_pos", "satellite.world_vel"])
```

### Execution Backends

nox-py supports two execution backends, selected via `backend` parameter on `w.run()` and `w.build()`:

| Backend | Default | Tick Execution | Supports All JAX Ops | Performance |
|---------|---------|----------------|---------------------|-------------|
| `"cranelift"` | Yes | Pure Rust (no GIL) | No (some limitations) | Fast |
| `"jax-cpu"` | No | Python/JAX per-tick | Yes | Moderate |
| `"jax-gpu"` | No | Python/JAX per-tick | Yes | Good for JAX-heavy models |


### 6. External Control Mode (Real-Time with External Inputs)
Enable external clients to control simulation components:
```python
# Define components with external control metadata
ControlInput = ty.Annotated[
    jax.Array, 
    el.Component("control_input", el.ComponentType.F64, 
                 metadata={"external_control": "true"})
]

# Run simulation in real-time with DB connection
w.run(system, 
      simulation_rate=120.0,      # Simulation frequency (Hz)
      generate_real_time=True,    # Real-time execution
      db_addr="0.0.0.0:2240")    # Listen for external connections
```

External clients can then connect and control these components in real-time. See the [Rust client example](../db/examples/rust_client/README.md) for a complete implementation.

## Performance Profiling

Analyze and optimize your simulation's computational complexity with the built-in profiler:

```bash
# Standard benchmark - runtime metrics only
python sim.py bench --ticks 100

# Full profiling - complexity analysis + runtime metrics + graph visualization
python sim.py bench --ticks 100 --profile
```

### Profiling Output (`--profile` flag)

The profiler provides complexity-weighted analysis to identify truly expensive code paths:

**Complexity-Weighted Hot Spots:**
```
[Hot Spots by Complexity]
Top Python lines by computational cost:

  main.py:180 - 26 ops, 2897 FLOPs (16.2% of compute)
    Code: signal = jax.lax.scan(f, init, signal[2:])[1]
    
  main.py:420 - 3 ops, 1440 FLOPs (8.1% of compute)
    Code: return jnp.concatenate((buffer[1:], a_rel.reshape(1, 3)))
```

**Operation Breakdown by Actual Cost:**
```
[Operation Breakdown]
  By Complexity (estimated FLOPs):
  call                   5769 FLOPs (32.3%) -   97 ops ( 2.0%)  ⚠️ High cost/op
  mhlo.multiply          1185 FLOPs ( 6.6%) - 1068 ops (21.8%)  ✓ Low cost/op
```

The profiler automatically includes:
- **Complexity-weighted rankings** - Operations weighted by computational cost (FLOPs), not just count
- **HLO analysis** - Instruction breakdown and operation categorization
- **Memory footprint** - Per-component memory usage
- **Hot spot identification** - Python source lines ranked by actual compute cost
- **DOT graph visualization** - Computation graphs in Graphviz format (saved to `profile_output/graphs/`)
- **Runtime metrics** - Execution timing and throughput

### Viewing the Computation Graph

After profiling, you can visualize the HLO computation graph. The profiler generates 2 DOT files:

- `cpu_after_optimizations.dot` - Optimized graph (recommended starting point)
- `before_optimizations.dot` - Pre-optimization graph

```bash
# Interactive viewer (recommended - requires xdot)
xdot profile_output/graphs/cpu_after_optimizations.dot

# Or use the exact command from the profile output

# Render to PNG
dot -Tpng profile_output/graphs/cpu_after_optimizations.dot -o graph.png
open graph.png

# Render to SVG (better for large graphs)
dot -Tsvg profile_output/graphs/cpu_after_optimizations.dot -o graph.svg
```

**Install visualization tools (if needed):**
```bash
# macOS (includes both dot and xdot)
brew install graphviz
brew install xdot

# Ubuntu/Debian
sudo apt-get install graphviz xdot
```

### When to Use

- **Development**: Standard `bench` for quick performance checks
- **Optimization**: `bench --profile` to identify computationally expensive code and get actionable insights
- **Verification**: Re-run `bench --profile` after optimizations to measure improvements

Output files are saved to `profile_output/` directory next to your simulation file for easy access.

## Database Integration

### Embedded Database (Default)
Simulations automatically create a temporary database:
```python
w.run(system)  # Creates temp DB in system temp directory
```

When a simulation records to a persistent database with `db_path` or `ELODIN_DB_PATH`,
Elodin also captures project-local Python source files under
`{db}/simulation_source/`. The snapshot is intended for later analysis and
provenance; it includes resolved `.py` modules from the local project, not the
compiled simulation, virtualenv, third-party packages, or non-Python assets.

### Connect to Existing Database
```python
# Start external database
# $ elodin-db run [::]:2240 ~/.elodin/db

# Connect from simulation
w.run(system, db_addr="127.0.0.1:2240")
```

### Save Simulation Data
```python
exec = w.build(system)
exec.run(1000)
exec.save_archive("simulation.arrow", format="arrow")  # Also: "parquet", "csv"
```

## Component Discovery

Discover all components and entities in a simulation without running it:

```bash
# Output JSON with all components and entities
python examples/rocket/main.py components
```

**Output Example:**
```json
{
  "components": [
    {
      "name": "world_pos",
      "type": "f64",
      "shape": [7],
      "metadata": {
        "element_names": "q0,q1,q2,q3,x,y,z",
        "priority": "5"
      }
    },
    {
      "name": "thrust",
      "type": "f64",
      "metadata": {
        "priority": "17"
      }
    }
    // ... more components
  ],
  "entities": [
    {
      "id": 1,
      "name": "rocket",
      "components": ["world_pos", "thrust", "fin_control", ...]
    },
    {
      "id": 0,
      "name": "Globals",
      "components": ["tick", "simulation_time_step"]
    }
  ],
  "total_components": 26,
  "total_entities": 2
}
```

This feature is useful for:
- Understanding simulation structure before running
- Integration with external tools (pipe to `jq` for queries)
- Generating documentation of simulation interfaces
- Debugging component registration and entity relationships
- Discovering which components belong to which entities

## Core Concepts

### World
Container for all components and systems:
```python
w = el.World()
```

### Hierarchical Components & Archetypes
Components are organized hierarchically using dot notation. When you spawn an archetype with a name, that name becomes the root of the component tree:
```python
import elodin as el
import jax.numpy as jnp

@el.dataclass
class Satellite(el.Archetype):
    world_pos: el.WorldPos
    world_vel: el.WorldVel
    inertia: el.Inertia
    
# Creates components: "satellite.world_pos", "satellite.world_vel", "satellite.inertia"
w.spawn(Satellite(
    world_pos=el.SpatialTransform(linear=jnp.array([7000e3, 0, 0])),
    world_vel=el.SpatialMotion(linear=jnp.array([0, 7.5e3, 0])),
    inertia=el.SpatialInertia(mass=500.0)
), name="satellite")
```

### Systems
Transform components each tick:
```python
@el.system
def gravity(q: el.Query[el.WorldPos, el.Inertia]) -> el.Query[el.Force]:
    return q.map(el.Force, lambda pos, inertia: 
        calculate_gravity(pos, inertia))

@el.map
def drag(vel: el.WorldVel) -> el.Force:
    return el.Force(linear=-0.01 * vel.linear())
```

### System Composition
Combine systems with pipes:
```python
physics = gravity | drag | el.six_dof(integrator=el.Integrator.Rk4)
w.run(physics, simulation_rate=120.0)
```

### Graph Systems
Handle relationships between named components:
```python
Edge = el.Annotated[el.Edge, el.Component("constraint")]

@el.system
def spring_force(
    graph: el.GraphQuery[Edge],
    q: el.Query[el.WorldPos]
) -> el.Query[el.Force]:
    return graph.edge_fold(
        left_query=q,
        right_query=q,
        return_type=el.Force,
        init_value=el.Force(),
        fold_fn=spring_calculation
    )
```

## External Control & Hardware-in-the-Loop

nox-py supports external control of simulation components, enabling hardware-in-the-loop testing and real-time control system development.

### Setting Up External Control

1. **Define External Control Components**:
```python
import typing as ty
import elodin as el
import jax.numpy as jnp

# Component with external_control metadata won't be written back by simulation
ThrustCommand = ty.Annotated[
    jax.Array,
    el.Component("thrust_command", el.ComponentType.F64,
                 metadata={"external_control": "true"})
]

@el.dataclass
class Spacecraft(el.Archetype):
    # External control input
    thrust_command: ThrustCommand = field(default_factory=lambda: jnp.float64(0.0))
    # Regular simulation state
    world_pos: el.WorldPos
    world_vel: el.WorldVel
```

2. **Use in Physics Systems**:
```python
@el.map
def apply_thrust(thrust_cmd: ThrustCommand, force: el.Force) -> el.Force:
    # External control directly affects physics
    return force + el.Force(linear=jnp.array([thrust_cmd, 0, 0]))
```

3. **Run in Real-Time Mode**:
```python
# Match simulation rate to real-time for responsive control
w.run(physics_system,
      simulation_rate=120.0,      # 120Hz simulation
      generate_real_time=True,    # Real-time playback
      db_addr="0.0.0.0:2240")     # Accept external connections
```

### Connecting External Controllers

External controllers (flight computers, ground stations, test harnesses) can connect via:
- **TCP/UDP**: Using Impeller protocol
- **Shared Memory**: For local hardware-in-the-loop
- **Serial**: For embedded systems

Example with Rust client:
```rust
// Connect to simulation
let client = Client::connect("127.0.0.1:2240").await?;

// Send control commands
loop {
    let thrust = calculate_thrust_command();
    client.set_component("thrust_command", thrust).await?;
    sleep(Duration::from_millis(10)).await;
}
```

### Real-World Example: Rocket Fin Control

The `rocket.py` example demonstrates external trim control:
```python
# External trim control for rocket fins
FinControlTrim = ty.Annotated[
    jax.Array,
    el.Component("fin_control_trim", el.ComponentType.F64,
                 metadata={"external_control": "true"})
]

@el.map
def aero_coefs(fin_deflect: FinDeflect, fin_trim: FinControlTrim) -> AeroCoefs:
    # Combine autonomous control with external trim
    effective_deflect = jnp.clip(fin_deflect + fin_trim, -40.0, 40.0)
    # ... calculate aerodynamics
```

Run the complete example:
```bash
# Terminal 1: Simulation
python examples/rocket/main.py run 0.0.0.0:2240

# Terminal 2: External controller
cargo run --release -p elodin-db-rust-client

# Terminal 3: Visualization
elodin editor 127.0.0.1:2240
```

### Best Practices

1. **Initialize External Components**: Provide default values for operation before external control connects
2. **Validate Inputs**: Clamp or validate external inputs to prevent instability
3. **Rate Limiting**: External controllers should respect simulation timestep
4. **Failsafe**: Design systems to handle loss of external control gracefully

## Advanced Features

### S10 Process Orchestration
Define complex simulation pipelines:
```python
def plan(out_dir):
    return el.Recipe(
        name="drone_sim",
        path="drone.py",
        addr="[::]:2240",
        optimize=True
    )
```
*Learn more about S10: [../s10/README.md](../s10/README.md)*

### Custom Components
```python
Telemetry = el.Annotated[
    jax.Array,
    el.Component("telemetry", el.ComponentType(el.PrimitiveType.F64, (10,)))
]
```

### Impeller Streaming
Real-time telemetry to external systems:
```python
# Automatic streaming when connected to Elodin-DB
w.run(system, db_addr="127.0.0.1:2240")
```

### GPU Acceleration
```python
# Explicit backend selection:
#   "cranelift" (default), "jax-cpu", "jax-gpu"
exec = w.build(system, backend="jax-gpu", optimize=True)
```

Use GPU backends when your simulation has substantial parallel work (many entities,
large per-entity state, or expensive pairwise interactions). For small worlds (1-10
entities), CPU backends usually win due to GPU launch/transfer overhead.

For strict-realism backend comparison (same 35-body truth scenario on all backends):

```bash
nix develop --command uv run examples/n-body/benchmark_backends.py
```

This example simulates the full 35-body solar-system truth dataset with all-pairs gravity,
updates telemetry at a lower rate than simulation ticks, and overlays truth ghost bodies
for visual comparison in the editor.

To validate strict-realism fidelity after a run:

```bash
# Run benchmark (prints db_path[backend] for each run)
nix develop --command sh -c 'ELODIN_NBODY_BENCH_TICKS=20000 ELODIN_NBODY_BENCH_REPEATS=1 uv run examples/n-body/benchmark_backends.py'

# Export one backend's DB using the printed path
nix develop --command sh -c 'elodin-db export <db_path_from_benchmark_output> --format csv --output /tmp/n-body-export.csv'

# Compute aggregate error metrics and accuracy coefficient
nix develop --command sh -c 'ELODIN_NBODY_EXPORT_DIR=/tmp/n-body-export.csv uv run examples/n-body/accuracy_report.py'
```

Expected behavior for this strict-realism setup:
- Transfers are typically not the bottleneck (H2D/D2H near zero).
- Kernel time dominates and can still favor CPU, especially on FP64-light GPUs.
- GPU becomes more competitive mainly on hardware with strong FP64 throughput or larger parallel workloads.

### Earth Gravity Models

nox-py includes high-performance Earth gravity models for spacecraft simulations:

#### J2 Model
Simple oblate Earth model for quick orbital mechanics:
```python
from elodin.j2 import J2

gravity_model = J2()
# Compute gravitational acceleration at position (x, y, z) for given mass
force = gravity_model.compute_field(x=7000e3, y=0, z=0, mass=500.0)
```
*Implementation: [python/elodin/j2.py](python/elodin/j2.py)*

#### EGM08 Model
High-fidelity spherical harmonic gravity model with real-time performance:
```python
from elodin.egm08 import EGM08

# Initialize with desired degree (higher = more accurate, slower)
# Degree 10: ~0.1ms, Degree 100: ~1ms, Degree 250: ~2.5ms
gravity_model = EGM08(max_degree=64)

# Compute gravitational acceleration
force = gravity_model.compute_field(x=7000e3, y=0, z=0, mass=500.0)
```
*Implementation: [python/elodin/egm08.py](python/elodin/egm08.py)*

**Key Features:**
- Fully vectorized JAX implementation for GPU acceleration
- Pre-computed coefficients downloaded on first use
- Real-time capable: <50ms at full fidelity (degree 2190)
- <2.5ms for typical operational degrees (≤250)

*Read about the optimization approach: [FSW Workshop 2025 Abstract](python/elodin/FSW%20Workshop%202025%20abstract.md)*

This model enables:
- Entire satellite constellation simulations at high fidelity
- Accurate orbit propagation for mission planning
- Real-time conjunction analysis
- Precise landing trajectory calculations

#### Usage in Simulations
```python
@el.map
def gravity_effector(pos: el.WorldPos, mass: el.Inertia) -> el.Force:
    # Use EGM08 for high-fidelity gravity
    gravity_model = EGM08(max_degree=100)
    force = gravity_model.compute_field(
        pos.linear()[0], pos.linear()[1], pos.linear()[2], 
        mass.mass()
    )
    return el.Force(linear=force)

# Add to your system pipeline
sys = gravity_effector | el.six_dof()
```

*See real usage in spacecraft simulations:*
- [Cube-sat with EGM08 gravity](../../examples/cube-sat/main.py#L25) - Degree 64 for accurate ADCS
- [Cube-sat JAX simulation](../../examples/cube-sat-pysim/main.py#L26) - Degree 10 for faster training

## Examples

### Three-Body Problem
*Full implementation: [../../examples/three-body/main.py](../../examples/three-body/main.py)*
```python
import elodin as el
import jax.numpy as jnp

w = el.World(frame=el.Frame.GCRF)

# Spawn three bodies - names become component hierarchy roots
w.spawn(el.Body(
    world_pos=el.WorldPos(linear=jnp.array([1.0, 0.0, 0.0])),
    world_vel=el.WorldVel(linear=jnp.array([0.0, 0.5, 0.0])),
    inertia=el.Inertia(1.0)
), name="body_a")  # Creates: body_a.world_pos, body_a.world_vel, body_a.inertia

# Define gravity system
@el.system
def gravity(graph: el.GraphQuery[Edge], q: el.Query[el.WorldPos, el.Inertia]) -> el.Query[el.Force]:
    # ... implement N-body gravity ...
    
w.run(el.six_dof(sys=gravity))
```

### Spacecraft ADCS
*Full implementation: [../../examples/cube-sat/main.py](../../examples/cube-sat/main.py) | JAX-only version: [../../examples/cube-sat-pysim/main.py](../../examples/cube-sat-pysim/main.py)*
```python
# Complete MEKF, LQR control, reaction wheels, and sensor simulation
sys = sensors | kalman_filter | control | actuators | el.six_dof()
w.run(sys, simulation_rate=120.0)
```

### Rocket with Aerodynamics
*Full implementation: [../../examples/rocket/main.py](../../examples/rocket/main.py)*
```python
# 6DOF rocket simulation with drag, thrust curves, and fin control
sys = non_effectors | el.six_dof(sys=effectors, integrator=el.Integrator.Rk4)
```

### Additional Examples
- **Ball with Bounce**: [../../examples/ball/sim.py](../../examples/ball/sim.py) - Simple physics with collision detection
- **Drone Control**: [../../examples/drone/sim.py](../../examples/drone/sim.py) - Quadcopter dynamics and control

## Integration with Other Tools

### JAXMarl
JAX RL libraries such as JAXMarl expect environments whose `reset` and `step` are pure functions
of an explicit state. `sim.step_fn`, `sim.get` and `sim.set` provide exactly that, so the whole
environment step can be jitted and vectorized across environments:
```python
import elodin as el
import jax
import jax.numpy as jnp

world, system = build_drone_swarm()  # four drones named drone_0 .. drone_3
sim = world.to_jax(system, simulation_rate=50.0)
agents = [f"drone_{i}" for i in range(4)]

def reset(key):
    state = sim.state
    for agent, k in zip(agents, jax.random.split(key, len(agents))):
        pos = sim.get(state, "world_pos", agent)
        state = sim.set(state, "world_pos", agent, pos.at[4:].add(jax.random.normal(k, (3,))))
    return state

def step(state, actions):
    for agent in agents:
        state = sim.set(state, "control", agent, actions[agent])
    state = sim.step_fn(state)
    obs = {agent: sim.get(state, "sensors", agent) for agent in agents}
    return state, obs

# 1024 environments, each with its own start positions, stepped in parallel
states = jax.vmap(reset)(jax.random.split(jax.random.key(0), 1024))
states, obs = jax.jit(jax.vmap(step))(states, actions)
```

### OpenAI Gym
```python
class ElodinEnv(gym.Env):
    def __init__(self):
        self.sim = build_world().to_jax(system)
    
    def step(self, action):
        self.sim.set_state("control", "agent", action)
        self.sim.step(1)
        return self.sim.get_state("observation", "agent")
```
*JAXSim implementation: [python/elodin/jaxsim.py](python/elodin/jaxsim.py)*

### Native C and C++ hosts
`sim.export_model(path)` writes one passive, synchronous simulation step with its initial state,
versioned schema and build manifest. `World.export_model` can also retain named prepared batches
as caller-facing row interfaces. `libs/elodin-model/package.py` turns that directory into static
and shared CMake targets with C and header-only C++ APIs, which a class of the caller's own
steps without Python:
```python
sim = world.to_jax(system, simulation_rate=120.0)
sim.export_model("build/model")
```
The library does not own a loop, wall clock, files, callbacks, hooks or processes. A caller can
open once, reset and write new case inputs repeatedly in the same process, then invoke one model
transition whenever its own schedule calls for it.
With `world.to_jax(..., workers=8)`, the systems trace as `World.run(workers=8)` runs them, so
the exported step reproduces that run bit for bit, and runs its independent calls on worker
threads. See [examples/ball-cpp](../../examples/ball-cpp) for the whole workflow and
[examples/many-agents-cpp](../../examples/many-agents-cpp) for a SITL with flight software.

## Performance Tips

1. **Use cranelift backend** for production: `w.build(system)` (default)
2. **Batch operations** in JAX mode: `jax.vmap(sim.step_fn)`
3. **Profile bottlenecks**: `exec.profile()` returns timing breakdowns
4. **Minimize Python callbacks** in hot loops
5. **Use graph systems** for many-to-many relationships

## Architecture Details

### PyO3 Bindings
The Rust core provides Python bindings for:
- Hierarchical component operations
- Spatial math (quaternions, spatial vectors)
- Graph operations for relationships between components
- NOX compiler interface

### NOX Compiler → cranelift / JAX
Transforms Python-defined systems into compiled executables:
- **cranelift backend** (default): JAX → StableHLO → cranelift → Pure Rust execution per tick
- **JAX backend**: JAX → `jax.jit()` → Python/XLA execution per tick
- Automatic vectorization and memory layout optimization

### Impeller Protocol
High-performance pub-sub for telemetry:
- Zero-copy serialization
- Automatic component discovery
- Time-synchronized streams
- Multiple transport backends (TCP, UDP, shared memory)

## Development

### Running Tests
```bash
pytest tests/
```

### Building Documentation
```bash
# Documentation at https://docs.elodin.systems
```

## Architecture Notes: Hierarchical Components

### No Entity-Component-System (ECS)

Unlike traditional game engines, Elodin uses **hierarchical components** without entities. This design decision ([PR #88](https://github.com/elodin-sys/elodin/pull/88)) simplifies integration with flight software:

**Traditional ECS:**
```python
# Would have entities with IDs
entity_id = w.spawn(components)  # Returns EntityId(42)
w.add_component(entity_id, new_component)
```

**Elodin's Hierarchical Components:**
```python
# Components organized by hierarchical names
w.spawn(DroneBody(...), name="drone")  # Creates "drone.world_pos", "drone.world_vel", etc.
w.spawn(IMUSensor(...), name="drone.imu")  # Creates "drone.imu.accel", "drone.imu.gyro", etc.
```

### Benefits for SITL/HITL Testing

This architecture makes flight software integration straightforward:

1. **Natural Namespacing** - Components like `drone.motors.0.rpm` match how engineers think about systems
2. **Direct Mapping** - Flight software components map directly to simulation components
3. **No Entity Management** - Flight software doesn't need to track entity IDs
4. **Simple Telemetry** - Component paths are human-readable in logs and debugging

### Accessing Components

Components are referenced by their full hierarchical path:
```python
# In simulation
exec.history(["drone.world_pos", "drone.imu.accel", "drone.motors.0.rpm"])

# Flight software sees the same paths via Impeller
// Component: "drone.imu.accel" -> [ax, ay, az]
```

## Related Projects

- [Elodin Editor](../../apps/elodin) - 3D visualization and debugging
- [Elodin-DB](../db) - Time-series telemetry database
- [Impeller](../impeller) - High-performance pub-sub protocol
- [NOX](../nox) - Tensor compiler
- [Roci](../roci) - Flight software framework

## License

See the repository's LICENSE file for details.

### Cloud analyses

`elodin.cloud.runs()` returns the recordings authorized for a Cloud execution, with
`id`, `name`, `start_us`, `end_us` and a `client()` context manager. Outside an execution it
raises an error. For example:

```python
import elodin.cloud as cloud

for run in cloud.runs():
    with run.client() as db:
        print(run.name, db.components())
```

Quick mode supports `components`, `time_series`, `latest` and `earliest_timestamp` with
the `elodin.db.Client` signatures. Typed paginated reads preserve integer precision,
tensor shape, equal timestamps and source order. Each client pins its run publication;
a changed publication fails the read. Other methods require `full_database: true`.
Full mode returns the stock client connected to the runner's private database on
`127.0.0.1`. Analysis output files belong in `os.environ["ELODIN_OUTPUT_DIR"]`.

The runner supplies `ELODIN_CLOUD_BROKER_URL` and `ELODIN_CLOUD_TOKEN`. The broker contract
uses `GET /runs` (mode and scoped run handles), `GET /runs/{id}/components`,
`GET /runs/{id}/earliest_timestamp` and `POST /runs/{id}/samples`. Samples are Arrow IPC streams decoded by PyArrow: `time_us` is int64, and `values` retains
the exact primitive type in lists of the descriptor width. Schema metadata carries
`snapshot`, `primitive`, `shape`, `publication` and nullable `next_cursor`. Requests carry `name`, range, limit, cursor, publication
and `latest`; the broker authorizes every request against the execution's saved scope.
