# Dzhanibekov Effect

Demonstrates the tennis-racket theorem (intermediate-axis instability) on a torque-free rigid T-handle integrated with Dormand-Prince 5(4).

The body spins about its intermediate principal axis (body Y) at one revolution per 0.75 s with a small perturbation on X and Z, causing periodic 180-degree flips while `handle.step_error` peaks during each flip.

## Run

```sh
elodin editor examples/dzhanibekov-effect/main.py
```

Or run headless:

```sh
elodin run examples/dzhanibekov-effect/main.py
```
