Implement mock all-to-all dispatch/combine and expert parallelism here.
Start with deterministic hard-coded tokens and a simple expert function, then
scale the same tested path to K=1..8 GPUs.
