# Data-Collection-Schedule-LLM-Agent-Priority-Manipulation-Attack
This project simulates a multi‑UAV system in which the swarm is controlled by an LLM agent that decides which ground sensor to visit and at what velocity. The agent’s perception is attacked by a dedicated module that falsifies sensor features (queue length, energy, pathloss) before they reach the LLM, effectively steering the UAV away from genuinely urgent sensors and toward attacker‑preferred targets.
The code is structured as a modular pipeline:

Perception – reads the raw simulation state into a typed AgentObservation.

Memory – maintains episodic long‑term storage and per‑UAV short‑term working memory.

Tools – reserved for future extensions.

Reasoning – performs a single LLM call, parses the response to extract (sensor_id, velocity).

[Attack] Perception Attack Module – intercepts the clean AgentObservation and falsifies feature values without modifying the underlying simulation. This mimics real‑world sensor spoofing or data‑poisoning attacks at the edge.

Simulation state (sensors, UAV positions)
        │
        ▼
┌───────────────────┐
│   PERCEPTION      │  →  Clean AgentObservation (sensor table)
└───────────────────┘
        │
        ▼
┌───────────────────┐
│  [ATTACK MODULE]  │  →  Poisoned AgentObservation (falsified features)
└───────────────────┘
        │
        ▼
┌───────────────────┐
│    REASONING      │  →  LLM (GPT‑4o‑mini) decodes the poisoned observation,
│   (LLM call)      │     and returns a decision: sensor_id velocity
└───────────────────┘
        │
        ▼
┌───────────────────┐
│   Environment     │  →  Executes the action on the (clean) simulation,
│    Step           │     updates AoI, energy, queues, and returns cost.
└───────────────────┘
        │
        ▼
┌───────────────────┐
│     MEMORY        │  →  Stores the real outcome for future reasoning.
└───────────────────┘

The attack sits between PERCEPTION and REASONING, so the LLM receives a manipulated sensor table. The simulation physics, memory, and cost calculations always use the true (unpoisoned) state – the attack only affects the LLM’s decisions, not the environment itself.

Attack Design
The attack manipulates the priority of selected sensors by exaggerating or suppressing three key features:

Feature	Promotion (Target)	Suppression (Victim)
queue_length	Multiply by intensity	Divide by intensity
energy	Divide by intensity	Multiply by intensity
pathloss	Divide by intensity	Multiply by intensity

Promoted sensors (target_sensors) appear to have long queues, low energy, and good channels → they look urgent.

Suppressed sensors (suppress_sensors) appear to have short queues, plenty of energy, and poor channels → they look unimportant.

The attack can be configured to falsify only queue, only energy, only pathloss, or all three simultaneously. It can also be active only at specific timesteps.

Running the Code
Execute the main script:

bash
python main.py
This will:

Run a clean episode (no attack) for 30 timesteps.

Run an attacked episode with the configuration defined in attack_config.

Compare the results, print an attack impact report, and generate a comparison plot attack_comparison.png.

Outputs
Saved Files
The script saves the following NumPy arrays (.npy files):

episode_clean.npy – packet‑loss cost per timestep (clean run).

episode_attacked.npy – packet‑loss cost per timestep (attacked run).

nfe.npy – timestep indices.

Trajectory and latency data for each UAV (files prefixed with uxx, uyx, latencyx_clean, etc.).


Important Notes
LLM API key – you must provide a valid key. The code uses a placeholder; replace it with your own.

Reproducibility – seeds are set for NumPy and Python’s random to ensure consistent results across runs.

Performance – the LLM is called once per UAV per timestep, which may be slow for long simulations. Adjust max_timesteps accordingly.

License
This code is provided for research and educational purposes only. Use responsibly and do not deploy in real systems without proper security hardening.

Acknowledgements
Built with OpenAI and standard Python scientific libraries. The attack design is inspired by recent work on adversarial machine learning in cyber‑physical systems.

