# Project context

This is the shared Resource-Aware Tower Defense reinforcement learning project.
Before answering questions about the proposal, architecture, experiments, results,
or next steps, read:

- [Research memory](docs/experiments/project-memory.md) for experiment history, findings and limitations.
- [Final study protocol](docs/experiments/final-protocol.md) for the completed reference experiment.
- [Final study results](docs/experiments/results/final-study-v2_100k/README.md) for published data and figures.
- [README](README.md) for installation, training, evaluation and live viewing.

The handoff ZIP restores the proposal, checkpoints and raw experiments under
`runs/`; a fresh Git clone contains the published summaries but lacks these files.
Use the run artifacts for exact measurements when they are available. Record
which experiment and configuration a result belongs to. Keep historical pilot
results distinct from the completed final study and future hypotheses.

Coordinate the hypothesis and protocol before new scientific experiments. Keep
new output directories distinct from existing runs, use the same comparison
settings across policies, and record seeds, configuration, and Git revision.
Run `python -m pytest -q` for code changes. Follow the current user's instructions
for training, branch operations and publication. Update the shared research
memory with verified findings that future collaborators need.
