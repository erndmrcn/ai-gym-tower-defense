"""Build the same research agent for evaluation and live spectating."""


def make_research_actor(env, placement, checkpoint, seed):
    if checkpoint is None:
        return placement.choose

    raise ValueError("Learned policy checkpoints are not supported yet")
