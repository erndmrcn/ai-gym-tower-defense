"""Build the same research agent for evaluation and live spectating."""


def make_research_actor(env, placement, checkpoint, seed):
    if checkpoint is None:
        return placement.choose

    import torch

    from ai_gym_td.research_policy import ResearchPolicy, tensor_observation

    policy = ResearchPolicy(env, checkpoint["config"]["architecture"])
    policy.load_state_dict(checkpoint["weights"])
    policy.eval()
    torch.manual_seed(seed)

    @torch.inference_mode()
    def act(obs, info):
        latent, _, _, _ = policy.decision(tensor_observation(obs, "cpu"))
        return policy.decode(latent[0], obs, info, placement)

    return act
