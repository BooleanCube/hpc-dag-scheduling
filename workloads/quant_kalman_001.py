"""quant-kalman-001 — a bank of twelve independent Kalman filters.

Size class: large graph (~5,000 nodes), (32,32) state matrices, 8 KiB each.

What it represents: tracking hidden quantities, such as time-varying betas or fair values, from
noisy observations. Each filter alternates between predicting its state and correcting it with a
new observation. The covariance uses the Joseph form, which stays symmetric and positive-definite
under rounding.

What it stresses: long independent chains of tiny tasks. Each filter is 16 steps of about 27 nodes,
every step depends on the one before, and filters never interact until the final concat. At most 12
chains can advance at once, whatever the cluster size. Every matrix fits in a few KiB and most
tasks take microseconds, so per-task overhead dominates.

Suggested: -n 1, 2, 3, 4, 6.
"""

from frontend import Graph, InitNode, Node, concat, emit, solve_spd


def build(*, filters: int = 12, steps: int = 16, state_size: int = 32, obs_size: int = 8) -> Graph:
    """Build the filter bank.

    Args:
        filters: Independent filters.
        steps: Observations each filter processes; at most 49, which keeps seeds distinct.
        state_size: Hidden state dimension.
        obs_size: Observation dimension.

    Returns:
        A graph whose output is the ``(state_size, filters)`` matrix of final states.
    """
    eye = InitNode((state_size, state_size), seed=0, distribution="eye", name="eye")
    obs_eye = InitNode((obs_size, obs_size), seed=0, distribution="eye", name="obs_eye")
    start = InitNode((state_size, 1), seed=0, distribution="zeros", name="start")
    transition = eye * 0.98
    transition_t = transition.T
    process_noise = eye * 0.01
    obs_noise = obs_eye * 0.5

    finals: list[Node] = []
    for f in range(filters):
        seed = 27000 + 50 * f
        h = InitNode((obs_size, state_size), seed=seed, distribution="normal", name=f"h_{f}")
        h_t = h.T
        state: Node = start
        cov: Node = eye
        for t in range(steps):
            observed = InitNode(
                (obs_size, 1), seed=seed + 1 + t, distribution="normal", name=f"z_{f}_{t}"
            )
            state = transition @ state
            cov = (transition @ cov) @ transition_t + process_noise
            # K = P H' S^-1, so K' = S^-1 (P H')', because S is symmetric.
            cross = cov @ h_t
            gain_t = solve_spd(h @ cross + obs_noise, cross.T)
            gain = gain_t.T
            state = state + gain @ (observed - h @ state)
            shrink = eye - gain @ h
            cov = (shrink @ cov) @ shrink.T + (gain @ obs_noise) @ gain_t
        finals.append(state)

    return Graph(
        [concat(finals, axis=1)],
        dag_id="quant-kalman-001",
        description="12 independent 16-step Kalman filters with 32 states and 8 observations",
    )


if __name__ == "__main__":
    emit(build())
