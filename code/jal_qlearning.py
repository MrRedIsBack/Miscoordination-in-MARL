"""
Joint action learners (JAL) on the penalty game.

Same setup as the independent learner experiment in
il_qlearning.py: same game, learning rates, epsilon schedule,
number of rounds and number of runs. The only change is the learner, which now
sees its partner's actions (Claus and Boutilier, 1998):

    Q(joint action), plus counts of what the partner has played

Needs il_qlearning.py in the same folder. Run it from the folder that contains
latex/; it saves latex/figures/code/jal_tuning.png.
"""

from pathlib import Path

import numpy as np

import il_qlearning as il

FIGURE = Path("latex/figures/code/jal_tuning.png")


def expected_values(Q, counts):
    """
    Stages 1 and 2. Q[g, own, partner] is game g's joint action table and
    counts[g, partner] is how often each partner action has been seen.

        belief(b) = C(b) / sum_c C(c)
        EV(a)     = sum_b Q(a, b) * belief(b)
    """
    belief = counts / counts.sum(axis=1, keepdims=True)
    return np.einsum("gab,gb->ga", Q, belief)


def play_jal(payoff, alpha, n_games, rng):
    """Play n_games independent games; return both agents' final greedy actions."""
    n = il.N_ACTIONS
    g = np.arange(n_games)

    # Stage 0. Each agent indexes its table as [own action, partner action].
    Q1, Q2 = np.zeros((n_games, n, n)), np.zeros((n_games, n, n))
    C1, C2 = np.ones((n_games, n)), np.ones((n_games, n))

    for t in range(il.N_ROUNDS):
        epsilon = il.epsilon_at(t)

        # Stages 1 to 3: beliefs, expected values, epsilon-greedy on EV
        a1 = il.choose_actions(expected_values(Q1, C1), epsilon, rng)
        a2 = il.choose_actions(expected_values(Q2, C2), epsilon, rng)

        # Stage 4: shared reward
        r = payoff[a1, a2]

        # Stage 5: update the joint action that was played
        Q1[g, a1, a2] += alpha * (r - Q1[g, a1, a2])
        Q2[g, a2, a1] += alpha * (r - Q2[g, a2, a1])

        # Stage 6: count the partner's action
        C1[g, a2] += 1
        C2[g, a1] += 1

    return (il.argmax_random_tiebreak(expected_values(Q1, C1), rng),
            il.argmax_random_tiebreak(expected_values(Q2, C2), rng))


def fraction_optimal(payoff, alpha, n_games, rng):
    """Share of games whose final greedy joint action is an optimal one."""
    a1, a2 = play_jal(payoff, alpha, n_games, rng)
    return np.mean([il.is_optimal(x, y) for x, y in zip(a1, a2)])


def run():
    """Same learning rates, values of k and number of games as the IL figure."""
    rng = np.random.default_rng(0)
    curves = {}
    print(" alpha | " + " ".join(f"{k:>5}" for k in il.K_GRID))
    for alpha in il.ALPHAS:
        curves[alpha] = np.array([
            fraction_optimal(il.penalty_game(k), alpha, il.N_SEEDS, rng)
            for k in il.K_GRID])
        print(f"{alpha:>6} | " + " ".join(f"{p:5.1%}" for p in curves[alpha]),
              flush=True)
    return curves


if __name__ == "__main__":
    # Reuse the IL plotting function so the two figures look identical.
    il.FIGURE_TUNING = str(FIGURE.with_suffix(""))
    il.plot_learning_rates(run())