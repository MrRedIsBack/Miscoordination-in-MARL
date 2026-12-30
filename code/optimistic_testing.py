"""
Optimistic exploration for joint action learners (JAL), on the penalty and
climbing games. The strategies are from Claus and Boutilier (1998, Sec. 5).

Each agent still learns Q(own action, partner action), counts what its partner
plays, and picks actions with Boltzmann exploration. Only the score given to
each action changes:

    normal     EV(a)   = sum_b Q(a, b) * belief(b)
    OB         MaxQ(a) = max_b Q(a, b)
    WOB        MaxQ(a) * (belief that the partner plays the b giving that max)
    Combined   RHO * MaxQ(a) + (1 - RHO) * EV(a)

Everything else is identical to boltzmann_experiment.py: same games, decay
factors, learning rate, number of rounds and number of runs.

Needs boltzmann_experiment.py in the same folder. Run it from the folder that
contains latex/. It takes about 5 minutes and saves, in latex/figures/code/:

    ob_boltzmann.png, wob_boltzmann.png, combined_boltzmann.png
                              both games, one line per starting temperature
    optimistic_climbing.tex   share of runs reaching the climbing optimum
    optimistic_play.tex       what agents play in the last 100 rounds of the
                              penalty game (k = -35, T0 = 50)
    optimistic_cooling.tex    climbing game at T0 = 50, faster and slower cooling
    optimistic_rho.tex        Combined at T0 = 50 for several values of RHO
"""

import numpy as np
import matplotlib.pyplot as plt

import boltzmann_exploration as bz

RHO = 0.5                   # the value Claus and Boutilier use
RHOS = [0, 0.25, 0.5, 0.75, 1]
DECAYS = [0.9, 0.95, 0.99, 0.995, 0.998]
HOT = 50                    # the start at which the normal JAL did worst
HARSH_K = -35               # the harshest penalty we test
PLOT_ROUNDS = 1500          # the climbing curves are flat after this
LAST = 100                  # rounds used to measure what agents end up playing


# ---------------------------------------------------------------------------
# The four ways to score an action. Q[g, own, partner], counts[g, partner].
# ---------------------------------------------------------------------------
def normal(Q, counts):
    return bz.expected_values(Q, counts)


def ob(Q, counts):
    return Q.max(axis=2)


def wob(Q, counts):
    best = Q.max(axis=2, keepdims=True)
    belief = counts / counts.sum(axis=1, keepdims=True)
    match = np.einsum("gab,gb->ga", (Q == best).astype(float), belief)
    return best[:, :, 0] * match


def combined(rho):
    return lambda Q, counts: (rho * Q.max(axis=2)
                              + (1 - rho) * bz.expected_values(Q, counts))


STRATEGIES = {"Normal": normal, "OB": ob, "WOB": wob, "Combined": combined(RHO)}


# ---------------------------------------------------------------------------
# Running the games
# ---------------------------------------------------------------------------
def play_jal(payoff, start, decay, score, n_games, rng, history=None, late=None):
    """
    Two joint action learners using `score`. The same as bz.play_jal apart from
    how actions are scored. If late is a list, the joint actions played in each
    of the last LAST rounds are added to it.
    """
    n, g = bz.N_ACTIONS, np.arange(n_games)
    Q1, Q2 = np.zeros((n_games, n, n)), np.zeros((n_games, n, n))
    C1, C2 = np.ones((n_games, n)), np.ones((n_games, n))
    for t in range(bz.N_ROUNDS):
        S1, S2 = score(Q1, C1), score(Q2, C2)
        if history is not None:
            history.append(bz.greedy_joint_action(S1, S2))
        T = bz.temperature(t, start, decay)
        a1, a2 = bz.boltzmann(S1, T, rng), bz.boltzmann(S2, T, rng)
        r = payoff[a1, a2]
        Q1[g, a1, a2] += bz.ALPHA * (r - Q1[g, a1, a2])
        Q2[g, a2, a1] += bz.ALPHA * (r - Q2[g, a2, a1])
        C1[g, a2] += 1
        C2[g, a1] += 1
        if late is not None and t >= bz.N_ROUNDS - LAST:
            late.append(n * a1 + a2)
    return (bz.argmax_random_tiebreak(score(Q1, C1), rng),
            bz.argmax_random_tiebreak(score(Q2, C2), rng))


def check_normal():
    """With the normal score the results must equal bz.play_jal's exactly."""
    for payoff, decay in [(bz.penalty_game(-20), bz.PENALTY_DECAY),
                          (bz.CLIMBING, bz.CLIMBING_DECAY)]:
        ours = play_jal(payoff, 10, decay, normal, 50, np.random.default_rng(1))
        theirs = bz.play_jal(payoff, 10, decay, 50, np.random.default_rng(1))
        assert all((x == y).all() for x, y in zip(ours, theirs))
    print("check passed: the normal score gives the normal JAL")


def penalty_share(k, start, score, rng):
    a1, a2 = play_jal(bz.penalty_game(k), start, bz.PENALTY_DECAY, score,
                      bz.N_RUNS, rng)
    return np.mean((a1 == a2) & (a1 != 1))


def climbing_run(start, score, rng, decay=bz.CLIMBING_DECAY):
    """Share on the optimum over time, and share ending on each joint action."""
    history = []
    a1, a2 = play_jal(bz.CLIMBING, start, decay, score, bz.N_RUNS, rng, history)
    final = bz.N_ACTIONS * a1 + a2
    path = history + [final]
    curve = [np.mean(path[t] == 0) for t in bz.ROUNDS]
    late = curve[bz.ROUNDS.index(PLOT_ROUNDS):]
    if decay == bz.CLIMBING_DECAY and max(late) - min(late) > 0.001:
        print(f"note: a climbing curve with T0 = {start} still moves by "
              f"{max(late) - min(late):.1%} after round {PLOT_ROUNDS}")
    return (curve,
            np.bincount(final, minlength=9) / bz.N_RUNS)


def penalty_play(score, rng):
    """Shares of optimal, safe, k and zero rounds near the end, and mean reward."""
    late = []
    payoff = bz.penalty_game(HARSH_K)
    play_jal(payoff, HOT, bz.PENALTY_DECAY, score, bz.N_RUNS, rng, late=late)
    share = np.bincount(np.concatenate(late), minlength=9) / (LAST * bz.N_RUNS)
    kinds = [share[0] + share[8], share[4], share[2] + share[6],
             share[[1, 3, 5, 7]].sum()]
    return kinds, float(share @ payoff.ravel())


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def plot(penalty, climbing, filename):
    """The same layout as the Boltzmann figures, but both panels go to 100%."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 3.3))
    bz.draw_panel(left, bz.K_GRID, penalty, "value of $k$", "Penalty game")
    bz.draw_panel(right, bz.ROUNDS, climbing, "round", "Climbing game",
                  x_max=PLOT_ROUNDS)
    left.set_xticks(range(-35, 1, 5))
    right.set_xticks(range(0, PLOT_ROUNDS + 1, 500))
    left.set_ylabel("runs reaching an optimal\njoint action", color=bz.GREY,
                    fontsize=10)
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=2.5)
    fig.legend(*left.get_legend_handles_labels(), loc="lower center",
               ncol=len(bz.START_TEMPERATURES), frameon=False, fontsize=9,
               labelcolor=bz.GREY)
    fig.savefig(bz.FOLDER / filename, dpi=300, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)
    print(f"saved {bz.FOLDER / filename}", flush=True)


def percent(share):
    return f"{100 * share:.1f}\\%"


def write_table(filename, first, heads, rows):
    """rows maps the first column to a list of cells that are already text."""
    lines = [r"\begin{tabular}{l" + "r" * len(heads) + "}", r"  \toprule",
             f"  {first} & " + " & ".join(heads) + r" \\", r"  \midrule"]
    lines += [f"  {name} & " + " & ".join(cells) + r" \\"
              for name, cells in rows.items()]
    lines += [r"  \bottomrule", r"\end{tabular}"]
    text = "\n".join(lines) + "\n"
    (bz.FOLDER / filename).write_text(text)
    print(f"\nsaved {bz.FOLDER / filename}\n{text}", flush=True)


if __name__ == "__main__":
    check_normal()
    rng = np.random.default_rng(0)
    bz.FOLDER.mkdir(parents=True, exist_ok=True)
    starts = bz.START_TEMPERATURES

    climbing_rows, cooling_rows, play_rows = {}, {}, {}
    for name, score in STRATEGIES.items():
        climbing, ends = {}, {}
        for T in starts:
            climbing[T], ends[T] = climbing_run(T, score, rng)
        climbing_rows[name] = [percent(ends[T][0]) for T in starts]
        cooling_rows[name] = [
            percent(ends[HOT][0] if d == bz.CLIMBING_DECAY
                    else climbing_run(HOT, score, rng, d)[1][0]) for d in DECAYS]
        kinds, reward = penalty_play(score, rng)
        play_rows[name] = [percent(p) for p in kinds] + [f"${reward:.1f}$"]

        if name != "Normal":        # its figure is jal_boltzmann.png
            penalty = {T: [penalty_share(k, T, score, rng) for k in bz.K_GRID]
                       for T in starts}
            print(f"\n{name}, penalty game\n   T0 | "
                  + " ".join(f"{k:>6}" for k in bz.K_GRID))
            for T in starts:
                print(f"{T:>5} | " + " ".join(f"{p:6.1%}" for p in penalty[T]))
            plot(penalty, climbing, f"{name.lower()}_boltzmann.png")

    rho_rows = {f"$\\rho = {rho}$": [
        percent(penalty_share(HARSH_K, HOT, combined(rho), rng)),
        percent(climbing_run(HOT, combined(rho), rng)[1][0])] for rho in RHOS}

    write_table("optimistic_climbing.tex", "Strategy",
                [f"$T_0 = {T}$" for T in starts], climbing_rows)
    write_table("optimistic_play.tex", "Strategy",
                ["Optimal", "Safe", "Pays $k$", "Pays 0", "Average reward"],
                play_rows)
    write_table("optimistic_cooling.tex", "Strategy",
                [f"decay {d}" for d in DECAYS], cooling_rows)
    write_table("optimistic_rho.tex", "Combined with",
                [f"Penalty, $k = {HARSH_K}$", "Climbing"], rho_rows)