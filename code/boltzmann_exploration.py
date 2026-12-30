"""
Normal Boltzmann exploration on the penalty game and the climbing game.

Same setup as the epsilon-greedy experiments (same values of k, number of
rounds and number of runs, alpha = 0.1). The only change is how actions are
chosen. Instead of epsilon-greedy, each agent plays action a with probability

    P(a) = exp(score(a) / T) / sum_b exp(score(b) / T)

where the score is

    independent learner (IL):     Q(a)
    joint action learner (JAL):   EV(a) = sum_b Q(a, b) * belief(b)

T starts at one of START_TEMPERATURES, is multiplied by a decay factor every
round, and never drops below T_MIN. The decay factors are the ones Claus and
Boutilier (1998) use for these games: 0.99 for the penalty game (they also try
0.9) and 0.995 for the climbing game.

Needs only numpy and matplotlib. Run it from the folder that contains latex/.
It takes about 1.5 minutes and saves two figures in latex/figures/code/, each with
the penalty game on the left and the climbing game on the right:

    il_boltzmann.png     jal_boltzmann.png

and four LaTeX tables, to be included with \\input:

    il_penalty.tex       jal_penalty.tex      share of runs reaching an optimum
    il_climbing.tex      jal_climbing.tex     where the runs end up

It also prints which joint action each group of climbing runs was on just
before it settled.
"""

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

N_RUNS = 1000       # independent runs behind each point
N_ROUNDS = 5000     # rounds in each run
N_ACTIONS = 3
TABLE_K = [-8, -12, -16, -20, -25, -35]     # values of k shown in the tables
K_GRID = [0, -2, -4, -6, -8, -10, -12, -14, -16, -18, -20, -25, -30, -35]

ALPHA = 0.1
START_TEMPERATURES = [2, 5, 10, 20, 50]
PENALTY_DECAY = 0.99
CLIMBING_DECAY = 0.995
T_MIN = 0.1

CLIMBING_PLOT_ROUNDS = 1000             # nothing changes after this, so not drawn
PLOT_EVERY = 25                         # rounds between points on the climbing curves
ROUNDS = list(range(0, N_ROUNDS, PLOT_EVERY)) + [N_ROUNDS]
TRACK_RNG = np.random.default_rng(1)    # separate, so tracking never changes a run

CLIMBING = np.array([[ 11, -30, 0],
                     [-30,   7, 6],
                     [  0,   0, 5]], dtype=float)

FOLDER = Path("latex/figures/code")
GREY = "#666666"
COLOURS = ["#9cc4f2", "#5e9fe6", "#257de0", "#0f4a96", "#06203f"]


def penalty_game(k):
    return np.array([[10, 0,  k],
                     [ 0, 2,  0],
                     [ k, 0, 10]], dtype=float)


def argmax_random_tiebreak(values, rng):
    """
    Index of the largest entry, with ties broken uniformly at random rather
    than by position.

    numpy's argmax returns the FIRST maximal index, so with Q initialised to
    zero every agent would prefer action 0 before it had learned anything.
    That would make the two optima of the penalty game non-symmetric by
    accident. Accepts a 1-D array or a 2-D array of rows.
    """
    v = np.atleast_2d(values)
    is_best = v == v.max(axis=1, keepdims=True)
    picks = (rng.random(v.shape) * is_best).argmax(axis=1)
    return picks if np.ndim(values) > 1 else int(picks[0])


def expected_values(Q, counts):
    """
    Stages 1 and 2. Q[g, own, partner] is game g's joint action table and
    counts[g, partner] is how often each partner action has been seen.

        belief(b) = C(b) / sum_c C(c)
        EV(a)     = sum_b Q(a, b) * belief(b)
    """
    belief = counts / counts.sum(axis=1, keepdims=True)
    return np.einsum("gab,gb->ga", Q, belief)


def temperature(t, start, decay):
    return max(T_MIN, start * decay ** t)


def boltzmann(scores, T, rng):
    """Sample one action per game from the Boltzmann probabilities."""
    # Subtracting the maximum avoids overflow and leaves P unchanged.
    weights = np.exp((scores - scores.max(axis=1, keepdims=True)) / T)
    cumulative = np.cumsum(weights / weights.sum(axis=1, keepdims=True), axis=1)
    draws = rng.random((len(scores), 1))
    return np.minimum((draws > cumulative).sum(axis=1), N_ACTIONS - 1)


def greedy_joint_action(scores_1, scores_2):
    """Each game's greedy joint action as one number: 3 * row + column."""
    a1 = argmax_random_tiebreak(scores_1, TRACK_RNG)
    a2 = argmax_random_tiebreak(scores_2, TRACK_RNG)
    return N_ACTIONS * a1 + a2


def play_il(payoff, start, decay, n_games, rng, history=None):
    """
    Two independent learners. Returns both agents' final greedy actions.
    If history is a list, every round's greedy joint actions are added to it.
    """
    g = np.arange(n_games)
    Q1, Q2 = np.zeros((n_games, N_ACTIONS)), np.zeros((n_games, N_ACTIONS))
    for t in range(N_ROUNDS):
        if history is not None:
            history.append(greedy_joint_action(Q1, Q2))
        T = temperature(t, start, decay)
        a1, a2 = boltzmann(Q1, T, rng), boltzmann(Q2, T, rng)
        r = payoff[a1, a2]
        Q1[g, a1] += ALPHA * (r - Q1[g, a1])
        Q2[g, a2] += ALPHA * (r - Q2[g, a2])
    return argmax_random_tiebreak(Q1, rng), argmax_random_tiebreak(Q2, rng)


def play_jal(payoff, start, decay, n_games, rng, history=None):
    """Two joint action learners. Tables are indexed [own, partner]."""
    n, g = N_ACTIONS, np.arange(n_games)
    Q1, Q2 = np.zeros((n_games, n, n)), np.zeros((n_games, n, n))
    C1, C2 = np.ones((n_games, n)), np.ones((n_games, n))
    for t in range(N_ROUNDS):
        EV1, EV2 = expected_values(Q1, C1), expected_values(Q2, C2)
        if history is not None:
            history.append(greedy_joint_action(EV1, EV2))
        T = temperature(t, start, decay)
        a1, a2 = boltzmann(EV1, T, rng), boltzmann(EV2, T, rng)
        r = payoff[a1, a2]
        Q1[g, a1, a2] += ALPHA * (r - Q1[g, a1, a2])
        Q2[g, a2, a1] += ALPHA * (r - Q2[g, a2, a1])
        C1[g, a2] += 1
        C2[g, a1] += 1
    return (argmax_random_tiebreak(expected_values(Q1, C1), rng),
            argmax_random_tiebreak(expected_values(Q2, C2), rng))


def penalty_results(play, name, rng):
    """Share of runs ending on an optimal joint action, for each T0 and k."""
    print(f"\n{name}, penalty game\n   T0 | " + " ".join(f"{k:>6}" for k in K_GRID))
    curves = {}
    for start in START_TEMPERATURES:
        curves[start] = []
        for k in K_GRID:
            a1, a2 = play(penalty_game(k), start, PENALTY_DECAY, N_RUNS, rng)
            curves[start].append(np.mean((a1 == a2) & (a1 != 1)))
        print(f"{start:>5} | " + " ".join(f"{p:6.1%}" for p in curves[start]),
              flush=True)
    return curves


def climbing_results(play, name, rng):
    """
    curves[T0]: share of runs whose greedy joint action is (a0, b0), over time.
    ends[T0]:   share of runs finishing on each of the nine joint actions.
    """
    print(f"\n{name}, climbing game")
    curves, ends = {}, {}
    for start in START_TEMPERATURES:
        history = []
        a1, a2 = play(CLIMBING, start, CLIMBING_DECAY, N_RUNS, rng, history)
        path = np.array(history + [N_ACTIONS * a1 + a2])    # [round, run]
        final = path[-1]
        curves[start] = [np.mean(path[t] == 0) for t in ROUNDS]
        late = curves[start][ROUNDS.index(CLIMBING_PLOT_ROUNDS):]
        if max(late) > min(late):
            print(f"WARNING: the T0 = {start} line still moves by "
                  f"{max(late) - min(late):.1%} after round {CLIMBING_PLOT_ROUNDS}")
        ends[start] = np.bincount(final, minlength=9) / N_RUNS

        # The joint action each run was on just before it settled for good.
        moved = path != final
        last_move = N_ROUNDS - moved[::-1].argmax(axis=0)
        before = path[last_move, np.arange(N_RUNS)]
        print(f"  T0 = {start}")
        for cell in np.argsort(-ends[start]):
            here = final == cell
            if here.sum() == 0:
                continue
            came_from = np.bincount(before[here], minlength=9) / here.sum()
            print(f"    {ends[start][cell]:6.1%} end on {label(cell)}, coming from "
                  + ", ".join(f"{label(c)} {came_from[c]:.0%}"
                              for c in np.argsort(-came_from)[:3] if came_from[c] > 0),
                  flush=True)
    return curves, ends


def label(cell):
    row, column = divmod(int(cell), N_ACTIONS)
    return f"<a{row},b{column}>={CLIMBING[row, column]:g}"


def write_table(filename, heads, rows):
    """A LaTeX tabular with one row of percentages per starting temperature."""
    lines = [r"\begin{tabular}{" + "r" * (len(heads) + 1) + "}",
             r"  \toprule",
             "  $T_0$ & " + " & ".join(heads) + r" \\",
             r"  \midrule"]
    for start in START_TEMPERATURES:
        cells = " & ".join(f"{100 * share:.1f}\\%" for share in rows[start])
        lines.append(f"  {start} & {cells} " + r"\\")
    lines += [r"  \bottomrule", r"\end{tabular}"]
    (FOLDER / filename).write_text("\n".join(lines) + "\n")
    print(f"saved {FOLDER / filename}")


def write_penalty_table(curves, filename):
    columns = [K_GRID.index(k) for k in TABLE_K]
    write_table(filename, [f"$k={k}$" for k in TABLE_K],
                {T: [curves[T][c] for c in columns] for T in START_TEMPERATURES})


def write_climbing_table(ends, filename):
    """Columns ordered by reward: (a2,b2), (a1,b2), (a1,b1), (a0,b0)."""
    cells = [8, 5, 4, 0]
    heads = [f"$\\langle a_{c // 3},b_{c % 3}\\rangle = {CLIMBING[c // 3, c % 3]:g}$"
             for c in cells]
    write_table(filename, heads,
                {T: [ends[T][c] for c in cells] for T in START_TEMPERATURES})
    for T in START_TEMPERATURES:
        other = 1 - ends[T][cells].sum()
        if other > 1e-9:
            print(f"WARNING: {filename}, T0 = {T}: {other:.1%} end on other cells")


def draw_panel(ax, x, curves, x_label, title, x_max=None, y_max=1.0):
    """One game: one line per starting temperature."""
    for start, colour in zip(START_TEMPERATURES, COLOURS):
        ax.plot(x, curves[start], color=colour, linewidth=1.8,
                label=f"$T_0 = {start}$")
    ax.set_title(title, fontsize=11, loc="left", pad=10)
    ax.set_xlabel(x_label, color=GREY, fontsize=10)
    ax.set_xlim(min(x), max(x) if x_max is None else x_max)
    ax.set_ylim(-0.03 * y_max, 1.05 * y_max)
    ticks = np.linspace(0, y_max, 5 if y_max == 1.0 else 6)
    ax.set_yticks(ticks, [f"{p:.0%}" for p in ticks])
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(colors=GREY, labelsize=9, length=0)


def plot_side_by_side(penalty, climbing, filename):
    """Penalty game on the left, climbing game on the right, one legend."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 3.3))
    draw_panel(left, K_GRID, penalty, "value of $k$", "Penalty game")
    draw_panel(right, ROUNDS, climbing, "round", "Climbing game",
               x_max=CLIMBING_PLOT_ROUNDS, y_max=0.25)
    right.set_xticks(range(0, CLIMBING_PLOT_ROUNDS + 1, 250))
    left.set_ylabel("runs reaching an optimal\njoint action", color=GREY,
                    fontsize=10)
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=2.5)
    fig.legend(*left.get_legend_handles_labels(), loc="lower center",
               ncol=len(START_TEMPERATURES), frameon=False, fontsize=9,
               labelcolor=GREY)
    fig.savefig(FOLDER / filename, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"saved {FOLDER / filename}")


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    FOLDER.mkdir(parents=True, exist_ok=True)
    for play, name, short in [(play_il, "Independent learners", "il"),
                              (play_jal, "Joint action learners", "jal")]:
        penalty = penalty_results(play, name, rng)
        climbing, ends = climbing_results(play, name, rng)
        plot_side_by_side(penalty, climbing, f"{short}_boltzmann.png")
        write_penalty_table(penalty, f"{short}_penalty.tex")
        write_climbing_table(ends, f"{short}_climbing.tex")