"""
Joint action learners (JAL) with a sliding window on the penalty and climbing
games.

A normal JAL bases its beliefs on every action its partner has ever played.
Here it only uses the last WINDOW rounds and forgets anything older:

    belief(b) = (times the partner played b in the window) / (window length)

Everything else is identical to boltzmann_experiment.py: same games, decay
factors, learning rate, number of rounds and number of runs.

Claus and Boutilier (1998, Sec. 4) say that windows helped in their initial
experiments but do not report any results, so this is our own exploration.

Needs boltzmann_experiment.py in the same folder. Run it from the folder that
contains latex/. It takes about 3 minutes and saves, in latex/figures/code/:

    jal_windows.png              both games at T0 = 50, one line per window
    windows_penalty.tex          share reaching an optimum at k = -35
    windows_climbing.tex         share reaching the optimum
    windows_climbing_ends.tex    where the runs end up at T0 = 50
    windows_cooling.tex          share reaching the optimum in the climbing game
                                 at T0 = 50, for faster and slower cooling
"""

import numpy as np
import matplotlib.pyplot as plt

import boltzmann_exploration as bz

WINDOWS = [2, 5, 10, 50, 200, None]     # None means remember everything
COLOURS = ["#9cc4f2", "#5e9fe6", "#257de0", "#0f4a96", "#06203f", "#f47230"]
DECAYS = [0.99, 0.995, 0.998, 0.999]    # for windows_cooling.tex
FIGURE_T0 = 50          # the start at which the normal JAL did worst
TABLE_K = -35           # the harshest penalty we test


def name_of(window):
    return "all rounds" if window is None else f"last {window}"


def play_jal(payoff, start, decay, window, n_games, rng, history=None):
    """
    Two joint action learners. The same as bz.play_jal, except that the
    counts C only cover the last `window` rounds.

    The starting counts of one per action are treated as three old rounds, so
    they are forgotten like any others. With window=None nothing is forgotten
    and this is exactly the normal JAL.
    """
    n, g = bz.N_ACTIONS, np.arange(n_games)
    Q1, Q2 = np.zeros((n_games, n, n)), np.zeros((n_games, n, n))
    C1, C2 = np.ones((n_games, n)), np.ones((n_games, n))

    # seen[s] is the partner action observed at step s; steps 0 to n - 1 are
    # the starting counts.
    seen1 = np.zeros((n + bz.N_ROUNDS, n_games), dtype=np.int8)
    seen2 = np.zeros((n + bz.N_ROUNDS, n_games), dtype=np.int8)
    seen1[:n] = seen2[:n] = np.arange(n)[:, None]
    if window is not None:
        for s in range(n - window):         # only when the window is under 3
            C1[:, s] -= 1
            C2[:, s] -= 1

    for t in range(bz.N_ROUNDS):
        EV1, EV2 = bz.expected_values(Q1, C1), bz.expected_values(Q2, C2)
        if history is not None:
            history.append(bz.greedy_joint_action(EV1, EV2))
        T = bz.temperature(t, start, decay)
        a1, a2 = bz.boltzmann(EV1, T, rng), bz.boltzmann(EV2, T, rng)
        r = payoff[a1, a2]
        Q1[g, a1, a2] += bz.ALPHA * (r - Q1[g, a1, a2])
        Q2[g, a2, a1] += bz.ALPHA * (r - Q2[g, a2, a1])

        # Count the new observation, then forget the one leaving the window.
        s = n + t
        seen1[s], seen2[s] = a2, a1
        C1[g, a2] += 1
        C2[g, a1] += 1
        if window is not None and s >= window:
            C1[g, seen1[s - window]] -= 1
            C2[g, seen2[s - window]] -= 1

    return (bz.argmax_random_tiebreak(bz.expected_values(Q1, C1), rng),
            bz.argmax_random_tiebreak(bz.expected_values(Q2, C2), rng))


def check_full_memory():
    """With window=None the results must equal the normal JAL's exactly."""
    for payoff, decay in [(bz.penalty_game(-20), bz.PENALTY_DECAY),
                          (bz.CLIMBING, bz.CLIMBING_DECAY)]:
        ours = play_jal(payoff, 10, decay, None, 50, np.random.default_rng(1))
        normal = bz.play_jal(payoff, 10, decay, 50, np.random.default_rng(1))
        assert all((x == y).all() for x, y in zip(ours, normal))
    print("check passed: remembering all rounds gives the normal JAL")


def penalty_share(k, start, window, rng):
    a1, a2 = play_jal(bz.penalty_game(k), start, bz.PENALTY_DECAY, window,
                      bz.N_RUNS, rng)
    return np.mean((a1 == a2) & (a1 != 1))


def climbing_run(start, window, rng, decay=bz.CLIMBING_DECAY):
    """Share on the optimum over time, and share ending on each joint action."""
    history = []
    a1, a2 = play_jal(bz.CLIMBING, start, decay, window, bz.N_RUNS,
                      rng, history)
    final = bz.N_ACTIONS * a1 + a2
    path = history + [final]
    curve = [np.mean(path[t] == 0) for t in bz.ROUNDS]
    late = curve[bz.ROUNDS.index(bz.CLIMBING_PLOT_ROUNDS):]
    if decay == bz.CLIMBING_DECAY and max(late) > min(late):
        print(f"note: window {name_of(window)}, T0 = {start} still moves by "
              f"{max(late) - min(late):.1%} after round {bz.CLIMBING_PLOT_ROUNDS}")
    return curve, np.bincount(final, minlength=9) / bz.N_RUNS


def plot(penalty, climbing):
    """Same layout as the Boltzmann figures, with one line per window."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 3.3))
    for window, colour in zip(WINDOWS, COLOURS):
        left.plot(bz.K_GRID, penalty[window], color=colour, linewidth=1.8,
                  label=name_of(window))
        right.plot(bz.ROUNDS, climbing[window], color=colour, linewidth=1.8)
    left.set_xlim(min(bz.K_GRID), 0)
    left.set_xticks(range(-35, 1, 5))
    right.set_xlim(0, bz.CLIMBING_PLOT_ROUNDS)
    right.set_xticks(range(0, bz.CLIMBING_PLOT_ROUNDS + 1, 250))
    left.set_ylabel("runs reaching an optimal\njoint action", color=bz.GREY,
                    fontsize=10)
    for ax, title, x_label, top, step in [
            (left, "Penalty game", "value of $k$", 1.0, 0.25),
            (right, "Climbing game", "round", 1.0, 0.25)]:
        ax.set_title(title, fontsize=11, loc="left", pad=10)
        ax.set_xlabel(x_label, color=bz.GREY, fontsize=10)
        ax.set_ylim(-0.03 * top, 1.05 * top)
        ticks = np.arange(0, top + step / 2, step)
        ax.set_yticks(ticks, [f"{p:.0%}" for p in ticks])
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#cccccc")
        ax.tick_params(colors=bz.GREY, labelsize=9, length=0)
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=2.5)
    fig.legend(*left.get_legend_handles_labels(), loc="lower center",
               ncol=len(WINDOWS), frameon=False, fontsize=9, labelcolor=bz.GREY,
               columnspacing=1.4, handlelength=1.6)
    fig.savefig(bz.FOLDER / "jal_windows.png", dpi=300, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)
    print(f"saved {bz.FOLDER / 'jal_windows.png'}")


def write_table(filename, heads, rows):
    """A LaTeX tabular with one row of percentages per window."""
    lines = [r"\begin{tabular}{l" + "r" * len(heads) + "}", r"  \toprule",
             "  Rounds remembered & " + " & ".join(heads) + r" \\", r"  \midrule"]
    for window in WINDOWS:
        cells = " & ".join(f"{100 * p:.1f}\\%" for p in rows[window])
        lines.append(f"  {name_of(window)} & {cells} " + r"\\")
    lines += [r"  \bottomrule", r"\end{tabular}"]
    text = "\n".join(lines) + "\n"
    (bz.FOLDER / filename).write_text(text)
    print(f"\nsaved {bz.FOLDER / filename}\n{text}")


if __name__ == "__main__":
    check_full_memory()
    rng = np.random.default_rng(0)
    bz.FOLDER.mkdir(parents=True, exist_ok=True)

    penalty_curves, climbing_curves = {}, {}
    penalty_rows, climbing_rows, end_rows, cooling_rows = {}, {}, {}, {}
    for window in WINDOWS:
        print(f"running: {name_of(window)}", flush=True)
        penalty_curves[window] = [penalty_share(k, FIGURE_T0, window, rng)
                                  for k in bz.K_GRID]
        at_figure_T0 = penalty_curves[window][bz.K_GRID.index(TABLE_K)]
        penalty_rows[window] = [
            at_figure_T0 if T == FIGURE_T0 else penalty_share(TABLE_K, T, window, rng)
            for T in bz.START_TEMPERATURES]

        climbing_rows[window] = []
        for T in bz.START_TEMPERATURES:
            curve, ends = climbing_run(T, window, rng)
            climbing_rows[window].append(ends[0])
            if T == FIGURE_T0:
                climbing_curves[window] = curve
                end_rows[window] = ends[[8, 5, 4, 0]]
                if end_rows[window].sum() < 1 - 1e-9:
                    print("WARNING: some runs end on other joint actions")

        at_figure_T0 = climbing_rows[window][bz.START_TEMPERATURES.index(FIGURE_T0)]
        cooling_rows[window] = [
            at_figure_T0 if decay == bz.CLIMBING_DECAY
            else climbing_run(FIGURE_T0, window, rng, decay)[1][0]
            for decay in DECAYS]

    plot(penalty_curves, climbing_curves)
    starts = [f"$T_0 = {T}$" for T in bz.START_TEMPERATURES]
    write_table("windows_penalty.tex", starts, penalty_rows)
    write_table("windows_climbing.tex", starts, climbing_rows)
    write_table("windows_climbing_ends.tex",
                [r"$\langle a_2,b_2\rangle = 5$", r"$\langle a_1,b_2\rangle = 6$",
                 r"$\langle a_1,b_1\rangle = 7$", r"$\langle a_0,b_0\rangle = 11$"],
                end_rows)
    write_table("windows_cooling.tex", [f"decay {d}" for d in DECAYS], cooling_rows)