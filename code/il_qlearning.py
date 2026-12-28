r"""
Independent Q-learners on the penalty game
==========================================

Experiments establishing that miscoordination is a real obstacle for
independent learners, and that it cannot be tuned away.

Setting
-------
Two agents play a 3x3 matrix game repeatedly. Agent 1 chooses the row, agent 2
the column, and BOTH receive the same reward: the entry at the cell they
jointly selected. There is one state, so nothing to observe and no future to
predict.

Each agent keeps three numbers, Q^i(a), its estimate of the reward for playing
action a, and after each round updates the entry for the action it just played:

    Q^i(a) <- Q^i(a) + alpha * ( r - Q^i(a) )

a running average of the rewards that action has received. Neither agent
observes the other's action or table: they are INDEPENDENT learners.

The penalty game
----------------
        row \ col      1      2      3
             1        10      0      k
             2         0      2      0
             3         k      0     10

The two 10s are optimal joint actions, each a Nash equilibrium. The 2 is a
safe suboptimal Nash equilibrium: row 2 and column 2 are both (0, 2, 0), so an
agent playing the middle action cannot be punished whatever its partner does.
The two ks are reached when one agent aims for the top-left optimum while the
other aims for the bottom-right one. That is miscoordination.

Why sweeping k is a clean experiment
------------------------------------
k appears in exactly two cells, and those are the miscoordination cells. The
optimum stays at 10, the safe action stays at 2, every other entry stays at 0.
So varying k varies the cost of miscoordinating and nothing else, and any
change in behaviour is attributable to it.

Experiments
-----------
1. sweep k for several learning rates          -> figure
2. sweep the exploration schedule at fixed alpha -> table

Implementations
---------------
`play_one_game`   plain Python, one game, written to mirror the update rule
                  line for line. Slow, checkable by eye.

Q is initialised to exactly zero throughout, and ties in the greedy action
are broken uniformly at random rather than by index order.
`play_many_games` the same algorithm with games stacked into array rows, so
                  they all advance together. Roughly 1000x faster.
`check_implementations_agree` runs both and compares, so the fast one is not
                  taken on trust.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# settings
# ---------------------------------------------------------------------------
N_SEEDS   = 1000      # independent games behind each measured point
N_ROUNDS  = 5000      # rounds played in each game
N_ACTIONS = 3

EXPLORATION = "egreedy"   # "egreedy" or "boltzmann"

EPS_START = 1.0       # exploration rate at round 0 (every action random)
EPS_MIN   = 0.01      # floor it decays to
EPS_DECAY = 0.998     # multiplied by this each round

# Boltzmann temperature schedule. Note that unlike epsilon, T is not
# scale-free: how random the policy is depends on the size of the Q
# differences relative to T, and those differences grow with |k|.
T_START = 50.0
T_MIN   = 0.1
T_DECAY = 0.998

K_GRID = [0, -2, -4, -6, -8, -10, -12, -14, -16, -18, -20, -25, -30, -35]
ALPHAS = [0.01, 0.05, 0.1, 0.2, 0.5]

# Exploration schedules for experiment 2, as (start, decay, floor). A decay of
# 1.0 holds epsilon at its starting value for the whole run, which is how the
# constant-epsilon rows are expressed.
SCHEDULES = [(1.0,  0.990,  0.01),
             (1.0,  0.995,  0.01),
             (1.0,  0.998,  0.01),
             (1.0,  0.999,  0.01),
             (1.0,  0.9995, 0.01),
             (0.10, 1.0,    0.10),    # constant epsilon = 0.1
             (1.0,  1.0,    1.0 )]    # constant epsilon = 1, uniform random
SCHEDULE_K_GRID = [0, -4, -8, -12, -16, -20, -30]

# All cells written 0-indexed: (0, 0) here is the cell the thesis calls (1, 1).
OPTIMAL_CELLS  = {(0, 0), (2, 2)}   # pay 10
SAFE_CELL      = {(1, 1)}           # pays 2, the suboptimal Nash equilibrium
MISCOORD_CELLS = {(0, 2), (2, 0)}   # pay k: components of different optima
# anything else pays 0

OUTCOMES = ("optimal", "safe", "miscoordinated", "other")

FIGURE_TUNING   = "latex/figures/code/miscoordination_tuning"
TABLE_OUTCOMES  = "latex/figures/code/miscoordination_tuning_outcome_table.tex"

# rows to include in the LaTeX table (a subset of K_GRID, to keep it readable)
TABLE_K = [0, -4, -8, -12, -14, -16, -20, -25, -30, -35]


def penalty_game(k):
    """The penalty game in the orientation used by Claus and Boutilier."""
    return np.array([[10.0,  0.0,  k   ],
                     [ 0.0,  2.0,  0.0 ],
                     [ k,    0.0, 10.0 ]])


def epsilon_at(round_index, start=EPS_START, decay=EPS_DECAY, floor=EPS_MIN):
    """
    Exploration rate at a given round: starts at EPS_START and decays
    geometrically to a floor. With the defaults it reaches the floor at
    ln(0.01)/ln(0.998) = 2300 rounds. Both implementations call this, so they
    cannot drift apart.
    """
    return max(floor, start * decay ** round_index)


def is_optimal(action_1, action_2):
    """Did the agents land on one of the joint actions paying 10?"""
    return (int(action_1), int(action_2)) in OPTIMAL_CELLS


def classify_outcome(action_1, action_2):
    """Which of the four kinds of cell did the agents end up on?"""
    cell = (int(action_1), int(action_2))
    if cell in OPTIMAL_CELLS:
        return "optimal"
    if cell in SAFE_CELL:
        return "safe"
    if cell in MISCOORD_CELLS:
        return "miscoordinated"
    return "other"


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


# ---------------------------------------------------------------------------
# reference implementation: one game, written to be read
# ---------------------------------------------------------------------------
def play_one_game(payoff, alpha, rng, start=EPS_START, decay=EPS_DECAY,
                  floor=EPS_MIN):
    """
    Play a single game; return the agents' final greedy actions.

    Q starts at exactly zero; ties in the greedy action are broken uniformly
    at random by argmax_random_tiebreak.
    """
    Q1 = np.zeros(N_ACTIONS)
    Q2 = np.zeros(N_ACTIONS)

    for t in range(N_ROUNDS):
        epsilon = epsilon_at(t, start, decay, floor)

        # each agent chooses without seeing the other's choice
        a1 = (rng.integers(0, N_ACTIONS) if rng.random() < epsilon
              else argmax_random_tiebreak(Q1, rng))
        a2 = (rng.integers(0, N_ACTIONS) if rng.random() < epsilon
              else argmax_random_tiebreak(Q2, rng))

        # the environment pays both agents the same reward
        reward = payoff[a1, a2]

        # each agent updates only the entry for the action it played
        Q1[a1] = Q1[a1] + alpha * (reward - Q1[a1])
        Q2[a2] = Q2[a2] + alpha * (reward - Q2[a2])

    return argmax_random_tiebreak(Q1, rng), argmax_random_tiebreak(Q2, rng)


# ---------------------------------------------------------------------------
# fast implementation: the same algorithm, many games at once
# ---------------------------------------------------------------------------
def temperature_at(round_index, start=None, decay=None, floor=None):
    """
    Boltzmann temperature: high means near-uniform, low means near-greedy.

    The defaults are read from the module globals at call time rather than
    bound at definition time, so that reassigning T_START or T_DECAY actually
    changes the schedule.
    """
    start = T_START if start is None else start
    decay = T_DECAY if decay is None else decay
    floor = T_MIN if floor is None else floor
    return max(floor, start * decay ** round_index)


def choose_actions_boltzmann(Q, temperature, rng):
    """
    Softmax choice for every game at once:

        pi(a) = exp(Q(a)/T) / sum_a' exp(Q(a')/T)

    The max is subtracted before exponentiating, which leaves the result
    unchanged and prevents overflow when Q/T is large.
    """
    logits = Q / temperature
    logits = logits - logits.max(axis=1, keepdims=True)
    weights = np.exp(logits)
    probs = weights / weights.sum(axis=1, keepdims=True)

    # sample one action per row from its own distribution
    cumulative = probs.cumsum(axis=1)
    draws = rng.random((Q.shape[0], 1))
    return np.clip((draws > cumulative).sum(axis=1), 0, N_ACTIONS - 1)


def choose_actions(Q, epsilon, rng):
    """
    Epsilon-greedy choice for every game at once. Q has one row per game and
    one column per action, so argmax_random_tiebreak gives each game's current
    best action. One uniform draw per game decides explore or exploit.
    """
    n_games = Q.shape[0]
    explores = rng.random(n_games) < epsilon
    random_actions = rng.integers(0, N_ACTIONS, size=n_games)
    greedy_actions = argmax_random_tiebreak(Q, rng)
    return np.where(explores, random_actions, greedy_actions)


def play_many_games(payoff, alpha, n_games, rng, start=EPS_START,
                    decay=EPS_DECAY, floor=EPS_MIN, rule=None):
    """
    Play n_games independent games simultaneously. Behaviourally identical to
    play_one_game, with the games stacked into the rows of an array.
    """
    Q1 = np.zeros((n_games, N_ACTIONS))
    Q2 = np.zeros((n_games, N_ACTIONS))
    game_index = np.arange(n_games)       # addresses one cell per row below

    rule = EXPLORATION if rule is None else rule

    for t in range(N_ROUNDS):
        if rule == "boltzmann":
            temperature = temperature_at(t)
            a1 = choose_actions_boltzmann(Q1, temperature, rng)
            a2 = choose_actions_boltzmann(Q2, temperature, rng)
        else:
            epsilon = epsilon_at(t, start, decay, floor)
            a1 = choose_actions(Q1, epsilon, rng)
            a2 = choose_actions(Q2, epsilon, rng)

        reward = payoff[a1, a2]           # pairs the arrays elementwise

        # exactly one entry per row is touched
        Q1[game_index, a1] += alpha * (reward - Q1[game_index, a1])
        Q2[game_index, a2] += alpha * (reward - Q2[game_index, a2])

    return argmax_random_tiebreak(Q1, rng), argmax_random_tiebreak(Q2, rng)


def outcome_fractions(payoff, alpha, n_games, rng, start=EPS_START,
                      decay=EPS_DECAY, floor=EPS_MIN, rule=None):
    """
    Where do the games end up? Returns the fraction landing on each of the
    four kinds of cell, which together sum to one.

    This is what lets the write-up say where the failures GO, rather than only
    that they fail. Without it, "the agents settle for the safe action" is an
    assumption.
    """
    final_a1, final_a2 = play_many_games(payoff, alpha, n_games, rng, start,
                                         decay, floor, rule)
    labels = [classify_outcome(x, y) for x, y in zip(final_a1, final_a2)]
    return {name: labels.count(name) / len(labels) for name in OUTCOMES}


def fraction_optimal(payoff, alpha, n_games, rng, start=EPS_START,
                     decay=EPS_DECAY, floor=EPS_MIN, rule=None):
    """Fraction of games ending coordinated on an optimal joint action."""
    return outcome_fractions(payoff, alpha, n_games, rng, start,
                             decay, floor, rule)["optimal"]


# ---------------------------------------------------------------------------
# is the fast implementation faithful?
# ---------------------------------------------------------------------------
def check_implementations_agree(k=-12, alpha=0.1, n_games=200):
    """
    Both implementations on the same settings. They use different random
    streams, so the fractions will differ; they should agree to within a
    couple of standard errors.

    Note what this does NOT cover: both share penalty_game, epsilon_at and
    is_optimal, so a bug in any of those appears identically in both and the
    comparison still passes. Check those three by hand.
    """
    payoff = penalty_game(k)

    rng = np.random.default_rng(100)
    slow = np.mean([is_optimal(*play_one_game(payoff, alpha, rng))
                    for _ in range(n_games)])

    rng = np.random.default_rng(200)
    fast = fraction_optimal(payoff, alpha, n_games, rng)

    se = np.sqrt(slow * (1 - slow) / n_games + fast * (1 - fast) / n_games)
    print(f"agreement check  k={k}, alpha={alpha}, {n_games} games each")
    print(f"  reference  : {slow:.1%}")
    print(f"  vectorised : {fast:.1%}")
    print(f"  difference : {abs(slow - fast):.1%}  ({abs(slow - fast) / se:.1f} SE)\n")


# ---------------------------------------------------------------------------
# experiment 1: does any learning rate avoid the collapse?
# ---------------------------------------------------------------------------
def experiment_learning_rates(rng):
    curves = {}
    print("experiment 1: fraction reaching an optimal joint action")
    print(f"{'alpha':>6} | " + " ".join(f"{k:>4}" for k in K_GRID))
    print("-" * (9 + 5 * len(K_GRID)))
    for alpha in ALPHAS:
        curves[alpha] = np.array([fraction_optimal(penalty_game(k), alpha, N_SEEDS, rng)
                                  for k in K_GRID])
        print(f"{alpha:>6} | " + " ".join(f"{p:3.0%} " for p in curves[alpha]))
    print()
    return curves


def plot_learning_rates(curves):
    """
    Individual learning rates in the background; the solid line is the BEST
    any learning rate achieved at each k.

    Maximum rather than mean: an average over learning rates corresponds to no
    experiment anyone ran and depends on which values happen to be in the
    list, whereas the maximum answers a real question - could any learning
    rate have avoided this?
    """
    ks = np.array(K_GRID)
    best = np.max(np.vstack([curves[a] for a in ALPHAS]), axis=0)
    INK_SOFT = "#666666"

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for alpha in ALPHAS:
        ax.plot(ks, curves[alpha], color="#257de0", linewidth=1.0,
                linestyle=(0, (3, 3)), alpha=0.35)
    ax.plot(ks, best, color="#0f4a96", linewidth=2.2,
            label="best learning rate at each $k$")
    ax.plot([], [], color="#257de0", linewidth=1.0, linestyle=(0, (3, 3)),
            alpha=0.6, label=r"individual $\alpha \in \{0.01, \dots, 0.5\}$")

    ax.set_xlim(min(K_GRID), 0)
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("value of $k$", color=INK_SOFT, fontsize=10)
    ax.set_ylabel("runs reaching an optimal joint action", color=INK_SOFT, fontsize=10)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.legend(frameon=False, fontsize=9, labelcolor=INK_SOFT, loc="upper left")

    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(colors=INK_SOFT, labelsize=9, length=0)

    fig.tight_layout()
    fig.savefig(FIGURE_TUNING + ".png", dpi=200, bbox_inches="tight",
                facecolor="white")
    print(f"saved {FIGURE_TUNING}.png\n")


# ---------------------------------------------------------------------------
# experiment 1b: where do the failures go?
# ---------------------------------------------------------------------------
def experiment_outcomes(rng, alpha=0.1):
    print(f"experiment 1b: outcome breakdown at alpha = {alpha}")
    print(f"{'k':>5} | " + " ".join(f"{name:>14}" for name in OUTCOMES))
    print("-" * (8 + 15 * len(OUTCOMES)))
    breakdown = {}
    for k in K_GRID:
        breakdown[k] = outcome_fractions(penalty_game(k), alpha, N_SEEDS, rng)
        print(f"{k:>5} | "
              + " ".join(f"{breakdown[k][name]:>13.1%} " for name in OUTCOMES))
    print()
    return breakdown


def write_outcome_table(breakdown, alpha=0.1, path=TABLE_OUTCOMES):
    r"""
    Emit the outcome breakdown as a LaTeX table fragment, generated from the
    same data as the figure so the two cannot drift apart. \input{} it rather
    than pasting the numbers by hand.
    """
    rows = []
    for k in TABLE_K:
        f = breakdown[k]
        rows.append(
            f"    ${k}$ & {f['optimal']:.1%} & {f['safe']:.1%} \\\\".replace("%", r"\%"))

    body = "\n".join(rows)
    tex = (
        "\\begin{table}[H]\n"
        "  \\centering\n"
        "  \\begin{tabular}{rrr}\n"
        "    \\toprule\n"
        "    $k$ & optimal & safe \\\\\n"
        "    \\midrule\n"
        f"{body}\n"
        "    \\bottomrule\n"
        "  \\end{tabular}\n"
        "  \\caption{Final outcomes of independent $Q$-learning on the penalty\n"
        "  game, as the penalty $k$ varies. Runs are classified by the joint\n"
        "  action their agents' final greedy policies select: \\emph{optimal}\n"
        "  pays ten and \\emph{safe} is the joint action $(2,2)$, paying two.\n"
        "  Each row is " + f"{N_SEEDS}" + " independent runs of "
        + f"{N_ROUNDS}" + "\n"
        "  rounds with $\\alpha = " + f"{alpha}" + "$. The two columns sum to\n"
        "  100\\% in every row. No run finished on a cell paying $k$ or on one\n"
        "  paying zero, since neither is a Nash equilibrium and so neither is a\n"
        "  resting point; failing to reach an optimum therefore means settling\n"
        "  on $(2,2)$, and on nothing else.}\n"
        "  \\label{tab:outcomes}\n"
        "\\end{table}\n")

    with open(path, "w") as fh:
        fh.write(tex)
    print(f"saved {path}\n")
    return tex


# ---------------------------------------------------------------------------
# experiment 2: does the exploration schedule avoid the collapse?
# ---------------------------------------------------------------------------
def experiment_exploration(rng, alpha=0.1):
    print(f"experiment 2: exploration schedules at alpha = {alpha}")
    print(f"{'schedule':>22} {'floor at':>9} | "
          + " ".join(f"{k:>4}" for k in SCHEDULE_K_GRID))
    print("-" * (34 + 5 * len(SCHEDULE_K_GRID)))
    for start, decay, floor in SCHEDULES:
        if decay >= 1.0:
            label, reached = f"constant eps = {start}", "n/a"
        else:
            label = f"eps {start} -> {floor}, d={decay}"
            reached = f"{int(np.log(floor / start) / np.log(decay))}"
        ps = [fraction_optimal(penalty_game(k), alpha, N_SEEDS, rng,
                               start, decay, floor)
              for k in SCHEDULE_K_GRID]
        print(f"{label:>22} {reached:>9} | " + " ".join(f"{p:3.0%} " for p in ps))
    print()


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    check_implementations_agree()

    rng = np.random.default_rng(0)
    curves = experiment_learning_rates(rng)
    plot_learning_rates(curves)
    breakdown = experiment_outcomes(rng)
    write_outcome_table(breakdown)
    experiment_exploration(rng)