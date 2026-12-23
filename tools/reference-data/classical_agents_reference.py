"""Reference values for ClassicalAgentReferenceTests.

A seeded transcript of episodes on a random 5-state chain, some of which a time limit cuts off, is replayed through
independent implementations of the algorithms as the books and papers print them (Sutton & Barto 1998 and 2018,
van Hasselt 2010, van Seijen et al. 2009, Bradtke & Barto 1996, Lagoudakis & Parr 2003, Thompson 1933). A cut-off episode
goes on in principle, so its last state keeps its value. Random draws come from a copy of System.Random. Run:
python tools/reference-data/classical_agents_reference.py
"""
import math

import numpy as np

from _fixture import fixture_path, write_json
from sac_reference import DotNetRandom

GAMMA, ALPHA, LAMBDA, N, EPS = 0.9, 0.3, 0.7, 3, 0.2
NS, NA, TERMINAL, LIMIT = 5, 3, 5, 9
PHI = np.array([[1.0, 0.0, 0.2], [0.8, 0.3, 0.1], [0.5, 0.6, 0.4], [0.2, 0.9, 0.3], [0.1, 0.4, 1.0], [0.0, 0.0, 0.0]])


def transcript(seed=11, count=30):
    """Episodes of (s, a, r, s2, terminated, truncated): action 0 goes left, 1 stays, 2 (the most frequent) goes right, each with slips."""
    rng = np.random.default_rng(seed)
    episodes = []
    for _ in range(count):
        s, episode = int(rng.integers(2)), []
        while True:
            a = int(rng.choice(NA, p=[0.2, 0.2, 0.6]))
            move = a - 1 if rng.random() < 0.8 else int(rng.integers(3)) - 1
            s2 = min(max(s + move, 0), TERMINAL)
            r = round(float(rng.normal(1.0 if s2 == TERMINAL else -0.1, 0.05)), 3)
            terminated = s2 == TERMINAL
            truncated = not terminated and len(episode) + 1 == LIMIT
            episode.append((s, a, r, s2, terminated, truncated))
            s = s2
            if terminated or truncated:
                break
        episodes.append(episode)
    return episodes


EPISODES = transcript()
STEPS = [t for e in EPISODES for t in e]


def table():
    return np.zeros((NS + 1, NA))


def expected(row, eps=EPS):
    return eps * row.mean() + (1 - eps) * row.max()


def tail(Q, t, value):
    """gamma times the value of the state after a step, nothing if the episode ended there."""
    return 0.0 if t[4] else GAMMA * value(Q[t[3]])


def q_learning():
    Q = table()
    for t in STEPS:
        s, a, r = t[:3]
        Q[s, a] += ALPHA * (r + tail(Q, t, np.max) - Q[s, a])
    return Q


def expected_sarsa(start=0.5, end=0.05, decay=0.9):
    Q, eps = table(), start
    for t in STEPS:
        s, a, r = t[:3]
        Q[s, a] += ALPHA * (r + tail(Q, t, lambda row: expected(row, eps)) - Q[s, a])
        if t[4] or t[5]:
            eps = max(end, eps * decay)
    return Q


def pick(values, draw):
    """argmax, with equal values decided by one draw per further candidate."""
    best, ties = 0, 1
    for i in range(1, len(values)):
        if values[i] > values[best]:
            best, ties = i, 1
        elif values[i] == values[best]:
            ties += 1
            if draw.next(ties) == 0:
                best = i
    return best


def double_q(seed=5):
    A, B, draw = table(), table(), DotNetRandom(seed)
    for s, a, r, s2, terminated, _ in STEPS:
        X, Y = (A, B) if draw.next_double() < 0.5 else (B, A)
        value = 0.0 if terminated else Y[s2, pick(X[s2], draw)]
        X[s, a] += ALPHA * (r + GAMMA * value - X[s, a])
    return np.concatenate([A, B], 1)


def n_step(n, on_policy):
    Q = table()
    for episode in EPISODES:
        T = len(episode)
        last = episode[-1]
        # The update of step tau is made at time tau + n (or at the end), in order of tau.
        for tau in range(T):
            h = min(tau + n, T)
            G = sum(GAMMA ** (i - tau) * episode[i][2] for i in range(tau, h))
            if h < T:
                row = Q[episode[h][0]]
                G += GAMMA ** (h - tau) * (row[episode[h][1]] if on_policy else row.max())
            elif not last[4]:
                row = Q[last[3]]
                G += GAMMA ** (h - tau) * (expected(row) if on_policy else row.max())
            s, a = episode[tau][:2]
            Q[s, a] += ALPHA * (G - Q[s, a])
    return Q


def visit(e, s, a, kind):
    e[s, a] = {"Accumulating": e[s, a] + 1, "Replacing": 1.0, "Dutch": (1 - ALPHA) * e[s, a] + 1}[kind]


def sarsa_lambda(kind):
    Q = table()
    for episode in EPISODES:
        e = table()
        for i, t in enumerate(episode):
            s, a, r = t[:3]
            if i + 1 < len(episode):
                following = GAMMA * Q[t[3], episode[i + 1][1]]
            else:
                following = tail(Q, t, expected)
            delta = r + following - Q[s, a]
            visit(e, s, a, kind)
            Q += ALPHA * delta * e
            e *= GAMMA * LAMBDA
    return Q


def q_lambda(kind, cut):
    Q = table()
    for episode in EPISODES:
        e, before = table(), None
        for t in episode:
            s, a, r = t[:3]
            judged = Q[s] if before is None else before
            if cut and judged[a] < judged.max():
                e[:] = 0
            delta = r + tail(Q, t, np.max) - Q[s, a]
            before = Q[t[3]].copy()
            visit(e, s, a, kind)
            Q += ALPHA * delta * e
            e *= GAMMA * LAMBDA
    return Q


def dyna(seed, planning, kappa=None, untried=True):
    Q, draw, model, order, last = table(), DotNetRandom(seed), {}, [], np.zeros((NS + 1, NA))
    for now, t in enumerate(STEPS, 1):
        s, a, r, s2, terminated, _ = t
        Q[s, a] += ALPHA * (r + tail(Q, t, np.max) - Q[s, a])
        if s not in order:
            order.append(s)
        model[s, a] = (r, None if terminated else s2)
        last[s, a] = now
        for _ in range(planning):
            p = order[draw.next(len(order))]
            if kappa is not None and untried:
                b = draw.next(NA)
            else:
                known = [x for x in range(NA) if (p, x) in model]
                b = known[draw.next(len(known))]
            reward, following = model.get((p, b), (0.0, p))
            bonus = 0.0 if kappa is None else kappa * math.sqrt(now - last[p, b])
            value = 0.0 if following is None else Q[following].max()
            Q[p, b] += ALPHA * (reward + bonus + GAMMA * value - Q[p, b])
    return Q


def prioritized_sweeping(planning=4, theta=0.01):
    Q, model, queue = table(), {}, {}

    def priority(pair):
        reward, following = model[pair]
        return abs(reward + (0.0 if following is None else GAMMA * Q[following].max()) - Q[pair])

    def push(pair):
        p = priority(pair)
        if p > theta and p > queue.get(pair, 0.0):
            queue[pair] = p

    for s, a, r, s2, terminated, _ in STEPS:
        model[s, a] = (r, None if terminated else s2)
        push((s, a))
        for _ in range(planning):
            if not queue:
                break
            pair = max(queue, key=lambda x: queue[x])
            del queue[pair]
            reward, following = model[pair]
            Q[pair] += ALPHA * (reward + (0.0 if following is None else GAMMA * Q[following].max()) - Q[pair])
            for other, (_, leads_to) in model.items():
                if leads_to == pair[0]:
                    push(other)
    return Q


def returns(episode, after):
    G, out = after, []
    for t in reversed(episode):
        G = t[2] + GAMMA * G
        out.append(G)
    return out[::-1]


def monte_carlo(first_only, value):
    Q, collected = table(), {}
    for episode in EPISODES:
        after = 0.0 if episode[-1][4] else value(Q[episode[-1][3]])
        G, seen = returns(episode, after), set()
        for i, (s, a, *_) in enumerate(episode):
            if first_only and (s, a) in seen:
                continue
            seen.add((s, a))
            collected.setdefault((s, a), []).append(G[i])
        for (s, a), values in collected.items():
            Q[s, a] = np.mean(values)
    return Q


def monte_carlo_without_cut_episodes():
    Q, collected = table(), {}
    for episode in EPISODES:
        if not episode[-1][4]:
            continue
        G, seen = returns(episode, 0.0), set()
        for i, (s, a, *_) in enumerate(episode):
            if (s, a) not in seen:
                seen.add((s, a))
                collected.setdefault((s, a), []).append(G[i])
    for pair, values in collected.items():
        Q[pair] = np.mean(values)
    return Q


def off_policy_monte_carlo(eps=0.3):
    Q, C = table(), table()
    for episode in EPISODES:
        # b(a|s) of the values the actions were chosen by, before this episode is learned from.
        b = []
        for s, a, *_ in episode:
            best = Q[s] == Q[s].max()
            b.append(eps / NA + (1 - eps) * best[a] / best.sum())
        G, W = (0.0 if episode[-1][4] else Q[episode[-1][3]].max()), 1.0
        for i in range(len(episode) - 1, -1, -1):
            s, a, r = episode[i][:3]
            G = r + GAMMA * G
            C[s, a] += W
            Q[s, a] += W / C[s, a] * (G - Q[s, a])
            if int(np.argmax(Q[s])) != a:
                break
            W /= b[i]
    return Q


def empirical_model():
    n, total, moves = table(), table(), np.zeros((NS + 1, NA, NS + 1))
    for s, a, r, s2, terminated, _ in STEPS:
        n[s, a] += 1
        total[s, a] += r
        if not terminated:
            moves[s, a, s2] += 1
    return n, total, moves


def optimal_values():
    n, total, moves = empirical_model()
    V = np.zeros(NS + 1)
    for _ in range(20000):
        with np.errstate(all="ignore"):
            Q = np.where(n > 0, (total + GAMMA * moves @ V) / n, -np.inf)
        V = np.where(n.sum(1) > 0, Q.max(1), 0.0)
    return V[:NS], Q[:NS].argmax(1)


def actor_critic(discounted, actor=0.1, critic=0.2):
    H, V = table(), np.zeros(NS + 1)
    for episode in EPISODES:
        weight = 1.0
        for s, a, r, s2, terminated, _ in episode:
            delta = r + (0.0 if terminated else GAMMA * V[s2]) - V[s]
            pi = np.exp(H[s]) / np.exp(H[s]).sum()
            V[s] += critic * delta
            H[s] += actor * weight * delta * (np.eye(NA)[a] - pi)
            if discounted:
                weight *= GAMMA
    return np.concatenate([H, V[:, None]], 1)


def features(s, bias):
    return np.append(PHI[s], 1.0) if bias else PHI[s]


def linear(on_policy, bias, alpha=0.1):
    W = np.zeros((NA, 4 if bias else 3))
    for episode in EPISODES:
        for i, (s, a, r, s2, terminated, _) in enumerate(episode):
            following = W @ features(s2, bias)
            if terminated:
                value = 0.0
            elif not on_policy:
                value = following.max()
            else:
                value = following[episode[i + 1][1]] if i + 1 < len(episode) else expected(following)
            phi = features(s, bias)
            W[a] += alpha * (r + GAMMA * value - W[a] @ phi) * phi
    return W


def lspi(iterations=4, ridge=0.01):
    W = np.zeros((NA, 3))
    for _ in range(iterations):
        A, b = ridge * np.eye(3 * NA), np.zeros(3 * NA)
        for s, a, r, s2, terminated, _ in STEPS:
            phi, following = np.zeros(3 * NA), np.zeros(3 * NA)
            phi[3 * a:3 * a + 3] = PHI[s]
            if not terminated:
                chosen = int(np.argmax(W @ PHI[s2]))
                following[3 * chosen:3 * chosen + 3] = PHI[s2]
            A += np.outer(phi, phi - GAMMA * following)
            b += r * phi
        W = np.linalg.solve(A, b).reshape(NA, 3)
    return W


def lstd(bias, ridge=0.01):
    k = 4 if bias else 3
    A, b = ridge * np.eye(k), np.zeros(k)
    for s, _, r, s2, terminated, _ in STEPS:
        phi = features(s, bias)
        A += np.outer(phi, phi - (0.0 if terminated else GAMMA) * features(s2, bias))
        b += r * phi
    return np.linalg.solve(A, b)


PULLS = [(int(a), round(float(r), 3)) for a, r in zip(
    np.random.default_rng(3).integers(NA, size=40), np.random.default_rng(4).random(40))]


def gradient_bandit(baseline, alpha=0.1):
    H, seen = np.zeros(NA), []
    for a, r in PULLS:
        mean = 0.0 if not baseline else np.mean(seen) if seen else r
        pi = np.exp(H) / np.exp(H).sum()
        H = H + alpha * (r - mean) * (np.eye(NA)[a] - pi)
        seen.append(r)
    return H


def ucb(seed=9, c=2.0, steps=60):
    """The arms UCB picks when arm a always pays PAY[a]."""
    draw, total, pulls, chosen = DotNetRandom(seed), np.zeros(NA), np.zeros(NA), []
    for t in range(1, steps + 1):
        bounds = [math.inf if pulls[a] == 0 else total[a] / pulls[a] + c * math.sqrt(math.log(t) / pulls[a]) for a in range(NA)]
        arm = pick(bounds, draw)
        chosen.append(arm)
        total[arm] += PAY[arm]
        pulls[arm] += 1
    return chosen


PAY = [0.0, 1.0, 0.5]


def gaussian(draw):
    u1, u2 = draw.next_double(), draw.next_double()
    return math.sqrt(-2.0 * math.log(max(u1, 5e-324))) * math.sin(2.0 * math.pi * u2)


def gamma_draw(draw, shape):
    """Marsaglia and Tsang (2000) for shape >= 1."""
    d = shape - 1.0 / 3.0
    c = 1.0 / math.sqrt(9.0 * d)
    while True:
        x = gaussian(draw)
        v = (1.0 + c * x) ** 3
        if v <= 0:
            continue
        if math.log(draw.next_double()) < 0.5 * x * x + d - d * v + d * math.log(v):
            return d * v


def thompson(seed=13, steps=60):
    draw, counts, chosen = DotNetRandom(seed), np.ones((NA, 2)), []
    for _ in range(steps):
        samples = []
        for a in range(NA):
            x, y = gamma_draw(draw, counts[a, 0]), gamma_draw(draw, counts[a, 1])
            samples.append(x / (x + y))
        arm = pick(samples, draw)
        chosen.append(arm)
        reward = PAY[arm]
        success = reward == 1.0 or (reward > 0.0 and draw.next_double() < reward)
        counts[arm, 0 if success else 1] += 1
    return chosen, counts


def main():
    values, policy = optimal_values()
    arms, counts = thompson()
    kinds = ("Accumulating", "Replacing", "Dutch")
    data = {
        "phi": PHI, "steps": [[s, a, r, s2, int(d), int(c)] for s, a, r, s2, d, c in STEPS],
        "qLearning": q_learning(), "expectedSarsa": expected_sarsa(), "doubleQ": double_q(),
        "sarsa": n_step(1, True), "nStepSarsa": n_step(N, True), "nStepQ": n_step(N, False),
        **{f"sarsaLambda{k}": sarsa_lambda(k) for k in kinds}, **{f"watkins{k}": q_lambda(k, True) for k in kinds},
        "naiveQLambda": q_lambda("Accumulating", False),
        "dynaQ": dyna(21, 5), "dynaQPlus": dyna(22, 5, 0.05), "dynaQPlusTriedOnly": dyna(23, 5, 0.05, False),
        "prioritizedSweeping": prioritized_sweeping(),
        "firstVisit": monte_carlo(True, expected), "everyVisit": monte_carlo(False, expected),
        "exploringStarts": monte_carlo(True, np.max), "discardCut": monte_carlo_without_cut_episodes(),
        "offPolicy": off_policy_monte_carlo(), "optimalValues": values, "optimalPolicy": policy,
        "actorCritic": actor_critic(True), "actorCriticUndiscounted": actor_critic(False),
        "linearQ": linear(False, False), "linearQBias": linear(False, True),
        "linearSarsa": linear(True, False), "linearSarsaBias": linear(True, True),
        "lspi": lspi(), "lstd": lstd(False), "lstdBias": lstd(True),
        "pulls": PULLS, "gradientBandit": gradient_bandit(True), "gradientBanditNoBaseline": gradient_bandit(False),
        "pay": PAY, "ucbArms": ucb(), "thompsonArms": arms, "thompsonCounts": counts,
    }
    data = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in data.items()}
    write_json(fixture_path("tests/AiDotNet.Tests/ReinforcementLearning/ReferenceData/classical_agents_reference.json"), data)
    print(len(STEPS), "steps,", sum(1 for e in EPISODES if not e[-1][4]), "of", len(EPISODES), "episodes cut off")
    print("policy", policy, "ucb", arms[:10], np.bincount(ucb()), np.bincount(arms))


if __name__ == "__main__":
    main()
