namespace AiDotNet.ReinforcementLearning.Agents.DynamicProgramming;

/// <summary>
/// The model of the environment the planning agents learn from experience: how often each state-action pair led to each
/// next state, and its mean reward. States are rows of the agent's table; -1 is the end of an episode.
/// </summary>
internal sealed class EmpiricalTransitionModel
{
    private sealed class Pair
    {
        internal double Count, RewardSum;
        internal readonly List<int> Next = new();
        internal readonly List<double> Times = new();
    }

    private readonly int _actions;
    private readonly SortedDictionary<int, Pair> _pairs = new();

    internal EmpiricalTransitionModel(int actions) => _actions = actions;

    /// <summary>The number of state-action pairs that have been tried.</summary>
    internal int PairCount => _pairs.Count;

    internal void Add(int row, int action, double reward, int nextRow)
    {
        int key = row * _actions + action;
        if (!_pairs.TryGetValue(key, out var pair)) _pairs[key] = pair = new Pair();
        pair.Count++;
        pair.RewardSum += reward;
        int known = pair.Next.IndexOf(nextRow);
        if (known >= 0)
        {
            pair.Times[known]++;
            return;
        }

        pair.Next.Add(nextRow);
        pair.Times.Add(1.0);
    }

    internal bool IsTried(int row, int action) => _pairs.ContainsKey(row * _actions + action);

    /// <summary>The mean reward plus the discounted mean value of the next state, for a pair that has been tried.</summary>
    internal double Value<T>(int row, int action, StateTable<T> values, double gamma)
    {
        var pair = _pairs[row * _actions + action];
        double next = 0.0;
        for (int i = 0; i < pair.Next.Count; i++)
            if (pair.Next[i] >= 0) next += pair.Times[i] * values.Values(pair.Next[i])[0];
        return (pair.RewardSum + gamma * next) / pair.Count;
    }

    /// <summary>The model as numbers: per pair its key, count, reward sum, number of outcomes, and each outcome with its count.</summary>
    internal double[] Save()
    {
        var saved = new List<double>();
        foreach (var entry in _pairs)
        {
            var pair = entry.Value;
            saved.AddRange([entry.Key, pair.Count, pair.RewardSum, pair.Next.Count]);
            for (int i = 0; i < pair.Next.Count; i++) saved.AddRange([pair.Next[i], pair.Times[i]]);
        }

        return saved.ToArray();
    }

    internal void Load(double[] saved)
    {
        _pairs.Clear();
        for (int at = 0; at < saved.Length;)
        {
            if (at + 4 > saved.Length || !(saved[at + 3] >= 1.0) || at + 4 + 2 * saved[at + 3] > saved.Length)
                throw new InvalidDataException("The saved model of the environment is incomplete.");
            var pair = new Pair { Count = saved[at + 1], RewardSum = saved[at + 2] };
            int outcomes = (int)saved[at + 3];
            for (int i = 0; i < outcomes; i++)
            {
                pair.Next.Add((int)saved[at + 4 + 2 * i]);
                pair.Times.Add(saved[at + 5 + 2 * i]);
            }

            double total = 0.0;
            foreach (double times in pair.Times) total += times;
            if (total != pair.Count) throw new InvalidDataException("The saved transition counts do not add up.");
            _pairs[(int)saved[at]] = pair;
            at += 4 + 2 * outcomes;
        }
    }
}
