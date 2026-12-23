namespace AiDotNet.ReinforcementLearning.Agents;

/// <summary>What a learned model says about a state it was taken to.</summary>
/// <typeparam name="TState">The model's own state.</typeparam>
/// <param name="State">The model's state.</param>
/// <param name="Reward">The reward for getting there.</param>
/// <param name="Priors">The probability the policy gives every action in it.</param>
/// <param name="Value">Its value.</param>
internal sealed record ModelStep<TState>(TState State, double Reward, double[] Priors, double Value);

/// <summary>The result of a search.</summary>
/// <param name="Visits">How often every action of the root was tried.</param>
/// <param name="Value">The mean return found from the root.</param>
internal sealed record TreeSearchResult(int[] Visits, double Value);

/// <summary>
/// Monte Carlo tree search with a learned model (Schrittwieser et al., 2020, Appendix B). Every simulation follows the
/// pUCT rule from the root to an action not tried before, asks the model for that state and backs its value up; nothing
/// limits the depth.
/// </summary>
/// <remarks>
/// The rule picks the largest Q(s, a) + P(s, a) * sqrt(N(s)) / (1 + N(s, a)) * (c1 + log((N(s) + c2 + 1) / c2)), with Q
/// scaled to [0, 1] by the smallest and largest Q found in the tree so far and 0 for an action not tried. N(s) counts the
/// visits of the state, the one that added it to the tree included, as in the authors' pseudocode. Equal scores go to the
/// action with the larger prior.
/// </remarks>
/// <typeparam name="TState">The model's own state.</typeparam>
internal sealed class LatentTreeSearch<TState>
{
    private sealed class Node
    {
        internal Node(ModelStep<TState> step)
        {
            Step = step;
            Children = new Node?[step.Priors.Length];
        }

        internal ModelStep<TState> Step { get; }

        internal Node?[] Children { get; }

        internal int Visits { get; set; }

        internal double ValueSum { get; set; }

        internal double Value => Visits == 0 ? 0.0 : ValueSum / Visits;
    }

    private readonly double _discount, _constant, _base;
    private readonly Func<TState, int, ModelStep<TState>> _model;
    private double _smallest = double.PositiveInfinity, _largest = double.NegativeInfinity;

    /// <summary>Initializes a search.</summary>
    /// <param name="model">Takes an action in a state of the model.</param>
    /// <param name="discount">The discount factor.</param>
    /// <param name="constant">c1 of the pUCT rule.</param>
    /// <param name="baseCount">c2 of the pUCT rule.</param>
    internal LatentTreeSearch(Func<TState, int, ModelStep<TState>> model, double discount, double constant, double baseCount)
    {
        _model = model;
        _discount = discount;
        _constant = constant;
        _base = baseCount;
    }

    /// <summary>Runs <paramref name="simulations"/> simulations from <paramref name="root"/>.</summary>
    internal TreeSearchResult Run(ModelStep<TState> root, int simulations)
    {
        _smallest = double.PositiveInfinity;
        _largest = double.NegativeInfinity;
        var top = new Node(root);
        for (int i = 0; i < simulations; i++) Simulate(top);
        return new TreeSearchResult(top.Children.Select(child => child?.Visits ?? 0).ToArray(), simulations == 0 ? root.Value : top.Value);
    }

    private void Simulate(Node root)
    {
        var path = new List<Node> { root };
        while (true)
        {
            var parent = path[path.Count - 1];
            int action = Select(parent);
            if (parent.Children[action] is { } known)
            {
                path.Add(known);
                continue;
            }

            var leaf = new Node(_model(parent.Step.State, action));
            parent.Children[action] = leaf;
            path.Add(leaf);
            break;
        }

        double value = path[path.Count - 1].Step.Value;
        for (int i = path.Count - 1; i >= 0; i--)
        {
            var node = path[i];
            node.ValueSum += value;
            node.Visits++;
            value = node.Step.Reward + _discount * value;
            if (i == 0) break;
            double q = ActionValue(node);
            _smallest = Math.Min(_smallest, q);
            _largest = Math.Max(_largest, q);
        }
    }

    private double ActionValue(Node child) => child.Step.Reward + _discount * child.Value;

    private int Select(Node node)
    {
        double exploration = Math.Sqrt(node.Visits) * (_constant + Math.Log((node.Visits + _base + 1.0) / _base));
        int best = 0;
        double bestScore = double.NegativeInfinity;
        for (int action = 0; action < node.Children.Length; action++)
        {
            double prior = node.Step.Priors[action];
            double score = prior * exploration;
            if (node.Children[action] is { } child) score = score / (1.0 + child.Visits) + Scaled(ActionValue(child));
            if (score > bestScore || (score == bestScore && prior > node.Step.Priors[best])) (best, bestScore) = (action, score);
        }

        return best;
    }

    private double Scaled(double q) => _largest > _smallest ? (q - _smallest) / (_largest - _smallest) : q;
}
