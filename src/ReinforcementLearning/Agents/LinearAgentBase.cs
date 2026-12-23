using AiDotNet.Models.Options;
using AiDotNet.ReinforcementLearning.Parameters;

namespace AiDotNet.ReinforcementLearning.Agents;

/// <summary>Base of the agents whose action values are linear in the state's features: Q(s, a) = w_a . phi(s).</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public abstract partial class LinearAgentBase<T> : ClassicalAgentBase<T>, IActionValueProvider<T>
{
    private readonly bool _useBias;
    private Matrix<T> _weights;

    private protected LinearAgentBase(EpsilonGreedyLinearOptions<T> options)
        : base(options ?? throw new ArgumentNullException(nameof(options)), options.FeatureSize, options.ActionSize,
            (options.EpsilonStart, options.EpsilonEnd, options.EpsilonDecay))
    {
        Gamma = Fraction(options.DiscountFactor, nameof(options.DiscountFactor));
        DiscountFactor = NumOps.FromDouble(Gamma);
        _useBias = options.UseBias;
        _weights = new Matrix<T>(Actions, FeatureWidth);
    }

    /// <summary>The discount factor.</summary>
    private protected double Gamma { get; }

    /// <summary>The number of features, with the constant one if there is one.</summary>
    private protected int FeatureWidth => FeatureCount + (_useBias ? 1 : 0);

    /// <summary>The weights: row a holds w_a.</summary>
    internal Matrix<T> Weights
    {
        get => _weights;
        private protected set => _weights = value;
    }

    /// <inheritdoc/>
    protected override void RegisterComponents()
        => RegisterParameterComponent("LinearAgentBase.weights", new MatrixParameterSource<T>(() => _weights));

    /// <summary>A copy of the state as features, followed by a one if the agent has a bias.</summary>
    private protected Vector<T> Features(Vector<T> state)
        => _useBias ? RLTensorOps.Concat(state, RLTensorOps.OneHot<T>(1, 0)) : state.Clone();

    /// <summary>The value of every action.</summary>
    private protected virtual Vector<T> ActionValues(Vector<T> features) => RLTensorOps.LinearQValues(_weights, features);

    Vector<T> IActionValueProvider<T>.GetActionValues(Vector<T> state)
    {
        CheckState(state);
        return ActionValues(Features(state));
    }

    private protected override int ChooseAction(Vector<T> state, bool training) => Best(ReadValues(Features(state)), training);

    private double[] ReadValues(Vector<T> features)
    {
        var values = new double[Actions];
        StateTable<T>.CopyToDouble(ActionValues(features), values);
        return values;
    }

    /// <summary>The highest action value.</summary>
    private protected double MaxValue(Vector<T> features) => ReadValues(features).Max();

    /// <summary>The value the epsilon-greedy policy expects.</summary>
    private protected double ExpectedValue(Vector<T> features)
    {
        var values = ReadValues(features);
        return Epsilon * values.Average() + (1.0 - Epsilon) * values.Max();
    }

    /// <summary>The semi-gradient step w_a += alpha (target - Q(s, a)) phi(s) (Sutton &amp; Barto 2018, Section 9.4).</summary>
    private protected void MoveTowards(Vector<T> features, int action, double target, double stepSize)
    {
        double error = target - NumOps.ToDouble(RLTensorOps.LinearQValue(_weights, action, features));
        RLTensorOps.AddScaledToRow(_weights, action, features, NumOps.FromDouble(stepSize * error));
        RecordUpdate(error);
    }

    /// <inheritdoc/>
    public override Dictionary<string, T> GetMetrics()
    {
        var metrics = base.GetMetrics();
        metrics["weight_norm"] = RLTensorOps.FrobeniusNorm(_weights);
        return metrics;
    }
}
