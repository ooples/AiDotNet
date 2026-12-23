using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.ReinforcementLearning.Parameters;
using AiDotNet.ReinforcementLearning.Training;

namespace AiDotNet.ReinforcementLearning.Agents.AdvancedRL;

/// <summary>
/// LSTD (least-squares temporal difference) learning: the value of every state under a given policy.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> LSTD computes the value function weights directly using
/// matrix operations instead of iterative updates. While standard TD learning takes many
/// small steps toward the answer, LSTD solves for the answer in one computation (like
/// solving a system of equations). This is much more sample-efficient but uses more memory
/// and compute per update. Best for problems with linear function approximation and
/// moderate state spaces.</para>
/// <para>
/// LSTD evaluates a policy and does not improve it: set the policy in
/// <see cref="LSTDOptions{T}.Policy"/>. <see cref="LSTDAgent{T}.Predict"/> returns the value of a state. To find a better
/// policy use <see cref="LSPIAgent{T}"/>.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create an LSTD agent that solves value function weights directly
/// var options = new LSTDOptions&lt;double&gt; { FeatureSize = 4, ActionSize = 2 };
/// var agent = new LSTDAgent&lt;double&gt;(options);
///
/// // Store steps taken by the policy, solve, then predict the value of a state
/// var state = new Vector&lt;double&gt;(new double[] { 0.5, -0.3, 1.0, 0.2 });
/// var action = agent.SelectAction(state);
/// agent.StoreExperience(state, action, 1.0, state, done: true);
/// agent.Train();
/// var value = agent.Predict(state);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.ReinforcementLearningAgent)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Least-Squares Temporal Difference Learning",
    "https://doi.org/10.1023/A:1007382027895",
    Year = 1996,
    Authors = "Bradtke, S. J. & Barto, A. G.")]
public partial class LSTDAgent<T> : ClassicalAgentBase<T>
{
    private readonly LSTDOptions<T> _options;
    private readonly double _gamma;
    private readonly int _width;

    // The sums over all steps: A = sum phi(s) (phi(s) - gamma phi(s'))^T, row by row, and b = sum phi(s) r.
    private double[] _a, _b;
    private Vector<T> _weights;
    private bool _isSolved = true;

    /// <summary>Creates an agent with default options.</summary>
    public LSTDAgent() : this(new LSTDOptions<T>())
    {
    }

    /// <summary>Creates an agent with the given options.</summary>
    /// <param name="options">The settings.</param>
    public LSTDAgent(LSTDOptions<T> options)
        : base(options ?? throw new ArgumentNullException(nameof(options)), options.FeatureSize, options.ActionSize)
    {
        _options = options;
        _gamma = Fraction(options.DiscountFactor, nameof(options.DiscountFactor));
        DiscountFactor = NumOps.FromDouble(_gamma);
        if (!(options.RegularizationParam >= 0.0))
            throw new ArgumentOutOfRangeException(nameof(options), options.RegularizationParam, "RegularizationParam cannot be negative.");
        _width = options.FeatureSize + (options.UseBias ? 1 : 0);
        _a = new double[_width * _width];
        _b = new double[_width];
        _weights = new Vector<T>(_width);
    }

    /// <summary>The weights w of V(s) = w . phi(s).</summary>
    internal Vector<T> Weights => _weights;

    /// <inheritdoc/>
    protected override void RegisterComponents()
        => RegisterParameterComponent("LSTDAgent.weights", new VectorParameterSource<T>(() => _weights));

    /// <inheritdoc/>
    internal override bool NeedsItsOwnExploration => true;

    internal override LearningSchedule Learning => LearningSchedule.EveryEpisode;

    /// <summary>An action of the policy that is evaluated.</summary>
    public override Vector<T> SelectAction(Vector<T> state, bool training = true)
    {
        if (_options.Policy is not { } policy) return base.SelectAction(state, training);
        CheckState(state);
        return policy.SelectAction(state, training);
    }

    // Without a policy in the options, every action is equally likely.
    private protected override int ChooseAction(Vector<T> state, bool training) => Random.Next(Actions);

    /// <summary>Predicts the value of a state under the policy.</summary>
    public override Vector<T> Predict(Vector<T> input)
    {
        CheckState(input);
        var features = Features(input);
        var weights = new double[_width];
        StateTable<T>.CopyToDouble(_weights, weights);
        double value = 0.0;
        for (int i = 0; i < weights.Length; i++) value += weights[i] * features[i];
        return Vector<T>.CreateDefault(1, NumOps.FromDouble(value));
    }

    /// <inheritdoc/>
    public override int[] GetOutputShape() => [1];

    // The values do not depend on which action was taken, so any policy's action vector will do.
    private protected override int ActionIndex(Vector<T> action) => action is null ? throw new ArgumentNullException(nameof(action)) : 0;

    private double[] Features(Vector<T> state)
    {
        var features = new double[_width];
        StateTable<T>.CopyToDouble(state, features.AsSpan(0, state.Length));
        if (_options.UseBias) features[_width - 1] = 1.0;
        return features;
    }

    private protected override void Learn(
        Vector<T> state, int action, double reward, Vector<T> nextState, bool terminated, bool truncated)
    {
        double[] features = Features(state), difference = Features(state);
        if (!terminated)
        {
            var next = Features(nextState);
            for (int i = 0; i < difference.Length; i++) difference[i] -= _gamma * next[i];
        }

        for (int i = 0; i < features.Length; i++)
        {
            _b[i] += features[i] * reward;
            for (int j = 0; j < difference.Length; j++) _a[i * _width + j] += features[i] * difference[j];
        }

        _isSolved = false;
    }

    // w = (A + lambda I)^-1 b (Bradtke & Barto 1996, Section 5).
    private protected override void Plan()
    {
        if (_isSolved) return;
        var system = new Matrix<double>(_width, _width);
        var cells = system.AsWritableSpan();
        _a.CopyTo(cells);
        for (int i = 0; i < _width; i++) cells[i * (_width + 1)] += _options.RegularizationParam;
        var solution = AiDotNet.Helpers.LinalgDispatch<double>.Solve(
            Tensor<double>.FromMatrix(system), new Tensor<double>([_width, 1], new Vector<double>(_b)));
        var before = _weights;
        _weights = solution.Cast<T>().ToVector();
        var change = new double[_width];
        StateTable<T>.CopyToDouble(AiDotNetEngine.Current.Subtract(_weights, before), change);
        RecordUpdate(Math.Sqrt(change.Sum(step => step * step)));
        _isSolved = true;
    }
}
