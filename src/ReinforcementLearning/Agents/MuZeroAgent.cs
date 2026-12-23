using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;
using AiDotNet.Regularization;
using AiDotNet.ReinforcementLearning.ReplayBuffers;

namespace AiDotNet.ReinforcementLearning.Agents.MuZero;

/// <summary>
/// MuZero: plans with a tree search inside a model of the environment that it learns itself.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Three functions are trained together: the representation function turns an observation into a model state, the dynamics
/// function turns a model state and an action into the next one and its reward, and the prediction function gives the policy
/// and the value of a model state. An action is chosen by a Monte Carlo tree search over the model. Training unrolls the
/// model along stored experience and fits the reward to the observed one, the policy to the search's visit counts and the
/// value to an n-step return that ends with the value a later search found.
/// </para>
/// <para>
/// This agent is for one player with discrete actions. The paper's sign changes for two-player games and its Reanalyze
/// variant are not part of it.
/// </para>
/// <para><b>For Beginners:</b> A chess player imagines moves and answers before touching a piece. MuZero does the same
/// without being told the rules: it learns from experience what its moves lead to, and imagines with that.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var options = new MuZeroOptions&lt;double&gt; { StateSize = 4, ActionSize = 2, SupportSize = 10, BatchSize = 128 };
/// var agent = new MuZeroAgent&lt;double&gt;(options);
/// Vector&lt;double&gt; action = agent.SelectAction(new Vector&lt;double&gt;(4));
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.ReinforcementLearningAgent)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model",
    "https://arxiv.org/abs/1911.08265",
    Year = 2020,
    Authors = "Schrittwieser, J., Antonoglou, I., Hubert, T., Simonyan, K., Sifre, L., Schmitt, S., et al.")]
public partial class MuZeroAgent<T> : OffPolicyAgentBase<T>
{
    private const string ModelId = "muzero/model";
    private const int Representation = 0, Dynamics = 1, Prediction = 2;

    private readonly MuZeroOptions<T> _options;

    [ParameterAlias(ModelId)]
    private readonly NetworkGroup<T> _model;

    // The observation, visit distribution and value of the last search in training; they go with the transition stored for it.
    private Vector<T>? _searchedState;
    private double[]? _searchResult;

    /// <summary>Initializes an agent with the default options.</summary>
    public MuZeroAgent() : this(new MuZeroOptions<T>())
    {
    }

    /// <summary>Initializes an agent.</summary>
    /// <param name="options">The network sizes, search and training settings.</param>
    public MuZeroAgent(MuZeroOptions<T> options) : base(options, Checked(options).LearningRate, new MeanSquaredErrorLoss<T>())
    {
        _options = options;
        int latent = options.LatentStateSize, actions = options.ActionSize;
        var linear = new IdentityActivation<T>();
        _model = CreateGroup(
            [
                (options.StateSize, MlpLayers(options.RepresentationLayers, latent, linear)),
                (latent + actions, MlpLayers(options.DynamicsLayers, latent + HeadWidth, linear)),
                (latent, MlpLayers(options.PredictionLayers, actions + HeadWidth, linear)),
            ],
            options.OptimizerFactory?.Invoke() ?? CreateDefaultOptimizer());
        Networks.Add(_model);
        SaveOptimizerOf(_model);
    }

    /// <summary>The three functions.</summary>
    internal NetworkGroup<T> Model => _model;

    // Outputs of a value or reward head.
    private int HeadWidth => _options.SupportSize == 0 ? 1 : 2 * _options.SupportSize + 1;

    /// <inheritdoc/>
    protected override void RegisterComponents() => RegisterParameterComponent(ModelId, _model);

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateDefaultOptimizer()
    {
        double rate = NumOps.ToDouble(LearningRate);
        return new MomentumOptimizer<T, Tensor<T>, Tensor<T>>(null, new MomentumOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = rate,
            MaxLearningRate = Math.Max(rate, 0.1),
            InitialMomentum = _options.Momentum,
            UseAdaptiveLearningRate = false,
            UseAdaptiveMomentum = false,
            EnableGradientClipping = false,
            LearningRateScheduler = _options.LearningRateDecay == 1.0
                ? null
                : new ExponentialLRScheduler(rate, Math.Pow(_options.LearningRateDecay, 1.0 / _options.LearningRateDecaySteps)),
            SchedulerStepMode = SchedulerStepMode.StepPerBatch,
            Regularization = new L2Regularization<T, Tensor<T>, Tensor<T>>(
                new RegularizationOptions { Type = RegularizationType.L2, Strength = _options.WeightDecay }),
        });
    }

    // ===== Acting =====

    /// <summary>The temperature the next training action is drawn with.</summary>
    internal double Temperature
        => _options.VisitTemperature
            * Math.Pow(_options.VisitTemperatureDecay, _options.VisitTemperatureDecaySteps.Count(step => CompletedUpdates >= step));

    /// <summary>
    /// Searches from <paramref name="state"/> and returns the chosen action as a one-hot vector: drawn by visit counts in
    /// training, the most visited one otherwise.
    /// </summary>
    public override Vector<T> SelectAction(Vector<T> state, bool training = true)
    {
        if (state is null) throw new ArgumentNullException(nameof(state));
        int actions = _options.ActionSize;
        if (DrawsWarmupAction(training)) return RLTensorOps.OneHot<T>(actions, Random.Next(actions));

        var result = Search(state, training);
        if (!training) return RLTensorOps.OneHot<T>(actions, Draw(VisitDistribution(result.Visits, 0.0), 0.0));

        _searchedState = state.Clone();
        _searchResult = VisitDistribution(result.Visits, 1.0).Append(result.Value).ToArray();
        return RLTensorOps.OneHot<T>(actions, Draw(VisitDistribution(result.Visits, Temperature), Random.NextDouble()));
    }

    /// <summary>The search from <paramref name="state"/>, with noise in the root's policy when <paramref name="explore"/> is set.</summary>
    internal TreeSearchResult Search(Vector<T> state, bool explore)
    {
        double discount = NumOps.ToDouble(DiscountFactor);
        var hidden = Hidden(Tensor<T>.FromVector(state, [1, state.Length]));
        var (priors, value) = Judge(hidden);
        if (explore && _options.RootExplorationFraction > 0.0) priors = WithRootNoise(priors);
        var search = new LatentTreeSearch<Tensor<T>>(Imagine, discount, _options.PUCTConstant, _options.PUCTBase);
        return search.Run(new ModelStep<Tensor<T>>(hidden, 0.0, priors, value), _options.NumSimulations);
    }

    // One step of the learned model.
    private ModelStep<Tensor<T>> Imagine(Tensor<T> hidden, int action)
    {
        int latent = _options.LatentStateSize;
        var taken = Tensor<T>.FromVector(RLTensorOps.OneHot<T>(_options.ActionSize, action), [1, _options.ActionSize]);
        var output = _model.Evaluate(Dynamics, Engine.TensorConcatenate([hidden, taken], 1));
        var next = ScaleHidden(Engine.TensorSlice(output, [0, 0], [1, latent]));
        double reward = Expected(Engine.TensorSlice(output, [0, latent], [1, HeadWidth]))[0];
        var (priors, value) = Judge(next);
        return new ModelStep<Tensor<T>>(next, reward, priors, value);
    }

    private Tensor<T> Hidden(Tensor<T> states) => ScaleHidden(_model.Evaluate(Representation, states));

    private (double[] Priors, double Value) Judge(Tensor<T> hidden)
    {
        var output = _model.Evaluate(Prediction, hidden);
        var logits = Engine.TensorSlice(output, [0, 0], [1, _options.ActionSize]);
        return (Probabilities(logits.Cast<double>().ToVector().ToArray()),
            Expected(Engine.TensorSlice(output, [0, _options.ActionSize], [1, HeadWidth]))[0]);
    }

    /// <summary>Scales every row to [0, 1], the range of the actions beside it (Appendix G).</summary>
    private Tensor<T> ScaleHidden(Tensor<T> hidden)
    {
        var largest = Engine.ReduceMax(hidden, [1], true);
        var smallest = Engine.TensorNegate(Engine.ReduceMax(Engine.TensorNegate(hidden), [1], true));
        var range = Engine.TensorAddScalar(Engine.TensorSubtract(largest, smallest), NumOps.FromDouble(1e-5));
        return Engine.TensorBroadcastDivide(Engine.TensorBroadcastSubtract(hidden, smallest), range);
    }

    /// <summary>The softmax of <paramref name="logits"/>; a logit that is not finite gets nothing, and none finite a uniform policy.</summary>
    internal static double[] Probabilities(double[] logits)
    {
        static bool Finite(double z) => !double.IsNaN(z) && !double.IsInfinity(z);
        double max = logits.Where(Finite).DefaultIfEmpty(double.NegativeInfinity).Max();
        if (double.IsNegativeInfinity(max)) return logits.Select(_ => 1.0 / logits.Length).ToArray();
        var weights = logits.Select(z => Finite(z) ? Math.Exp(z - max) : 0.0).ToArray();
        double total = weights.Sum();
        return weights.Select(weight => weight / total).ToArray();
    }

    /// <summary>Mixes Dirichlet noise into the root's policy: (1 - f) p + f eta.</summary>
    internal double[] WithRootNoise(double[] priors)
    {
        double fraction = _options.RootExplorationFraction;
        var noise = priors.Select(_ => Random.NextGamma(_options.RootDirichletAlpha)).ToArray();
        double total = noise.Sum();
        return total > 0.0 ? priors.Select((prior, a) => (1.0 - fraction) * prior + fraction * noise[a] / total).ToArray() : priors;
    }

    /// <summary>The visits to the power 1 / temperature as probabilities; temperature 0 puts everything on the most visited action.</summary>
    internal static double[] VisitDistribution(int[] visits, double temperature)
    {
        int most = visits.Max();
        if (most == 0) return visits.Select(_ => 1.0 / visits.Length).ToArray();
        if (temperature <= 0.0)
        {
            int best = Array.IndexOf(visits, most);
            return visits.Select((_, a) => a == best ? 1.0 : 0.0).ToArray();
        }

        // Divided by the largest count first, so that a small temperature cannot overflow.
        var weights = visits.Select(count => Math.Pow(count / (double)most, 1.0 / temperature)).ToArray();
        double total = weights.Sum();
        return weights.Select(weight => weight / total).ToArray();
    }

    private static int Draw(double[] distribution, double uniform)
    {
        double sum = 0.0;
        int last = 0;
        for (int a = 0; a < distribution.Length; a++)
        {
            if (distribution[a] <= 0.0) continue;
            sum += distribution[a];
            last = a;
            if (uniform < sum) break;
        }

        return last;
    }

    // ===== Storing =====

    /// <inheritdoc/>
    private protected override void AddToReplay(Experience<T, Vector<T>, Vector<T>> experience)
    {
        if (_searchedState is { } searched && _searchResult is { } result
            && searched.Length == experience.State.Length && RLTensorOps.SameValues(searched, experience.State))
            experience = experience with { Annotation = result };
        (_searchedState, _searchResult) = (null, null);
        base.AddToReplay(experience);
    }

    /// <summary>A labelled action is the policy target itself, whatever the search thought.</summary>
    protected override void StoreSupervisedExperience(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState, bool done)
    {
        (_searchedState, _searchResult) = (null, null);
        base.StoreSupervisedExperience(state, action, reward, nextState, done);
    }

    // ===== Learning =====

    /// <inheritdoc/>
    private protected override T Update(ReplaySample<T> sample)
    {
        var (data, priorities) = BuildTargets(sample);
        sample.Priorities = priorities;
        return _model.TrainOn(data.Cast<T>(), Objective);
    }

    // Columns of a training row: the observation; the policy and value targets of the first state; then for every unrolled
    // step the action and the policy, value and reward targets. The weight of its loss follows every target.
    private int RowWidth => _options.StateSize + TargetWidth + _options.UnrollSteps * StepWidth;

    private int TargetWidth => _options.ActionSize + 1 + HeadWidth + 1;

    private int StepWidth => _options.ActionSize + TargetWidth + HeadWidth + 1;

    /// <summary>
    /// The training rows of <paramref name="sample"/> and the priority |search value - value target| of every sequence.
    /// </summary>
    internal (Tensor<double> Data, List<double> Priorities) BuildTargets(ReplaySample<T> sample)
    {
        var slots = SlotsOf(sample);
        int unroll = _options.UnrollSteps, horizon = _options.TDSteps, actions = _options.ActionSize;
        int width = RowWidth, targets = TargetWidth, step = StepWidth, head = HeadWidth, count = sample.Count;
        double discount = NumOps.ToDouble(DiscountFactor);
        var sequences = slots.Select(slot => StoredSequence(slot, unroll + horizon + 1)).ToList();
        var rewards = sequences.Select(sequence => Doubles(Vector<T>.FromEnumerable(sequence.Select(entry => entry.Reward)))).ToList();
        var weights = sample.Weights is { } given ? Doubles(given) : Enumerable.Repeat(1.0, count).ToArray();
        var states = sample.States.Cast<double>().ToVector().ToArray();

        // States no search valued: those of experience the agent did not collect itself, and the one after a sequence that
        // stops without a terminal state. The network values them, all in one batch.
        var unvalued = new List<Vector<T>>();
        int ValueLater(Vector<T> state)
        {
            unvalued.Add(state);
            return unvalued.Count - 1;
        }

        int Position(Experience<T, Vector<T>, Vector<T>> entry) => entry.Annotation is null ? ValueLater(entry.State) : -1;
        var rootAt = sequences.Select(sequence => Position(sequence[0])).ToArray();
        var ends = new List<(int Row, int Step, double Factor, int At)>();
        var values = new double[count, unroll + 1];
        for (int row = 0; row < count; row++)
        {
            var sequence = sequences[row];
            for (int k = 0; k <= unroll && k < sequence.Count; k++)
            {
                double factor = 1.0;
                int next = k;
                for (; next < k + horizon && next < sequence.Count; next++, factor *= discount) values[row, k] += factor * rewards[row][next];
                if (next < sequence.Count)
                {
                    int at = Position(sequence[next]);
                    if (at >= 0) ends.Add((row, k, factor, at));
                    else values[row, k] += factor * SearchValue(sequence[next]);
                }
                else if (!sequence[sequence.Count - 1].Done)
                {
                    ends.Add((row, k, factor, ValueLater(sequence[sequence.Count - 1].NextState)));
                }
            }
        }

        double[] network = unvalued.Count == 0 ? [] : NetworkValues(unvalued);
        foreach (var (row, k, factor, at) in ends) values[row, k] += factor * network[at];

        var data = new double[count * width];
        for (int row = 0; row < count; row++)
        {
            var sequence = sequences[row];
            bool terminal = sequence[sequence.Count - 1].Done;
            int start = row * width;
            Array.Copy(states, row * _options.StateSize, data, start, _options.StateSize);
            for (int k = 0; k <= unroll; k++)
            {
                double weight = weights[row] / count * (k == 0 ? 1.0 : 1.0 / unroll);
                int at = start + _options.StateSize + (k == 0 ? 0 : targets + (k - 1) * step);
                if (k > 0)
                {
                    // Past the end of the episode the action is arbitrary, and the reward 0 (an absorbing state).
                    bool taken = k - 1 < sequence.Count;
                    data[at + (taken ? RLTensorOps.ArgMax(sequence[k - 1].Action) : Random.Next(actions))] = 1.0;
                    int rewardAt = at + actions + targets;
                    WriteScalar(data, rewardAt, taken ? rewards[row][k - 1] : 0.0);
                    data[rewardAt + head] = taken || terminal ? weight : 0.0;
                    at += actions;
                }

                bool known = k < sequence.Count;
                if (known)
                {
                    if (sequence[k].Annotation is { } search) Array.Copy(search, 0, data, at, actions);
                    else data[at + RLTensorOps.ArgMax(sequence[k].Action)] = 1.0;
                    data[at + actions] = weight;
                }

                WriteScalar(data, at + actions + 1, known ? values[row, k] : 0.0);
                data[at + actions + 1 + head] = known || terminal ? weight * _options.ValueLossWeight : 0.0;
            }
        }

        var priorities = Enumerable.Range(0, count)
            .Select(row => Math.Abs((rootAt[row] >= 0 ? network[rootAt[row]] : SearchValue(sequences[row][0])) - values[row, 0]))
            .ToList();
        return (new Tensor<double>([count, width], new Vector<double>(data)), priorities);
    }

    private static double SearchValue(Experience<T, Vector<T>, Vector<T>> entry)
        => entry.Annotation is { } search ? search[search.Length - 1] : throw new InvalidOperationException("The experience has no search value.");

    private static double[] Doubles(Vector<T> values) => values.AsTensor().Cast<double>().ToVector().ToArray();

    /// <summary>The value the network gives each of <paramref name="states"/>.</summary>
    private double[] NetworkValues(List<Vector<T>> states)
    {
        var output = _model.Evaluate(Prediction, Hidden(RLTensorOps.Batch(states, _options.StateSize)));
        return Expected(Engine.TensorSlice(output, [0, _options.ActionSize], [states.Count, HeadWidth]));
    }

    /// <summary>
    /// The loss of Equation 1: for the first state and each of the K unrolled ones, the policy's cross-entropy with the
    /// visit counts plus the value and reward losses, the unrolled ones times 1 / K. The gradient into every state the
    /// dynamics function starts from again is halved (Appendix G).
    /// </summary>
    private Tensor<T> Objective(Tensor<T> data)
    {
        int count = data.Shape[0], actions = _options.ActionSize, latent = _options.LatentStateSize, head = HeadWidth;
        Tensor<T> Columns(Tensor<T> rows, int from, int width) => Engine.TensorSlice(rows, [0, from], [count, width]);
        Tensor<T> Weighted(Tensor<T> perRow, int weightAt)
            => Engine.ReduceSum(Engine.TensorMultiply(perRow, Columns(data, weightAt, 1)), [0, 1], false);
        Tensor<T> CrossEntropy(Tensor<T> logits, Tensor<T> target)
            => Engine.TensorNegate(Engine.ReduceSum(Engine.TensorMultiply(target, Engine.TensorLogSoftmax(logits, 1)), [1], true));
        Tensor<T> ScalarLoss(Tensor<T> output, int at)
        {
            var target = Columns(data, at, head);
            if (head > 1) return Weighted(CrossEntropy(output, target), at + head);
            var error = Engine.TensorSubtract(output, target);
            return Weighted(Engine.TensorMultiply(error, error), at + head);
        }

        Tensor<T> Judged(Tensor<T> hidden, int at)
        {
            var output = _model.Run(Prediction, hidden);
            return Engine.TensorAdd(
                Weighted(CrossEntropy(Columns(output, 0, actions), Columns(data, at, actions)), at + actions),
                ScalarLoss(Columns(output, actions, head), at + actions + 1));
        }

        var hidden = ScaleHidden(_model.Run(Representation, Columns(data, 0, _options.StateSize)));
        int column = _options.StateSize;
        var total = Judged(hidden, column);
        column += TargetWidth;
        var half = NumOps.FromDouble(0.5);
        for (int k = 1; k <= _options.UnrollSteps; k++, column += StepWidth)
        {
            var output = _model.Run(Dynamics, Engine.TensorConcatenate([hidden, Columns(data, column, actions)], 1));
            hidden = ScaleHidden(Columns(output, 0, latent));
            total = Engine.TensorAdd(total, Engine.TensorAdd(
                Judged(hidden, column + actions),
                ScalarLoss(Columns(output, latent, head), column + actions + TargetWidth)));
            hidden = Engine.TensorAdd(
                Engine.TensorMultiplyScalar(hidden, half), Engine.TensorMultiplyScalar(Engine.StopGradient(hidden), half));
        }

        return total;
    }

    // ===== Values as categories (Appendix F) =====

    private const double Epsilon = 0.001;

    /// <summary>h(x) = sign(x) (sqrt(|x| + 1) - 1) + 0.001 x.</summary>
    internal static double Squash(double x) => Math.Sign(x) * (Math.Sqrt(Math.Abs(x) + 1.0) - 1.0) + Epsilon * x;

    /// <summary>The inverse of <see cref="Squash"/>.</summary>
    internal static double Unsquash(double y)
    {
        double root = (Math.Sqrt(1.0 + 4.0 * Epsilon * (Math.Abs(y) + 1.0 + Epsilon)) - 1.0) / (2.0 * Epsilon);
        return Math.Sign(y) * (root * root - 1.0);
    }

    /// <summary>Writes a target: the number itself, or its share in each of the two whole numbers beside its scaled value.</summary>
    private void WriteScalar(double[] data, int at, double value)
    {
        int size = _options.SupportSize;
        if (size == 0)
        {
            data[at] = value;
            return;
        }

        double scaled = Math.Max(-size, Math.Min(size, Squash(value)));
        int low = Math.Min((int)Math.Floor(scaled), size - 1);
        data[at + low + size] = 1.0 - (scaled - low);
        data[at + low + size + 1] = scaled - low;
    }

    /// <summary>The number every row of a value or reward head stands for.</summary>
    private double[] Expected(Tensor<T> outputs)
    {
        int size = _options.SupportSize;
        if (size == 0) return outputs.Cast<double>().ToVector().ToArray();
        int head = HeadWidth;
        var probabilities = Engine.TensorSoftmax(outputs, 1).Cast<double>().ToVector().ToArray();
        return Enumerable.Range(0, outputs.Shape[0])
            .Select(row => Unsquash(Enumerable.Range(0, head).Sum(i => probabilities[row * head + i] * (i - size))))
            .ToArray();
    }

    // ===== Settings =====

    /// <summary>MuZero has no target network.</summary>
    private protected override void ApplyTargetUpdateFrequency(int frequency)
        => RejectTrainingOption(true, nameof(Configuration.RLTrainingOptions<T>.TargetNetworkConfig));

    private static MuZeroOptions<T> Checked(MuZeroOptions<T> options)
    {
        if (options is null) throw new ArgumentNullException(nameof(options));
        Positive(options.LatentStateSize, nameof(options.LatentStateSize));
        Positive(options.NumSimulations, nameof(options.NumSimulations));
        Positive(options.UnrollSteps, nameof(options.UnrollSteps));
        Positive(options.TDSteps, nameof(options.TDSteps));
        Positive(options.LearningRateDecaySteps, nameof(options.LearningRateDecaySteps));
        void Require(bool valid, double value, string message)
        {
            if (!valid) throw new ArgumentOutOfRangeException(nameof(options), value, message);
        }

        static bool AtLeastZero(double value) => value >= 0.0 && !double.IsInfinity(value);
        Require(options.SupportSize >= 0, options.SupportSize, "SupportSize cannot be negative.");
        Require(AtLeastZero(options.VisitTemperature), options.VisitTemperature, "VisitTemperature must be a finite number of at least 0.");
        Require(options.VisitTemperatureDecay is > 0.0 and <= 1.0, options.VisitTemperatureDecay, "VisitTemperatureDecay must be above 0 and at most 1.");
        Require(options.LearningRateDecay is > 0.0 and <= 1.0, options.LearningRateDecay, "LearningRateDecay must be above 0 and at most 1.");
        Require(options.Momentum is >= 0.0 and < 1.0, options.Momentum, "Momentum must be at least 0 and below 1.");
        Require(AtLeastZero(options.WeightDecay), options.WeightDecay, "WeightDecay must be a finite number of at least 0.");
        Require(AtLeastZero(options.ValueLossWeight), options.ValueLossWeight, "ValueLossWeight must be a finite number of at least 0.");
        Require(AtLeastZero(options.PUCTConstant), options.PUCTConstant, "PUCTConstant must be a finite number of at least 0.");
        Require(options.PUCTBase > 0.0, options.PUCTBase, "PUCTBase must be positive.");
        Require(options.RootDirichletAlpha > 0.0, options.RootDirichletAlpha, "RootDirichletAlpha must be positive.");
        Require(options.RootExplorationFraction is >= 0.0 and <= 1.0, options.RootExplorationFraction, "RootExplorationFraction must be from 0 to 1.");
        double tau = MathHelper.GetNumericOperations<T>().ToDouble(options.TargetUpdateTau);
        Require(tau == 1.0, tau, "MuZero has no target network, so TargetUpdateTau must stay 1.");
        return options;
    }
}
