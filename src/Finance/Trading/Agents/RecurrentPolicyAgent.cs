using System;
using System.Collections.Generic;
using AiDotNet.Enums;
using AiDotNet.Finance.Trading.Evaluation;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;

namespace AiDotNet.Finance.Trading.Agents;

/// <summary>
/// A RECURRENT continuous policy for the portfolio-manager harness: an LSTM carries hidden state across the
/// episode, so the policy conditions each action on the whole history it has seen — not just the fixed
/// observation window an MLP policy is limited to. This is the recurrent-policy path for the greenfield
/// trading-agent research: partial observability (regime, position history) is exactly where a recurrent policy
/// should beat a memoryless one, and the experiment runner ranks that on the untouched holdout.
/// <para>
/// Trained on-policy with REINFORCE + a return baseline, back-propagating through time over each episode's
/// rollout (the natural fit for recurrence — on-policy methods learn from full sequences, no sequence-replay
/// surgery). Exploration uses a fixed Gaussian σ, so the policy-gradient objective reduces to
/// <c>Σ advantageₜ · ½‖actionₜ − μₜ‖² / σ²</c> — a numerically robust loss (no exp/log of parameters). Reuses
/// the tape-trainable LSTM cell + Adam path proven by the DeepAR model. Implements the narrow
/// <see cref="IPortfolioAgent{T}"/> so it drops straight into <see cref="PortfolioExperimentRunner"/>.
/// </para>
/// </summary>
/// <typeparam name="T">Element type (float/double).</typeparam>
public sealed partial class RecurrentPolicyAgent<T> : IPortfolioAgent<T>, IDisposable
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private static IEngine Engine => AiDotNetEngine.Current;

    private readonly int _stateDim;
    private readonly int _actionDim;
    private readonly int _hidden;
    private readonly double _sigma;
    private readonly T _gamma;
    private readonly Random _rng;

    private readonly DeepARLstmCellTape<T> _cell;   // recurrent core (tape-trainable)
    [AiDotNet.Attributes.TrainableParameter]
    private readonly Tensor<T> _meanW;              // [actionDim, hidden]
    [AiDotNet.Attributes.TrainableParameter]
    private readonly Tensor<T> _meanB;              // [actionDim, 1]
    private readonly IReadOnlyList<Tensor<T>> _trainable;
    private readonly AdamOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;

    // One episode's update on the shared fused session: the compiled plan when it applies, the eager tape otherwise.
    private readonly Training.TapeTrainingStepper<T> _stepper;

    /// <summary>Episode updates run on the fused compiled plan.</summary>
    internal int FusedTrainingStepCount => _stepper.FusedStepCount;

    /// <summary>Episode updates run on the eager tape.</summary>
    internal int EagerTrainingStepCount => _stepper.EagerStepCount;

    // Per-episode recurrent state (eager act path).
    [AiDotNet.Attributes.Scratch]
    [AiDotNet.Attributes.KeepsActivation("Persistent LSTM hidden state across sequential time steps")]
    private Tensor<T> _h;
    [AiDotNet.Attributes.Scratch]
    [AiDotNet.Attributes.KeepsActivation("Persistent LSTM cell state across sequential time steps")]
    private Tensor<T> _c;

    // Current-episode rollout.
    private readonly List<Tensor<T>> _states = new();
    private readonly List<Tensor<T>> _actions = new();
    private readonly List<T> _rewards = new();
    private bool _episodeDone;
    private bool _disposed;

    public RecurrentPolicyAgent(
        int stateDim, int actionDim, int hidden = 32, double explorationSigma = 0.2,
        double learningRate = 1e-3, double gamma = 0.99, int seed = 0)
    {
        if (stateDim <= 0) throw new ArgumentOutOfRangeException(nameof(stateDim));
        if (actionDim <= 0) throw new ArgumentOutOfRangeException(nameof(actionDim));
        if (hidden <= 0) throw new ArgumentOutOfRangeException(nameof(hidden));

        _stateDim = stateDim;
        _actionDim = actionDim;
        _hidden = hidden;
        _sigma = explorationSigma > 1e-6 ? explorationSigma : 1e-6;
        _gamma = NumOps.FromDouble(gamma);
        _rng = RandomHelper.CreateSeededRandom(seed);

        // Arm the per-layer initialization seed scope before any layer is built: this agent is not a NeuralNetworkBase,
        // so its layers otherwise drew their seeds from whatever sequence the last model constructed on this thread left
        // armed, and equal seeds gave run-order-dependent weights.
        AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.ResetForModelConstruction(seed);
        _cell = new DeepARLstmCellTape<T>(stateDim, hidden, seed);
        double stddev = Math.Sqrt(2.0 / hidden);
        _meanW = CreateRandom(new[] { actionDim, hidden }, stddev, seed + 7);
        _meanB = new Tensor<T>(new[] { actionDim, 1 });

        var trainable = new List<Tensor<T>>();
        trainable.AddRange(Training.TapeTrainingStep<T>.CollectParameters(new NeuralNetworks.Layers.LayerBase<T>[] { _cell }, -1));
        trainable.Add(_meanW);
        trainable.Add(_meanB);
        _trainable = trainable;

        _optimizer = new AdamOptimizer<T, Tensor<T>, Tensor<T>>(
            null, new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>> { InitialLearningRate = learningRate });
        _stepper = new Training.TapeTrainingStepper<T>(this);

        ResetHidden();
    }

    /// <summary>
    /// Weights uniform on <c>(-stddev, stddev)</c> from a generator seeded with <paramref name="seed"/>. Each draw is
    /// <c>(2u - 1) · stddev</c> formed in double and rounded to <typeparamref name="T"/> once; rounding u to
    /// <typeparamref name="T"/> before scaling would add a second rounding to every weight.
    /// </summary>
    internal static Tensor<T> CreateRandom(int[] shape, double stddev, int seed)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        int total = 1;
        for (int d = 0; d < shape.Length; d++) total *= shape[d];
        var raw = new double[total];
        for (int i = 0; i < total; i++)
            raw[i] = (rng.NextDouble() * 2 - 1) * stddev;
        return new Tensor<T>(shape, new Vector<T>(Array.ConvertAll(raw, NumOps.FromDouble)));
    }

    [System.Diagnostics.CodeAnalysis.MemberNotNull(nameof(_h), nameof(_c))]
    private void ResetHidden()
    {
        _h = new Tensor<T>(new[] { _hidden, 1 });
        _c = new Tensor<T>(new[] { _hidden, 1 });
    }

    /// <summary>Eager mean action for one observation, advancing the recurrent state. tanh-bounded to [-1, 1].</summary>
    private Tensor<T> Forward(Tensor<T> xt)
    {
        var (h, c) = _cell.Step(xt, _h, _c);
        _h = h;
        _c = c;

        var proj = Engine.TensorAdd(Engine.TensorMatMul(_meanW, h), _meanB); // [A,1]
        return Engine.Tanh(proj);
    }

    /// <inheritdoc />
    public Vector<T> SelectAction(Vector<T> state, bool explore)
    {
        var xt = Engine.Reshape(PolicyGradientRollout<T>.Column(state, _stateDim), new[] { _stateDim, 1 });
        var mean = Forward(xt); // advances the recurrent state (must happen on every act, incl. inference) -> [A,1]

        // The exploration noise sigma * z, one Gaussian draw per action in master's order (only when exploring), each
        // formed in double and rounded to T once; the action is then clip(mean + noise, -1, 1) on the whole tensor.
        Tensor<T>? noise = null;
        if (explore)
        {
            var raw = new double[_actionDim];
            for (int a = 0; a < _actionDim; a++) raw[a] = _sigma * _rng.NextGaussian();
            noise = new Tensor<T>(new[] { _actionDim, 1 }, new Vector<T>(Array.ConvertAll(raw, NumOps.FromDouble)));
        }

        // The hidden state advances above (a recurrent policy must), but the rollout is NOT recorded here — so a
        // greedy backtest that never calls StoreExperience cannot grow or contaminate the training buffers.
        return PolicyGradientRollout<T>.Act(mean, noise);
    }

    /// <inheritdoc />
    public void StoreExperience(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState, bool done)
    {
        // Record the rollout HERE (owning a copy of the supplied state/action) — the transition the trainer
        // actually stored — so only true training steps feed the BPTT replay.
        _states.Add(PolicyGradientRollout<T>.Column(state, _stateDim));
        _actions.Add(PolicyGradientRollout<T>.Column(action, _actionDim));
        _rewards.Add(reward);
        _episodeDone = done;

        // The next action belongs to a new episode, so it must start from the zero state the BPTT replay assumes
        // (ReplayMeans runs every episode from zero). Carrying the finished episode's (h, c) into the next one made
        // the acting policy differ from the policy being trained (#3004).
        if (done)
        {
            ResetHidden();
        }
    }

    /// <inheritdoc />
    public T Train()
    {
        // On-policy: only update at the end of a complete episode rollout.
        if (!_episodeDone || _states.Count == 0 || _states.Count != _rewards.Count)
        {
            return NumOps.Zero;
        }

        // BPTT: replay the rollout through the LSTM from a zero state; minimize Σ adv·½‖a−μ‖²/σ².
        var weights = PolicyGradientRollout<T>.LossWeights(_rewards, _gamma, _sigma);
        T reported = _stepper.Step(new Training.FusedTrainingStepRequest<T>
        {
            Layers = Array.Empty<ITrainableLayer<T>>(),
            Input = PolicyGradientRollout<T>.States(_states),
            Target = PolicyGradientRollout<T>.Target(_actions, weights),
            Forward = ReplayMeans,
            ComputeLoss = (means, target) => PolicyGradientRollout<T>.Loss(means, target, _actionDim),
            Optimizer = _optimizer,
            ExtraParameters = _trainable,
        });

        _states.Clear();
        _actions.Clear();
        _rewards.Clear();
        _episodeDone = false;
        return reported;
    }

    /// <summary>
    /// The policy means [actionDim, n] over a rollout's states [stateDim, n], replayed through the LSTM from a zero
    /// state. Each step's state is a column of the input, so a compiled plan replays each episode's own states.
    /// </summary>
    private Tensor<T> ReplayMeans(Tensor<T> states)
    {
        int n = states.Shape[1];
        var sequence = Engine.Reshape(Engine.TensorTranspose(states), new[] { 1, n, _stateDim });
        var hidden = Engine.TensorTranspose(Engine.Reshape(_cell.Sequence(sequence), new[] { n, _hidden }));
        return Engine.Tanh(Engine.TensorAdd(Engine.TensorMatMul(_meanW, hidden), _meanB));
    }

    /// <inheritdoc />
    public void ResetEpisode()
    {
        ResetHidden();
        _states.Clear();
        _actions.Clear();
        _rewards.Clear();
        _episodeDone = false;
    }

    /// <summary>
    /// Releases the LSTM cell this agent owns (its pool-rented weights and registered engine state).
    /// </summary>
    /// <remarks>
    /// Mirrors the RL agent bases: owned layers are released through the once-only guard, so a repeated
    /// call -- or the cell being released by another path -- is harmless. The head weights
    /// <c>_meanW</c>/<c>_meanB</c> are ordinary tensors with nothing to release.
    /// </remarks>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        DisposeOnceGuard.DisposeAll(new object?[] { _cell }, nameof(RecurrentPolicyAgent<T>));
    }
}
