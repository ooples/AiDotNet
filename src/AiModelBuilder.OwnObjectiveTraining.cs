using AiDotNet.Diffusion;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet;

/// <content>
/// Training a model on its own objective, such as a diffusion model's noise prediction: the builder's optimizer, schedule and
/// batches reach the model's <c>Train</c>, in memory and from a stream.
/// </content>
public partial class AiModelBuilder<T, TInput, TOutput>
{
    /// <summary>Gives a diffusion model the configured optimizer, with its regularization, to step itself with.</summary>
    /// <exception cref="NotSupportedException">The optimizer cannot step on gradients, or there is none to regularize with.</exception>
    private void ApplyDiffusionOptimizer()
    {
        if (_model is not DiffusionModelBase<T> diffusion) return;
        if (_optimizer is null)
        {
            if (_regularization is not null)
                throw new NotSupportedException(
                    $"{nameof(ConfigureRegularization)} is applied by the optimizer that steps {diffusion.GetType().Name}. Pass one to {nameof(ConfigureOptimizer)}.");
            return;
        }

        if (_optimizer is not IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> optimizer)
            throw new NotSupportedException(
                $"{diffusion.GetType().Name} is trained on its gradients, which {_optimizer.GetType().Name} does not use. Pass a "
                + $"gradient-based optimizer over tensors to {nameof(ConfigureOptimizer)}.");
        if (_regularization is not null)
        {
            if (_optimizer is not Optimizers.GradientBasedOptimizerBase<T, TInput, TOutput> regularized)
                throw new NotSupportedException($"{_optimizer.GetType().Name} has no place for {nameof(ConfigureRegularization)}'s penalty.");
            regularized.SetRegularization(_regularization);
        }
        diffusion.UseTrainingOptimizer(optimizer);
    }

    /// <summary>Refuses to train a diffusion model in memory on one of several ranks, which would each end with other weights.</summary>
    private void RejectDiffusionRanks()
    {
        int ranks = (_distributedBackend ?? _distributedConfiguration?.CommunicationBackend)?.WorldSize ?? 1;
        if (_model is DiffusionModelBase<T> diffusion && ranks > 1)
            throw new NotSupportedException(
                $"Training {diffusion.GetType().Name} does not support several ranks: the ranks' gradients are not exchanged.");
    }

    /// <summary>Refuses the streaming settings that a diffusion model's training step cannot honour.</summary>
    private void RejectDiffusionStreamingConfiguration(int gradientAccumulationSteps, int worldSize)
    {
        if (_model is not DiffusionModelBase<T> diffusion) return;
        var refused = new List<string>();
        if (gradientAccumulationSteps > 1)
            refused.Add("GradientAccumulationSteps: every batch is one update; use a larger batch size");
        if (worldSize > 1)
            refused.Add("several ranks: the ranks' gradients are not exchanged");
        if (refused.Count > 0)
            throw new NotSupportedException($"Training {diffusion.GetType().Name} from a stream does not support {string.Join("; ", refused)}.");
    }

    /// <summary>
    /// One update of a diffusion model on a streamed batch, or one per sample when the samples' shapes differ.
    /// </summary>
    /// <returns>The mean loss and the number of updates.</returns>
    private (T Loss, int Updates) TrainDiffusionBatch(DiffusionModelBase<T> diffusion, Tensor<T>[] inputs, Tensor<T>[] outputs)
    {
        if (TryStackTensorBatch(inputs, out var input) && input is not null)
        {
            // Without a condition the sample is its own target, as in memory: the labels of such a loader mean nothing here.
            bool conditional = TryStackTensorBatch(outputs, out var output) && output is not null && diffusion.TrainsOnConditions(input, output);
            diffusion.Train(input, conditional && output is not null ? output : input);
            return (diffusion.GetLastLoss(), 1);
        }

        var numOps = MathHelper.GetNumericOperations<T>();
        T sum = numOps.Zero;
        for (int i = 0; i < inputs.Length; i++)
        {
            var one = TrainDiffusionBatch(diffusion, new[] { inputs[i] }, new[] { outputs[i] });
            sum = numOps.Add(sum, one.Loss);
        }
        return (numOps.Divide(sum, numOps.FromDouble(inputs.Length)), inputs.Length);
    }

    /// <summary>
    /// A model's loss on held-out data: for a diffusion model the loss it trains on, with noise and timesteps drawn from
    /// <paramref name="draw"/>, so that every evaluation asks for the same predictions.
    /// </summary>
    private static T HeldOutLoss(IFullModel<T, TInput, TOutput> model, ILossFunction<T> lossFunction, TInput x, TOutput y, int draw) =>
        model is DiffusionModelBase<T> diffusion && x is Tensor<T> input && y is Tensor<T> output
            ? diffusion.EvaluateDenoisingLoss(input, diffusion.TrainsOnConditions(input, output) ? output : input, ValidationSeed + draw)
            : SampleLoss(model, lossFunction, x, y);

    private const int ValidationSeed = 42;

    /// <summary>
    /// Whether the optimizer's early stopping applies. A diffusion model's loss varies with the noise drawn for each step, so
    /// there it must be asked for.
    /// </summary>
    private bool UsesEarlyStopping => _model is not DiffusionModelBase<T> || _optimizer?.GetOptions().ChosenEarlyStopping == true;

    /// <summary>
    /// The samples at <paramref name="indices"/> as one batch: tensors whose first axis holds one row each, joined along it.
    /// False when they are not such tensors of one shape, which train one at a time.
    /// </summary>
    private static bool TryJoinRows<TSample>(IReadOnlyList<TSample> samples, IReadOnlyList<int> indices, out TSample batch)
    {
        batch = samples[indices[0]];
        if (indices.Count == 1) return true;
        var rows = new Tensor<T>[indices.Count];
        for (int i = 0; i < rows.Length; i++)
        {
            if (samples[indices[i]] is not Tensor<T> { Rank: >= 2 } row || row.Shape[0] != 1 || !row._shape.SequenceEqual((i == 0 ? row : rows[0])._shape))
                return false;
            rows[i] = row;
        }
        if (AiDotNetEngine.Current.TensorConcatenate(rows, 0) is not TSample joined) return false;
        batch = joined;
        return true;
    }

    /// <summary>Ends an epoch for the optimizer of a model that steps itself, so a per-epoch schedule advances.</summary>
    private void EndOwnObjectiveEpoch()
    {
        if (_model is DiffusionModelBase<T> && _optimizer is Optimizers.GradientBasedOptimizerBase<T, TInput, TOutput> gradientOptimizer)
            gradientOptimizer.OnEpochEnd();
    }

    /// <summary>The loss of a diffusion model's last update; zero for another model, which reports none.</summary>
    private double LastOwnObjectiveLoss() =>
        _model is DiffusionModelBase<T> diffusion ? MathHelper.GetNumericOperations<T>().ToDouble(diffusion.GetLastLoss()) : 0;

    /// <summary>
    /// What follows an in-memory epoch of a model training on its own objective, as from a stream: the training callbacks, the
    /// training monitor, the stopping criterion and the optimizer's early stopping, on the epoch's mean loss.
    /// </summary>
    private sealed class OwnObjectiveProgress : IDisposable
    {
        private readonly AiModelBuilder<T, TInput, TOutput> _owner;
        private readonly EpochProgressBridge _bridge;
        private readonly string? _monitorSession;
        private readonly int _epochs;
        private readonly List<double> _losses = new();
        private bool _ended;

        public OwnObjectiveProgress(AiModelBuilder<T, TInput, TOutput> owner, int epochs, CancellationToken cancellationToken)
        {
            _owner = owner;
            _epochs = epochs;
            owner._stoppingLossHistory.Clear();
            if (owner._trainingMonitor is { } monitor && owner._model is { } model)
                _monitorSession = monitor.StartSession(
                    sessionName: $"training-{model.GetType().Name}",
                    metadata: new Dictionary<string, object> { ["model_type"] = model.GetType().Name, ["start_time"] = DateTime.UtcNow });
            _bridge = new EpochProgressBridge(owner, _monitorSession, cancellationToken, epochs, MathHelper.GetNumericOperations<T>().Zero);
            owner.InvokeTrainingCallbacksBegin(epochs);
        }

        /// <summary>Why training ended before its last epoch, or null.</summary>
        public string? StopReason { get; private set; }

        /// <summary>The mean loss of every epoch; null for a model that reports no loss.</summary>
        public Dictionary<string, List<double>>? History =>
            _owner._model is DiffusionModelBase<T> ? new Dictionary<string, List<double>> { ["train_loss"] = _losses } : null;

        /// <summary>Reports the epoch and returns whether training ends with it.</summary>
        public bool Stops(int epoch, double meanLoss)
        {
            _losses.Add(meanLoss);
            T loss = MathHelper.GetNumericOperations<T>().FromDouble(meanLoss);
            if (!_bridge.OnEpoch(epoch, _epochs, loss))
                StopReason = _bridge.StopReason ?? "a training callback requested a stop";
            else if (_owner._model is DiffusionModelBase<T> && _owner.UsesEarlyStopping
                && OptimizerBase<T, TInput, TOutput>.RecordLossAndCheckEarlyStopping(_owner._optimizer, epoch, () => loss))
                StopReason = $"optimizer early-stopping criterion met at epoch {epoch}";
            return StopReason is not null;
        }

        /// <summary>Tells the callbacks and the monitor that training has ended, also when it failed.</summary>
        public void Dispose()
        {
            if (_ended) return;
            _ended = true;
            _owner.InvokeTrainingCallbacksEnd(_bridge.LastEpoch, _epochs, _bridge.LastLoss, _bridge.Elapsed);
            if (_monitorSession is not null) _owner._trainingMonitor?.EndSession(_monitorSession);
        }
    }
}
