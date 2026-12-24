using AiDotNet.Helpers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// The network's side of stochastic variance-reduced gradient training (SVRG; Johnson &amp; Zhang, 2013): the gradients
/// at the anchor parameters. The optimizer owns the anchor and applies the correction (see
/// <c>GradientBasedOptimizerBase.ApplyVarianceReductionCorrection</c>).
/// </summary>
public abstract partial class NeuralNetworkBase<T>
{
    // Holds the live parameter values while a step's anchor gradient runs at the anchor weights; reused every step.
    private Tensor<T>[]? _varianceReductionSwapBuffer;

    /// <summary>The parameters the eager tape step trains through the optimizer (the step's <c>trainableParams</c>).</summary>
    private IReadOnlyList<Tensor<T>> VarianceReductionParameters()
        => CollectLayerOwnedTrainableTensorsForClipping(CollectModelTrainableTensors());

    /// <summary>
    /// The training objective of the eager tape step (forward, target alignment, loss, declared composite objective),
    /// recorded on the current tape.
    /// </summary>
    private Tensor<T> VarianceReductionObjective(Tensor<T> input, Tensor<T> expected, LossFunctions.LossFunctionBase<T> loss)
    {
        if (FusedReadoutForTraining() is { } fusedReadout)
        {
            var readoutInput = ForwardForTrainingToReadout(input);
            return FusedReadoutObjective(fusedReadout, readoutInput, expected, loss, input);
        }

        var output = GuardedTrainingForward(input);
        var aligned = AlignTargetToOutputShape(output, expected);
        return ApplyCompositeObjective(loss.ComputeTapeLoss(output, aligned), input);
    }

    /// <summary>
    /// Runs forward, loss and backward on a fresh tape and hands the parameter gradients to <paramref name="consume"/>
    /// while they are still valid (a top-level tape releases its arena when it ends). Takes no optimizer step.
    /// </summary>
    private void ComputeVarianceReductionGradients(
        Tensor<T> input,
        Tensor<T> expected,
        IReadOnlyList<Tensor<T>> parameters,
        Action<IReadOnlyDictionary<Tensor<T>, Tensor<T>>> consume)
    {
        var loss = LossFunction as LossFunctions.LossFunctionBase<T>
            ?? throw new InvalidOperationException("Variance reduction needs a LossFunctionBase<T> loss for tape gradients.");
        // Neither the refresh nor the anchor pass is a training step: registered buffers (BatchNorm running statistics)
        // it updates are restored afterwards, as a detached training forward does. Training mode stays on, so
        // normalization still uses the batch's statistics.
        var buffers = new List<Tensor<T>>();
        foreach (var layer in Layers) CollectSnapshotBuffers(layer, buffers);
        Tensor<T>[] saved;
        using (AiDotNet.Tensors.Engines.TensorScope.Suspend())
            saved = Training.TensorCheckpoint<T>.Capture(buffers);
        try
        {
            using var tape = new GradientTape<T>(new GradientTapeOptions { Persistent = false });
            var lossTensor = VarianceReductionObjective(input, expected, loss);
            var gradients = tape.ComputeGradients(lossTensor, sources: parameters);
            SparseEmbeddingOptimizerHelpers.MaterializeSparseGradients(parameters, gradients, Engine);
            consume(gradients);
        }
        finally
        {
            Training.TensorCheckpoint<T>.Restore(buffers, saved);
        }
    }

    /// <summary>
    /// Computes the gradient of this step's batch loss at the optimizer's anchor parameters and applies the
    /// variance-reduction correction to <paramref name="gradients"/>: swaps the anchor values into the live parameters,
    /// runs forward, loss and backward on a fresh tape (no step), restores the live values, then rewrites each gradient
    /// <c>g</c> as <c>g + g_full - g_anchor</c>. Called by the eager tape step before any clipping.
    /// </summary>
    internal void ApplyVarianceReductionStepCorrection(
        GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>> optimizer,
        Tensor<T> input,
        Tensor<T> expected,
        IReadOnlyList<Tensor<T>> parameters,
        Dictionary<Tensor<T>, Tensor<T>> gradients,
        Training.CompiledStepRandom<T>.CaptureScope? liveDraws = null)
    {
        if (optimizer is null) throw new ArgumentNullException(nameof(optimizer));
        if (gradients is null) throw new ArgumentNullException(nameof(gradients));
        SparseEmbeddingOptimizerHelpers.MaterializeSparseGradients(parameters, gradients, Engine);
        var anchorWeights = optimizer.VarianceReductionAnchorWeights(parameters);
        using (AiDotNet.Tensors.Engines.TensorScope.Suspend())
        {
            if (_varianceReductionSwapBuffer is { } swap && !SwapBufferFits(swap, parameters))
                _varianceReductionSwapBuffer = null;
            _varianceReductionSwapBuffer = Training.TensorCheckpoint<T>.Capture(parameters, _varianceReductionSwapBuffer);
        }

        var live = _varianceReductionSwapBuffer;
        Training.TensorCheckpoint<T>.Restore(parameters, anchorWeights);
        AiDotNet.NeuralNetworks.Layers.DerivedTensorCacheGeneration.NoteMutatedMany(parameters);
        try
        {
            // The live forward's draws, replayed: the same dropout masks at the anchor weights, so g - g_anchor removes
            // noise instead of adding an independent mask's.
            using (liveDraws is null ? null : Training.CompiledStepRandom<T>.ReplayDraws(liveDraws))
                ComputeVarianceReductionGradients(input, expected, parameters,
                    anchorGradients => optimizer.ApplyVarianceReductionCorrection(gradients, anchorGradients));
        }
        finally
        {
            Training.TensorCheckpoint<T>.Restore(parameters, live);
            AiDotNet.NeuralNetworks.Layers.DerivedTensorCacheGeneration.NoteMutatedMany(parameters);
        }
    }

    private static bool SwapBufferFits(Tensor<T>[] swap, IReadOnlyList<Tensor<T>> parameters)
    {
        if (swap.Length != parameters.Count) return false;
        for (int i = 0; i < swap.Length; i++)
        {
            if (swap[i].Rank != parameters[i].Rank) return false;
            for (int d = 0; d < swap[i].Rank; d++)
                if (swap[i].Shape[d] != parameters[i].Shape[d]) return false;
        }

        return true;
    }

    /// <summary>
    /// Starts an anchor refresh for <paramref name="optimizer"/>: the caller feeds every training batch (unshuffled is
    /// fine) through <see cref="VarianceReductionRefresh.Accumulate"/>, then calls
    /// <see cref="VarianceReductionRefresh.Complete"/>, which installs the current parameters as the anchor and the
    /// sample-weighted mean of the batch gradients as the full gradient. No optimizer step is taken.
    /// </summary>
    internal VarianceReductionRefresh BeginVarianceReductionRefresh(GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>> optimizer)
        => new VarianceReductionRefresh(this, optimizer ?? throw new ArgumentNullException(nameof(optimizer)));

    /// <summary>One pass over the training data that computes the full gradient at the current (anchor) parameters.</summary>
    internal sealed class VarianceReductionRefresh : IDisposable
    {
        private readonly NeuralNetworkBase<T> _network;
        private readonly GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>> _optimizer;
        private readonly bool _wasTraining;
        private IReadOnlyList<Tensor<T>>? _parameters;
        private Tensor<T>[]? _sums;
        private long _samples;
        private long _batches;
        private int _firstBatchSize;
        // Null until batches of different sizes appear; then whether the loss sums over the batch instead of averaging.
        private bool? _sumReduced;
        private bool _completed;
        private bool _disposed;

        internal VarianceReductionRefresh(NeuralNetworkBase<T> network, GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>> optimizer)
        {
            _network = network;
            _optimizer = optimizer;
            _wasTraining = network.IsTrainingMode;
            network.EnsureLayerRandomSeedsWired();
            network.SetTrainingMode(true);
        }

        /// <summary>
        /// Adds one batch's gradient. The full gradient is the expected step gradient over the epoch's batches: for a
        /// mean-reduced loss the sample-weighted mean of the batch gradients, for a sum-reduced loss (whose batch gradient
        /// grows with the batch) their unweighted mean. With equal batches the two agree; the first batch of another size
        /// decides which the loss is (<see cref="LossSumsOverBatch"/>).
        /// </summary>
        internal void Accumulate(Tensor<T> input, Tensor<T> target, int sampleCount)
        {
            if (_completed || _disposed) throw new InvalidOperationException("The refresh has already ended.");
            if (input is null) throw new ArgumentNullException(nameof(input));
            if (target is null) throw new ArgumentNullException(nameof(target));
            if (sampleCount <= 0) return;
            var network = _network;

            // The same input preparation the training step applies (TrainCore's batch promotion, TrainWithTape's input
            // preparation), so the full gradient and the step gradients score the same objective.
            if (!network.PredictCoreOwnsPublicInputPreparation())
                (input, target) = network.NormalizeBatchDim(input, target);
            if (!network.ForwardForTrainingOwnsPublicInputPreparation())
                input = network.PrepareInputForTraining(input);

            if (_parameters is null)
            {
                // The first training step's one-time work runs here when the refresh precedes it, so the anchor is the
                // weights that step would start from: lazy layers materialize (eval forward, no gradient) and the LSUV
                // initialization rescales once.
                if (network.HasLazyUninitializedLayers())
                {
                    network.SetTrainingMode(false);
                    try
                    {
                        using (new NoGradScope<T>())
                            network.ForwardForTraining(input);
                    }
                    finally { network.SetTrainingMode(true); }
                }

                network.ApplyLsuvInitOnce(input);
                var parameters = network.VarianceReductionParameters();
                using (AiDotNet.Tensors.Engines.TensorScope.Suspend())
                using (AiDotNet.Tensors.Helpers.TensorArena.Suspend())
                {
                    var sums = new Tensor<T>[parameters.Count];
                    for (int i = 0; i < sums.Length; i++)
                    {
                        sums[i] = new Tensor<T>(parameters[i].Shape.ToArray());
                        sums[i].AsWritableSpan().Clear();
                    }

                    _sums = sums;
                }

                _parameters = parameters;
            }

            var tracked = _parameters;
            var accumulators = _sums ?? throw new InvalidOperationException("The refresh has no accumulators.");
            if (_batches == 0) _firstBatchSize = sampleCount;
            else if (_sumReduced is null && sampleCount != _firstBatchSize)
            {
                _sumReduced = LossSumsOverBatch(input, target);
                if (_sumReduced == true)
                {
                    // Every earlier batch had the first batch's size and was weighted by it: back to unit weights.
                    var unweight = network.NumOps.FromDouble(1.0 / _firstBatchSize);
                    using var noGrad = new NoGradScope<T>();
                    foreach (var sum in accumulators) network.Engine.TensorMultiplyScalarInPlace(sum, unweight);
                }
            }
            var weight = network.NumOps.FromDouble(_sumReduced == true ? 1 : sampleCount);
            network.ComputeVarianceReductionGradients(input, target, tracked, gradients =>
            {
                using var noGrad = new NoGradScope<T>();
                for (int i = 0; i < tracked.Count; i++)
                {
                    if (!gradients.TryGetValue(tracked[i], out var g) || g is null) continue;
                    var scaled = network.Engine.TensorMultiplyScalar(g, weight);
                    network.Engine.TensorAddInPlace(accumulators[i],
                        scaled.Rank == accumulators[i].Rank ? scaled : network.Engine.Reshape(scaled, accumulators[i]._shape));
                }
            });
            _samples += sampleCount;
            _batches++;
        }

        /// <summary>
        /// Whether the training loss sums over the batch rather than averaging: the loss of the batch stacked with a copy
        /// of itself is twice the batch's loss for a sum and equal to it for a mean. Evaluated in inference mode without
        /// gradients, so dropout draws nothing and normalization layers neither use nor update batch statistics.
        /// </summary>
        private bool LossSumsOverBatch(Tensor<T> input, Tensor<T> target)
        {
            var network = _network;
            var loss = network.LossFunction as LossFunctions.LossFunctionBase<T>
                ?? throw new InvalidOperationException("Variance reduction needs a LossFunctionBase<T> loss for tape gradients.");
            network.SetTrainingMode(false);
            try
            {
                using var noGrad = new NoGradScope<T>();
                double Loss(Tensor<T> x, Tensor<T> y)
                {
                    var output = network.ForwardForTraining(x);
                    var value = loss.ComputeTapeLoss(output, network.AlignTargetToOutputShape(output, y));
                    return network.NumOps.ToDouble(value.GetFlat(0));
                }

                double single = Loss(input, target);
                double doubled = Loss(network.Engine.TensorConcatenate(new[] { input, input }, 0),
                    network.Engine.TensorConcatenate(new[] { target, target }, 0));
                if (double.IsNaN(single) || double.IsNaN(doubled) || double.IsInfinity(single) || double.IsInfinity(doubled))
                    throw new InvalidOperationException(
                        "Variance reduction could not determine the loss reduction for batches of different sizes: the loss is not finite.");
                // Mean: doubled == single; sum: doubled == 2 single. A zero loss is the same either way.
                return Math.Abs(doubled - 2 * single) < Math.Abs(doubled - single);
            }
            finally
            {
                network.SetTrainingMode(true);
            }
        }

        /// <summary>Installs the current parameters as the anchor and the accumulated mean as its full gradient.</summary>
        internal void Complete()
        {
            if (_completed || _disposed) throw new InvalidOperationException("The refresh has already ended.");
            var parameters = _parameters;
            var sums = _sums;
            if (parameters is null || sums is null || _samples <= 0)
                throw new InvalidOperationException("The variance-reduction refresh saw no training samples.");

            using (AiDotNet.Tensors.Engines.TensorScope.Suspend())
            using (AiDotNet.Tensors.Helpers.TensorArena.Suspend())
            using (new NoGradScope<T>())
            {
                var inverse = _network.NumOps.FromDouble(1.0 / (_sumReduced == true ? _batches : _samples));
                for (int i = 0; i < sums.Length; i++)
                    _network.Engine.TensorMultiplyScalarInPlace(sums[i], inverse);
                var anchor = Training.TensorCheckpoint<T>.Capture(parameters);
                _optimizer.SetVarianceReductionAnchor(parameters, anchor, sums);
            }

            _completed = true;
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            _network.SetTrainingMode(_wasTraining);
        }
    }
}
