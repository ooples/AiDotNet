using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks;

public abstract partial class NeuralNetworkBase<T>
{
    /// <summary>
    /// Whether <see cref="Predict(Tensor{T})"/> returns decoded labels instead of the scores the loss is defined on.
    /// </summary>
    internal virtual bool PredictsDecodedLabels => false;

    /// <summary>
    /// The training loss on data the network does not train on: the output of the training forward, in evaluation mode
    /// and without a gradient, against the targets prepared as a training step prepares them.
    /// </summary>
    /// <remarks>
    /// It does not use <see cref="Predict(Tensor{T})"/>, which may turn scores into probabilities or labels. The network is left as
    /// it was found: mode, random progress and the way later steps store its parameters.
    /// </remarks>
    /// <param name="input">The input of one batch.</param>
    /// <param name="target">Its targets.</param>
    /// <param name="loss">The loss training minimizes.</param>
    /// <param name="chunk">
    /// The most samples one forward takes. The loss is computed once, on the outputs of all of them, so it is the loss of
    /// the whole set, also for a loss that is no plain mean over samples.
    /// </param>
    internal T EvaluateHeldOutLoss(Tensor<T> input, Tensor<T> target, ILossFunction<T> loss, int chunk = int.MaxValue)
    {
        HeldOutLossHasOwnTerms = false;
        if (input.Rank > 1 && input.Shape[0] > chunk)
        {
            _heldOutRows = input.Shape[0];
            _heldOutChunk = Math.Max(1, chunk);
        }

        bool wasTraining = IsTrainingMode;
        bool readOutside = _parametersReadOutsideOwnStep;
        int checkpointSegment = _automaticCheckpointSegmentSize;
        if (wasTraining) SetTrainingMode(false);
        try
        {
            using var noGradient = new NoGradScope<T>();

            // Only a number leaves this method. Both host (TensorArena) and device (TensorScope) results are recycled here
            // unless a layer or the loss keeps a result between calls.
            if (!ReleasesPredictResults || loss is not LossFunctionBase<T> { KeepsResultsBetweenCalls: false })
            {
                // The caller's scope must not reclaim results a layer or the loss keeps for its next call.
                using var suspendArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
                using var suspend = TensorScope.Suspend();
                return HeldOutObjective(input, target, loss);
            }
            using var arena = AiDotNet.Tensors.Helpers.TensorArena.Create(poolWhenNested: true);
            using var results = TensorScope.Begin();
            return HeldOutObjective(input, target, loss);
        }
        finally
        {
            _heldOutRows = 0;

            // Nothing holds on to the parameters this forward read.
            _parametersReadOutsideOwnStep = readOutside;
            _automaticCheckpointSegmentSize = checkpointSegment;
            if (wasTraining) SetTrainingMode(true);
        }
    }

    /// <summary>
    /// Computes <see cref="EvaluateHeldOutLoss"/>. A model whose <see cref="Train(Tensor{T}, Tensor{T})"/> prepares its
    /// data or computes its loss in its own way does the same here.
    /// </summary>
    private protected virtual T HeldOutObjective(Tensor<T> input, Tensor<T> target, ILossFunction<T> loss)
        => EvaluateTrainingObjective(input, target, loss);

    /// <summary>
    /// Whether the last <see cref="EvaluateHeldOutLoss"/> added terms of the model to the loss. They belong to one forward,
    /// so values of several chunks do not combine to the value of the whole set.
    /// </summary>
    internal bool HeldOutLossHasOwnTerms { get; private set; }

    // The samples of the held-out set and how many of them a forward takes; no rows when it is not cut.
    private int _heldOutRows;
    private int _heldOutChunk;

    // The training forward of an evaluation, in chunks when a held-out set is cut. Only the outputs of the chunks are kept.
    private Tensor<T> EvaluationForward(Tensor<T> input)
    {
        int rows = _heldOutRows, chunk = _heldOutChunk;
        if (rows == 0 || input.Rank < 2 || input.Shape[0] != rows) return AdaptedTrainingForward(input);

        bool reuseChunkBuffers = ReleasesPredictResults && input.IsContiguous && !input.HasPendingGpuData
            && Engine is not DirectGpuTensorEngine;
        var fullBuffer = reuseChunkBuffers ? t_predictChunkBuffer : null;
        var tailBuffer = reuseChunkBuffers ? t_predictTailBuffer : null;
        if (reuseChunkBuffers)
        {
            t_predictChunkBuffer = null;
            t_predictTailBuffer = null;
        }

        T[]? values = null;
        int[] shape = Array.Empty<int>();
        int rowSize = 0;
        try
        {
            for (int start = 0; start < rows; start += chunk)
            {
                int count = Math.Min(chunk, rows - start);
                using var results = TensorScope.Current is null ? null : TensorScope.Begin();
                var slice = reuseChunkBuffers
                    ? (count == chunk
                        ? CopyRowsInto(ref fullBuffer, input, start, start + count)
                        : CopyRowsInto(ref tailBuffer, input, start, start + count))
                    : SliceAlongAxis0(input, start, start + count);
                var output = AdaptedTrainingForward(slice);
                if (values is null)
                {
                    // An output without a row per sample cannot be put together again.
                    if (output.Rank == 0 || output.Shape[0] != count) break;
                    shape = output.Shape.ToArray();
                    shape[0] = rows;
                    rowSize = output.Length / count;
                    values = new T[checked(rows * rowSize)];
                }
                else if (output.Length != count * rowSize)
                {
                    values = null;
                    break;
                }

                if (output.IsContiguous && !output.HasPendingGpuData)
                {
                    using var outputKeep = new KeepAliveScope(output);
                    output.AsSpanUnmarked().Slice(0, count * rowSize).CopyTo(values.AsSpan(start * rowSize, count * rowSize));
                }
                else
                {
                    output.ToArray().CopyTo(values, start * rowSize);
                }
            }
        }
        finally
        {
            if (reuseChunkBuffers)
            {
                t_predictChunkBuffer ??= fullBuffer;
                t_predictTailBuffer ??= tailBuffer;
            }
        }

        return values is null ? AdaptedTrainingForward(input) : new Tensor<T>(values, shape);
    }

    /// <summary>Evaluates a loss of the training forward's output, as a custom training step computes it.</summary>
    private protected T EvaluateOnTrainingForward(Tensor<T> input, Func<Tensor<T>, Tensor<T>> objective)
    {
        using var notAStep = BeginObjectiveEvaluation();
        var value = objective(EvaluationForward(input));
        return value.Length > 0 ? value[0] : NumOps.Zero;
    }
}
