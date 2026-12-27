using AiDotNet.Helpers;
using AiDotNet.Tensors;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.SelfSupervisedLearning;

/// <summary>
/// Runs a default self-supervised pretraining loop over unlabeled data with representation-collapse
/// monitoring and an optional linear-probe quality estimate.
/// </summary>
internal static class SelfSupervisedLearningPretrainer
{
    /// <summary>The most features the linear probe solves for; its system has their square in entries.</summary>
    private const int MaxProbeFeatures = 4096;

    /// <summary>
    /// Pretrains <paramref name="method"/> for the given epochs on the batches of <paramref name="batchesOfEpoch"/>,
    /// watching for representation collapse. It ends early when <paramref name="onEpoch"/> returns false or the token is
    /// cancelled: the step at hand is dropped, the epoch is reported and the encoder keeps what it learned.
    /// </summary>
    /// <param name="method">The method to train.</param>
    /// <param name="batchesOfEpoch">The batches of an epoch (zero-based), each [rows, ...] in the data's own shape.</param>
    /// <param name="prepareInput">What an encoder input gets before the encoder, or null.</param>
    /// <param name="epochs">The number of passes over the data.</param>
    /// <param name="onEpoch">Gets every epoch with its mean loss, or null when no step of it was completed.</param>
    /// <param name="linearProbe">Scores the finished encoder, or null. A run that ended early is not scored.</param>
    /// <param name="cancellationToken">Ends the training.</param>
    /// <param name="collapseThreshold">The spread below which the representations count as collapsed.</param>
    public static async Task<SelfSupervisedLearningPretrainingResult<T>> RunAsync<T>(
        ISelfSupervisedLearningMethod<T> method,
        Func<int, IAsyncEnumerable<Tensor<T>>> batchesOfEpoch,
        Func<Tensor<T>, Tensor<T>>? prepareInput,
        int epochs,
        Func<int, double?, bool>? onEpoch,
        Func<double?>? linearProbe,
        CancellationToken cancellationToken,
        double collapseThreshold = 1e-3)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var epochLosses = new List<double>(epochs);
        int steps = 0;
        int epochsRun = 0;
        bool stopped = false;
        Tensor<T>? firstBatch = null;

        for (int epoch = 0; epoch < epochs && !stopped; epoch++)
        {
            double lossSum = 0;
            int batches = 0;
            // The warm-up, cosine and momentum schedules advance by epoch.
            method.OnEpochStart(epoch);
            try
            {
                await foreach (var batch in batchesOfEpoch(epoch).WithCancellation(cancellationToken).ConfigureAwait(false))
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    firstBatch ??= batch;
                    lossSum += StepLoss(method, batch, numOps);
                    batches++;
                    steps++;
                }
            }
            catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
            {
                stopped = true;
            }

            if (batches == 0 && !stopped)
            {
                throw new InvalidOperationException("Self-supervised training has no data: the data loader gave no batch.");
            }

            method.OnEpochEnd(epoch);
            if (!stopped) epochsRun++;
            double? loss = batches > 0 ? lossSum / batches : null;
            if (loss is { } mean) epochLosses.Add(mean);
            if (onEpoch is not null && !onEpoch(epoch, loss)) stopped = true;
        }

        // Collapse check: spread of the encoder's representations across a batch.
        double repStd = 0;
        bool collapsed = false;
        if (firstBatch is not null)
        {
            repStd = RepresentationStdDev(method, prepareInput is null ? firstBatch : prepareInput(firstBatch), numOps);
            collapsed = firstBatch.Shape[0] > 1 && repStd < collapseThreshold;
        }

        return new SelfSupervisedLearningPretrainingResult<T>
        {
            MethodName = method.Name,
            EpochsRun = epochsRun,
            StepsRun = steps,
            FinalLoss = epochLosses.Count > 0 ? epochLosses[^1] : 0.0,
            EpochLosses = epochLosses,
            CollapseDetected = collapsed,
            RepresentationStdDev = repStd,
            LinearProbeR2 = stopped ? null : linearProbe?.Invoke(),
        };
    }

    private static double StepLoss<T>(ISelfSupervisedLearningMethod<T> method, Tensor<T> batch, INumericOperations<T> numOps) =>
        numOps.ToDouble(method.TrainStep(batch).Loss);

    /// <summary>Rows [start, start + count) of the data, in the data's own shape.</summary>
    internal static Tensor<T> Slice<T>(Tensor<T> data, int start, int count)
    {
        int stride = data.Length / data.Shape[0];
        var shape = data.Shape.ToArray();
        shape[0] = count;
        var batch = new Tensor<T>(shape);
        data.Contiguous().AsSpan().Slice(start * stride, count * stride).CopyTo(batch.AsWritableSpan());

        return batch;
    }

    private static double RepresentationStdDev<T>(ISelfSupervisedLearningMethod<T> method, Tensor<T> batch, INumericOperations<T> numOps)
    {
        var repr = method.Encode(batch);
        int rows = repr.Shape[0];
        int k = repr.Length / rows;
        if (rows < 2 || k == 0)
        {
            return 0.0;
        }

        return FeatureStdDev(repr.Contiguous().Reshape(rows, k));
    }

    /// <summary>
    /// Mean over features of the unbiased per-feature standard deviation of a [rows, k] matrix, computed in
    /// double as master did: in Half the squared deviations overflow past 65504.
    /// </summary>
    internal static double FeatureStdDev<T>(Tensor<T> matrix)
    {
        int rows = matrix.Shape[0];
        var engine = AiDotNetEngine.Current;
        var values = matrix.Cast<double>();
        var centered = engine.TensorSubtract(values, engine.ReduceMean(values, new[] { 0 }, keepDims: true));
        var variance = engine.TensorDivideScalar(
            engine.ReduceSum(engine.TensorMultiply(centered, centered), new[] { 0 }, keepDims: false), (double)(rows - 1));

        return engine.TensorMean(engine.TensorSqrt(variance));
    }

    /// <summary>
    /// How well the learned representations linearly predict the targets (in-sample), encoded batch by batch, or null with
    /// the reason when the probe would not fit in memory.
    /// </summary>
    internal static (double? R2, string? Skipped) LinearProbeR2<T>(
        ISelfSupervisedLearningMethod<T> method, Tensor<T> data, Vector<T> targets, int batchSize)
    {
        int n = data.Shape[0];
        var encoded = new List<Tensor<T>>();
        int k = 0;
        for (int start = 0; start < n; start += batchSize)
        {
            int count = Math.Min(batchSize, n - start);
            var features = method.Encode(Slice(data, start, count));
            k = features.Length / count;
            if (k > MaxProbeFeatures)
            {
                return (null, $"the encoder gives {k} values per sample and the probe handles {MaxProbeFeatures}");
            }

            encoded.Add(features.Contiguous().Reshape(count, k));
        }

        if (k == 0 || n < 2)
        {
            return (0.0, null);
        }

        var all = encoded.Count == 1 ? encoded[0] : AiDotNetEngine.Current.TensorConcatenate(encoded.ToArray(), 0);
        return (RidgeR2(all, targets.AsTensor().Reshape(targets.Length, 1)), null);
    }

    /// <summary>
    /// R² of a ridge fit (λ = 1e-3, with a bias column) of the first n targets on [n, k] features. Fitted
    /// in double as master did: in Half the normal equations FᵀF overflow past 65504.
    /// </summary>
    internal static double RidgeR2<T>(Tensor<T> features, Tensor<T> targets)
    {
        int n = features.Shape[0];
        int k = features.Shape[1];
        var engine = AiDotNetEngine.Current;

        // Design matrix with a bias column: F[n, k+1].
        int p = k + 1;
        var ones = engine.TensorAddScalar(new Tensor<double>(new[] { n, 1 }), 1.0);
        var f = engine.TensorConcatenate(new[] { features.Cast<double>(), ones }, 1);
        var y = engine.TensorSlice(targets.Cast<double>(), new[] { 0, 0 }, new[] { n, 1 });

        // Ridge normal equations: (FᵀF + λI) w = Fᵀy, solved by LU with partial pivoting.
        const double lambda = 1e-3;
        var fT = engine.TensorTranspose(f);
        var ata = engine.TensorAdd(
            engine.TensorMatMul(fT, f), engine.TensorMultiplyScalar(engine.TensorEye<double>(p), lambda));
        var aty = engine.TensorMatMul(fT, y);

        var (w, info) = LinalgDispatch<double>.SolveEx(ata, aty);
        if (engine.TensorCountNonzero(info) != 0)
        {
            return 0.0;
        }

        double meanY = engine.TensorMean(y);
        var residual = engine.TensorSubtract(y, engine.TensorMatMul(f, w));
        var deviation = engine.TensorAddScalar(y, -meanY);
        double ssRes = engine.TensorSum(engine.TensorMultiply(residual, residual));
        double ssTot = engine.TensorSum(engine.TensorMultiply(deviation, deviation));

        return ssTot > 0 ? 1.0 - (ssRes / ssTot) : 0.0;
    }
}
