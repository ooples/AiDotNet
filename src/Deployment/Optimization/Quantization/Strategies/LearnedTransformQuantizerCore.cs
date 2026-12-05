using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;

namespace AiDotNet.Deployment.Optimization.Quantization.Strategies;

/// <summary>
/// Shared engine for quantizers that learn an invertible block transform P (rows of the flattened parameter vector
/// are mapped to W P, quantized per row with a searched clip ratio, and mapped back with P^-1).
/// </summary>
/// <remarks>
/// <para>The strategy-specific part is only how candidate transforms are parameterized and learned
/// (<see cref="TransformLearner"/>): OSTQuant uses an orthogonal (Cayley-retracted) rotation with diagonal scaling,
/// FlatQuant uses a Kronecker product of two small affine factors with diagonal scaling. Both learners return a short
/// list of candidate transforms (the identity, their initialization and snapshots along the optimization
/// trajectory).</para>
/// <para>Candidate selection: without calibration data the candidate with the lowest measured weight
/// reconstruction error wins. With calibration data, each candidate's quantized model is run on the calibration
/// inputs and compared with the full-precision model's outputs using <see cref="TransformQuantizationHelper.OutputLoss"/>
/// (KL-Top for OSTQuant, MSE for FlatQuant); ties fall back to weight error. Because the identity transform with
/// clip ratio 1 is always a candidate, the selected configuration is never worse than per-row round-to-nearest on
/// the selection objective.</para>
/// </remarks>
internal sealed class LearnedTransformQuantizerCore<T, TInput, TOutput>
{
    /// <summary>Learns candidate transforms from (sampled) weight rows.</summary>
    internal delegate IReadOnlyList<BlockTransform> TransformLearner(double[] rows, int rowCount, int n, int bits);

    private static readonly double[] ClipGrid = { 1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7 };
    private const int MaxLearningRows = 2048;
    private const int MaxCalibrationSamples = 32;

    private readonly int _blockSize;
    private readonly TransformLearner _learner;
    private readonly Func<int> _topK;

    private BlockTransform? _selected;
    private int _selectedForLength = -1;
    private int _selectedForBits = -1;
    private ulong _selectedForWeights;

    internal LearnedTransformQuantizerCore(int blockSize, TransformLearner learner, Func<int> topK)
    {
        _blockSize = Math.Max(4, TransformQuantizationHelper.NextPowerOfTwo(blockSize));
        _learner = learner;
        _topK = topK;
    }

    internal Dictionary<string, double> ScaleFactors { get; } = new();

    internal List<string> Warnings { get; } = new();

    /// <summary>The transform chosen by the last calibration or quantization (null before either ran).</summary>
    internal BlockTransform? SelectedTransform => _selected;

    /// <summary>Block size actually used for a vector of the given length.</summary>
    internal int BlockSizeFor(int length) =>
        Math.Max(2, Math.Min(_blockSize, TransformQuantizationHelper.NextPowerOfTwo(Math.Max(2, length))));

    /// <summary>Quantizes (fake-quantizes) a flat parameter vector with the selected / learned transform.</summary>
    internal Vector<T> QuantizeParameters(Vector<T> parameters, int bits)
    {
        // The cached transform (and its calibration loss) belongs to the exact weights that were scored: weights that
        // changed since (same count, e.g. after more training) or a different bit width are re-selected, and the stale
        // calibration loss is dropped by SelectByWeightError.
        if (_selected is null || _selectedForLength != parameters.Length || _selectedForBits != bits
            || _selectedForWeights != Fingerprint(parameters))
        {
            SelectByWeightError(parameters, bits);
        }

        var transform = _selected ?? BlockTransform.Identity(BlockSizeFor(parameters.Length));
        return Apply(parameters, transform, bits);
    }

    internal IFullModel<T, TInput, TOutput> Quantize(IFullModel<T, TInput, TOutput> model, int bits)
    {
        if (model == null) throw new ArgumentNullException(nameof(model));
        var parameterizable = InterfaceGuard.Parameterizable(model);
        var quantized = QuantizeParameters(parameterizable.GetParameters(), bits);
        return parameterizable.WithParameters(quantized);
    }

    /// <returns><see langword="true"/> when the transform was chosen by output-space loss on calibration samples;
    /// <see langword="false"/> when no sample could be scored and the weight-error choice was kept instead.</returns>
    internal bool Calibrate(IFullModel<T, TInput, TOutput> model, IEnumerable<TInput> calibrationData, int bits)
    {
        if (model == null) throw new ArgumentNullException(nameof(model));
        if (calibrationData == null) throw new ArgumentNullException(nameof(calibrationData));

        var samples = calibrationData.Take(MaxCalibrationSamples).ToList();
        if (samples.Count == 0)
        {
            throw new ArgumentException("Calibration data cannot be empty", nameof(calibrationData));
        }

        var parameterizable = InterfaceGuard.Parameterizable(model);
        var parameters = parameterizable.GetParameters();
        var candidates = LearnCandidates(parameters, bits, out var rows, out int rowCount, out int n);

        var teacher = new List<double[]>(samples.Count);
        var usable = new List<TInput>(samples.Count);
        foreach (var sample in samples)
        {
            try
            {
                teacher.Add(TransformQuantizationHelper.FlattenOutput<T, TOutput>(model.Predict(sample)));
                usable.Add(sample);
            }
            catch (Exception ex) when (ex is not OperationCanceledException && ex is not OutOfMemoryException)
            {
                Warnings.Add($"Calibration sample failed: {ex.Message}");
            }
        }

        if (usable.Count == 0)
        {
            return FallBackToWeightError(parameters, bits, "no calibration sample could be scored");
        }

        BlockTransform? best = null;
        double bestLoss = double.PositiveInfinity;
        double bestWeightError = double.PositiveInfinity;
        int topK = _topK();
        foreach (var candidate in candidates)
        {
            var reconstructed = TransformQuantizationHelper.TransformQuantize(rows, rowCount, n, candidate, bits, ClipGrid, out _);
            double weightError = TransformQuantizationHelper.SquaredError(reconstructed, rows);
            double loss = 0;
            var student = parameterizable.WithParameters(TransformQuantizationHelper.FromPadded<T>(reconstructed, parameters.Length));
            for (int i = 0; i < usable.Count; i++)
            {
                var output = TransformQuantizationHelper.FlattenOutput<T, TOutput>(student.Predict(usable[i]));
                loss += TransformQuantizationHelper.OutputLoss(teacher[i], output, topK);
            }
            loss /= usable.Count;

            // A NaN/Inf loss (nonfinite logits, or an output whose length differs from the teacher's) cannot be
            // ranked: NaN would make every later comparison false and let the candidate win by default.
            if (double.IsNaN(loss) || double.IsInfinity(loss))
            {
                Warnings.Add("A transform candidate produced a nonfinite or mismatched calibration loss and was skipped.");
                continue;
            }

            bool better = loss < bestLoss - 1e-12 * Math.Max(1.0, Math.Abs(bestLoss))
                || (Math.Abs(loss - bestLoss) <= 1e-12 * Math.Max(1.0, Math.Abs(bestLoss)) && weightError < bestWeightError);
            if (best is null || better)
            {
                best = candidate;
                bestLoss = loss;
                bestWeightError = weightError;
            }
        }

        if (best is null)
        {
            return FallBackToWeightError(parameters, bits, "every transform candidate produced a nonfinite calibration loss");
        }

        Remember(best, parameters, bits);
        ScaleFactors["calibration_loss"] = bestLoss;
        return true;
    }

    // Keeps the weight-only choice but never reports a calibration loss that no output comparison produced.
    private bool FallBackToWeightError(Vector<T> parameters, int bits, string reason)
    {
        Warnings.Add($"Output calibration skipped ({reason}); the transform was selected by weight reconstruction error.");
        ScaleFactors.Remove("calibration_loss");
        SelectByWeightError(parameters, bits);
        return false;
    }

    private void SelectByWeightError(Vector<T> parameters, int bits)
    {
        ScaleFactors.Remove("calibration_loss");
        var candidates = LearnCandidates(parameters, bits, out var rows, out int rowCount, out int n);
        BlockTransform? best = null;
        double bestError = double.PositiveInfinity;
        foreach (var candidate in candidates)
        {
            // Scored row batch by row batch: no model-sized reconstruction is kept per candidate.
            double error = TransformQuantizationHelper.TransformQuantizeError(rows, rowCount, n, candidate, bits, ClipGrid);
            if (best is null || error < bestError)
            {
                best = candidate;
                bestError = error;
            }
        }

        Remember(best, parameters, bits);
    }

    private IReadOnlyList<BlockTransform> LearnCandidates(
        Vector<T> parameters, int bits, out double[] rows, out int rowCount, out int n)
    {
        n = BlockSizeFor(parameters.Length);
        rows = TransformQuantizationHelper.ToPaddedRows(parameters, n, out rowCount);
        var sample = TransformQuantizationHelper.SampleRows(rows, rowCount, n, MaxLearningRows, out int sampledCount);

        var candidates = new List<BlockTransform> { BlockTransform.Identity(n) };
        try
        {
            candidates.AddRange(_learner(sample, sampledCount, n, bits));
        }
        catch (Exception ex) when (ex is not OperationCanceledException && ex is not OutOfMemoryException)
        {
            Warnings.Add($"Transform learning failed, using identity: {ex.Message}");
        }

        return candidates;
    }

    private void Remember(BlockTransform? transform, Vector<T> parameters, int bits)
    {
        _selected = transform;
        _selectedForLength = parameters.Length;
        _selectedForBits = bits;
        _selectedForWeights = Fingerprint(parameters);
    }

    // FNV-1a-style mix of every weight's value hash (bit-based for float/double), in order: identifies the weight vector
    // a selection was made for.
    private static ulong Fingerprint(Vector<T> parameters)
    {
        ulong hash = 14695981039346656037UL;
        foreach (var value in parameters.AsSpan())
        {
            hash ^= unchecked((uint)(value?.GetHashCode() ?? 0));
            hash *= 1099511628211UL;
        }
        return hash ^ (ulong)parameters.Length;
    }

    private Vector<T> Apply(Vector<T> parameters, BlockTransform transform, int bits)
    {
        int n = transform.Size;
        var rows = TransformQuantizationHelper.ToPaddedRows(parameters, n, out int rowCount);
        var reconstructed = TransformQuantizationHelper.TransformQuantize(rows, rowCount, n, transform, bits, ClipGrid, out double meanScale);
        ScaleFactors["global"] = meanScale;
        return TransformQuantizationHelper.FromPadded<T>(reconstructed, parameters.Length);
    }

    /// <summary>
    /// Backtracking gradient descent on the flatness surrogate shared by the learners. <paramref name="evaluate"/>
    /// maps the current parameters to a transform (or null if not invertible); <paramref name="step"/> proposes new
    /// parameters given a gradient with respect to P and a step size. Returns the snapshots taken every
    /// <paramref name="snapshotEvery"/> accepted steps plus the final transform.
    /// </summary>
    internal static List<BlockTransform> Descend<TState>(
        double[] rows, int rowCount, int n, TState initial, int iterations,
        Func<TState, BlockTransform?> evaluate,
        Func<TState, BlockTransform, double[], double, TState> step,
        int snapshotEvery)
    {
        var snapshots = new List<BlockTransform>();
        var state = initial;
        var transform = evaluate(state);
        if (transform is null) return snapshots;
        snapshots.Add(transform);

        var gradient = new double[n * n];
        double value = TransformQuantizationHelper.FlatnessSurrogate(rows, rowCount, n, transform, gradient);
        double stepSize = 0.05;
        int accepted = 0;
        for (int iter = 0; iter < iterations && stepSize > 1e-6; iter++)
        {
            double gradNorm = Math.Sqrt(gradient.Sum(g => g * g));
            if (!(gradNorm > 0) || double.IsNaN(gradNorm)) break;

            var proposal = step(state, transform, gradient, stepSize / gradNorm);
            var proposedTransform = evaluate(proposal);
            if (proposedTransform is null)
            {
                stepSize *= 0.5;
                continue;
            }

            var proposedGradient = new double[n * n];
            double proposedValue = TransformQuantizationHelper.FlatnessSurrogate(rows, rowCount, n, proposedTransform, proposedGradient);
            if (proposedValue < value && !double.IsNaN(proposedValue))
            {
                state = proposal;
                transform = proposedTransform;
                gradient = proposedGradient;
                value = proposedValue;
                stepSize *= 1.2;
                accepted++;
                if (snapshotEvery > 0 && accepted % snapshotEvery == 0)
                {
                    snapshots.Add(transform);
                }
            }
            else
            {
                stepSize *= 0.5;
            }
        }

        if (!ReferenceEquals(snapshots[snapshots.Count - 1], transform))
        {
            snapshots.Add(transform);
        }

        return snapshots;
    }
}
