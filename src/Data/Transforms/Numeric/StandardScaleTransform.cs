namespace AiDotNet.Data.Transforms.Numeric;

/// <summary>
/// Applies Z-score normalization: (x - mean) / std, computing mean and std from a reference dataset.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>
/// Unlike <see cref="NormalizeTransform{T}"/> which requires pre-computed mean/std,
/// this transform computes statistics from a reference dataset during construction.
/// </para>
/// <para><b>For Beginners:</b> Z-score normalization converts your data so that
/// the average becomes 0 and the spread becomes 1. This is computed from a reference
/// dataset (typically the training set) and then applied to all data.
/// </para>
/// </remarks>
public class StandardScaleTransform<T> : IFittableTransform<T[], T[]>, ISavedByStatistics<T>
{
    private readonly Tensor<T>? _mean;
    private readonly Tensor<T>? _std;

    /// <summary>Creates a transform that still has to learn the mean and standard deviation; see <see cref="Fit"/>.</summary>
    public StandardScaleTransform()
    {
    }

    /// <summary>
    /// Creates a standard scaler from a reference dataset.
    /// </summary>
    /// <param name="referenceData">The reference data to compute statistics from. Each row is a sample.</param>
    public StandardScaleTransform(T[][] referenceData)
    {
        if (referenceData is null)
        {
            throw new ArgumentNullException(nameof(referenceData));
        }

        if (referenceData.Length == 0)
        {
            throw new ArgumentException("Reference data cannot be empty.", nameof(referenceData));
        }

        int featureCount = referenceData[0].Length;
        for (int i = 0; i < referenceData.Length; i++)
        {
            if (referenceData[i] is null)
            {
                throw new ArgumentException($"Reference data row {i} is null.", nameof(referenceData));
            }

            if (referenceData[i].Length != featureCount)
            {
                throw new ArgumentException(
                    $"Reference data row {i} has {referenceData[i].Length} elements, expected {featureCount}.",
                    nameof(referenceData));
            }
        }

        int rows = referenceData.Length;
        if (featureCount == 0)
        {
            _mean = new Tensor<T>(new[] { 0 });
            _std = new Tensor<T>(new[] { 0 });
        }
        else
        {
            // The statistics are fitted in double (one cast of the data, one cast of the results), like the
            // scalar fit: in T the squared deviations overflow half precision past 256 and the 1e-12 guard
            // underflows to zero.
            var engine = AiDotNetEngine.Current;
            var data = TransformTensors.Rows(referenceData, featureCount).Cast<double>();
            var shape = new[] { rows, featureCount };

            // Compute mean (column sums / rows)
            var mean = engine.TensorDivideScalar(engine.ReduceSum(data, new[] { 0 }, keepDims: true), (double)rows);

            // Compute (population) standard deviation; near-zero deviations fall back to 1
            var centered = engine.TensorSubtract(data, engine.TensorBroadcastTo(mean, shape));
            var variance = engine.TensorDivideScalar(
                engine.ReduceSum(engine.TensorMultiply(centered, centered), new[] { 0 }, keepDims: false), (double)rows);
            var std = engine.TensorSqrt(variance);
            var tiny = engine.TensorLessThan(std, 1e-12);
            var ones = new Tensor<double>(new[] { featureCount });
            ones.Fill(1.0);

            _mean = mean.Reshape(new[] { featureCount }).Cast<T>();
            _std = engine.TensorWhere(tiny, ones, std).Cast<T>();
        }
    }

    /// <summary>
    /// Creates a standard scaler from pre-computed statistics.
    /// </summary>
    /// <param name="mean">The mean for each feature.</param>
    /// <param name="std">The standard deviation for each feature.</param>
    public StandardScaleTransform(T[] mean, T[] std)
    {
        if (mean is null)
        {
            throw new ArgumentNullException(nameof(mean));
        }

        if (std is null)
        {
            throw new ArgumentNullException(nameof(std));
        }

        if (mean.Length != std.Length)
        {
            throw new ArgumentException(
                $"Mean length ({mean.Length}) must match std length ({std.Length}).",
                nameof(std));
        }

        _mean = TransformTensors.FromStatistics<T>(mean);
        _std = TransformTensors.FromStatistics<T>(std);
    }

    /// <inheritdoc/>
    public bool IsFitted => _mean is not null;

    /// <inheritdoc/>
    public ITransform<T[], T[]> Fit(IReadOnlyList<T[]> samples)
    {
        if (samples is null) throw new ArgumentNullException(nameof(samples));
        return new StandardScaleTransform<T>(samples as T[][] ?? samples.ToArray());
    }

    SavedTransformStep<T> ISavedByStatistics<T>.Save()
    {
        var (mean, std) = Statistics();
        return new SavedTransformStep<T>
        {
            Kind = TransformStepKind.StandardScale,
            First = mean.ToVector(),
            Second = std.ToVector(),
        };
    }

    private (Tensor<T> Mean, Tensor<T> Std) Statistics()
        => _mean is { } first && _std is { } second
            ? (first, second)
            : throw new InvalidOperationException(
                "The transform has not learned its statistics yet. Fit it on the training samples, or give it to a data " +
                "loader and let the build do so.");

    /// <inheritdoc/>
    public T[] Apply(T[] input)
    {
        if (input is null)
        {
            throw new ArgumentNullException(nameof(input));
        }

        var (mean, std) = Statistics();
        int len = Math.Min(input.Length, mean.Length);
        var result = new T[input.Length];

        if (len > 0)
        {
            // (x - mean) / std over the first len features
            var engine = AiDotNetEngine.Current;
            var values = TransformTensors.Prefix(input, len);
            var normalized = engine.TensorDivide(
                engine.TensorSubtract(values, TransformTensors.Prefix(mean, len)),
                TransformTensors.Prefix(std, len));
            normalized.AsSpan().CopyTo(result.AsSpan(0, len));
        }

        // Features beyond the fitted statistics pass through unchanged
        Array.Copy(input, len, result, len, input.Length - len);

        return result;
    }
}
