using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Models.Options;
using AiDotNet.Enums;
using AiDotNet.Attributes;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;

namespace AiDotNet.Preprocessing.TimeSeries;

/// <summary>
/// Creates lagged and leading features from time series data.
/// </summary>
/// <remarks>
/// <para>
/// This transformer shifts data backward (lag) or forward (lead) in time to create
/// features representing past or future values at each time step.
/// </para>
/// <para><b>For Beginners:</b> Lagged features capture historical information:
///
/// For example, if you want to predict today's stock price:
/// - Lag 1: Yesterday's price
/// - Lag 2: Price from 2 days ago
/// - Lag 7: Price from a week ago
///
/// Lead features capture future values (useful for targets, not features):
/// - Lead 1: Tomorrow's price (what you might want to predict)
///
/// Why lag features matter:
/// - Many time series have autocorrelation (past values predict future)
/// - They help models learn temporal patterns
/// - They're the simplest form of "memory" for a model
///
/// Example:
/// Original: [100, 101, 102, 103, 104]
/// Lag-1:    [NaN, 100, 101, 102, 103]
/// Lag-2:    [NaN, NaN, 100, 101, 102]
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
public class LagLeadTransformer<T> : TimeSeriesTransformerBase<T>
{
    #region Fields

    /// <summary>
    /// The lag steps to create.
    /// </summary>
    private readonly int[] _lagSteps;

    /// <summary>
    /// The lead steps to create.
    /// </summary>
    private readonly int[] _leadSteps;

    #endregion

    #region Constructor

    /// <summary>
    /// Creates a new lag/lead transformer with the specified options.
    /// </summary>
    /// <param name="options">Configuration options, or null for defaults.</param>
    public LagLeadTransformer(TimeSeriesFeatureOptions? options = null)
        : base(options)
    {
        _lagSteps = Options.LagSteps;
        _leadSteps = Options.LeadSteps;
    }

    #endregion

    #region Properties

    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    #endregion

    #region Core Implementation

    /// <inheritdoc />
    protected override void FitCore(Tensor<T> data)
    {
        // Lag/Lead don't need to learn parameters
    }

    /// <inheritdoc />
    protected override Tensor<T> TransformCore(Tensor<T> data)
    {
        int timeSteps = GetTimeSteps(data);
        int inputFeatures = InputFeatureCount;
        int outputFeatures = OutputFeatureCount;

        if (data.Rank <= 2
            && AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && TrySnapshotInRangeSteps(timeSteps, out int[] safeLags, out int[] safeLeads))
        {
            if (typeof(T) == typeof(double))
                return TransformCoreDouble(data, timeSteps, inputFeatures, outputFeatures, safeLags, safeLeads);
            if (typeof(T) == typeof(float))
                return TransformCoreFloat(data, timeSteps, inputFeatures, outputFeatures, safeLags, safeLeads);
        }

        var output = new Tensor<T>(new[] { timeSteps, outputFeatures });
        var outSpan = output.AsWritableSpan();

        for (int t = 0; t < timeSteps; t++)
        {
            int rowOffset = t * outputFeatures;
            int outputIdx = 0;

            // Create lag features
            foreach (int lag in _lagSteps)
            {
                for (int f = 0; f < inputFeatures; f++)
                {
                    int sourceTime = t - lag;
                    T value = sourceTime >= 0
                        ? GetValue(data, sourceTime, f)
                        : GetNaN();
                    outSpan[rowOffset + outputIdx++] = value;
                }
            }

            // Create lead features
            foreach (int lead in _leadSteps)
            {
                for (int f = 0; f < inputFeatures; f++)
                {
                    int sourceTime = t + lead;
                    T value = sourceTime < timeSteps
                        ? GetValue(data, sourceTime, f)
                        : GetNaN();
                    outSpan[rowOffset + outputIdx++] = value;
                }
            }
        }

        output.MarkModified();

        return output;
    }

    /// <summary>
    /// Snapshots the lag/lead step arrays (the options arrays are caller-owned and mutable) and
    /// verifies every step keeps the unchecked typed loops inside the input rows: lags must be
    /// non-negative (so t - lag never exceeds t) and leads non-negative without int overflow for
    /// any t &lt; timeSteps. Otherwise the reference path runs, which preserves its indexer exceptions.
    /// </summary>
    private bool TrySnapshotInRangeSteps(int timeSteps, out int[] lags, out int[] leads)
    {
        lags = (int[])_lagSteps.Clone();
        leads = (int[])_leadSteps.Clone();
        for (int i = 0; i < lags.Length; i++)
        {
            if (lags[i] < 0) return false;
        }
        long maxT = Math.Max(0, timeSteps - 1);
        for (int i = 0; i < leads.Length; i++)
        {
            if (leads[i] < 0 || maxT + leads[i] > int.MaxValue) return false;
        }
        return true;
    }

    private Tensor<T> TransformCoreDouble(Tensor<T> data, int timeSteps, int inputFeatures, int outputFeatures, int[] lags, int[] leads)
    {
        var output = new Tensor<T>(new[] { timeSteps, outputFeatures });
        if (timeSteps == 0 || outputFeatures == 0) return output;

        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(output.AsWritableSpan()));

        for (int t = 0; t < timeSteps; t++)
        {
            int dstRow = t * outputFeatures;
            int outCol = 0;
            for (int li = 0; li < lags.Length; li++)
            {
                int sourceTime = t - lags[li];
                if (sourceTime >= 0)
                {
                    int srcRow = sourceTime * inputFeatures;
                    for (int f = 0; f < inputFeatures; f++)
                        Unsafe.Add(ref dst, dstRow + outCol++) = Unsafe.Add(ref src, srcRow + f);
                }
                else
                {
                    for (int f = 0; f < inputFeatures; f++)
                        Unsafe.Add(ref dst, dstRow + outCol++) = double.NaN;
                }
            }

            for (int li = 0; li < leads.Length; li++)
            {
                int sourceTime = t + leads[li];
                if (sourceTime < timeSteps)
                {
                    int srcRow = sourceTime * inputFeatures;
                    for (int f = 0; f < inputFeatures; f++)
                        Unsafe.Add(ref dst, dstRow + outCol++) = Unsafe.Add(ref src, srcRow + f);
                }
                else
                {
                    for (int f = 0; f < inputFeatures; f++)
                        Unsafe.Add(ref dst, dstRow + outCol++) = double.NaN;
                }
            }
        }
        return output;
    }

    private Tensor<T> TransformCoreFloat(Tensor<T> data, int timeSteps, int inputFeatures, int outputFeatures, int[] lags, int[] leads)
    {
        var output = new Tensor<T>(new[] { timeSteps, outputFeatures });
        if (timeSteps == 0 || outputFeatures == 0) return output;

        ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(output.AsWritableSpan()));

        for (int t = 0; t < timeSteps; t++)
        {
            int dstRow = t * outputFeatures;
            int outCol = 0;
            for (int li = 0; li < lags.Length; li++)
            {
                int sourceTime = t - lags[li];
                if (sourceTime >= 0)
                {
                    int srcRow = sourceTime * inputFeatures;
                    for (int f = 0; f < inputFeatures; f++)
                        Unsafe.Add(ref dst, dstRow + outCol++) = Unsafe.Add(ref src, srcRow + f);
                }
                else
                {
                    for (int f = 0; f < inputFeatures; f++)
                        Unsafe.Add(ref dst, dstRow + outCol++) = float.NaN;
                }
            }

            for (int li = 0; li < leads.Length; li++)
            {
                int sourceTime = t + leads[li];
                if (sourceTime < timeSteps)
                {
                    int srcRow = sourceTime * inputFeatures;
                    for (int f = 0; f < inputFeatures; f++)
                        Unsafe.Add(ref dst, dstRow + outCol++) = Unsafe.Add(ref src, srcRow + f);
                }
                else
                {
                    for (int f = 0; f < inputFeatures; f++)
                        Unsafe.Add(ref dst, dstRow + outCol++) = float.NaN;
                }
            }
        }
        return output;
    }

    /// <inheritdoc />
    protected override Tensor<T> TransformParallel(Tensor<T> data)
    {
        int timeSteps = GetTimeSteps(data);
        int inputFeatures = InputFeatureCount;
        int outputFeatures = OutputFeatureCount;

        var outArray = new T[timeSteps * outputFeatures];

        Parallel.For(0, timeSteps, t =>
        {
            int rowOffset = t * outputFeatures;
            int outputIdx = 0;

            foreach (int lag in _lagSteps)
            {
                for (int f = 0; f < inputFeatures; f++)
                {
                    int sourceTime = t - lag;
                    T value = sourceTime >= 0
                        ? GetValue(data, sourceTime, f)
                        : GetNaN();
                    outArray[rowOffset + outputIdx++] = value;
                }
            }

            foreach (int lead in _leadSteps)
            {
                for (int f = 0; f < inputFeatures; f++)
                {
                    int sourceTime = t + lead;
                    T value = sourceTime < timeSteps
                        ? GetValue(data, sourceTime, f)
                        : GetNaN();
                    outArray[rowOffset + outputIdx++] = value;
                }
            }
        });

        var output = new Tensor<T>(outArray, new[] { timeSteps, outputFeatures });

        return output;
    }

    #endregion

    #region Incremental Computation

    /// <summary>
    /// Computes lag/lead features incrementally from the circular buffer.
    /// </summary>
    protected override T[] ComputeIncrementalFeatures(IncrementalState<T> state, T[] newDataPoint)
    {
        var features = new T[OutputFeatureCount];
        int featureIdx = 0;
        int maxWindow = GetMaxWindowSize();

        // Create lag features
        foreach (int lag in _lagSteps)
        {
            for (int f = 0; f < InputFeatureCount; f++)
            {
                // state.BufferPosition is where the current value was just written
                // For lag=1, we want the value at BufferPosition - 1 (previous position)
                // For lag=k, we want the value at BufferPosition - k
                int bufferLen = state.RollingBuffer[f].Length;
                int currentPos = state.BufferPosition;
                int lagPos = (currentPos - lag + bufferLen) % bufferLen;

                // Check if we have enough history for this lag
                if (state.PointsProcessed >= lag && lag <= maxWindow)
                {
                    features[featureIdx++] = state.RollingBuffer[f][lagPos];
                }
                else
                {
                    features[featureIdx++] = GetNaN();
                }
            }
        }

        // Lead features don't make sense for incremental (we don't have future data)
        foreach (int _ in _leadSteps)
        {
            for (int f = 0; f < InputFeatureCount; f++)
            {
                features[featureIdx++] = GetNaN();
            }
        }

        return features;
    }

    #endregion

    #region Serialization

    /// <summary>
    /// Exports transformer-specific parameters for serialization.
    /// </summary>
    protected override Dictionary<string, object> ExportParameters()
    {
        return new Dictionary<string, object>
        {
            ["LagSteps"] = _lagSteps,
            ["LeadSteps"] = _leadSteps
        };
    }

    /// <summary>
    /// Imports transformer-specific parameters for validation.
    /// </summary>
    protected override void ImportParameters(Dictionary<string, object> parameters)
    {
        if (parameters.TryGetValue("LagSteps", out var lagObj))
        {
            var savedLags = lagObj switch
            {
                int[] arr => arr,
                IEnumerable<object> enumerable => enumerable.Select(x => Convert.ToInt32(x)).ToArray(),
                _ => []
            };

            if (!savedLags.SequenceEqual(_lagSteps))
            {
                throw new ArgumentException(
                    "Saved LagSteps do not match current configuration.");
            }
        }

        if (parameters.TryGetValue("LeadSteps", out var leadObj))
        {
            var savedLeads = leadObj switch
            {
                int[] arr => arr,
                IEnumerable<object> enumerable => enumerable.Select(x => Convert.ToInt32(x)).ToArray(),
                _ => []
            };

            if (!savedLeads.SequenceEqual(_leadSteps))
            {
                throw new ArgumentException(
                    "Saved LeadSteps do not match current configuration.");
            }
        }
    }

    #endregion

    #region Feature Naming

    /// <inheritdoc />
    protected override string[] GenerateFeatureNames()
    {
        var names = new List<string>();
        var inputNames = GetInputFeatureNames();
        var sep = GetSeparator();

        // Lag feature names
        foreach (int lag in _lagSteps)
        {
            foreach (string inputName in inputNames)
            {
                names.Add($"{inputName}{sep}lag{sep}{lag}");
            }
        }

        // Lead feature names
        foreach (int lead in _leadSteps)
        {
            foreach (string inputName in inputNames)
            {
                names.Add($"{inputName}{sep}lead{sep}{lead}");
            }
        }

        return [.. names];
    }

    /// <inheritdoc />
    protected override string[] GetOperationNames()
    {
        var ops = new List<string>();

        foreach (int lag in _lagSteps)
        {
            ops.Add($"lag_{lag}");
        }

        foreach (int lead in _leadSteps)
        {
            ops.Add($"lead_{lead}");
        }

        return [.. ops];
    }

    #endregion
}
