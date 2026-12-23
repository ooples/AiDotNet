using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.DistributedTraining;

/// <summary>
/// Lets the batch normalization layers of one training step use the mean and variance of all processes' rows.
/// </summary>
/// <remarks>
/// <para>
/// Every process runs the same layers, so their exchanges meet in order. A process without rows runs none; it follows the
/// others in <see cref="FinishPass"/> and adds zero rows to each exchange.
/// </para>
/// <para>
/// A row's output depends on every process's rows through the shared statistics, so its gradient does too. Each process
/// scales what it sends by its number of scored targets, because the step weights the processes' gradients that way.
/// </para>
/// </remarks>
internal sealed class SyncBatchNormStep<T> : IDisposable
{
    [ThreadStatic]
    private static SyncBatchNormStep<T>? _current;

    private readonly ICommunicationBackend<T> _backend;
    private readonly SyncBatchNormStep<T>? _outer;
    private readonly bool _equalPasses;
    private readonly bool _someProcessIsIdle;
    private readonly int _firstWithRows;
    private readonly Action<int>? _shareBuffers;
    private long _scoredTargets;
    private bool _finished;

    private SyncBatchNormStep(ICommunicationBackend<T> backend, int passes, Action<int>? shareBuffers)
    {
        _backend = backend;
        _shareBuffers = shareBuffers;
        long[] all = CollectiveValues<T>.GatherLongs(backend, passes);
        _someProcessIsIdle = all.Contains(0L);
        _firstWithRows = Array.FindIndex(all, count => count > 0);
        _equalPasses = all.Where(count => count > 0).Distinct().Count() <= 1;
        _outer = _current;
        _current = this;
    }

    /// <summary>The step this thread is running with synchronized batch normalization, or null.</summary>
    public static SyncBatchNormStep<T>? Current => _current;

    /// <summary>Starts a step on every process; null when the coordinator does not synchronize batch normalization.</summary>
    /// <param name="coordinator">The processes of the step.</param>
    /// <param name="passes">How many forward passes this process makes in the step; 0 when it has no rows.</param>
    /// <param name="network">The network of the step. A process without rows takes its running averages from another.</param>
    public static SyncBatchNormStep<T>? Begin(
        DistributedTapeCoordinator<T>? coordinator, int passes, NeuralNetworks.NeuralNetworkBase<T>? network = null)
        => coordinator is { SyncBatchNorm: true, WorldSize: > 1 }
            ? new SyncBatchNormStep<T>(coordinator.Backend, passes, network is null
                ? null
                : root => coordinator.BroadcastBuffers(network.CollectRegisteredBuffers(), network.InvalidateLayerWeightCaches, root))
            : null;

    /// <summary>Sets how many targets the loss of the next backward pass is the mean of.</summary>
    public void SetScoredTargets(long count) => _scoredTargets = count;

    /// <summary>What a gradient of the next backward pass is multiplied by to count like the other processes'.</summary>
    public double GradientWeight
    {
        get
        {
            RequireScoredTargets();
            return _scoredTargets;
        }
    }

    /// <summary>Refuses a backward pass over a batch without scored targets, which has no gradient to share.</summary>
    public void RequireScoredTargets()
    {
        if (_scoredTargets > 0) return;
        throw new NotSupportedException(
            "With SyncBatchNorm, every batch needs at least one target that counts in the loss. Leave out batches whose " +
            "targets are all ignored.");
    }

    /// <summary>Gathers equally long values from every process, by rank.</summary>
    public Vector<T> AllGather(Vector<T> values)
    {
        if (_finished)
        {
            throw new NotSupportedException(
                "An optimizer that evaluates the loss again within a step cannot be used with SyncBatchNorm on several processes.");
        }

        if (!_equalPasses)
        {
            throw new NotSupportedException(
                "SyncBatchNorm needs the same number of accumulated batches on every process. Use data that divides evenly, " +
                "or no gradient accumulation.");
        }

        if (_someProcessIsIdle) LongestExchange(values.Length);
        return _backend.AllGather(values);
    }

    /// <summary>Ends a forward or backward pass: a process without rows takes part in the others' exchanges until then.</summary>
    public void FinishPass()
    {
        if (!_someProcessIsIdle) return;
        for (int length = LongestExchange(0); length > 0; length = LongestExchange(0))
        {
            _backend.AllGather(new Vector<T>(length));
        }
    }

    /// <summary>Ends the last backward pass of the step.</summary>
    public void Finish()
    {
        if (_finished) return;
        FinishPass();
        _finished = true;
        if (_someProcessIsIdle && _firstWithRows >= 0) _shareBuffers?.Invoke(_firstWithRows);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (ReferenceEquals(_current, this)) _current = _outer;
    }

    private int LongestExchange(int mine) => (int)CollectiveValues<T>.GatherLongs(_backend, mine).Max();
}

/// <summary>
/// Normalizes a batch with the mean and variance of every process's rows, as one differentiable step.
/// </summary>
/// <remarks>The input has the shape [outer, channels, inner]; the learned scale and shift are not part of it.</remarks>
internal sealed class SyncBatchNormFunction<T> : AutogradFunction<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private readonly SyncBatchNormStep<T> _step;
    private readonly double _epsilon;
    private Tensor<T>? _normalized;
    private Tensor<T>? _inverseDeviation;

    public SyncBatchNormFunction(SyncBatchNormStep<T> step, double epsilon)
    {
        _step = step;
        _epsilon = epsilon;
    }

    /// <summary>
    /// Normalizes a training batch with every process's rows; null when this is not a synchronized step, or when all
    /// processes together have a single value per channel.
    /// </summary>
    /// <param name="engine">The engine that computes.</param>
    /// <param name="input">The batch, with channels on axis 1 (axis 0 for an unbatched rank-3 image).</param>
    /// <param name="scale">The learned scale per channel.</param>
    /// <param name="shift">The learned shift per channel.</param>
    /// <param name="epsilon">What is added to the variance.</param>
    public static (Tensor<T> Output, Tensor<T> Mean, Tensor<T> Variance, long Count)? TryNormalize(
        IEngine engine, Tensor<T> input, Tensor<T> scale, Tensor<T> shift, double epsilon)
    {
        if (SyncBatchNormStep<T>.Current is not { } step || Training.CompiledStepRandom<T>.InNonStepForward) return null;
        int channels = scale.Length;
        int outer = input.Rank == 3 ? 1 : input.Shape[0];
        var rows = engine.Reshape(input, new[] { outer, channels, input.Length / (outer * channels) });
        var function = new SyncBatchNormFunction<T>(step, epsilon);
        function.Gather(engine, rows);
        if (function.Count <= 1) return null;

        int[] perChannel = { 1, channels, 1 };
        var scaled = engine.TensorMultiply(function.Apply(rows), engine.Reshape(scale, perChannel));
        var output = engine.Reshape(engine.TensorAdd(scaled, engine.Reshape(shift, perChannel)), input._shape);
        return (output, function.Mean, function.Variance, function.Count);
    }

    /// <summary>The values per channel on all processes.</summary>
    public long Count { get; private set; }

    /// <summary>The mean per channel over all processes.</summary>
    public Tensor<T> Mean { get; private set; } = new(new[] { 0 });

    /// <summary>The biased variance per channel over all processes.</summary>
    public Tensor<T> Variance { get; private set; } = new(new[] { 0 });

    /// <summary>
    /// Exchanges the statistics. Call once before <see cref="AutogradFunction{T}.Apply"/>; the result needs
    /// <see cref="Count"/> above 1 to be usable.
    /// </summary>
    public void Gather(IEngine engine, Tensor<T> input)
    {
        using var noGrad = new NoGradScope<T>();
        int channels = input.Shape[1];
        long count = (long)input.Shape[0] * input.Shape[2];
        var mean = engine.ReduceMean(input, new[] { 0, 2 }, keepDims: true);
        var centered = engine.TensorSubtract(input, mean);
        var squares = engine.ReduceSum(engine.TensorMultiply(centered, centered), new[] { 0, 2 }, keepDims: false);

        var mine = new Vector<T>((2 * channels) + CollectiveValues<T>.ElementsPerLong);
        Span<T> packed = mine.AsWritableSpan();
        mean.ToArray().AsSpan().CopyTo(packed);
        squares.ToArray().AsSpan().CopyTo(packed.Slice(channels));
        CollectiveValues<T>.PackLong(packed.Slice(2 * channels), count);
        Combine(_step.AllGather(mine), channels);
    }

    // Each process's own mean and squared deviations are combined, not sums of squares: those lose digits when the mean is
    // large compared to the spread.
    [AiDotNet.Attributes.ScalarKernel("Combines two host values per channel and process")]
    private void Combine(Vector<T> all, int channels)
    {
        int length = (2 * channels) + CollectiveValues<T>.ElementsPerLong;
        ReadOnlySpan<T> values = all.AsSpan();
        int processes = values.Length / length;
        var counts = new long[processes];
        long total = 0;
        for (int p = 0; p < processes; p++)
        {
            counts[p] = CollectiveValues<T>.UnpackLong(values.Slice((p * length) + (2 * channels), CollectiveValues<T>.ElementsPerLong));
            total += counts[p];
        }

        Count = total;
        if (total == 0) return;
        var mean = new T[channels];
        var variance = new T[channels];
        var inverse = new T[channels];
        for (int c = 0; c < channels; c++)
        {
            double sum = 0.0;
            for (int p = 0; p < processes; p++) sum += counts[p] * NumOps.ToDouble(values[(p * length) + c]);
            double center = sum / total;
            double squares = 0.0;
            for (int p = 0; p < processes; p++)
            {
                double distance = NumOps.ToDouble(values[(p * length) + c]) - center;
                squares += NumOps.ToDouble(values[(p * length) + channels + c]) + (counts[p] * distance * distance);
            }

            mean[c] = NumOps.FromDouble(center);
            variance[c] = NumOps.FromDouble(squares / total);
            inverse[c] = NumOps.FromDouble(1.0 / Math.Sqrt((squares / total) + _epsilon));
        }

        Mean = new Tensor<T>(new[] { channels }, new Vector<T>(mean));
        Variance = new Tensor<T>(new[] { channels }, new Vector<T>(variance));
        _inverseDeviation = new Tensor<T>(new[] { 1, channels, 1 }, new Vector<T>(inverse));
    }

    /// <inheritdoc/>
    public override Tensor<T> Forward(AutogradContext ctx, params Tensor<T>[] inputs)
    {
        var engine = AiDotNetEngine.Current;
        var inverse = _inverseDeviation ?? throw new InvalidOperationException("The statistics were not gathered.");
        var centered = engine.TensorSubtract(inputs[0], engine.Reshape(Mean, inverse._shape));
        _normalized = engine.TensorMultiply(centered, inverse);
        return _normalized;
    }

    /// <inheritdoc/>
    public override Tensor<T>?[] Backward(AutogradContext ctx, Tensor<T> gradOutput)
    {
        var engine = AiDotNetEngine.Current;
        var inverse = _inverseDeviation ?? throw new InvalidOperationException("The statistics were not gathered.");
        var normalized = _normalized ?? throw new InvalidOperationException("The forward pass has not run.");
        int channels = inverse.Shape[1];
        var sums = engine.ReduceSum(gradOutput, new[] { 0, 2 }, keepDims: false).ToArray();
        var products = engine.ReduceSum(engine.TensorMultiply(gradOutput, normalized), new[] { 0, 2 }, keepDims: false).ToArray();
        var (meanGradient, meanProduct) = ShareGradients(sums, products, channels);

        // d/dx of (x - mean) * s with mean and s taken over every process's rows.
        var gradient = engine.TensorSubtract(gradOutput, meanGradient);
        gradient = engine.TensorSubtract(gradient, engine.TensorMultiply(normalized, meanProduct));
        return new Tensor<T>?[] { engine.TensorMultiply(gradient, inverse) };
    }

    [AiDotNet.Attributes.ScalarKernel("Adds up two host values per channel and process")]
    private (Tensor<T> MeanGradient, Tensor<T> MeanProduct) ShareGradients(T[] sums, T[] products, int channels)
    {
        double weight = _step.GradientWeight;
        var mine = new Vector<T>(2 * channels);
        Span<T> packed = mine.AsWritableSpan();
        for (int c = 0; c < channels; c++)
        {
            packed[c] = NumOps.FromDouble(NumOps.ToDouble(sums[c]) * weight);
            packed[channels + c] = NumOps.FromDouble(NumOps.ToDouble(products[c]) * weight);
        }

        Vector<T> all = _step.AllGather(mine);
        ReadOnlySpan<T> values = all.AsSpan();
        var means = new T[2 * channels];
        for (int i = 0; i < means.Length; i++)
        {
            double total = 0.0;
            for (int offset = i; offset < values.Length; offset += means.Length) total += NumOps.ToDouble(values[offset]);
            means[i] = NumOps.FromDouble(total / (Count * weight));
        }

        int[] shape = { 1, channels, 1 };
        return (new Tensor<T>(shape, new Vector<T>(means.AsSpan(0, channels).ToArray())),
            new Tensor<T>(shape, new Vector<T>(means.AsSpan(channels).ToArray())));
    }
}
