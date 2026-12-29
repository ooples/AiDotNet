using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.ComputerVision.Segmentation.PointCloud;

/// <summary>
/// Owns the parameter tensors of a Point Transformer V3 network and hands them to its modules by
/// slot, so a module never caches a tensor the owning layer may later rebind (clone, load,
/// copy-on-write sharing).
/// </summary>
internal sealed class PtContext<T>
{
    private readonly List<Tensor<T>> _created = new();
    private readonly List<PersistentTensorRole> _roles = new();
    private readonly List<(Tensor<T> Tensor, string Name)> _buffers = new();
    private readonly bool _truncatedNormalInit;

    internal PtContext(Random random, bool truncatedNormalInit)
    {
        Random = random ?? throw new ArgumentNullException(nameof(random));
        _truncatedNormalInit = truncatedNormalInit;
    }

    internal Random Random { get; }

    internal IEngine Engine => AiDotNetEngine.Current;

    internal INumericOperations<T> NumOps { get; } = MathHelper.GetNumericOperations<T>();

    /// <summary>The live parameter list of the owner; null while the network is being built.</summary>
    internal Func<IReadOnlyList<Tensor<T>>>? Live { get; set; }

    internal IReadOnlyList<Tensor<T>> Created => _created;

    internal IReadOnlyList<PersistentTensorRole> Roles => _roles;

    internal IReadOnlyList<(Tensor<T> Tensor, string Name)> Buffers => _buffers;

    internal Tensor<T> this[int slot] => Live is null ? _created[slot] : Live()[slot];

    internal int Add(Tensor<T> tensor, PersistentTensorRole role)
    {
        _created.Add(tensor);
        _roles.Add(role);
        return _created.Count - 1;
    }

    internal void AddBuffer(Tensor<T> tensor, string name) => _buffers.Add((tensor, name));

    internal int NextSeed() => Random.Next();

    /// <summary>
    /// PTv3 m1 keeps PyTorch's default <c>nn.Linear</c> / spconv initialisation, U(-1/sqrt(fan_in),
    /// 1/sqrt(fan_in)); the Sonata backbone (m2) and its heads use <c>trunc_normal_(std=0.02)</c>
    /// with zero biases.
    /// </summary>
    internal void InitializeWeight(Tensor<T> weight, int fanIn)
    {
        if (_truncatedNormalInit)
        {
            // trunc_normal_ cuts at +-2 absolute; at std 0.02 that is 100 sigma, so a plain normal is the same draw.
            Engine.TensorNormalInPlace(weight, 0.0, 0.02, NextSeed());
            return;
        }

        double bound = 1.0 / Math.Sqrt(Math.Max(1, fanIn));
        Engine.TensorUniformInPlace(weight, -bound, bound, NextSeed());
    }

    internal void InitializeBias(Tensor<T> bias, int fanIn)
    {
        if (_truncatedNormalInit) return;
        double bound = 1.0 / Math.Sqrt(Math.Max(1, fanIn));
        Engine.TensorUniformInPlace(bias, -bound, bound, NextSeed());
    }
}

/// <summary><c>nn.Linear</c>: <c>y = x W + b</c> with <c>W</c> stored <c>[in, out]</c>.</summary>
internal sealed class PtLinear<T>
{
    private readonly PtContext<T> _ctx;
    private readonly int _weight;
    private readonly int _bias;

    internal PtLinear(PtContext<T> ctx, int inputSize, int outputSize, bool bias = true, int? fanIn = null)
    {
        _ctx = ctx;
        InputSize = inputSize;
        OutputSize = outputSize;
        int fan = fanIn ?? inputSize;
        var w = new Tensor<T>(new[] { inputSize, outputSize });
        ctx.InitializeWeight(w, fan);
        _weight = ctx.Add(w, PersistentTensorRole.Weights);
        _bias = -1;
        if (bias)
        {
            var b = new Tensor<T>(new[] { outputSize });
            ctx.InitializeBias(b, fan);
            _bias = ctx.Add(b, PersistentTensorRole.Biases);
        }
    }

    internal int InputSize { get; }

    internal int OutputSize { get; }

    internal Tensor<T> Weight => _ctx[_weight];

    internal Tensor<T>? Bias => _bias >= 0 ? _ctx[_bias] : null;

    internal Tensor<T> Forward(Tensor<T> x) => _ctx.Engine.FusedLinear(x, Weight, Bias, FusedActivationType.None);

    internal Tensor<T> ProjectWithoutBias(Tensor<T> x) => _ctx.Engine.FusedLinear(x, Weight, null, FusedActivationType.None);

    internal Tensor<T> ProjectShift(Tensor<T> shift) => Forward(_ctx.Engine.Reshape(shift, new[] { 1, InputSize }));
}

/// <summary>A per-point normalisation over the channel axis.</summary>
internal abstract class PtNorm<T>
{
    /// <summary>Pointcept projects, optionally max-pools, then normalizes. A per-channel bias commutes
    /// with cell maxima. For batch statistics, carry it separately into the centering operation.</summary>
    internal Tensor<T> Project(PtLinear<T> projection, Tensor<T> x, bool training,
        PaddedPointCloudLevel<T>? level = null, Func<Tensor<T>, Tensor<T>>? pool = null, Tensor<T>? inputShift = null)
    {
        if (training && this is PtBatchNorm<T> batch && projection.Bias is { } bias)
        {
            var values = projection.ProjectWithoutBias(x);
            // W(x + a) + b = Wx + (Wa + b). Both the running mean and a singleton read the complete offset.
            var shift = inputShift is null ? bias : projection.ProjectShift(inputShift);
            return batch.NormalizeProjection(pool is null ? values : pool(values), shift, level);
        }

        var projected = projection.Forward(x);
        if (pool is not null) projected = pool(projected);
        return level is null ? Forward(projected, training) : ForwardPadded(projected, level);
    }

    internal abstract Tensor<T> Forward(Tensor<T> x, bool training);

    /// <summary>The training forward over a padded level: only its real rows count.</summary>
    internal abstract Tensor<T> ForwardPadded(Tensor<T> x, PaddedPointCloudLevel<T> level);
}

/// <summary><c>nn.LayerNorm(channels)</c>, eps 1e-5.</summary>
internal sealed class PtLayerNorm<T> : PtNorm<T>
{
    private readonly PtContext<T> _ctx;
    private readonly int _gamma;
    private readonly int _beta;

    internal PtLayerNorm(PtContext<T> ctx, int channels)
    {
        _ctx = ctx;
        var gamma = new Tensor<T>(new[] { channels });
        gamma.Fill(ctx.NumOps.One);
        _gamma = ctx.Add(gamma, PersistentTensorRole.NormalizationParams);
        _beta = ctx.Add(new Tensor<T>(new[] { channels }), PersistentTensorRole.NormalizationParams);
    }

    internal override Tensor<T> Forward(Tensor<T> x, bool training)
        => _ctx.Engine.TensorLayerNorm(x, _ctx[_gamma], _ctx[_beta], 1e-5);

    /// <remarks>Each row is normalised by itself, so padding cannot reach a real one.</remarks>
    internal override Tensor<T> ForwardPadded(Tensor<T> x, PaddedPointCloudLevel<T> level) => Forward(x, true);
}

/// <summary>
/// <c>nn.BatchNorm1d(channels, eps=1e-3, momentum=0.01)</c> over the points, as PTv3 m1 uses in its
/// stem, pooling and unpooling.
/// </summary>
internal sealed class PtBatchNorm<T> : PtNorm<T>
{
    private const double Epsilon = 1e-3;
    private const double Momentum = 0.01;
    private readonly PtContext<T> _ctx;
    private readonly int _gamma;
    private readonly int _beta;
    private readonly Tensor<T> _runningMean;
    private readonly Tensor<T> _runningVariance;

    internal PtBatchNorm(PtContext<T> ctx, int channels, string name)
    {
        _ctx = ctx;
        var gamma = new Tensor<T>(new[] { channels });
        gamma.Fill(ctx.NumOps.One);
        _gamma = ctx.Add(gamma, PersistentTensorRole.NormalizationParams);
        _beta = ctx.Add(new Tensor<T>(new[] { channels }), PersistentTensorRole.NormalizationParams);
        _runningMean = new Tensor<T>(new[] { channels });
        _runningVariance = new Tensor<T>(new[] { channels });
        _runningVariance.Fill(ctx.NumOps.One);
        ctx.AddBuffer(_runningMean, name + ".running_mean");
        ctx.AddBuffer(_runningVariance, name + ".running_var");
    }

    internal override Tensor<T> Forward(Tensor<T> x, bool training)
    {
        var engine = _ctx.Engine;
        var ops = _ctx.NumOps;
        int count = x.Shape[0];
        if (training && count > 1)
        {
            Tensor<T> output;
            Tensor<T> mean;
            Tensor<T> variance;
            if (AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive)
            {
                var inputShape = x.Shape.ToArray();
                int ch = inputShape[1];
                mean = engine.ReduceMean(x, new[] { 0 }, keepDims: false);
                var centered = engine.TensorSubtract(
                    x,
                    engine.TensorBroadcastTo(engine.Reshape(mean, new[] { 1, ch }), inputShape));
                variance = engine.ReduceMean(engine.TensorMultiply(centered, centered), new[] { 0 }, keepDims: false);
                var invStd = engine.TensorReciprocal(engine.TensorSqrt(engine.TensorAddScalar(variance, ops.FromDouble(Epsilon))));
                var norm = engine.TensorMultiply(
                    centered,
                    engine.TensorBroadcastTo(engine.Reshape(invStd, new[] { 1, ch }), inputShape));
                output = engine.TensorAdd(
                    engine.TensorMultiply(norm, engine.TensorBroadcastTo(engine.Reshape(_ctx[_gamma], new[] { 1, ch }), inputShape)),
                    engine.TensorBroadcastTo(engine.Reshape(_ctx[_beta], new[] { 1, ch }), inputShape));
            }
            else
            {
                output = engine.BatchNorm(x, _ctx[_gamma], _ctx[_beta], Epsilon, out mean, out variance);
            }
            using (new NoGradScope<T>())
            {
                // PyTorch: running = (1 - momentum) * running + momentum * batch, with the unbiased variance.
                engine.TensorMultiplyScalarInPlace(_runningMean, ops.FromDouble(1.0 - Momentum));
                engine.TensorAddInPlace(_runningMean, engine.TensorMultiplyScalar(mean, ops.FromDouble(Momentum)));
                engine.TensorMultiplyScalarInPlace(_runningVariance, ops.FromDouble(1.0 - Momentum));
                double unbiased = Momentum * count / (count - 1.0);
                engine.TensorAddInPlace(_runningVariance, engine.TensorMultiplyScalar(variance, ops.FromDouble(unbiased)));
            }

            return output;
        }

        return ForwardWithRunningStatistics(x);
    }

    /// <summary>
    /// The training forward with the mean and variance taken over the level's real rows, as weighted sums, and the
    /// running statistics advanced by them. The weights and the unbiasing factor are tensors of the step, so a plan
    /// compiled for one row count serves the others.
    /// </summary>
    internal override Tensor<T> ForwardPadded(Tensor<T> x, PaddedPointCloudLevel<T> level)
        => NormalizeProjection(x, null, level);

    internal Tensor<T> NormalizeProjection(Tensor<T> x, Tensor<T>? bias, PaddedPointCloudLevel<T>? level)
    {
        var engine = _ctx.Engine;
        var ops = _ctx.NumOps;
        var shape = x.Shape.ToArray();
        var row = new[] { 1, shape[1] };
        var channels = new[] { shape[1] };
        var count = level?.Count ?? shape[0];
        var shift = bias is null ? null : engine.Reshape(bias, row);
        var projected = shift is null ? x : engine.TensorAdd(x, engine.TensorBroadcastTo(shift, shape));
        // A single point still needs the learned offset and uses the saved statistics.
        if (count <= 1) return ForwardWithRunningStatistics(projected);
        var weights = level is null ? null : engine.TensorBroadcastTo(level.RowWeights, shape);
        Tensor<T> Average(Tensor<T> values) => weights is null
            ? engine.ReduceMean(values, new[] { 0 }, keepDims: true)
            : engine.ReduceSum(engine.TensorMultiply(values, weights), new[] { 0 }, true);
        // mean(Wx + b) = mean(Wx) + b. Both paths reduce exactly opposite adjoints for b.
        // Reducing an already shifted tensor instead leaves a rounding residual that Adam can amplify.
        var mean = Average(x);
        if (shift is not null) mean = engine.TensorAdd(mean, shift);
        var centered = engine.TensorSubtract(projected, engine.TensorBroadcastTo(mean, shape));
        var variance = Average(engine.TensorMultiply(centered, centered));
        var inverseStd = engine.TensorReciprocal(engine.TensorSqrt(engine.TensorAddScalar(variance, ops.FromDouble(Epsilon))));
        var normalized = engine.TensorMultiply(centered, engine.TensorBroadcastTo(inverseStd, shape));
        var output = engine.TensorAdd(
            engine.TensorMultiply(normalized, engine.TensorBroadcastTo(engine.Reshape(_ctx[_gamma], row), shape)),
            engine.TensorBroadcastTo(engine.Reshape(_ctx[_beta], row), shape));
        if (AiDotNet.Training.CompiledStepRandom<T>.InNonStepForward) return output;

        using (new NoGradScope<T>())
        {
            engine.TensorMultiplyScalarInPlace(_runningMean, ops.FromDouble(1.0 - Momentum));
            engine.TensorAddInPlace(_runningMean,
                engine.TensorMultiplyScalar(engine.Reshape(mean, channels), ops.FromDouble(Momentum)));
            engine.TensorMultiplyScalarInPlace(_runningVariance, ops.FromDouble(1.0 - Momentum));
            var flatVariance = engine.Reshape(variance, channels);
            var unbiased = level is null
                ? engine.TensorMultiplyScalar(flatVariance, ops.FromDouble((double)count / (count - 1)))
                : engine.TensorMultiply(flatVariance, engine.TensorBroadcastTo(level.Unbiasing, channels));
            engine.TensorAddInPlace(_runningVariance, engine.TensorMultiplyScalar(unbiased, ops.FromDouble(Momentum)));
        }

        return output;
    }

    // Inference (and a single-point training batch, whose variance is undefined): running statistics.
    private Tensor<T> ForwardWithRunningStatistics(Tensor<T> x)
    {
        var engine = _ctx.Engine;
        var ops = _ctx.NumOps;
        var shape = x.Shape.ToArray();
        var std = engine.TensorSqrt(engine.TensorAddScalar(_runningVariance, ops.FromDouble(Epsilon)));
        var scale = engine.TensorDivide(_ctx[_gamma], std);
        var shift = engine.TensorSubtract(_ctx[_beta], engine.TensorMultiply(_runningMean, scale));
        var scaled = engine.TensorMultiply(x, engine.TensorBroadcastTo(engine.Reshape(scale, new[] { 1, shape[1] }), shape));
        return engine.TensorAdd(scaled, engine.TensorBroadcastTo(engine.Reshape(shift, new[] { 1, shape[1] }), shape));
    }
}

/// <summary>
/// spconv's <c>SubMConv3d</c>: a cubic sparse convolution evaluated only at occupied voxels, as a
/// gather of the <c>k^3</c> neighbours followed by one matrix multiply.
/// </summary>
internal sealed class PtSubmanifoldConv<T>
{
    private readonly PtContext<T> _ctx;
    private readonly PtLinear<T> _kernel;

    internal PtSubmanifoldConv(PtContext<T> ctx, int inputChannels, int outputChannels, int kernelSize, bool bias)
    {
        _ctx = ctx;
        KernelSize = kernelSize;
        InputChannels = inputChannels;
        int volume = kernelSize * kernelSize * kernelSize;
        _kernel = new PtLinear<T>(ctx, volume * inputChannels, outputChannels, bias, volume * inputChannels);
    }

    internal int KernelSize { get; }

    internal int InputChannels { get; }

    internal Tensor<T> Forward(PointCloudLevel<T> level, Tensor<T> x)
    {
        var engine = _ctx.Engine;
        int count = level.Count;
        int volume = KernelSize * KernelSize * KernelSize;
        var table = level.NeighbourTable(KernelSize);
        // Row `count` is the zero row empty voxels gather.
        var padded = engine.TensorConcatenate(new[] { x, new Tensor<T>(new[] { 1, InputChannels }) }, 0);
        var gathered = engine.TensorIndexSelect(padded, new Tensor<int>(table, new[] { table.Length }), 0);
        var patches = engine.Reshape(gathered, new[] { count, volume * InputChannels });
        return _kernel.Forward(patches);
    }

    /// <summary>The same convolution over a padded level, whose padded rows and empty voxels gather the zero row.</summary>
    internal Tensor<T> ForwardPadded(PaddedPointCloudLevel<T> level, Tensor<T> x)
    {
        var engine = _ctx.Engine;
        var padded = engine.TensorConcatenate(new[] { x, level.ZeroRow(InputChannels) }, 0);
        var gathered = engine.TensorIndexSelect(padded, level.Neighbours(KernelSize), 0);
        return _kernel.Forward(engine.Reshape(gathered,
            new[] { level.Rows, KernelSize * KernelSize * KernelSize * InputChannels }));
    }
}

/// <summary>Shared tensor helpers for the PTv3 modules.</summary>
internal static class PtOps
{
    internal static Tensor<int> Indices(int[] values) => new(values, new[] { values.Length });

    /// <summary>
    /// timm's <c>DropPath</c> on a <c>[points, channels]</c> feature: Pointcept applies it to
    /// <c>point.feat</c>, so each POINT's residual branch is dropped with probability <paramref name="rate"/>
    /// and the kept ones are scaled by <c>1 / (1 - rate)</c>.
    /// </summary>
    internal static Tensor<T> DropPath<T>(PtContext<T> ctx, Tensor<T> x, double rate, bool training)
    {
        if (!training || rate <= 0.0) return x;
        var engine = ctx.Engine;
        double keep = 1.0 - rate;
        var shape = x.Shape.ToArray();
        var mask = new Tensor<T>(new[] { shape[0], 1 });
        engine.TensorBernoulliInPlace(mask, keep, ctx.NextSeed());
        var scaled = engine.TensorMultiplyScalar(mask, ctx.NumOps.FromDouble(1.0 / keep));
        return engine.TensorMultiply(x, engine.TensorBroadcastTo(scaled, shape));
    }

    /// <summary>
    /// The factors <see cref="DropPath{T}"/> would multiply <paramref name="rows"/> rows by, from the same draw; null
    /// when it would draw nothing.
    /// </summary>
    internal static double[]? DropPathFactors<T>(PtContext<T> ctx, int rows, double rate)
    {
        if (rate <= 0.0) return null;
        double keep = 1.0 - rate;
        var mask = new Tensor<T>(new[] { rows, 1 });
        ctx.Engine.TensorBernoulliInPlace(mask, keep, ctx.NextSeed());
        var factors = PointCloudLeaves.ReadDoubles(mask);
        for (int i = 0; i < factors.Length; i++) factors[i] *= 1.0 / keep;
        return factors;
    }

    /// <summary>Drop path with factors drawn before the step.</summary>
    internal static Tensor<T> Scale<T>(IEngine engine, Tensor<T> x, Tensor<T>? factors)
        => factors is null ? x : engine.TensorMultiply(x, engine.TensorBroadcastTo(factors, x.Shape.ToArray()));

    /// <summary>Row-wise broadcast of a <c>[1, C]</c> or <c>[N, 1]</c> tensor to <paramref name="shape"/>.</summary>
    internal static Tensor<T> Broadcast<T>(IEngine engine, Tensor<T> x, int[] shape) => engine.TensorBroadcastTo(x, shape);
}
