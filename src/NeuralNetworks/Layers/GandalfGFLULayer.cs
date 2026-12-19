using System;
using System.Collections.Generic;
using AiDotNet.ActivationFunctions;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;

using AiDotNet.Attributes;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// GANDALF feature backbone: a stack of Gated Feature Learning Units (GFLUs), the defining
/// component of GANDALF (Joseph &amp; Raj 2022, "GANDALF: Gated Adaptive Network for Deep Automated
/// Learning of Features", section 3.1).
/// </summary>
/// <remarks>
/// <para>
/// Each stage <c>d</c> updates the running representation <c>h</c> (which starts at the input <c>x</c>) like a GRU,
/// as the authors' pytorch_tabular <c>GatedFeatureLearningUnit</c> with <c>t_softmax</c> does:
/// </para>
/// <code>
/// feature = t_softmax(M[d], relu(t[d])) * x           // learnable feature selection on the RAW input
/// z, r    = sigmoid(W_in[d](cat[feature, h]))          // update and reset gates, Linear(2F, 2F)
/// h_out   = tanh(W_out[d](cat[r * h, x]))              // candidate, Linear(2F, F)
/// h       = (1 - z) * h + z * h_out
/// </code>
/// <para>
/// <c>t_softmax(m, t) = softmax(m - max m + log(relu(m - max m + t) + 1e-8))</c> zeroes the features whose mask
/// logit sits more than <c>t</c> below the largest, so <c>t</c> is a learnable sparsity. The masks start as Beta
/// samples (one Beta(a, b) per stage, a and b uniform in [0.5, 10]) and each stage's <c>t</c> starts where 30% of
/// its features are masked out (pytorch_tabular's <c>gflu_feature_init_sparsity = 0.3</c>, <c>RSoftmax.calculate_t</c>).
/// </para>
/// <para>
/// Implemented as one composite layer held in a model's <c>Layers</c> list. The masks and sparsities are registered
/// trainable tensors and the linear sub-layers are registered via <see cref="LayerBase{T}.RegisterSubLayer"/>; the
/// forward is all tape-recorded Engine ops, so gradients reach every stage. Output: <c>[batch, numFeatures]</c>.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
// The update h <- (1-z)*h + z*h_out keeps the running representation at the input width for every stage, so the
// feature count is preserved end to end. Declared at rank 2 only: ForwardTraced reshapes to [batch, features], so a
// rank-3 input comes back out as rank 2 rather than identity, and claiming a higher rank here would be untrue.
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class GandalfGFLULayer<T> : LayerBase<T>, IShapeContract
{
    /// <summary>The fraction of features each stage's initial sparsity masks out (pytorch_tabular's default).</summary>
    private const double InitialFeatureSparsity = 0.3;
    private const double TSoftmaxEpsilon = 1e-8;

    private readonly int _numStages;
    private int _numFeatures = -1;
    private bool _built;

    private Tensor<T>[]? _maskLogits;                  // per-stage [numFeatures] feature-mask logits M[d]
    private Tensor<T>? _sparsity;                      // [numStages] t-softmax sparsities t (used as relu(t))
    private FullyConnectedLayer<T>[]? _inTransform;    // per-stage W_in: 2*numFeatures -> 2*numFeatures (z, r)
    private FullyConnectedLayer<T>[]? _outTransform;   // per-stage W_out: 2*numFeatures -> numFeatures (candidate)

    /// <summary>Initializes a GFLU stack.</summary>
    /// <param name="numFeatures">Number of input features.</param>
    /// <param name="numStages">Number of GFLU stages (GANDALF default 6).</param>
    public GandalfGFLULayer(
        [LayerState] int numFeatures,
        [LayerState] int numStages = 6)
        : base(new[] { numFeatures }, new[] { numFeatures })
    {
        if (numFeatures <= 0) throw new ArgumentOutOfRangeException(nameof(numFeatures));
        if (numStages <= 0) throw new ArgumentOutOfRangeException(nameof(numStages));
        _numStages = numStages;
        BuildComponents(numFeatures);
    }

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    private void BuildComponents(int numFeatures)
    {
        // A constant kept for the layer's lifetime: build it outside any caller's TensorArena, which would reissue
        // an engine result's buffer after Reset/Dispose.
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        // On a rebuild (fed width differs from the eager ctor build), unregister the previous
        // tensors and sub-layers before recreating: RegisterSubLayer / RegisterTrainableParameter
        // only append, so without this a width change would leave stale entries in the registry.
        if (_built)
        {
            if (_maskLogits is not null) foreach (var m in _maskLogits) UnregisterTrainableParameter(m);
            if (_sparsity is not null) UnregisterTrainableParameter(_sparsity);
            if (_inTransform is not null) foreach (var l in _inTransform) UnregisterSubLayer(l);
            if (_outTransform is not null) foreach (var l in _outTransform) UnregisterSubLayer(l);
        }

        _numFeatures = numFeatures;
        var rand = RandomSeed.HasValue
            ? RandomHelper.CreateSeededRandom(RandomSeed.Value)
            : RandomHelper.CreateSecureRandom();

        _maskLogits = new Tensor<T>[_numStages];
        _inTransform = new FullyConnectedLayer<T>[_numStages];
        _outTransform = new FullyConnectedLayer<T>[_numStages];
        var sparsities = new double[_numStages];
        var maskValues = new double[numFeatures];
        for (int s = 0; s < _numStages; s++)
        {
            // pytorch_tabular _create_feature_mask: every feature of a stage draws from one Beta(a, b), a and b
            // uniform in [0.5, 10].
            double alpha = 0.5 + 9.5 * rand.NextDouble();
            double beta = 0.5 + 9.5 * rand.NextDouble();
            for (int f = 0; f < numFeatures; f++) maskValues[f] = SampleBeta(rand, alpha, beta);
            sparsities[s] = InitialSparsity(maskValues, InitialFeatureSparsity);

            var logits = new Tensor<T>(new[] { numFeatures });
            ConversionsHelper.FromDoubles<T>(maskValues, logits.AsWritableSpan());
            _maskLogits[s] = logits;
            RegisterTrainableParameter(logits, PersistentTensorRole.Weights);

            _inTransform[s] = new FullyConnectedLayer<T>(2 * numFeatures, (IActivationFunction<T>?)null);
            _outTransform[s] = new FullyConnectedLayer<T>(numFeatures, (IActivationFunction<T>?)null);
            RegisterSubLayer(_inTransform[s]);
            RegisterSubLayer(_outTransform[s]);
        }

        _sparsity = new Tensor<T>(new[] { _numStages });
        ConversionsHelper.FromDoubles<T>(sparsities, _sparsity.AsWritableSpan());
        RegisterTrainableParameter(_sparsity, PersistentTensorRole.Weights);

        ResolveShapes(new[] { numFeatures }, new[] { numFeatures });
        _built = true;

        // Probe forward to resolve the lazy FullyConnectedLayer shapes so ParameterCount /
        // GetParameters / Clone work before any real forward.
        var probe = new Tensor<T>(new[] { 1, numFeatures });
        Forward(probe);
    }

    /// <summary>
    /// pytorch_tabular <c>RSoftmax.calculate_t</c> for one mask row: the <c>t</c> at which t-softmax zeroes the fraction
    /// <paramref name="sparsity"/> of the features, <c>-quantile(m - max m, q) + 1e-8</c> (linear interpolation, with
    /// <c>q</c> corrected for features whose <c>exp(m - max m)</c> already underflows to zero).
    /// </summary>
    internal static double InitialSparsity(ReadOnlySpan<double> maskRow, double sparsity)
    {
        int n = maskRow.Length;
        double max = double.NegativeInfinity;
        for (int f = 0; f < n; f++) if (maskRow[f] > max) max = maskRow[f];
        var shifted = new double[n];
        int zeros = 0;
        for (int f = 0; f < n; f++)
        {
            double v = maskRow[f] - max;
            if (Math.Exp(v) == 0.0) { zeros++; v = 0.0; }
            shifted[f] = v;
        }

        double zeroFraction = (double)zeros / n;
        double q = Math.Min(1.0, Math.Max(0.0, (sparsity - zeroFraction) / (1.0 - zeroFraction)));
        Array.Sort(shifted);
        double position = q * (n - 1);
        int lower = (int)Math.Floor(position);
        int upper = Math.Min(lower + 1, n - 1);
        double quantile = shifted[lower] + (position - lower) * (shifted[upper] - shifted[lower]);
        return -quantile + TSoftmaxEpsilon;
    }

    /// <summary>A Beta(alpha, beta) draw as X / (X + Y) of two Gamma draws (Marsaglia and Tsang).</summary>
    private static double SampleBeta(Random rand, double alpha, double beta)
    {
        double x = SampleGamma(rand, alpha);
        double y = SampleGamma(rand, beta);
        return x / (x + y);
    }

    private static double SampleGamma(Random rand, double shape)
    {
        if (shape < 1.0)
            return SampleGamma(rand, shape + 1.0) * Math.Pow(1.0 - rand.NextDouble(), 1.0 / shape);

        double d = shape - 1.0 / 3.0;
        double c = 1.0 / Math.Sqrt(9.0 * d);
        while (true)
        {
            double normal = Math.Sqrt(-2.0 * Math.Log(1.0 - rand.NextDouble())) * Math.Cos(2.0 * Math.PI * rand.NextDouble());
            double v = 1.0 + c * normal;
            if (v <= 0.0) continue;
            v = v * v * v;
            double u = 1.0 - rand.NextDouble();
            if (Math.Log(u) < 0.5 * normal * normal + d - d * v + d * Math.Log(v)) return d * v;
        }
    }

    /// <summary>Stage <paramref name="stage"/>'s feature mask <c>t_softmax(M[d], relu(t[d]))</c>, <c>[1, numFeatures]</c>.</summary>
    private Tensor<T> StageMask(int stage, Tensor<T> relaxedSparsity)
    {
        var logits = _maskLogits ?? throw new InvalidOperationException("The layer has not been built.");
        var row = Engine.Reshape(logits[stage], new[] { 1, _numFeatures });
        var max = Engine.ReduceMax(row, new[] { 1 }, keepDims: true, out _);                     // [1, 1]
        var shifted = Engine.TensorSubtract(row, Engine.TensorBroadcastTo(max, new[] { 1, _numFeatures }));
        var t = Engine.Reshape(Engine.TensorNarrow(relaxedSparsity, dim: 0, start: stage, length: 1), new[] { 1, 1 });
        var w = Engine.TensorAddScalar(
            Engine.ReLU(Engine.TensorAdd(shifted, Engine.TensorBroadcastTo(t, new[] { 1, _numFeatures }))),
            NumOps.FromDouble(TSoftmaxEpsilon));
        return Engine.Softmax(Engine.TensorAdd(shifted, Engine.TensorLog(w)));
    }

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        int features = input.Shape[input.Rank - 1];
        if (!_built || _numFeatures != features)
        {
            BuildLateSubLayers(() => BuildComponents(features));
        }

        int batch = features > 0 ? input.Length / features : 1;
        var x = Engine.Reshape(input, new[] { batch, _numFeatures });
        var h = x;
        var relaxed = Engine.ReLU(_sparsity ?? throw new InvalidOperationException("The layer has not been built."));
        var inTransform = _inTransform ?? throw new InvalidOperationException("The layer has not been built.");
        var outTransform = _outTransform ?? throw new InvalidOperationException("The layer has not been built.");

        for (int s = 0; s < _numStages; s++)
        {
            // Feature selection on the raw input x, every stage.
            var feature = Engine.TensorMultiply(x, StageMask(s, relaxed));                     // [batch, F]

            // Update and reset gates from [masked x, h].
            var gates = inTransform[s].Forward(Engine.TensorConcatenate(new[] { feature, h }, 1));  // [batch, 2F]
            var z = Engine.Sigmoid(Engine.TensorNarrow(gates, dim: 1, start: 0, length: _numFeatures));
            var r = Engine.Sigmoid(Engine.TensorNarrow(gates, dim: 1, start: _numFeatures, length: _numFeatures));

            // Candidate from [r * h, x], then h <- (1 - z) * h + z * h_out = h + z * (h_out - h).
            var candidate = Engine.Tanh(outTransform[s].Forward(
                Engine.TensorConcatenate(new[] { Engine.TensorMultiply(r, h), x }, 1)));   // [batch, F]
            // The explicit blend (1 - z) * h + z * candidate keeps the candidate exact when z saturates at 1, which
            // h + z * (candidate - h) loses to cancellation for large h.
            var keep = Engine.TensorAddScalar(Engine.TensorNegate(z), NumOps.One);
            h = Engine.TensorAdd(Engine.TensorMultiply(keep, h), Engine.TensorMultiply(z, candidate));
        }

        return h;
    }

    /// <inheritdoc/>
    /// <summary>
    /// GANDALF's feature importance (Joseph and Raj 2022, sec. 3.3): the per-stage feature masks
    /// (the t-softmax of the mask logits) averaged over the stages, a <c>[numFeatures]</c> distribution.
    /// </summary>
    internal Tensor<T> FeatureImportance()
    {
        var logits = _maskLogits ?? throw new InvalidOperationException("The layer has not been built.");
        var sparsity = _sparsity ?? throw new InvalidOperationException("The layer has not been built.");
        Tensor<T>? sum = null;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            var relaxed = Engine.ReLU(sparsity);
            for (int s = 0; s < logits.Length; s++)
            {
                var mask = Engine.Reshape(StageMask(s, relaxed), new[] { _numFeatures });
                sum = sum is null ? mask : Engine.TensorAdd(sum, mask);
            }

            return Engine.TensorDivideScalar(
                sum ?? throw new InvalidOperationException("The layer has no stages."), NumOps.FromDouble(logits.Length));
        }
    }

    public override void UpdateParameters(T learningRate)
    {
        // Mask logits are tape-updated (registered trainable tensors); the linear sub-layers update
        // their own parameters.
        foreach (var sub in GetSubLayers()) sub.UpdateParameters(learningRate);
    }

    /// <inheritdoc/>
    public override void ResetState()
    {
        foreach (var sub in GetSubLayers()) sub.ResetState();
    }

    /// <inheritdoc/>
    internal override Dictionary<string, string> GetMetadata()
    {
        var meta = base.GetMetadata();
        var inv = System.Globalization.CultureInfo.InvariantCulture;
        meta["NumStages"] = _numStages.ToString(inv);
        meta["NumFeatures"] = _numFeatures.ToString(inv);
        return meta;
    }
}
