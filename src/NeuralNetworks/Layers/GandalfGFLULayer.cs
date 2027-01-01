using System;
using System.Collections.Generic;
using System.IO;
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
/// its features are masked out (pytorch_tabular's <c>gflu_feature_init_sparsity</c>, <c>RSoftmax.calculate_t</c>).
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
    private const double TSoftmaxEpsilon = 1e-8;

    private readonly int _numFeatures;
    private readonly int _numStages;
    private readonly double _dropoutRate;
    private readonly double _initialFeatureSparsity;
    private readonly bool _learnSparsity;

    private readonly Tensor<T>[] _maskLogits;            // per-stage [numFeatures] feature-mask logits M[d]
    // Not readonly: loading and cloning can't rebind a readonly field, so a copy would keep its own random sparsities.
    private Tensor<T>? _sparsity;                        // [numStages] t-softmax sparsities t (used as relu(t))
    [Buffer]
    private readonly Tensor<T>? _fixedSparsity;          // the same, when training leaves them alone
    private readonly DenseLayer<T>[] _inTransform;       // per-stage W_in: 2*numFeatures -> 2*numFeatures (z, r)
    private readonly DenseLayer<T>[] _outTransform;      // per-stage W_out: 2*numFeatures -> numFeatures (candidate)
    private readonly DropoutLayer<T>? _dropout;

    /// <summary>Initializes a GFLU stack.</summary>
    /// <param name="numFeatures">Number of input features.</param>
    /// <param name="numStages">Number of GFLU stages (GANDALF default 6).</param>
    /// <param name="dropoutRate">Dropout after every stage.</param>
    /// <param name="initialFeatureSparsity">The fraction of the features each stage ignores at the start.</param>
    /// <param name="learnSparsity">Whether training changes how many features a stage ignores.</param>
    public GandalfGFLULayer(
        [LayerState] int numFeatures,
        [LayerState] int numStages = 6,
        [LayerState] double dropoutRate = 0.0,
        [LayerState] double initialFeatureSparsity = 0.3,
        [LayerState] bool learnSparsity = true)
        : base(new[] { numFeatures }, new[] { numFeatures })
    {
        if (numFeatures <= 0) throw new ArgumentOutOfRangeException(nameof(numFeatures));
        if (numStages <= 0) throw new ArgumentOutOfRangeException(nameof(numStages));
        if (!(dropoutRate >= 0 && dropoutRate < 1))
            throw new ArgumentOutOfRangeException(nameof(dropoutRate), dropoutRate, "A dropout rate is at least 0 and below 1.");
        if (!(initialFeatureSparsity >= 0 && initialFeatureSparsity <= 1))
            throw new ArgumentOutOfRangeException(nameof(initialFeatureSparsity), initialFeatureSparsity, "Must be from 0 to 1.");
        _numFeatures = numFeatures;
        _numStages = numStages;
        _dropoutRate = dropoutRate;
        _initialFeatureSparsity = initialFeatureSparsity;
        _learnSparsity = learnSparsity;

        var rand = RandomSeed.HasValue
            ? RandomHelper.CreateSeededRandom(RandomSeed.Value)
            : RandomHelper.CreateSecureRandom();
        _maskLogits = new Tensor<T>[numStages];
        _inTransform = new DenseLayer<T>[numStages];
        _outTransform = new DenseLayer<T>[numStages];
        var sparsities = new double[numStages];
        var maskValues = new double[numFeatures];
        for (int s = 0; s < numStages; s++)
        {
            // pytorch_tabular _create_feature_mask: every feature of a stage draws from one Beta(a, b), a and b
            // uniform in [0.5, 10].
            double alpha = 0.5 + 9.5 * rand.NextDouble();
            double beta = 0.5 + 9.5 * rand.NextDouble();
            for (int f = 0; f < numFeatures; f++) maskValues[f] = SampleBeta(rand, alpha, beta);
            sparsities[s] = InitialSparsity(maskValues, initialFeatureSparsity);

            _maskLogits[s] = new Tensor<T>(new[] { numFeatures });
            ConversionsHelper.FromDoubles<T>(maskValues, _maskLogits[s].AsWritableSpan());
            RegisterTrainableParameter(_maskLogits[s], PersistentTensorRole.Weights);
            _inTransform[s] = Linear(2 * numFeatures);
            _outTransform[s] = Linear(numFeatures);
            RegisterSubLayer(_inTransform[s]);
            RegisterSubLayer(_outTransform[s]);
        }

        var initial = new Tensor<T>(new[] { numStages });
        ConversionsHelper.FromDoubles<T>(sparsities, initial.AsWritableSpan());
        if (learnSparsity)
        {
            _sparsity = initial;
            RegisterTrainableParameter(_sparsity, PersistentTensorRole.Weights);
        }
        else
        {
            _fixedSparsity = initial;
            RegisterBuffer(_fixedSparsity, "fixedSparsity");
        }
        if (dropoutRate > 0)
        {
            _dropout = new DropoutLayer<T>(dropoutRate);
            RegisterSubLayer(_dropout);
        }

        DenseLayer<T> Linear(int width)
        {
            var layer = new DenseLayer<T>(width, (IActivationFunction<T>)new IdentityActivation<T>(),
                new TorchDefaultInitializationStrategy<T>(), BiasMode.Always);
            layer.ResolveFromShape(new[] { 2 * numFeatures });
            return layer;
        }
    }

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    private Tensor<T> Sparsity => _sparsity ?? _fixedSparsity ?? throw new InvalidOperationException("The layer has no sparsities.");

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

    /// <summary>The number of stages.</summary>
    internal int StageCount => _numStages;

    /// <inheritdoc/>
    /// <remarks>
    /// An earlier version held both projections of a stage as [outputs, inputs]. A <see cref="DenseLayer{T}"/> holds them as
    /// [inputs, outputs]. Nothing else about the calculation differs, so such a file gives the same answers.
    /// </remarks>
    internal override ParameterLayoutNode TranslateParameterLayout(ParameterLayoutNode layout)
        => !HasTransposedProjections(layout) ? layout : layout.WithChildren(layout.Children.Select((child, index) =>
            index < 2 * _numStages
                ? child.WithTensorShapes(new[] { new[] { child.TensorShapes[0][1], child.TensorShapes[0][0] }, child.TensorShapes[1] })
                : child).ToArray());

    /// <inheritdoc/>
    private protected override void ConvertRestoredValues(ParameterLayoutNode saved)
    {
        if (!HasTransposedProjections(saved)) return;
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        foreach (var projection in _inTransform.Concat(_outTransform))
        {
            var tensors = projection.GetTrainableParameters();
            Tensor<T> weights = tensors[0], biases = tensors[1];
            var stored = new Tensor<T>(new[] { weights.Shape[1], weights.Shape[0] }, weights.ToVector());
            projection.SetParameters(Vector<T>.Concatenate(new List<Vector<T>>
            {
                Engine.TensorTranspose(stored).Contiguous().ToVector(), biases.ToVector()
            }));
        }
    }

    // Whether a file holds the projections as [outputs, inputs]. The gate matrix is square and can't show its orientation, but
    // the candidate matrix of the same stage can. Every tensor must fit: still older stages were calculated differently, and
    // some of their shapes are the same.
    private bool HasTransposedProjections(ParameterLayoutNode layout)
    {
        var stages = Enumerable.Range(0, _numStages);
        bool Holds(ParameterLayoutNode node, params int[][] shapes)
            => node.TensorShapes.Length == shapes.Length && node.TensorShapes.Zip(shapes, (a, b) => a.SequenceEqual(b)).All(same => same);
        bool HasStages(Func<int, int[]> candidate) => layout.Children.Length >= 2 * _numStages && stages.All(stage =>
            Holds(layout.Children[2 * stage], new[] { 2 * _numFeatures, 2 * _numFeatures }, new[] { 2 * _numFeatures })
            && Holds(layout.Children[2 * stage + 1], candidate(2 * _numFeatures), new[] { _numFeatures }));

        if (HasStages(inputs => new[] { inputs, _numFeatures })) return false;
        // The masks of the stages, then the sparsities, which that version always trained.
        var own = stages.Select(_ => new[] { _numFeatures }).Concat(new[] { new[] { _numStages } }).ToArray();
        if (HasStages(inputs => new[] { _numFeatures, inputs }) && Holds(layout, own)) return true;
        throw new InvalidDataException(
            $"The saved GandalfGFLULayer doesn't have the tensors of {_numStages} stages with {_numFeatures} features. It was saved by "
            + "an earlier version that calculated the stages differently, or the file is damaged. Train the network again, or load "
            + "the file with the version of AiDotNet that saved it.");
    }

    /// <summary>
    /// Differentiable row max of a <c>[1, numFeatures]</c> tensor via a binary tree of
    /// <c>max(a, b) = b + relu(a - b)</c> so compiled training plans propagate gradients through the
    /// maximum identically to eager execution (compiled <c>ReduceMax</c> currently drops its backward gradient).
    /// </summary>
    private Tensor<T> RowMax(Tensor<T> row)
    {
        var cur = row;
        int len = _numFeatures;
        while (len > 1)
        {
            int half = len / 2;
            var left = Engine.TensorNarrow(cur, dim: 1, start: 0, length: half);
            var right = Engine.TensorNarrow(cur, dim: 1, start: half, length: half);
            var pairMax = Engine.TensorAdd(right, Engine.ReLU(Engine.TensorSubtract(left, right)));
            if ((len & 1) != 0)
            {
                var tail = Engine.TensorNarrow(cur, dim: 1, start: 2 * half, length: 1);
                cur = Engine.TensorConcatenate(new[] { pairMax, tail }, 1);
                len = half + 1;
            }
            else
            {
                cur = pairMax;
                len = half;
            }
        }

        return cur;
    }

    /// <summary>Stage <paramref name="stage"/>'s feature mask <c>t_softmax(M[d], relu(t[d]))</c>, <c>[1, numFeatures]</c>.</summary>
    private Tensor<T> StageMask(int stage, Tensor<T> relaxedSparsity)
    {
        var row = Engine.Reshape(_maskLogits[stage], new[] { 1, _numFeatures });
        var max = RowMax(row);                                                                    // [1, 1]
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
        if (input.Shape[input.Rank - 1] != _numFeatures)
            throw new ArgumentException(
                $"Expected {_numFeatures} features per row; got [{string.Join(", ", input.Shape.ToArray())}].", nameof(input));
        var x = Engine.Reshape(input, new[] { input.Length / _numFeatures, _numFeatures });
        var h = x;
        var relaxed = Engine.ReLU(Sparsity);

        for (int s = 0; s < _numStages; s++)
        {
            // Feature selection on the raw input x, every stage.
            var feature = Engine.TensorMultiply(x, StageMask(s, relaxed));                     // [batch, F]

            // Update and reset gates from [masked x, h].
            var gates = _inTransform[s].Forward(Engine.TensorConcatenate(new[] { feature, h }, 1));  // [batch, 2F]
            var z = Engine.Sigmoid(Engine.TensorNarrow(gates, dim: 1, start: 0, length: _numFeatures));
            var r = Engine.Sigmoid(Engine.TensorNarrow(gates, dim: 1, start: _numFeatures, length: _numFeatures));

            // Candidate from [r * h, x], then h <- (1 - z) * h + z * h_out = h + z * (h_out - h).
            var candidate = Engine.Tanh(_outTransform[s].Forward(
                Engine.TensorConcatenate(new[] { Engine.TensorMultiply(r, h), x }, 1)));   // [batch, F]
            // The explicit blend (1 - z) * h + z * candidate keeps the candidate exact when z saturates at 1, which
            // h + z * (candidate - h) loses to cancellation for large h.
            var keep = Engine.TensorAddScalar(Engine.TensorNegate(z), NumOps.One);
            h = Engine.TensorAdd(Engine.TensorMultiply(keep, h), Engine.TensorMultiply(z, candidate));
            if (_dropout is not null) h = _dropout.Forward(h);
        }

        return h;
    }

    /// <summary>
    /// GANDALF's feature importance (Joseph and Raj 2022, sec. 3.3): the feature masks (the t-softmax of the mask logits)
    /// summed over the stages, <c>[numFeatures]</c>.
    /// </summary>
    internal Tensor<T> FeatureImportance()
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var relaxed = Engine.ReLU(Sparsity);
        var sum = StageMask(0, relaxed);
        for (int s = 1; s < _numStages; s++) sum = Engine.TensorAdd(sum, StageMask(s, relaxed));
        return Engine.Reshape(sum, new[] { _numFeatures });
    }

    /// <inheritdoc/>
    public override void ResetState()
    {
        foreach (var sub in GetSubLayers()) sub.ResetState();
    }
}
