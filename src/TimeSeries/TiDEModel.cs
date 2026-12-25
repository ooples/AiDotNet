using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

using AiDotNet.Models.Parameters;

namespace AiDotNet.TimeSeries;

/// <summary>
/// TiDE — Time-series Dense Encoder (Das et al., TMLR 2023). A pure-MLP forecaster: a dense residual encoder maps the
/// lookback window to a latent, a dense residual decoder expands it into a vector for every one of the H horizon
/// steps, a temporal decoder shared across the steps maps each vector to its forecast, and a global linear residual
/// maps the window straight to the H outputs. Despite using no attention it matches or beats transformers on
/// long-horizon benchmarks at far lower cost.
/// </summary>
/// <remarks>
/// <para>
/// The layout is the reference implementation's (Darts <c>TiDEModel</c>) for a univariate series without covariates
/// and with its defaults: one encoder and one decoder residual block (Dense-ReLU-Dense-Dropout plus a linear skip,
/// no layer norm), the temporal decoder residual block, and the lookback skip. It trains with Adam on the mean
/// squared error of every horizon step, with exact hand-written gradients.
/// </para>
/// </remarks>
/// <typeparam name="T">Numeric type (float/double).</typeparam>
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Long-term Forecasting with TiDE: Time-series Dense Encoder", "https://arxiv.org/abs/2304.08424", Year = 2023, Authors = "Abhimanyu Das, Weihao Kong, Andrew Leach, Shaan Mathur, Rajat Sen, Rose Yu")]
public partial class TiDEModel<T> : TimeSeriesModelBase<T>
{
    private readonly TiDEOptions<T> _options;
    private readonly Random _random;
    private readonly int _l;      // lookback L
    private readonly int _h;      // hidden width of the encoder and decoder
    private readonly int _horizon; // H
    private readonly int _p;      // decoder output width per step
    private readonly int _ht;     // temporal decoder hidden width

    // Every weight is stored [in, out] and applied as x @ W + b, as torch.nn.Linear's weight transposed.
    // Encoder residual block, L -> h.
    [TrainableParameter] private readonly Tensor<T> _encW1; // [L, h]
    [TrainableParameter] private readonly Tensor<T> _encB1; // [h]
    [TrainableParameter] private readonly Tensor<T> _encW2; // [h, h]
    [TrainableParameter] private readonly Tensor<T> _encB2; // [h]
    [TrainableParameter] private readonly Tensor<T> _encWs; // [L, h]
    [TrainableParameter] private readonly Tensor<T> _encBs; // [h]
    // Decoder residual block, h -> H p.
    [TrainableParameter] private readonly Tensor<T> _decW1; // [h, h]
    [TrainableParameter] private readonly Tensor<T> _decB1; // [h]
    [TrainableParameter] private readonly Tensor<T> _decW2; // [h, H p]
    [TrainableParameter] private readonly Tensor<T> _decB2; // [H p]
    [TrainableParameter] private readonly Tensor<T> _decWs; // [h, H p]
    [TrainableParameter] private readonly Tensor<T> _decBs; // [H p]
    // Temporal decoder residual block, p -> 1, shared by the H steps.
    [TrainableParameter] private readonly Tensor<T> _tmpW1; // [p, ht]
    [TrainableParameter] private readonly Tensor<T> _tmpB1; // [ht]
    [TrainableParameter] private readonly Tensor<T> _tmpW2; // [ht, 1]
    [TrainableParameter] private readonly Tensor<T> _tmpB2; // [1]
    [TrainableParameter] private readonly Tensor<T> _tmpWs; // [p, 1]
    [TrainableParameter] private readonly Tensor<T> _tmpBs; // [1]
    // Global lookback residual, L -> H.
    [TrainableParameter] private readonly Tensor<T> _skipW; // [L, H]
    [TrainableParameter] private readonly Tensor<T> _skipB; // [H]

    // TiDE's reference implementation optionally normalizes each series before
    // the dense encoder and restores its scale after decoding. This supervised
    // Matrix/Vector adaptation keeps equivalent training-set statistics so raw
    // time indices and large target offsets do not destabilize the MLP.
    // In double: a mean rounded to T would shift every normalized value.
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private double[] _windowMeans;
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private double[] _windowStds;
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private double _targetMean;
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private double _targetStd = 1.0;

    public TiDEModel(TiDEOptions<T>? options = null)
        : base(options ??= new TiDEOptions<T>())
    {
        _options = options;
        Options = _options;
        if (_options.ForecastHorizon < 1)
            throw new ArgumentOutOfRangeException(nameof(options), "TiDEOptions.ForecastHorizon must be at least 1.");
        if (_options.DecoderOutputDim < 1)
            throw new ArgumentOutOfRangeException(nameof(options), "TiDEOptions.DecoderOutputDim must be at least 1.");
        if (_options.TemporalDecoderHiddenSize < 1)
            throw new ArgumentOutOfRangeException(nameof(options), "TiDEOptions.TemporalDecoderHiddenSize must be at least 1.");
        if (double.IsNaN(_options.DropoutRate) || _options.DropoutRate < 0 || _options.DropoutRate >= 1)
            throw new ArgumentOutOfRangeException(nameof(options), "TiDEOptions.DropoutRate must be in [0, 1).");

        _random = RandomHelper.CreateSeededRandom(SeedOr(42));
        _l = Math.Max(2, _options.LookbackWindow);
        _h = Math.Max(1, _options.HiddenSize);
        _horizon = _options.ForecastHorizon;
        _p = _options.DecoderOutputDim;
        _ht = _options.TemporalDecoderHiddenSize;

        _windowMeans = new double[_l];
        _windowStds = Ones(_l);

        // torch.nn.Linear's default initialization (Darts builds every layer with it): weight and bias both
        // U(-1/sqrt(fan_in), 1/sqrt(fan_in)).
        (_encW1, _encB1) = Linear(_l, _h);
        (_encW2, _encB2) = Linear(_h, _h);
        (_encWs, _encBs) = Linear(_l, _h);
        (_decW1, _decB1) = Linear(_h, _h);
        (_decW2, _decB2) = Linear(_h, _horizon * _p);
        (_decWs, _decBs) = Linear(_h, _horizon * _p);
        (_tmpW1, _tmpB1) = Linear(_p, _ht);
        (_tmpW2, _tmpB2) = Linear(_ht, 1);
        (_tmpWs, _tmpBs) = Linear(_p, 1);
        (_skipW, _skipB) = Linear(_l, _horizon);
    }

    private (Tensor<T> Weight, Tensor<T> Bias) Linear(int fanIn, int fanOut)
    {
        double bound = 1.0 / Math.Sqrt(fanIn);
        // The weights outlive any caller's TensorArena, which would reissue an engine result's buffer after
        // Reset/Dispose, so each is kept in storage of its own.
        return (ArenaOwnership.Owned(Uniform(new[] { fanIn, fanOut }, bound)), ArenaOwnership.Owned(Uniform(new[] { fanOut }, bound)));
    }

    private Tensor<T> Uniform(int[] shape, double bound)
    {
        int count = 1;
        foreach (int d in shape) count *= d;
        var unit = Tensor<T>.CreateRandom(_random, 1, count); // U[0, 1)
        return Engine.TensorSubtractScalar(Engine.TensorMultiplyScalar(unit, NumOps.FromDouble(2 * bound)), NumOps.FromDouble(bound))
            .Reshape(shape);
    }

    private IReadOnlyList<Tensor<T>> Weights() => new[]
    {
        _encW1, _encB1, _encW2, _encB2, _encWs, _encBs,
        _decW1, _decB1, _decW2, _decB2, _decWs, _decBs,
        _tmpW1, _tmpB1, _tmpW2, _tmpB2, _tmpWs, _tmpBs,
        _skipW, _skipB,
    };

    /// <summary>
    /// The last L columns of every row of <paramref name="rows"/> ([batch, cols]), zero-padded on the right
    /// when there are fewer columns, with non-finite values replaced by zero.
    /// </summary>
    private Tensor<double> Window(Tensor<double> rows)
    {
        int batch = rows.Shape[0];
        int count = rows.Shape[1];
        int start = Math.Max(0, count - _l);
        int take = Math.Min(_l, count);
        var window = take > 0
            ? Engine.TensorSlice(rows, new[] { 0, start }, new[] { batch, take })
            : new Tensor<double>(new[] { batch, 0 });
        if (take < _l)
        {
            window = Engine.TensorConcatenate(new[] { window, new Tensor<double>(new[] { batch, _l - take }) }, 1);
        }

        return AiDotNet.Helpers.NanToNumHelper.Apply(Engine, window, 0.0, 0.0, 0.0);
    }

    /// <summary>ReLU that maps NaN to zero, like <c>z &gt; 0 ? z : 0</c>.</summary>
    private Tensor<T> PositivePart(Tensor<T> z)
        => Engine.TensorWhere(Engine.TensorGreaterThan(z, NumOps.Zero), z, Engine.TensorZerosLike(z));

    private Tensor<T> Affine(Tensor<T> x, Tensor<T> w, Tensor<T> b)
    {
        int rows = x.Shape[0], cols = w.Shape[1];
        return Engine.TensorAdd(Engine.TensorMatMul(x, w), Engine.TensorBroadcastTo(b.Reshape(new[] { 1, cols }), new[] { rows, cols }));
    }

    /// <summary>The activations one residual block keeps for its backward pass.</summary>
    private sealed class BlockCache
    {
        public BlockCache(Tensor<T> input, Tensor<T> preActivation, Tensor<T> hidden, Tensor<T>? dropMask)
        {
            Input = input;
            PreActivation = preActivation;
            Hidden = hidden;
            DropMask = dropMask;
        }

        public Tensor<T> Input { get; }
        public Tensor<T> PreActivation { get; }
        public Tensor<T> Hidden { get; }
        public Tensor<T>? DropMask { get; }
    }

    /// <summary>
    /// Darts' <c>_ResidualBlock</c> without layer norm: Dropout(ReLU(x W1 + b1) W2 + b2) + (x Ws + bs). The dropout mask
    /// (already scaled by 1 / (1 - rate)) is drawn only while training.
    /// </summary>
    private (Tensor<T> Output, BlockCache Cache) Block(Tensor<T> x, Tensor<T> w1, Tensor<T> b1, Tensor<T> w2, Tensor<T> b2,
        Tensor<T> ws, Tensor<T> bs, bool training)
    {
        var pre = Affine(x, w1, b1);
        var hidden = PositivePart(pre);
        var dense = Affine(hidden, w2, b2);
        Tensor<T>? mask = null;
        if (training && _options.DropoutRate > 0)
        {
            var draws = Tensor<T>.CreateRandom(_random, dense.Shape[0], dense.Shape[1]);
            mask = Engine.TensorWhere(Engine.TensorGreaterThan(draws, NumOps.FromDouble(_options.DropoutRate)),
                Engine.TensorAddScalar(Engine.TensorZerosLike(dense), NumOps.FromDouble(1.0 / (1.0 - _options.DropoutRate))),
                Engine.TensorZerosLike(dense));
            dense = Engine.TensorMultiply(dense, mask);
        }

        return (Engine.TensorAdd(dense, Affine(x, ws, bs)), new BlockCache(x, pre, hidden, mask));
    }

    /// <summary>
    /// Backward of <see cref="Block"/>: writes the weight gradients at <paramref name="grads"/>[offset..offset+5] and
    /// returns the gradient of the block's input.
    /// </summary>
    private Tensor<T> BlockBackward(Tensor<T> dOut, BlockCache cache, Tensor<T> w1, Tensor<T> w2, Tensor<T> ws,
        Tensor<T>[] grads, int offset)
    {
        var dDense = cache.DropMask is null ? dOut : Engine.TensorMultiply(dOut, cache.DropMask);
        var xT = Engine.TensorTranspose(cache.Input);
        grads[offset + 4] = Engine.TensorMatMul(xT, dOut);
        grads[offset + 5] = Engine.ReduceSum(dOut, new[] { 0 }, keepDims: false);
        grads[offset + 2] = Engine.TensorMatMul(Engine.TensorTranspose(cache.Hidden), dDense);
        grads[offset + 3] = Engine.ReduceSum(dDense, new[] { 0 }, keepDims: false);
        var dHidden = Engine.TensorMatMul(dDense, Engine.TensorTranspose(w2));
        var dPre = Engine.TensorWhere(Engine.TensorGreaterThan(cache.PreActivation, NumOps.Zero), dHidden, Engine.TensorZerosLike(dHidden));
        grads[offset] = Engine.TensorMatMul(xT, dPre);
        grads[offset + 1] = Engine.ReduceSum(dPre, new[] { 0 }, keepDims: false);
        return Engine.TensorAdd(
            Engine.TensorMatMul(dOut, Engine.TensorTranspose(ws)),
            Engine.TensorMatMul(dPre, Engine.TensorTranspose(w1)));
    }

    private sealed class ForwardCache
    {
        public ForwardCache(BlockCache encoder, BlockCache decoder, BlockCache temporal, Tensor<T> window)
        {
            Encoder = encoder;
            Decoder = decoder;
            Temporal = temporal;
            Window = window;
        }

        public BlockCache Encoder { get; }
        public BlockCache Decoder { get; }
        public BlockCache Temporal { get; }
        public Tensor<T> Window { get; }
    }

    /// <summary>Normalized forecasts ([batch, H]) of normalized windows ([batch, L]).</summary>
    private (Tensor<T> Prediction, ForwardCache Cache) Forward(Tensor<T> x, bool training)
    {
        int batch = x.Shape[0];
        var (encoded, enc) = Block(x, _encW1, _encB1, _encW2, _encB2, _encWs, _encBs, training);
        var (decoded, dec) = Block(encoded, _decW1, _decB1, _decW2, _decB2, _decWs, _decBs, training);
        // [batch, H p] -> [batch H, p]: row b H + k is step k's decoder vector (Darts' view(batch, H, -1)).
        var steps = decoded.Reshape(new[] { batch * _horizon, _p });
        var (temporal, tmp) = Block(steps, _tmpW1, _tmpB1, _tmpW2, _tmpB2, _tmpWs, _tmpBs, training);
        var prediction = Engine.TensorAdd(temporal.Reshape(new[] { batch, _horizon }), Affine(x, _skipW, _skipB));
        return (prediction, new ForwardCache(enc, dec, tmp, x));
    }

    /// <summary>Gradients of every weight, in <see cref="Weights"/> order, for the prediction gradient <paramref name="dPrediction"/>.</summary>
    private Tensor<T>[] Backward(Tensor<T> dPrediction, ForwardCache cache)
    {
        int batch = dPrediction.Shape[0];
        var grads = new Tensor<T>[20];
        grads[18] = Engine.TensorMatMul(Engine.TensorTranspose(cache.Window), dPrediction);
        grads[19] = Engine.ReduceSum(dPrediction, new[] { 0 }, keepDims: false);
        var dSteps = BlockBackward(dPrediction.Reshape(new[] { batch * _horizon, 1 }), cache.Temporal, _tmpW1, _tmpW2, _tmpWs, grads, 12);
        var dEncoded = BlockBackward(dSteps.Reshape(new[] { batch, _horizon * _p }), cache.Decoder, _decW1, _decW2, _decWs, grads, 6);
        BlockBackward(dEncoded, cache.Encoder, _encW1, _encW2, _encWs, grads, 0);
        return grads;
    }

    private static double[] Ones(int length) => Enumerable.Repeat(1.0, length).ToArray();

    /// <summary>Also reads the input statistics of files that hold them as tensors.</summary>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        const string means = "TiDEModel._inputMeans", stds = "TiDEModel._inputStds";
        state.Declare(means, () => Tensor<T>.FromVector(ArimaEstimation.ToVector<T>(_windowMeans)), saved => _windowMeans = saved is null ? _windowMeans : ArimaEstimation.ToDoubles(saved.ToVector()));
        state.ReadOnlyFromLegacyPayloads(means);
        state.Declare(stds, () => Tensor<T>.FromVector(ArimaEstimation.ToVector<T>(_windowStds)), saved => _windowStds = saved is null ? _windowStds : ArimaEstimation.ToDoubles(saved.ToVector()));
        state.ReadOnlyFromLegacyPayloads(stds);
    }

    // Scaled in double and rounded to T once.
    private Tensor<T> NormalizeWindow(Tensor<double> x)
    {
        int batch = x.Shape[0];
        var means = Engine.TensorBroadcastTo(new Tensor<double>(_windowMeans, new[] { 1, _l }), new[] { batch, _l });
        var stds = Engine.TensorBroadcastTo(new Tensor<double>(_windowStds, new[] { 1, _l }), new[] { batch, _l });
        return Engine.TensorDivide(Engine.TensorSubtract(x, means), stds).Cast<T>();
    }

    /// <summary>Keeps <paramref name="std"/> where it is finite and above 1e-8, and uses 1 elsewhere.</summary>
    private Tensor<double> GuardStd(Tensor<double> std)
    {
        var ones = Engine.TensorOnesLike(std);
        return Engine.TensorWhere(Engine.TensorIsFinite(std),
            Engine.TensorWhere(Engine.TensorGreaterThan(std, 1e-8), std, ones), ones);
    }

    /// <summary>
    /// Fits the input and target statistics. They accumulate in double: a Half sum of the training
    /// values overflows past 65504, and the 1e-8 floor would round to zero in Half.
    /// </summary>
    private void FitNormalization(Tensor<double> w, Tensor<double> t)
    {
        int n = w.Shape[0];

        _windowMeans = new double[_l];
        _windowStds = Ones(_l);
        if (n > 0)
        {
            var means = Engine.ReduceMean(w, new[] { 0 }, keepDims: false);
            var centered = Engine.TensorSubtract(
                w, Engine.TensorBroadcastTo(means.Reshape(new[] { 1, _l }), new[] { n, _l }));
            var variances = Engine.ReduceSum(Engine.TensorMultiply(centered, centered), new[] { 0 }, keepDims: false);
            var stds = Engine.TensorSqrt(Engine.TensorDivideScalar(variances, (double)n));
            _windowMeans = means.Contiguous().ToArray();
            _windowStds = GuardStd(stds).Contiguous().ToArray();
        }

        // Non-finite targets are EXCLUDED from the statistics, matching NLinearModel.FitScalers.
        // Window already clamps non-finite inputs, so _windowMeans and _windowStds were protected;
        // the target path was not. A single NaN label made _targetMean NaN, and while _targetStd
        // rescues _targetStd back to 1.0, nothing rescued the mean -- every normalized target,
        // every error and every gradient then went NaN, training completed without an exception,
        // and every later prediction collapsed to 0 through the output guard. Silent and total.
        var finite = Engine.TensorIsFinite(t);
        var zeros = Engine.TensorZerosLike(t);
        int finiteTargets = Engine.TensorCountNonzero(Engine.TensorWhere(finite, Engine.TensorOnesLike(t), zeros));
        double targetMean = n > 0 && finiteTargets > 0
            ? Engine.TensorSum(Engine.TensorWhere(finite, t, zeros)) / finiteTargets
            : 0.0;

        double targetStd = 1.0;
        if (finiteTargets > 0)
        {
            var centered = Engine.TensorWhere(finite, Engine.TensorSubtractScalar(t, targetMean), zeros);
            targetStd = Math.Sqrt(Engine.TensorSum(Engine.TensorMultiply(centered, centered)) / finiteTargets);
        }

        _targetMean = targetMean;
        _targetStd = targetStd > 1e-8 && !double.IsNaN(targetStd) && !double.IsInfinity(targetStd)
            ? targetStd
            : 1.0;
    }

    /// <inheritdoc />
    /// <remarks>
    /// Trained on a series (a one-column time index), the window before observation t learns the H values from t on
    /// (the steps past the end of the series have no target and are left out of the loss). Trained on a matrix of
    /// windows, each row has one target, its next value, so only the first horizon step is supervised.
    /// </remarks>
    protected override void TrainCore(Matrix<T> x, Vector<T> y)
    {
        bool series = x.Columns == 1 && _l > 1 && y.Length >= 2;
        var (rows, targets) = SeriesWindows(x, y, _l);
        int n = rows.Shape[0];
        var windows = Window(rows);

        FitNormalization(windows, targets);
        var normalizedWindows = NormalizeWindow(windows);

        // Step k of row i is the target of row i + k on a series (consecutive rows are consecutive times), and has
        // none on a matrix of independent windows. Non-finite targets are left out as well: filtering the statistics
        // alone would not keep a NaN label out of the gradient.
        var finite = AiDotNet.Helpers.TensorFiniteness.FiniteMask(Engine, targets).Cast<T>().Reshape(new[] { n });
        var values = Engine.TensorDivideScalar(
            Engine.TensorSubtractScalar(AiDotNet.Helpers.NanToNumHelper.Apply(Engine, targets, 0.0, 0.0, 0.0), _targetMean), _targetStd).Cast<T>().Reshape(new[] { n });
        var stepTargets = new Tensor<T>[_horizon];
        var stepMasks = new Tensor<T>[_horizon];
        for (int k = 0; k < _horizon; k++)
        {
            int available = series ? Math.Max(0, n - k) : (k == 0 ? n : 0);
            stepTargets[k] = Shifted(values, series ? k : 0, available, n);
            stepMasks[k] = Shifted(finite, series ? k : 0, available, n);
        }

        var normalizedTargets = Engine.TensorStack(stepTargets, 1); // [n, H]
        var keep = Engine.TensorStack(stepMasks, 1);                 // [n, H], 1 where step k of row i has a target

        var weights = Weights();
        // The moments are kept in double whatever T is: in Half, v = (1 - beta2) g^2 and eps = 1e-8 underflow to 0
        // for |g| below about 0.005, which froze those weights (the zero-denominator guard then gave no step).
        Tensor<double>[] firstMoments, secondMoments;
        using (AiDotNet.Tensors.Helpers.TensorArena.Suspend())
        {
            firstMoments = weights.Select(w => new Tensor<double>(w.Shape.ToArray())).ToArray();
            secondMoments = weights.Select(w => new Tensor<double>(w.Shape.ToArray())).ToArray();
        }
        int step = 0;
        int batchSize = Math.Max(1, _options.BatchSize);
        for (int epoch = 0; epoch < _options.Epochs; epoch++)
        {
            TrainingCancellationToken.ThrowIfCancellationRequested();
            var order = Enumerable.Range(0, n).OrderBy(_ => _random.Next()).ToArray();

            for (int batchStart = 0; batchStart < n; batchStart += batchSize)
            {
                int batchEnd = Math.Min(batchStart + batchSize, n);
                var batch = new Tensor<int>(new[] { batchEnd - batchStart }, new Vector<int>(
                    new ArraySegment<int>(order, batchStart, batchEnd - batchStart)));
                var mask = Engine.TensorIndexSelect(keep, batch, 0);
                double count = Engine.TensorSum(mask.Cast<double>());
                if (count <= 0) continue;

                var (prediction, cache) = Forward(Engine.TensorIndexSelect(normalizedWindows, batch, 0), training: true);
                // d/dpred of the mean squared error over the supervised (row, step) entries.
                var error = Engine.TensorMultiply(
                    Engine.TensorSubtract(prediction, Engine.TensorIndexSelect(normalizedTargets, batch, 0)), mask);
                var grads = Backward(Engine.TensorMultiplyScalar(error, NumOps.FromDouble(2.0 / count)), cache);
                AdamStep(weights, grads, firstMoments, secondMoments, ++step);
            }
        }
    }

    /// <summary>The <paramref name="available"/> values of <paramref name="values"/> from <paramref name="start"/>, zero-padded to <paramref name="length"/>.</summary>
    private Tensor<T> Shifted(Tensor<T> values, int start, int available, int length)
    {
        if (available <= 0) return new Tensor<T>(new[] { length });
        var head = Engine.TensorSlice(values, new[] { start }, new[] { available });
        return available == length ? head : Engine.TensorConcatenate(new[] { head, new Tensor<T>(new[] { length - available }) }, 0);
    }

    /// <summary>
    /// A checkpoint must fill every weight slot: one saved before TiDE was rebuilt on the paper's encoder and decoder
    /// shares none of its slots, and restoring it leniently returned an untrained network marked as trained.
    /// </summary>
    private protected override bool RequiresEveryParameterSlotOnRestore => true;

    /// <summary>
    /// One Adam update (Kingma and Ba 2015, torch.optim.Adam defaults: beta1 0.9, beta2 0.999, eps 1e-8, no weight
    /// decay) of every weight, in place.
    /// </summary>
    private void AdamStep(IReadOnlyList<Tensor<T>> weights, Tensor<T>[] grads, Tensor<double>[] m, Tensor<double>[] v, int step)
    {
        // Outside Train's arena: the moments must outlive the step, and the step's temporaries must be collectable
        // rather than held in the arena until training returns (they grew with the number of updates).
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        const double Beta1 = 0.9, Beta2 = 0.999, Eps = 1e-8;
        double stepSize = _options.LearningRate / (1 - Math.Pow(Beta1, step));
        double sqrtCorrection2 = Math.Sqrt(1 - Math.Pow(Beta2, step));
        var engine = Engine;
        for (int i = 0; i < weights.Count; i++)
        {
            var g = grads[i].Cast<double>();
            m[i] = engine.TensorAdd(engine.TensorMultiplyScalar(m[i], Beta1), engine.TensorMultiplyScalar(g, 1 - Beta1));
            v[i] = engine.TensorAdd(engine.TensorMultiplyScalar(v[i], Beta2), engine.TensorMultiplyScalar(engine.TensorMultiply(g, g), 1 - Beta2));
            // theta -= lr / (1 - beta1^t) * m / (sqrt(v) / sqrt(1 - beta2^t) + eps), torch's ordering, in double; only
            // the step is rounded to T.
            var denominator = engine.TensorAddScalar(engine.TensorDivideScalar(engine.TensorSqrt(v[i]), sqrtCorrection2), Eps);
            var update = engine.TensorMultiplyScalar(engine.TensorDivide(m[i], denominator), stepSize);
            Engine.TensorSubtractInPlace(weights[i], update.Cast<T>());
        }
    }

    /// <inheritdoc />
    /// <remarks>
    /// A one-column input is a time index, not a window: as many rows as training observations are those
    /// observations (each predicted from the values before it), and any other number are the steps after them. A
    /// matrix of windows gets the value after each row.
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> input) =>
        TryForecastSeriesWindows(input, _l, PredictWindow, out var forecasts, PredictHorizon) ? forecasts : base.Predict(input);

    /// <inheritdoc />
    /// <remarks>
    /// The decoder emits <see cref="TiDEOptions{T}.ForecastHorizon"/> steps from one window, so a forecast is a run of
    /// those blocks, each continuing from the history and the blocks before it.
    /// </remarks>
    public override Vector<T> Forecast(Vector<T> history, int steps) => ForecastBlocksFromWindows(history, steps, _l, PredictHorizon);

    /// <inheritdoc />
    /// <param name="input">A window of the most recent values, oldest first, taken to end where training ended (the network reads its last LookbackWindow values; a shorter window is padded). It is not lag features: use <c>Forecast(history, steps)</c> for several steps after a history.</param>
    /// <remarks>
    /// The input is a window of the most recent values, oldest first, taken to end where training ended: the
    /// value returned is the first step of <c>Forecast</c> of the same values. The fitted trend of the times the
    /// window covers is taken out before the network reads it (the network was trained on windows without it), and
    /// the trend of the next time is put back.
    /// </remarks>
    public override T PredictSingle(Vector<T> input) => NextAfterWindow(input, PredictWindow);

    // Predict(lookback, horizon) is Forecast of the lookback: the trend advances with each step.
    private protected override bool LookbackPredictIsForecast => true;

    // The value after a window in the model's own terms (the fitted trend taken out), in the same terms.
    private double PredictWindow(double[] input)
    {
        double pred = PredictHorizon(input)[0];
        // GuardInDouble still runs on the result, as a second line of defence for the recursive-forecast path.
        return GuardInDouble(new[] { double.IsInfinity(pred) ? 0.0 : pred })[0];
    }

    // The H values after a window, in the model's own terms, denormalized.
    private double[] PredictHorizon(double[] input)
    {
        var xv = NormalizeWindow(Window(Tensor<double>.FromVector(new Vector<double>(input), new[] { 1, input.Length })));
        var (normalized, _) = Forward(xv, training: false);
        return TimeSeriesEngineOps<T>.DestandardizeInDouble(
            normalized.Contiguous().ToVector(), _targetStd, _targetMean);
    }

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            Name = "TiDE",
            Description = "Time-series Dense Encoder — dense residual encoder/decoder, temporal decoder and lookback residual over an H-step horizon (Das et al. 2023)",
            Complexity = ParameterCount,
            FeatureCount = _options.LookbackWindow,
            AdditionalInfo = new Dictionary<string, object>
            {
                { "LookbackWindow", _options.LookbackWindow },
                { "HiddenSize", _options.HiddenSize },
                { "ForecastHorizon", _options.ForecastHorizon },
                { "DecoderOutputDim", _options.DecoderOutputDim },
                { "TemporalDecoderHiddenSize", _options.TemporalDecoderHiddenSize },
            },
        };
    }

    /// <inheritdoc />
    protected override IFullModel<T, Matrix<T>, Vector<T>> CreateInstance()
        => new TiDEModel<T>(new TiDEOptions<T>(_options));
}
