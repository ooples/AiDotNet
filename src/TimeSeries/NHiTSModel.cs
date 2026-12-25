using AiDotNet.LearningRateSchedulers;
using AiDotNet.Helpers;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.LossFunctions;
using AiDotNet.Optimizers;
using AiDotNet.Models.Options;
using AiDotNet.Models.Parameters;
using AiDotNet.Tensors;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.TimeSeries;

/// <summary>
/// Implements N-HiTS (Neural Hierarchical Interpolation for Time Series) for efficient long-horizon forecasting.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// N-HiTS is an evolution of N-BEATS that addresses limitations in long-horizon forecasting through:
/// </para>
/// <list type="bullet">
/// <item>Multi-rate data sampling via hierarchical interpolation</item>
/// <item>Stack-specific input pooling to capture patterns at different frequencies</item>
/// <item>More efficient parameterization compared to N-BEATS</item>
/// <item>Interpolation-based basis functions for smoother predictions</item>
/// </list>
/// <para>
/// Original paper: Challu et al., "N-HiTS: Neural Hierarchical Interpolation for Time Series Forecasting" (AAAI 2023).
/// </para>
/// <para>
/// <b>Production-Ready Features:</b>
/// <list type="bullet">
/// <item>Uses Tensor&lt;T&gt; for GPU-accelerated operations via IEngine</item>
/// <item>Proper backpropagation via automatic differentiation</item>
/// <item>Vectorized operations - no scalar loops in hot paths</item>
/// <item>All parameters are trained (not subsets)</item>
/// </list>
/// </para>
/// <para><b>For Beginners:</b> N-HiTS improves upon N-BEATS by using a "zoom lens" approach to time series.
/// It looks at your data at three different zoom levels:
/// - Zoomed out (low resolution): Captures long-term trends like yearly seasonality
/// - Medium zoom: Captures medium-term patterns like monthly cycles
/// - Zoomed in (high resolution): Captures short-term fluctuations like daily variations
///
/// By combining insights from all three levels, it produces more accurate forecasts,
/// especially for predicting far into the future.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create N-HiTS model with default options for long-horizon forecasting
/// var options = new NHiTSOptions&lt;double&gt;();
///
/// // Prepare historical time series data
/// var history = new Vector&lt;double&gt;(new double[] { 112, 118, 132, 129, 121, 135, 148, 148, 136, 119, 104, 118,
///     115, 126, 141, 135, 125, 149, 170, 170, 158, 133, 114, 140 });
/// var trainingMatrix = new Matrix&lt;double&gt;(history.Length - 1, 1);
///
/// // Train the model on historical observations
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new NHiTSModel&lt;double&gt;(options))
///     .Build(trainingMatrix, history.SubVector(1, history.Length - 1));
///
/// // Forecast future values using hierarchical interpolation
/// var forecast = result.Predict(trainingMatrix);
/// // Result is available in the returned value
/// </code>
/// </example>
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("N-HiTS: Neural Hierarchical Interpolation for Time Series Forecasting", "https://arxiv.org/abs/2201.12886", Year = 2023, Authors = "Cristian Challu, Kin G. Olivares, Boris N. Oreshkin, Federico Garza, Max Mergenthaler-Canseco, Armin Dubrawski")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 1e-3, ReferenceBatchSize = 256,
                Source = "Challu et al. 2023, Sec. 4: trained with the ADAM optimizer and MAE loss at a "
                        + "batch size of 256 and an initial learning rate of 1e-3, halved three times "
                        + "across the training procedure. No schedule is declared because the paper "
                        + "gives neither the interval nor the points at which the halving occurs.")]
public partial class NHiTSModel<T> : TimeSeriesModelBase<T>, ISupportsLossFunction<T>
{
    /// <inheritdoc />
    /// <remarks>
    /// N-HiTS is a point forecaster: its head emits a single value per horizon step, so any
    /// pointwise loss is meaningful. Defaults to mean squared error when none is configured.
    /// </remarks>
    public void SetLossFunction(ILossFunction<T> lossFunction) => ApplyLossFunction(lossFunction);

    private readonly NHiTSOptions<T> _options;
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Vector<T> _trainingSeries = Vector<T>.Empty();
    private readonly List<NHiTSStackTensor<T>> _stacks;
    private readonly Random _random;

    // Draws the training-time dropout masks (DropoutRate, after every hidden ReLU as in neuralforecast's MLP);
    // inference never drops.
    private readonly Random _dropoutRandom;

    // Normalization statistics computed during training (zero-mean / unit-variance
    // of the training series). Applied to inputs before the network and inverted on
    // the network output so gradient flow stays well-scaled — mirrors NBEATSModel.
    private T _normMean = MathHelper.GetNumericOperations<T>().Zero;
    private T _normStd = MathHelper.GetNumericOperations<T>().One;

    // The lookback and horizon the stacks were built for. The options object stays caller-owned and mutable, so
    // training, input preparation and output indexing read these construction-time values rather than the options:
    // a later edit of LookbackWindow or ForecastHorizon cannot desynchronise them from the stacks' weights.
    private readonly int _lookback;
    private readonly int _horizon;

    /// <summary>
    /// Initializes a new instance of the NHiTSModel class.
    /// </summary>
    /// <param name="options">Configuration options for N-HiTS.</param>
    public NHiTSModel(NHiTSOptions<T>? options = null)
        : base(options ??= new NHiTSOptions<T>())
    {
        _options = options;
        Options = _options;
        _stacks = new List<NHiTSStackTensor<T>>();
        _random = RandomHelper.CreateSeededRandom(SeedOr(42));
        _dropoutRandom = RandomHelper.CreateSeededRandom(SeedOr(42) + 7919);

        ValidateNHiTSOptions();
        _lookback = _options.LookbackWindow;
        _horizon = _options.ForecastHorizon;
        InitializeStacks();
    }

    /// <summary>
    /// Validates N-HiTS specific options.
    /// </summary>
    private void ValidateNHiTSOptions()
    {
        if (_options.NumStacks <= 0)
            throw new ArgumentException("Number of stacks must be positive.");

        if (_options.PoolingKernelSizes is null || _options.PoolingKernelSizes.Length != _options.NumStacks)
            throw new ArgumentException($"Pooling kernel sizes length must match number of stacks ({_options.NumStacks}).");

        for (int i = 0; i < _options.PoolingKernelSizes.Length; i++)
        {
            if (_options.PoolingKernelSizes[i] <= 0)
                throw new ArgumentException(
                    $"Pooling kernel size at index {i} must be positive (was {_options.PoolingKernelSizes[i]}); " +
                    "a zero kernel divides by zero and a negative kernel produces an invalid downsampled length.");
        }

        if (_options.LookbackWindow <= 0)
            throw new ArgumentException("Lookback window must be positive.");

        if (_options.ForecastHorizon <= 0)
            throw new ArgumentException("Forecast horizon must be positive.");

        if (_options.NumBlocksPerStack <= 0)
            throw new ArgumentException("Number of blocks per stack must be positive.");

        if (_options.NumHiddenLayers <= 0 || _options.HiddenLayerSize <= 0)
            throw new ArgumentException("Each block needs at least one hidden layer of positive width.");

        // Stack s reads entry s; entries past NumStacks are unused (the defaults hold three, for three stacks).
        if (_options.PoolingModes is null || _options.PoolingModes.Length < _options.NumStacks)
            throw new ArgumentException($"Pooling modes must hold an entry for each of the {_options.NumStacks} stacks.");

        if (_options.InterpolationModes is null || _options.InterpolationModes.Length < _options.NumStacks)
            throw new ArgumentException($"Interpolation modes must hold an entry for each of the {_options.NumStacks} stacks.");

        for (int i = 0; i < _options.NumStacks; i++)
        {
            if (!Enum.IsDefined(typeof(NHiTSPoolingMode), _options.PoolingModes[i]))
                throw new ArgumentException($"Pooling mode at index {i} is not a defined NHiTSPoolingMode (was {(int)_options.PoolingModes[i]}).");
            if (!Enum.IsDefined(typeof(NHiTSInterpolationMode), _options.InterpolationModes[i]))
                throw new ArgumentException($"Interpolation mode at index {i} is not a defined NHiTSInterpolationMode (was {(int)_options.InterpolationModes[i]}).");
        }

        // Written as membership so NaN (which fails every comparison) is rejected too, rather than passing both range
        // checks and then silently disabling dropout at the `rate > 0` test.
        if (!(_options.DropoutRate >= 0.0 && _options.DropoutRate < 1.0))
            throw new ArgumentException($"Dropout rate must lie in [0, 1) (was {_options.DropoutRate}).");
    }

    /// <summary>
    /// Initializes all stacks with their respective pooling and interpolation configurations.
    /// </summary>
    private void InitializeStacks()
    {
        _stacks.Clear();

        for (int i = 0; i < _options.NumStacks; i++)
        {
            int poolingSize = _options.PoolingKernelSizes[i];

            // Expressiveness ratio: the paper gives stack s r_s^-1 = ceil(H / k) forecast knots
            // ("multi-rate signal interpolation", Challu et al. 2023 §3.2) and neuralforecast's
            // n_freq_downsample sets that ratio separately. There is no separate option here, so a
            // stack's ratio is its pooling kernel: the coarse (large-kernel) stacks emit few knots
            // for the low-frequency part of the horizon, the kernel-1 stack one knot per step. At
            // least one knot, so a kernel longer than the horizon still forecasts (a constant).
            // ceil(H / k) as 1 + (H - 1) / k: the same value for positive H and k, without the H + k - 1 that
            // overflows for a kernel near int.MaxValue. Always at least one knot.
            int numKnots = NHiTSStackTensor<T>.CeilDiv(_horizon, poolingSize);

            var stack = new NHiTSStackTensor<T>(
                _lookback,
                _horizon,
                numKnots,
                _options.HiddenLayerSize,
                _options.NumHiddenLayers,
                _options.NumBlocksPerStack,
                poolingSize,
                _options.PoolingModes[i],
                _options.InterpolationModes[i],
                _options.DropoutRate,
                seed: SeedOr(42) + i * 1000
            );

            _stacks.Add(stack);
        }
    }

    /// <summary>
    /// Sets the standardization statistics of the training series: its mean and population standard deviation (1
    /// when the series has no spread).
    /// </summary>
    /// <remarks>
    /// Both are taken in double and rounded once: in Half the sum of squared deviations of 40 values near 200 passes
    /// 65504, so the standard deviation was infinite and every standardized target 0.
    /// </remarks>
    /// <param name="y">The training series.</param>
    private void ComputeNormalizationStatistics(Vector<T> y)
    {
        var (mean, variance) = TensorReductionHelper.MeanAndPopulationVarianceAsDouble(Engine, y.AsTensor());
        double std = Math.Sqrt(variance);
        _normMean = NumOps.FromDouble(mean);
        _normStd = std <= 1e-10 ? NumOps.One : NumOps.FromDouble(std);
    }

    /// <summary>
    /// Trains the N-HiTS model with tape-based automatic differentiation and the Adam
    /// optimizer (Challu et al. 2023 use Adam), mirroring the working NBEATSModel path.
    /// </summary>
    /// <remarks>
    /// The previous implementation built an EMPTY gradient dictionary in
    /// <c>ForwardWithGradients</c> (the block backward pass had been stubbed out), so
    /// <c>ApplyGradients</c> updated nothing and the model never learned. This rewrite
    /// re-expresses the forward pass under a <see cref="GradientTape{T}"/> so autodiff
    /// produces the gradients for every stack weight/bias and <c>AdamOptimizer.Step</c>
    /// applies them. Interpreting the label vector <paramref name="y"/> as the univariate
    /// series, each sample supervises the full H-step horizon window (paper §3), and the
    /// doubly residual blocks forecast from multi-rate pooled views of the L-step lookback.
    /// </remarks>
    protected override void TrainCore(Matrix<T> x, Vector<T> y)
    {
        // Reject series that cannot produce a single training window BEFORE the
        // mean/variance pass (which divides by y.Length) and the window builder.
        // An empty series would divide by zero; any series shorter than
        // LookbackWindow + ForecastHorizon yields no valid windows and would train
        // silently on nothing (zero parameter updates).
        int requiredLength = checked(_lookback + _horizon);
        if (y.Length < requiredLength)
        {
            throw new ArgumentException(
                $"Training series must contain at least {requiredLength} values " +
                $"(LookbackWindow {_lookback} + ForecastHorizon {_horizon}); " +
                $"got {y.Length}.",
                nameof(y));
        }

        // Store training series BEFORE training loop for cancellation safety
        _trainingSeries = new Vector<T>(y.Length);
        for (int i = 0; i < y.Length; i++)
            _trainingSeries[i] = y[i];
        ModelParameters = new Vector<T>(1);
        ModelParameters[0] = NumOps.FromDouble(y.Length);

        // Normalize the series to zero mean / unit variance for stable gradient flow.
        ComputeNormalizationStatistics(y);
        Vector<T> yNorm = Normalized(ArimaEstimation.ToDoubles(y));

        // Adam optimizer (Challu et al. 2023).
        var adamOptions = new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = _options.LearningRate
        };
        var optimizer = new AdamOptimizer<T, Tensor<T>, Tensor<T>>(null, adamOptions);

        // Collect every trainable weight/bias tensor from all stacks (registered via
        // RegisterTrainableParameter in the stack constructor).
        var allStacks = _stacks.Cast<Interfaces.ILayer<T>>().ToList();
        var trainableParams = Training.TapeTrainingStep<T>.CollectParameters(allStacks, -1);
        var trainableLayers = _stacks.Cast<ITrainableLayer<T>>().ToList();

        var trainingLoss = TrainingLoss;

        int lookback = _lookback;
        int horizon = _horizon;
        int numSamples = y.Length;

        bool timeBounded = _options.MaxTrainingTimeSeconds > 0;
        int maxEpochs = timeBounded ? int.MaxValue : _options.Epochs;

        // Best-checkpoint / early-stopping restore. Mini-batch Adam on a small
        // series is stable while descending but, once near the minimum, the noisy
        // per-batch gradient is amplified by Adam's 1/sqrt(v) term and the run can
        // walk away from the optimum in late epochs (full-batch training does not
        // show this). We therefore snapshot the parameters at the end of every
        // epoch whose mean training loss improves on the best seen, and restore the
        // best snapshot after training — so extra epochs can never make the returned
        // model worse. This is standard best-model checkpointing and needs no change
        // to the public options.
        double bestLoss = double.PositiveInfinity;
        Tensor<T>[]? bestSnapshot = null;

        // Valid window positions (idx with a full lookback AND target horizon), used
        // to score each epoch's FROZEN end-of-epoch weights for best-checkpoint
        // selection. Built once — the series doesn't change across epochs.
        var checkpointWindows = new List<int>();
        for (int idx = 0; idx < numSamples; idx++)
            if (idx >= lookback && idx + horizon <= yNorm.Length)
                checkpointWindows.Add(idx);

        for (int epoch = 0; epoch < maxEpochs; epoch++)
        {
            if (timeBounded && TrainingCancellationToken.IsCancellationRequested)
                break;
            TrainingCancellationToken.ThrowIfCancellationRequested();

            // Only windows with a complete lookback AND target (idx ∈ [L, N - H]) train, mirroring the paper's
            // windowed sampling. They are filtered once (checkpointWindows), before shuffling, so every batch but
            // the last has exactly BatchSize samples: each distinct batch shape is a separate compiled plan.
            var order = checkpointWindows.OrderBy(_ => _random.Next()).ToList();

            int epochSampleCount = 0;

            for (int batchStart = 0; batchStart < order.Count; batchStart += _options.BatchSize)
            {
                if (timeBounded && TrainingCancellationToken.IsCancellationRequested)
                    break;
                TrainingCancellationToken.ThrowIfCancellationRequested();

                int effectiveBatch = Math.Min(_options.BatchSize, order.Count - batchStart);
                var inputData = new T[effectiveBatch * lookback];
                var targetData = new T[effectiveBatch * horizon];
                for (int bi = 0; bi < effectiveBatch; bi++)
                {
                    int idx = order[batchStart + bi];
                    for (int j = 0; j < lookback; j++)
                        inputData[bi * lookback + j] = yNorm[idx - lookback + j];
                    for (int h = 0; h < horizon; h++)
                        targetData[bi * horizon + h] = yNorm[idx + h];
                }
                var batchInput = new Tensor<T>(new[] { effectiveBatch, lookback }, new Vector<T>(inputData));
                var batchTarget = new Tensor<T>(new[] { effectiveBatch, horizon }, new Vector<T>(targetData));

                // The doubly residual multi-rate stacks with dropout (RunStacksForTraining), the loss, the
                // backward and the Adam update: one fused compiled plan when it applies (CPU or GPU), the eager
                // tape otherwise (TrainTapeBatch). The epoch is SCORED separately on the frozen end-of-epoch
                // weights (see ValidationMse), so the per-batch loss is not accumulated here.
                TrainTapeBatch(trainableLayers, batchInput, batchTarget, RunStacksForTraining, trainingLoss.ComputeTapeLoss, optimizer);
                epochSampleCount += effectiveBatch;
            }

            // Snapshot the parameters if this epoch's FROZEN end-of-epoch weights are
            // the best so far. Score with ValidationMse (a no-update forward over the
            // window set) so bestLoss measures exactly the weights bestSnapshot
            // captures. Scoring by the epoch's mean PRE-update batch loss instead
            // would measure a mix of intra-epoch weight states, not the snapshot, so
            // a late-diverging epoch (good early batches, bad end weights) could be
            // wrongly selected as best. The extra pass is forward-only (no backprop).
            double epochLoss = epochSampleCount > 0
                ? ValidationMse(checkpointWindows, yNorm, lookback, horizon)
                : double.PositiveInfinity;
            if (!double.IsNaN(epochLoss) && !double.IsInfinity(epochLoss) && epochLoss < bestLoss)
            {
                bestLoss = epochLoss;
                bestSnapshot = SnapshotParameters(trainableParams, bestSnapshot);
            }

            // Surface the epoch to facade callbacks / patience-based early stopping (a diverged epoch reports
            // a non-finite loss, which counts as non-improving). Break on a callback/early-stopping veto.
            if (!ReportEpoch(epoch, timeBounded ? 0 : _options.Epochs, NumOps.FromDouble(epochLoss)))
            {
                break;
            }
        }

        // Restore the best checkpoint so late-epoch divergence cannot degrade the
        // returned model.
        if (bestSnapshot is not null)
            RestoreParameters(trainableParams, bestSnapshot);
    }

    /// <summary>
    /// Runs every stack over a <c>[B, L]</c> batch, returning the summed forecast <c>[B, H]</c>. Null only when the
    /// model has no stacks.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Doubly residual stacking (Challu et al. 2023 §3, inherited from N-BEATS): the blocks of all stacks run in
    /// sequence over one residual. Block b pools the residual x_b, its MLP emits a backcast of the whole lookback and
    /// the forecast knots, x_{b+1} = x_b - backcast_b, and the model forecast is the sum of every block's interpolated
    /// forecast. So a later (finer) stack only sees what the coarser stacks before it left unexplained.
    /// </para>
    /// <para>
    /// Everything stays row-major and dense ([B, L] residual, [B, H] forecast): a sum of permuted views of
    /// device-resident results gave a wrong answer on the DirectGpu engine (#1804, AiDotNet.Tensors#1090).
    /// </para>
    /// </remarks>
    internal Tensor<T>? RunForwardBatched(Tensor<T> input) => RunForwardBatched(input, training: false);

    /// <summary>
    /// <see cref="RunForwardBatched(Tensor{T})"/>, with dropout on the hidden activations when
    /// <paramref name="training"/> is set.
    /// </summary>
    private Tensor<T>? RunForwardBatched(Tensor<T> input, bool training)
    {
        var residual = input;
        Tensor<T>? aggregated = null;
        foreach (var stack in _stacks)
        {
            var forecast = stack.ForwardBlocks(ref residual, training ? _dropoutRandom : null);
            aggregated = aggregated is null
                ? forecast
                : Engine.TensorAdd(aggregated, forecast);
        }
        return aggregated;
    }

    private Tensor<T> RunStacksForTraining(Tensor<T> input)
        => RunForwardBatched(input, training: true) ?? throw new InvalidOperationException("N-HiTS has no stacks to run; the model was not initialized.");

    /// <summary>
    /// Validation MSE across up to 256 windows, scoring each epoch on its frozen end-of-epoch weights. Uses
    /// the current stack weights.
    /// </summary>
    private double ValidationMse(List<int> valid, Vector<T> yNorm, int L, int H)
    {
        int m = Math.Min(valid.Count, 256);
        if (m == 0) return double.NaN;
        var inputData = new T[m * L];
        var targetData = new T[m * H];
        for (int bi = 0; bi < m; bi++)
        {
            int idx = valid[bi];
            for (int j = 0; j < L; j++) inputData[bi * L + j] = yNorm[idx - L + j];
            for (int h = 0; h < H; h++) targetData[bi * H + h] = yNorm[idx + h];
        }
        var input = new Tensor<T>(new[] { m, L }, new Vector<T>(inputData));
        var pred = RunForwardBatched(input);
        if (pred is null) return double.NaN;
        double sum = 0.0;
        int n = pred.Length;
        for (int i = 0; i < n; i++)
        {
            double d = NumOps.ToDouble(pred[i]) - NumOps.ToDouble(targetData[i]);
            sum += d * d;
        }
        return sum / n;
    }

    /// <inheritdoc />
    public override Vector<T> Predict(Matrix<T> input)
    {
        // A one-column time index: the model's own forecasts (in-sample one-step, or past the training series).
        if (TryForecastTimeIndexInDouble(input, _trainingSeries, _lookback, window => HorizonAfter(window)[0], out var forecasts))
        {
            return forecasts;
        }

        int n = input.Rows;
        var predictions = new Vector<T>(n);
        // Forecast every row from its own lookback window (see DeepARModel.Predict: the prior
        // i < _trainingSeries.Length shortcut returned memorized training values for OOS rows).
        //
        // Rows of exactly LookbackWindow values run as one batched forward per chunk instead of one per row:
        // AiModelBuilder predicts the whole dataset after fitting, so per-row inference was a large share of a
        // production fit. Same values as PredictSingle (NHiTSBatchedPredictTests): ForecastHorizon runs the same
        // batched forward on a one-row batch. Any other row length keeps the per-row path, which reads a longer row's
        // last LookbackWindow values and rejects a shorter one (it used to be replaced by the training-series tail).
        int lookback = _lookback;

        // The batching condition depends only on the column count, so either every row is batched or none is.
        if (input.Columns != lookback)
        {
            return TimeSeriesEngineOps<T>.PredictRows(input, PredictSingle);
        }

        for (int c0 = 0; c0 < n; c0 += PredictChunkRows)
        {
            int rows = Math.Min(PredictChunkRows, n - c0);
            // A nested arena per chunk: its scratch is recycled when the chunk ends without touching any arena the
            // caller has open (whose tensors may still be live).
            using var chunkArena = AiDotNet.Tensors.Helpers.TensorArena.Create();
            // Each row's own window
            var windows = ArimaEstimation.ToDoubles(input.GetSubMatrix(c0, 0, rows, lookback).ToRowVector());
            var normalized = new Tensor<T>(new[] { rows, lookback }, Normalized(windows));
            var outNorm = RunForwardBatched(normalized)
                ?? throw new InvalidOperationException("N-HiTS has no stacks to run; the model was not initialized.");
            int horizon = _horizon;
            var firstStep = Engine.StridedGather(outNorm.Contiguous().ToVector(), 0, horizon);   // [rows, horizon] -> column 0
            ArimaEstimation.ToVector<T>(Denormalized(firstStep)).AsSpan()
                .CopyTo(predictions.AsWritableSpan().Slice(c0, rows));
        }
        return predictions;
    }

    // Rows per batched predict forward; bounds activation memory ([rows, HiddenLayerSize] per stack layer).
    private const int PredictChunkRows = 1024;

    /// <inheritdoc />
    /// <param name="input">A window of the most recent values, oldest first, at least LookbackWindow long (a longer one contributes its last LookbackWindow values). A shorter input is rejected. Use <c>Forecast(history, steps)</c> to forecast after a history.</param>
    public override T PredictSingle(Vector<T> input)
    {
        // A shorter window is rejected: it used to be replaced, silently, by the tail of the training series, which
        // answered for a different window than the caller's. A longer one contributes its last LookbackWindow values.
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (input.Length < _lookback)
        {
            throw new ArgumentException(
                $"Input length ({input.Length}) is shorter than the lookback window ({_lookback}): PredictSingle reads a window of the most recent values, oldest first. Use Forecast(history, steps) to forecast from a history.",
                nameof(input));
        }

        var forecast = ForecastHorizon(input);
        return forecast[0]; // Return first step
    }

    /// <summary>
    /// Forecasts the full horizon from one lookback window.
    /// </summary>
    /// <param name="input">The lookback window. A longer vector contributes its last <c>LookbackWindow</c> values (the
    /// most recent ones); a shorter one is stretched onto the lookback by nearest-lower resampling.</param>
    /// <returns>The <c>ForecastHorizon</c> forecasts, in the original scale. The lookback and horizon are the ones the
    /// model was constructed with; later edits of the options object do not change them.</returns>
    // Forecast(history, steps) reads the last LookbackWindow values of the history and returns the direct horizon,
    // continued from its own forecasts past it (the base forecast handed PredictSingle lag features, which it
    // replaced with the training tail, so every step repeated one value whatever the history).
    private protected override int DirectForecastLookback => _lookback;

    private protected override double[] ForecastWindowDirect(double[] window) => HorizonAfter(window);

    // Predict(lookback, horizon) is Forecast of the lookback: the direct horizon rather than one step at a time.
    private protected override bool LookbackPredictIsForecast => true;

    public Vector<T> ForecastHorizon(Vector<T> input)
    {
        int lookback = _lookback;
        Vector<T> window;
        if (input.Length >= lookback)
        {
            window = input.Length == lookback ? input : input.GetSubVector(input.Length - lookback, lookback);
        }
        else if (input.Length == 0)
        {
            throw new ArgumentException("The input window is empty.", nameof(input));
        }
        else
        {
            // Nearest-lower resampling: element i takes x[min(i·n / L, n - 1)]
            int sourceLength = input.Length;
            var sourceIndices = Enumerable.Range(0, lookback).Select(i => Math.Min((int)((long)i * sourceLength / lookback), sourceLength - 1));
            window = TimeSeriesEngineOps<T>.Gather(input, sourceIndices);
        }

        return ArimaEstimation.ToVector<T>(HorizonAfter(ArimaEstimation.ToDoubles(window)));
    }

    // The horizon after a window of LookbackWindow values: normalized with the training statistics, run through the same
    // batched forward Predict and training use (one row), and mapped back to the original scale.
    private double[] HorizonAfter(double[] window)
    {
        var normalized = Tensor<T>.FromVector(Normalized(window), new[] { 1, _lookback });
        var outNorm = RunForwardBatched(normalized)
            ?? throw new InvalidOperationException("N-HiTS has no stacks to run; the model was not initialized.");
        return Denormalized(outNorm.Contiguous().ToVector());
    }

    // Both directions use the statistics as they are stored, so what rounding them to T moved cancels.
    private Vector<T> Normalized(double[] values)
        => TimeSeriesEngineOps<T>.StandardizeInDouble(values, NumOps.ToDouble(_normMean), NumOps.ToDouble(_normStd));

    private double[] Denormalized(Vector<T> values)
        => TimeSeriesEngineOps<T>.DestandardizeInDouble(values, NumOps.ToDouble(_normStd), NumOps.ToDouble(_normMean));

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            Name = "N-HiTS",
            Description = "Neural Hierarchical Interpolation for Time Series with multi-rate sampling (Production-Ready)",
            Complexity = ParameterCount,
            FeatureCount = _lookback,
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NumStacks", _stacks.Count },
                { "LookbackWindow", _lookback },
                { "ForecastHorizon", _horizon },
                { "PoolingKernelSizes", _options.PoolingKernelSizes },
                { "ProductionReady", true }
            }
        };
    }

    /// <inheritdoc />
    protected override IFullModel<T, Matrix<T>, Vector<T>> CreateInstance()
    {
        return new NHiTSModel<T>(new NHiTSOptions<T>(_options));
    }

    // Marks the parameter layout of the separate backcast and forecast-knot heads. Checkpoints written before it held
    // one output head per block; their head slots match nothing in this layout and the stable-ID restore skips them.
    internal const int StateFormatMarker = 0x4E484954; // "NHIT"
    internal const int CurrentStateFormat = 1;

    /// <summary>Writes the state-format marker after the base payload.</summary>
    protected override void SerializeCore(BinaryWriter writer)
    {
        writer.Write(StateFormatMarker);
        writer.Write(CurrentStateFormat);
    }

    /// <summary>
    /// Refuses a trained checkpoint from an earlier state format. Its blocks had a single output head, so the
    /// stable-ID restore would skip every head and leave a model that reports itself trained while forecasting from
    /// randomly initialized heads; it must be retrained and saved again. An untrained checkpoint carries no fitted
    /// state and loads as before.
    /// </summary>
    /// <exception cref="InvalidDataException">A trained payload is not in the current state format.</exception>
    protected override void DeserializeCore(BinaryReader reader)
    {
        int format = 0;
        if (reader.BaseStream.Length - reader.BaseStream.Position >= 2 * sizeof(int) && reader.ReadInt32() == StateFormatMarker)
        {
            format = reader.ReadInt32();
        }

        if (IsTrained && format != CurrentStateFormat)
        {
            throw new InvalidDataException(
                $"This {GetType().Name} was saved in state format {format}; only format {CurrentStateFormat} can be " +
                "loaded. Earlier formats had one output head per block, so the saved heads cannot be restored into the " +
                "current backcast and forecast-knot heads. Retrain the model and save it again.");
        }
    }
}

/// <summary>
/// One N-HiTS stack: <c>NumBlocksPerStack</c> blocks that share a pooling kernel, pooling mode, knot count and
/// interpolation mode, run over the model's residual (Challu et al. 2023 §3).
/// </summary>
/// <remarks>
/// <para>
/// Block b: pooled = Pool(residual) with kernel k and stride k in ceil mode (the last window may be short) -> an MLP of
/// <c>numLayers</c> ReLU layers of <c>hiddenSize</c> (dropout after each when training) -> two linear heads, the
/// backcast (L values) and the forecast knots (<c>numKnots</c> values), which together are the paper's theta. The
/// forecast is the knots interpolated onto the H horizon steps, and the residual the next block reads is
/// residual - backcast.
/// </para>
/// <para>
/// Pooling windows are anchored at the most recent end of the lookback, so the short window (when k does not divide
/// L) covers the oldest values: neuralforecast pools the time-reversed series, and torch's ceil-mode pooling puts
/// the short window last in that order.
/// </para>
/// <para>
/// Interpolation follows torch's <c>F.interpolate</c> without corner alignment, as neuralforecast calls it: linear
/// samples knot position (i + 0.5)·n/H - 0.5 (clamped at 0) between its two neighbours; cubic is the Keys cubic
/// convolution (a = -0.75) over the four neighbours, with indices clamped to the knot range (torch's bicubic along
/// the time axis). Each horizon step reads at most two (linear) or four (cubic) knots, so the map is stored sparsely
/// as per-step knot indices and weights, [H, taps], and applied as a gather of the knots and a weighted sum: memory
/// O(H), where a dense [n, H] matrix would need O(n·H).
/// </para>
/// <para>
/// Parameters are registered per stack as every weight, then every bias, block by block; within a block the hidden
/// layers in order, then the backcast head, then the knot head. Weights are stored [in, out].
/// </para>
/// </remarks>
// Rank 1: the input is one lookback window ([L], a residual of the series) and the output that window's forecast
// ([H]); the constructor declares exactly that: `base(new[] { lookback }, new[] { horizon })`.
[TensorLayout(TensorAxis.Time, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Time, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal partial class NHiTSStackTensor<T> : NeuralNetworks.Layers.LayerBase<T>, IShapeContract
{
    /// <inheritdoc />
    /// <remarks>
    /// HAND-WRITTEN, and Fixed: the forecast length is the stack's configured horizon, whatever the input. The input
    /// must be exactly one lookback window (ForwardTraced reshapes it to [1, lookback]).
    /// </remarks>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        if (inputRank != 1 || _horizon <= 0) return null;

        return new[]
        {
            new OutputAxisContract(TensorAxis.Time, AxisRelation.Fixed(_horizon)),
        };
    }

    private readonly int _lookback;
    private readonly int _horizon;
    private readonly int _numKnots;
    private readonly int _hiddenSize;
    private readonly int _numLayers;
    private readonly int _numBlocks;
    private readonly NHiTSPoolingMode _poolingMode;
    private readonly NHiTSInterpolationMode _interpolationMode;
    private readonly double _dropoutRate;
    private readonly Random _random;

    // Per block: numLayers hidden layers, the backcast head, the knot head (registered as trainable parameters and
    // updated by Adam from tape-computed gradients).
    private readonly List<Tensor<T>> _weights;
    private readonly List<Tensor<T>> _biases;

    // The interpolation as taps: horizon step i is Σ_k knots[_tapIndices[i·taps + k]] · _tapWeights[0, i, k]. Both
    // are null when the knots already are the horizon (the identity).
    private readonly Tensor<int>? _tapIndices;   // [H · taps]
    private readonly Tensor<T>? _tapWeights;     // [1, H, taps]
    private readonly int _taps;

    public int PoolingSize { get; }

    /// <summary>The pooled length a block's MLP reads: ceil(lookback / PoolingSize) windows.</summary>
    public int PooledLength => CeilDiv(_lookback, PoolingSize);

    /// <summary>
    /// ceil(<paramref name="value"/> / <paramref name="divisor"/>) for positive arguments, as 1 + (value - 1) / divisor
    /// so it cannot overflow (value + divisor - 1 does for a divisor near <see cref="int.MaxValue"/>).
    /// </summary>
    internal static int CeilDiv(int value, int divisor) => 1 + (value - 1) / divisor;

    /// <summary>The number of forecast knots each block emits.</summary>
    public int NumKnots => _numKnots;

    public override bool SupportsTraining => true;
    public override void ResetState()
    {
        // This stack retains no forward or recurrent state.
        return;
    }

    /// <summary>
    /// Persists the constructor's arguments so DeserializationHelper can rebuild the stack with its own dimensions.
    /// <c>seed</c> is not persisted: it only seeds the initial weights, which the saved parameters replace.
    /// </summary>
    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        metadata["Lookback"] = _lookback.ToString();
        metadata["Horizon"] = _horizon.ToString();
        metadata["NumKnots"] = _numKnots.ToString();
        metadata["HiddenSize"] = _hiddenSize.ToString();
        metadata["NumLayers"] = _numLayers.ToString();
        metadata["NumBlocks"] = _numBlocks.ToString();
        metadata["PoolingSize"] = PoolingSize.ToString();
        metadata["PoolingMode"] = _poolingMode.ToString();
        metadata["InterpolationMode"] = _interpolationMode.ToString();
        metadata["DropoutRate"] = _dropoutRate.ToString("R", System.Globalization.CultureInfo.InvariantCulture);
        return metadata;
    }

    public NHiTSStackTensor(int lookback, int horizon, int numKnots, int hiddenSize, int numLayers, int numBlocks,
        int poolingSize, NHiTSPoolingMode poolingMode, NHiTSInterpolationMode interpolationMode, double dropoutRate = 0.0,
        int seed = 42)
        : base(new[] { lookback }, new[] { horizon })
    {
        if (lookback <= 0) throw new ArgumentOutOfRangeException(nameof(lookback));
        if (horizon <= 0) throw new ArgumentOutOfRangeException(nameof(horizon));
        if (numKnots <= 0) throw new ArgumentOutOfRangeException(nameof(numKnots));
        if (hiddenSize <= 0) throw new ArgumentOutOfRangeException(nameof(hiddenSize));
        if (numLayers <= 0) throw new ArgumentOutOfRangeException(nameof(numLayers));
        if (numBlocks <= 0) throw new ArgumentOutOfRangeException(nameof(numBlocks));
        if (poolingSize <= 0) throw new ArgumentOutOfRangeException(nameof(poolingSize));
        if (!Enum.IsDefined(typeof(NHiTSPoolingMode), poolingMode)) throw new ArgumentOutOfRangeException(nameof(poolingMode));
        if (!Enum.IsDefined(typeof(NHiTSInterpolationMode), interpolationMode)) throw new ArgumentOutOfRangeException(nameof(interpolationMode));
        // Membership, so NaN is rejected rather than silently disabling dropout.
        if (!(dropoutRate >= 0.0 && dropoutRate < 1.0)) throw new ArgumentOutOfRangeException(nameof(dropoutRate));

        _lookback = lookback;
        _horizon = horizon;
        _numKnots = numKnots;
        _hiddenSize = hiddenSize;
        _numLayers = numLayers;
        _numBlocks = numBlocks;
        PoolingSize = poolingSize;
        _poolingMode = poolingMode;
        _interpolationMode = interpolationMode;
        _dropoutRate = dropoutRate;
        _random = RandomHelper.CreateSeededRandom(seed);

        _weights = new List<Tensor<T>>();
        _biases = new List<Tensor<T>>();

        InitializeWeights();

        if (numKnots != horizon)
        {
            var (indices, weights, taps) = InterpolationTaps(numKnots, horizon, interpolationMode);
            _taps = taps;
            _tapIndices = new Tensor<int>(new[] { horizon * taps }, new Vector<int>(indices));
            _tapWeights = new Tensor<double>(new[] { 1, horizon, taps }, new Vector<double>(weights)).Cast<T>();
        }

        // Register every weight/bias so TapeTrainingStep.CollectParameters picks
        // them up and the Adam optimizer updates them from tape-computed gradients.
        foreach (var w in _weights)
            RegisterTrainableParameter(w, PersistentTensorRole.Weights);
        foreach (var b in _biases)
            RegisterTrainableParameter(b, PersistentTensorRole.Biases);
    }

    private int LayersPerBlock => _numLayers + 2;

    private void InitializeWeights()
    {
        for (int block = 0; block < _numBlocks; block++)
        {
            int fanIn = PooledLength;
            for (int layer = 0; layer < _numLayers; layer++)
            {
                AddLinear(fanIn, _hiddenSize);
                fanIn = _hiddenSize;
            }

            AddLinear(_hiddenSize, _lookback);  // backcast head
            AddLinear(_hiddenSize, _numKnots);  // forecast-knot head
        }
    }

    private void AddLinear(int fanIn, int fanOut)
    {
        _weights.Add(CreateRandomTensor([fanIn, fanOut], Math.Sqrt(2.0 / (fanIn + fanOut))));
        _biases.Add(new Tensor<T>([fanOut]));
    }

    private Tensor<T> CreateRandomTensor(int[] shape, double stddev)
    {
        // (u · 2 - 1) · stddev with u uniform in [0, 1), drawn in row-major order
        return Engine.TensorMultiplyScalar(
            Engine.TensorSubtractScalar(
                Engine.TensorMultiplyScalar(Tensor<T>.CreateRandom(_random, shape), NumOps.FromDouble(2.0)),
                NumOps.One),
            NumOps.FromDouble(stddev));
    }

    /// <summary>
    /// The interpolation from n knots onto H steps as taps: step i is Σ_k knots[indices[i·taps + k]] · weights[i·taps + k],
    /// with <c>taps</c> = 2 (linear) or 4 (cubic).
    /// </summary>
    /// <remarks>
    /// <para>
    /// torch <c>F.interpolate(size=H, align_corners=False)</c>: step i samples source position
    /// s = (i + 0.5)·n/H - 0.5. Linear clamps s at 0 and blends knots ⌊s⌋ and min(⌊s⌋ + 1, n - 1) by s - ⌊s⌋. Cubic
    /// takes knots ⌊s⌋ - 1 .. ⌊s⌋ + 2 (clamped to [0, n - 1]) with the Keys kernel at a = -0.75 for t = s - ⌊s⌋.
    /// </para>
    /// <para>
    /// A knot reached twice by one step (endpoint clamping) gets ONE tap holding its accumulated weight, the value the
    /// dense [n, H] matrix entry M[j, i] held, and the taps of a step are in ascending knot order; a step's unused
    /// taps repeat its last knot with weight 0. So each step sums the same nonzero products, in the same order, as the
    /// dense knots · M product did.
    /// </para>
    /// </remarks>
    internal static (int[] Indices, double[] Weights, int Taps) InterpolationTaps(int numKnots, int horizon, NHiTSInterpolationMode mode)
    {
        int taps = mode == NHiTSInterpolationMode.Cubic ? 4 : 2;
        var indices = new int[checked(horizon * taps)];
        var weights = new double[indices.Length];
        double scale = (double)numKnots / horizon;
        var stepIndices = new int[4];
        var stepWeights = new double[4];
        for (int i = 0; i < horizon; i++)
        {
            int used = 0;
            double src = (i + 0.5) * scale - 0.5;
            if (mode == NHiTSInterpolationMode.Cubic)
            {
                const double a = -0.75;
                double floor = Math.Floor(src);
                double t = src - floor;
                double[] w =
                {
                    CubicFar(t + 1.0, a),
                    CubicNear(t, a),
                    CubicNear(1.0 - t, a),
                    CubicFar(2.0 - t, a),
                };
                for (int o = -1; o <= 2; o++)
                    AddTap(stepIndices, stepWeights, ref used, Math.Min(Math.Max((int)floor + o, 0), numKnots - 1), w[o + 1]);
            }
            else
            {
                if (src < 0.0) src = 0.0;
                int i0 = (int)src;
                int i1 = i0 < numKnots - 1 ? i0 + 1 : i0;
                double l1 = src - i0;
                AddTap(stepIndices, stepWeights, ref used, i0, 1.0 - l1);
                AddTap(stepIndices, stepWeights, ref used, i1, l1);
            }

            for (int k = 0; k < taps; k++)
            {
                indices[i * taps + k] = k < used ? stepIndices[k] : stepIndices[used - 1];
                weights[i * taps + k] = k < used ? stepWeights[k] : 0.0;
            }
        }
        return (indices, weights, taps);
    }

    // Adds weight w for knot j to a step's taps; the clamped indices arrive in non-decreasing order, so a repeat is
    // always the last tap, and accumulating there reproduces the dense matrix's `M[j, i] += w`.
    private static void AddTap(int[] stepIndices, double[] stepWeights, ref int used, int j, double w)
    {
        if (used > 0 && stepIndices[used - 1] == j)
        {
            stepWeights[used - 1] += w;
            return;
        }
        stepIndices[used] = j;
        stepWeights[used] = 0.0 + w;
        used++;
    }

    /// <summary>
    /// The knots <c>[B, n]</c> interpolated onto the horizon, <c>[B, H]</c>: a gather of each step's taps and their
    /// weighted sum (tape-recorded, so the knot head trains through it).
    /// </summary>
    private Tensor<T> Interpolate(Tensor<T> knots)
    {
        if (_tapIndices is null || _tapWeights is null) return knots;
        int batch = knots.Shape[0];
        var gathered = Engine.Reshape(Engine.TensorIndexSelect(knots, _tapIndices, 1), new[] { batch, _horizon, _taps });
        return Engine.ReduceSum(Engine.TensorMultiply(gathered, _tapWeights), new[] { 2 }, keepDims: false);
    }

    // Keys cubic convolution kernel: |x| <= 1 and 1 < |x| < 2 branches.
    private static double CubicNear(double x, double a) => ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    private static double CubicFar(double x, double a) => ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a;

    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Shape.Length == 2)
        {
            var batch = input;
            return ForwardBlocks(ref batch, null);
        }

        var residual = Engine.Reshape(input, new[] { 1, _lookback });
        return Engine.Reshape(ForwardBlocks(ref residual, null), new[] { _horizon });
    }

    /// <summary>
    /// Runs this stack's blocks over the residual <c>[B, lookback]</c>, replacing it with what the blocks leave
    /// unexplained (each block subtracts its backcast), and returns the stack's forecast <c>[B, horizon]</c>.
    /// </summary>
    /// <param name="residual">The residual series, updated in place of the caller's reference.</param>
    /// <param name="dropoutRandom">The source of dropout masks while training; null at inference (no dropout).</param>
    internal Tensor<T> ForwardBlocks(ref Tensor<T> residual, Random? dropoutRandom)
    {
        Tensor<T>? forecast = null;
        for (int block = 0; block < _numBlocks; block++)
        {
            int baseIdx = block * LayersPerBlock;
            var h = Pool(residual);
            for (int layer = 0; layer < _numLayers; layer++)
            {
                h = Engine.FusedLinear(h, _weights[baseIdx + layer], _biases[baseIdx + layer], FusedActivationType.ReLU);
                if (dropoutRandom is not null && _dropoutRate > 0.0)
                {
                    // A per-step draw, so a compiled training plan redraws the mask on every replay.
                    h = Engine.TensorMultiply(h, AiDotNet.Training.CompiledStepRandom<T>.InvertedDropoutMask(h._shape, dropoutRandom, _dropoutRate));
                }
            }

            int backIdx = baseIdx + _numLayers;
            var backcast = Engine.FusedLinear(h, _weights[backIdx], _biases[backIdx], FusedActivationType.None);      // [B, L]
            var knots = Engine.FusedLinear(h, _weights[backIdx + 1], _biases[backIdx + 1], FusedActivationType.None); // [B, n]
            var blockForecast = Interpolate(knots);                                                                   // [B, H]

            residual = Engine.TensorSubtract(residual, backcast);
            forecast = forecast is null ? blockForecast : Engine.TensorAdd(forecast, blockForecast);
        }
        return forecast ?? throw new InvalidOperationException("N-HiTS stack has no blocks.");
    }

    /// <summary>
    /// Max or average pooling with kernel = stride = PoolingSize in ceil mode over <c>[B, L]</c>, giving
    /// <c>[B, ceil(L / k)]</c> in time order. Windows are anchored at the most recent value, so when k does not divide
    /// L the first (oldest) window is the short one and pools only the values it has. Kernel 1 is the identity.
    /// </summary>
    private Tensor<T> Pool(Tensor<T> input)
    {
        int k = PoolingSize;
        if (k <= 1) return input;
        int batch = input.Shape[0];
        int length = input.Shape[1];
        int fullWindows = length / k;
        int tail = length - fullWindows * k;

        Tensor<T>? full = null;
        if (fullWindows > 0)
        {
            var body = tail == 0 ? input : Engine.TensorNarrow(input, 1, tail, fullWindows * k);
            full = Reduce(Engine.Reshape(body, new[] { batch, fullWindows, k }), 2, keepDims: false);
        }
        if (tail == 0 && full is not null)
            return full;

        var oldest = Reduce(Engine.TensorNarrow(input, 1, 0, tail), 1, keepDims: true);
        return full is null ? oldest : Engine.TensorConcatenate(new[] { oldest, full }, axis: 1);
    }

    private Tensor<T> Reduce(Tensor<T> input, int axis, bool keepDims)
        => _poolingMode == NHiTSPoolingMode.MaxPool
            ? Engine.ReduceMax(input, new[] { axis }, keepDims)
            : Engine.ReduceMean(input, new[] { axis }, keepDims);
}
