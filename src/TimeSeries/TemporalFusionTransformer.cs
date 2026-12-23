#pragma warning disable CS8618 // Fields initialized in InitializeComponents called from constructor
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.TimeSeries.TFT;

namespace AiDotNet.TimeSeries;

/// <summary>
/// Implements the Temporal Fusion Transformer (TFT) per Lim et al. (2021).
/// Architecture retained here: input embedding → variable selection (softmax-weighted
/// feature combination, <see cref="TemporalFusionTransformerOptions{T}.UseVariableSelection"/>) → static-enrichment
/// GRN → <see cref="TemporalFusionTransformerOptions{T}.NumLayers"/> × (interpretable multi-head attention →
/// post-attention gated skip GRN) → forecast head, with dropout at
/// <see cref="TemporalFusionTransformerOptions{T}.DropoutRate"/> in every GRN and attention block during training.
/// </summary>
/// <remarks>
/// <para>
/// <b>Tape-based training.</b> The entire forward pass (<see cref="ForwardBatch"/>) is
/// expressed with batched <c>Engine.Tensor*</c> ops, so a
/// <see cref="Tensors.Engines.Autodiff.GradientTape{T}"/> produces the whole backward pass
/// automatically (no hand-derived gradients) and every op is GPU-dispatchable. Windows of
/// the z-normalized series are stacked into a <c>[B, L]</c> batch and the full H-step horizon
/// is supervised per sample with the pinball / quantile loss summed over every configured
/// <see cref="TemporalFusionTransformerOptions{T}.QuantileLevels"/> level, so the model learns a
/// genuine predictive spread (see <see cref="PredictQuantiles"/>); the point forecast is the
/// median-level head.
/// </para>
/// <para>
/// <b>Simplifications vs the full paper</b> (documented per the tape-conversion campaign):
/// (1) The sequential LSTM encoder-decoder is replaced by additive sinusoidal positional encodings feeding the
/// self-attention block (a recurrent scan differentiates poorly on the tape and does not
/// batch; positional encodings + attention recover temporal order). (2) For univariate series
/// (the only exogenous inputs available here) variable selection reduces to a learned
/// per-channel softmax gate over the embedded features rather than selection across multiple
/// exogenous variables; the model has no static or known-future covariate inputs. The GRN, variable-selection gating,
/// and interpretable multi-head attention (one value projection shared by every head and the heads averaged before
/// the output projection, Lim et al. Eq. 14-16, as pytorch-forecasting's <c>InterpretableMultiHeadAttention</c>) —
/// TFT's defining components — are all retained and fully differentiable.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting", "https://arxiv.org/abs/1912.09363", Year = 2021, Authors = "Bryan Lim, Sercan O. Arik, Nicolas Loeff, Tomas Pfister")]
public partial class TemporalFusionTransformer<T> : TimeSeriesModelBase<T>
{
    private readonly TemporalFusionTransformerOptions<T> _options;
    private readonly Random _random;
    private readonly int _hiddenSize;

    // Input embedding: scalar value at each timestep -> hiddenSize vector.
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T> _inputEmbeddingWeight; // [1, hiddenSize]
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T> _inputEmbeddingBias;   // [hiddenSize]

    // Sinusoidal positional encoding [maxLen, hiddenSize] (replaces the LSTM scan).
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Tensor<T> _positionalEncoding;
    // Host-side copy of the (constant) positional encoding. The forward assembles the per-batch PE from it
    // every step; indexing the tensor per element syncs the GPU batch*seq*dim times per forward.
    private T[]? _positionalEncodingHost;

    // Variable selection (softmax-weighted feature combination); null when UseVariableSelection is off.
    private GatedResidualNetwork<T>? _vsnFeatureGrn; // processes embedded features
    private GatedResidualNetwork<T>? _vsnSelectGrn;  // produces selection logits

    // The number of input variables the selection network weighs: the model reads one series.
    private const int NumInputVariables = 1;

    // Static-enrichment GRN.
    private GatedResidualNetwork<T> _enrichmentGrn;

    // NumLayers attention layers: interpretable multi-head attention (shared value projection, head-averaged) followed
    // by the post-attention gated skip connection (GRN), each layer feeding the next.
    private List<InterpretableMultiHeadAttention<T>> _attentionLayers;
    private List<GatedResidualNetwork<T>> _postAttentionGrns;

    /// <summary>
    /// Every parameter slot must come from the checkpoint. A checkpoint saved before the attention stack became
    /// NumLayers list members stores its attention and post-attention weights under the earlier single fields, so
    /// it is refused with the unmatched slots named rather than loaded with those blocks at their initialization.
    /// </summary>
    private protected override bool RequiresEveryParameterSlotOnRestore => true;

    /// <inheritdoc/>
    private protected override void ClearStateBeforeRestore()
    {
        base.ClearStateBeforeRestore();
        // The checkpoint restores the encoding tensor this was copied from.
        _positionalEncodingHost = null;
    }

    // True while TrainCore runs: dropout applies only then.
    private bool _training;
    private long _dropoutCalls;

    // Quantile forecast head: pooled hidden -> H-step forecast for each quantile level (quantile-major).
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T> _forecastWeight; // [hiddenSize, forecastHorizon * numQuantiles]
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T> _forecastBias;   // [forecastHorizon * numQuantiles]

    // Training state.
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Vector<T> _trainingSeries = Vector<T>.Empty();
    private T _normMean;
    private T _normStd;

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;

    public TemporalFusionTransformer(
        TemporalFusionTransformerOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(options ??= new TemporalFusionTransformerOptions<T>())
    {
        _options = options;
        Options = _options;
        _random = RandomHelper.CreateSeededRandom(SeedOr(42));
        _hiddenSize = _options.HiddenSize;
        _normMean = NumOps.Zero;
        _normStd = NumOps.One;
        _optimizer = optimizer;

        ValidateOptions();
        InitializeComponents();
    }

    private void ValidateOptions()
    {
        if (_options.LookbackWindow <= 0)
            throw new ArgumentException("LookbackWindow must be positive.", nameof(_options.LookbackWindow));
        if (_options.ForecastHorizon <= 0)
            throw new ArgumentException("ForecastHorizon must be positive.", nameof(_options.ForecastHorizon));
        if (_options.HiddenSize <= 0)
            throw new ArgumentException("HiddenSize must be positive.", nameof(_options.HiddenSize));
        if (_options.NumAttentionHeads <= 0)
            throw new ArgumentException("NumAttentionHeads must be positive.", nameof(_options.NumAttentionHeads));
        if (_options.HiddenSize % _options.NumAttentionHeads != 0)
            throw new ArgumentException(
                $"HiddenSize ({_options.HiddenSize}) must be divisible by NumAttentionHeads ({_options.NumAttentionHeads}).");
        if (_options.QuantileLevels == null || _options.QuantileLevels.Length == 0)
            throw new ArgumentException("QuantileLevels must contain at least one value.");
        foreach (var q in _options.QuantileLevels)
            if (q <= 0.0 || q >= 1.0)
                throw new ArgumentException(
                    $"Each quantile level must be strictly between 0 and 1; got {q}.", nameof(_options.QuantileLevels));
        if (_options.StaticCovariateSize != 0)
            throw new ArgumentException(
                "This TemporalFusionTransformer forecasts a univariate series from its own history and has no static " +
                "covariate input; StaticCovariateSize must be 0.", nameof(_options.StaticCovariateSize));
        if (_options.NumKnownFutureFeatures != 0)
            throw new ArgumentException(
                "This TemporalFusionTransformer forecasts a univariate series from its own history and has no input for " +
                "covariates; NumKnownFutureFeatures must be 0.", nameof(_options.NumKnownFutureFeatures));
        if (_options.NumLayers <= 0)
            throw new ArgumentException("NumLayers must be positive.", nameof(_options.NumLayers));
        if (!(_options.DropoutRate >= 0.0 && _options.DropoutRate < 1.0))
            throw new ArgumentException("DropoutRate must be in [0, 1).", nameof(_options.DropoutRate));
    }

    private void InitializeComponents()
    {
        int d = _hiddenSize;

        // Input embedding (scalar -> d).
        _inputEmbeddingWeight = CreateRandomTensor([1, d], Math.Sqrt(2.0));
        _inputEmbeddingBias = new Tensor<T>([d]);

        // Positional encoding for the full lookback window.
        _positionalEncoding = CreateSinusoidalPositionalEncoding(Math.Max(1, _options.LookbackWindow), d);
        _positionalEncodingHost = _positionalEncoding.GetCpuData();

        // Variable selection GRNs.
        if (_options.UseVariableSelection)
        {
            _vsnFeatureGrn = new GatedResidualNetwork<T>(d, d, d, seed: _random.Next());
            // One selection logit per input variable (Lim et al. 2021, Eq. 6); this model has one variable.
            _vsnSelectGrn = new GatedResidualNetwork<T>(d, d, NumInputVariables, seed: _random.Next());
        }

        // Static enrichment.
        _enrichmentGrn = new GatedResidualNetwork<T>(d, d, d, seed: _random.Next());

        // NumLayers × (interpretable attention, post-attention gated skip).
        _attentionLayers = new List<InterpretableMultiHeadAttention<T>>(_options.NumLayers);
        _postAttentionGrns = new List<GatedResidualNetwork<T>>(_options.NumLayers);
        for (int layer = 0; layer < _options.NumLayers; layer++)
        {
            _attentionLayers.Add(new InterpretableMultiHeadAttention<T>(d, _options.NumAttentionHeads, seed: _random.Next()));
            _postAttentionGrns.Add(new GatedResidualNetwork<T>(d, d, d, seed: _random.Next()));
        }

        // Quantile forecast head: projects the pooled features to H forecasts for EACH quantile level,
        // laid out quantile-major as [q0_h0..q0_h(H-1), q1_h0.., ...] (index = qi*H + h). Trained with the
        // pinball/quantile loss so each level learns a genuine predictive interval (TFT's defining feature).
        int horizon = _options.ForecastHorizon;
        int numQuantiles = _options.QuantileLevels.Length;
        int outDim = horizon * numQuantiles;
        _forecastWeight = CreateRandomTensor([d, outDim], Math.Sqrt(2.0 / (d + outDim)));
        _forecastBias = new Tensor<T>([outDim]);
    }

    // ── Training (tape + Adam) ──────────────────────────────────────────────────────
    /// <inheritdoc />
    protected override void TrainCore(Matrix<T> x, Vector<T> y)
    {
        _trainingSeries = new Vector<T>(y.Length);
        for (int i = 0; i < y.Length; i++) _trainingSeries[i] = y[i];

        // The network is trained on the series less its fitted trend (TimeSeriesRegressionOptions.Trend;
        // None leaves the series as it is): a window shows it a level and a short stretch of movement, and it
        // forecast a rising series flat.
        y = ArimaEstimation.ToVector<T>(RemoveFittedTrend(ArimaEstimation.ToDoubles(y)));
        ModelParameters = new Vector<T>(1);
        ModelParameters[0] = NumOps.FromDouble(y.Length);

        int lookback = _options.LookbackWindow;
        int horizon = _options.ForecastHorizon;

        // z-normalize for stable gradient flow (mirrors NBEATS / NHiTS / Informer).
        ComputeNormStats(y);
        var yNorm = new Vector<T>(y.Length);
        for (int i = 0; i < y.Length; i++)
            yNorm[i] = NumOps.Divide(NumOps.Subtract(y[i], _normMean), _normStd);

        var validIndices = new List<int>();
        for (int i = lookback; i + horizon <= y.Length; i++) validIndices.Add(i);
        if (validIndices.Count == 0)
        {
            throw new ArgumentException(
                $"Not enough data to build a single training sample. Require at least " +
                $"{lookback + horizon} points, got {y.Length}.", nameof(y));
        }

        var optimizer = _optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(
            null, new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>> { InitialLearningRate = _options.LearningRate });
        // Pinball / quantile loss, one per configured level. Summing them over the quantile-major forecast
        // trains a genuine spread (lower levels below, upper above) instead of a single point head.
        int numQuantiles = _options.QuantileLevels.Length;
        var quantileLosses = new QuantileLoss<T>[numQuantiles];
        for (int qi = 0; qi < numQuantiles; qi++)
            quantileLosses[qi] = new QuantileLoss<T>(_options.QuantileLevels[qi]);

        // Sum the mean pinball loss of every quantile's [B, H] slice of the [B, H*Q] forecast (all on the tape).
        Tensor<T> QuantilePinballLoss(Tensor<T> pred, Tensor<T> tgt)
        {
            Tensor<T>? total = null;
            for (int qi = 0; qi < numQuantiles; qi++)
            {
                var sliceQi = Engine.TensorNarrow(pred, 1, qi * horizon, horizon); // [B, H]
                var ql = quantileLosses[qi].ComputeTapeLoss(sliceQi, tgt);
                total = total is null ? ql : Engine.TensorAdd(total, ql);
            }
            // The options validation rejects an empty QuantileLevels, so at least one slice was summed.
            return total ?? throw new InvalidOperationException("TemporalFusionTransformer has no quantile levels to train.");
        }
        var allParams = CollectAllTrainableParameters();

        int batchSize = Math.Max(1, _options.BatchSize);
        double bestLoss = double.PositiveInfinity;
        Tensor<T>[]? bestSnapshot = null;

        for (int epoch = 0; epoch < _options.Epochs; epoch++)
        {
            TrainingCancellationToken.ThrowIfCancellationRequested();

            var shuffled = validIndices.OrderBy(_ => _random.Next()).ToList();
            double epochLossSum = 0.0;
            int epochCount = 0;

            for (int start = 0; start < shuffled.Count; start += batchSize)
            {
                TrainingCancellationToken.ThrowIfCancellationRequested();

                int end = Math.Min(start + batchSize, shuffled.Count);
                int b = end - start;

                var inputData = new T[b * lookback];
                var targetData = new T[b * horizon];
                for (int bi = 0; bi < b; bi++)
                {
                    int idx = shuffled[start + bi];
                    for (int j = 0; j < lookback; j++)
                        inputData[bi * lookback + j] = yNorm[idx - lookback + j];
                    for (int h = 0; h < horizon; h++)
                        targetData[bi * horizon + h] = yNorm[idx + h];
                }
                var batchInput = new Tensor<T>([b, lookback], new Vector<T>(inputData));
                var batchTarget = new Tensor<T>([b, horizon], new Vector<T>(targetData));

                // Variable selection, positional encoding, interpretable multi-head attention, quantile head, the pinball
                // loss, the backward and the update: one fused compiled plan when it applies (CPU or GPU), the eager
                // tape otherwise (TrainTapeBatch). Dropout is active only inside this call.
                T lossValue;
                _training = true;
                try
                {
                    lossValue = TrainTapeBatch(
                        Array.Empty<ITrainableLayer<T>>(), batchInput, batchTarget,
                        input => ForwardBatch(input, input.Shape[0], input.Shape[1]),
                        QuantilePinballLoss, optimizer, extraParameters: allParams);
                }
                finally
                {
                    _training = false;
                }

                epochLossSum += Convert.ToDouble(lossValue) * b;
                epochCount += b;
            }

            if (epochCount > 0)
            {
                double epochLoss = epochLossSum / epochCount;
                if (!double.IsNaN(epochLoss) && !double.IsInfinity(epochLoss) && epochLoss < bestLoss)
                {
                    bestLoss = epochLoss;
                    bestSnapshot = SnapshotParameters(allParams, bestSnapshot);
                }

                // Report after checkpointing so an early stop still leaves the best weights to
                // restore below.
                if (!ReportEpoch(epoch, _options.Epochs, NumOps.FromDouble(epochLoss)))
                {
                    break;
                }
            }
        }

        if (bestSnapshot is not null)
            RestoreParameters(allParams, bestSnapshot);
    }

    /// <summary>Collects all trainable parameter tensors (embedding, VSN, enrichment, attention, post-GRN, head).</summary>
    private IReadOnlyList<Tensor<T>> CollectAllTrainableParameters()
    {
        var p = new List<Tensor<T>>
        {
            _inputEmbeddingWeight, _inputEmbeddingBias,
            _forecastWeight, _forecastBias
        };
        if (_vsnFeatureGrn is not null) p.AddRange(_vsnFeatureGrn.GetTrainableParameters());
        if (_vsnSelectGrn is not null) p.AddRange(_vsnSelectGrn.GetTrainableParameters());
        p.AddRange(_enrichmentGrn.GetTrainableParameters());
        for (int layer = 0; layer < _attentionLayers.Count; layer++)
        {
            p.AddRange(_attentionLayers[layer].GetTrainableParameters());
            p.AddRange(_postAttentionGrns[layer].GetTrainableParameters());
        }

        return p;
    }

    // ── Batched IEngine forward (automatic GradientTape) ────────────────────────────
    // Inverted dropout at DropoutRate while training (identity otherwise). The mask is drawn through
    // CompiledStepRandom, so a compiled training plan redraws it before every replay.
    private Tensor<T> Drop(Tensor<T> x)
    {
        double rate = _options.DropoutRate;
        if (!_training || rate <= 0) return x;
        var mask = AiDotNet.Training.CompiledStepRandom<T>.Draw(x.Shape.ToArray(), FillDropoutMask);
        return Engine.TensorMultiply(x, mask);
    }

    private void FillDropoutMask(Tensor<T> mask)
    {
        double rate = _options.DropoutRate;
        ulong call = unchecked((ulong)System.Threading.Interlocked.Increment(ref _dropoutCalls) - 1);
        int seed = unchecked((int)(((uint)SeedOr(42) * 2654435761u) ^ (uint)call));
        var drawn = Engine.TensorDropoutMask<T>(mask.Shape.ToArray(), NumOps.FromDouble(rate), NumOps.FromDouble(1.0 / (1.0 - rate)), seed);
        drawn.AsSpan().CopyTo(mask.AsWritableSpan());
    }

    // Row-wise affine map: x[N, in] · W[in, out] + bias[out] -> [N, out] (W stored [in, out]).
    private Tensor<T> MatMulBias(Tensor<T> x, Tensor<T> w, Tensor<T>? bias)
    {
        var r = Engine.TensorMatMul(x, w);
        if (bias != null) r = Engine.TensorAdd(r, Engine.Reshape(bias, [1, bias.Shape[0]]));
        return r;
    }

    /// <summary>
    /// Batched forward: <c>batchInput [B, L]</c> (z-normalized) -> point forecast <c>[B, H]</c>.
    /// </summary>
    private Tensor<T> ForwardBatch(Tensor<T> batchInput, int batch, int seq)
    {
        int d = _hiddenSize;

        // 1. Input embedding + sinusoidal positional encoding -> [B*L, d].
        var flatIn = Engine.Reshape(batchInput, [batch * seq, 1]);
        var emb = Engine.TensorMatMul(flatIn, _inputEmbeddingWeight); // [B*L, d]
        emb = Engine.TensorAdd(emb, Engine.Reshape(_inputEmbeddingBias, [1, d]));
        var posData = new Vector<T>(batch * seq * d);
        var peHost = _positionalEncodingHost ??= _positionalEncoding.GetCpuData();
        // The first seq positional rows, repeated for every batch row (bulk copies of a constant)
        var peRows = peHost.AsSpan(0, seq * d);
        var posSpan = posData.AsWritableSpan();
        for (int bi = 0; bi < batch; bi++)
            peRows.CopyTo(posSpan.Slice(bi * seq * d, seq * d));
        emb = Engine.TensorAdd(emb, new Tensor<T>([batch * seq, d], posData));

        // 2. Variable selection (Lim et al. 2021, Eqs. 6-8): v = Softmax(GRN_v(Xi)) over the INPUT VARIABLES, each
        // variable processed by its own GRN, and the selected input sum_j v_j xi~_j. With this model's one variable
        // the weight is softmax over a single logit, exactly 1 (skipped when disabled).
        var selected = emb;
        if (_vsnSelectGrn is not null && _vsnFeatureGrn is not null)
        {
            var selectionWeights = Engine.Softmax(_vsnSelectGrn.Forward(emb, Drop), 1); // [B*L, variables]
            var processed = _vsnFeatureGrn.Forward(emb, Drop);                          // [B*L, d]
            selected = Engine.TensorMultiply(processed, Engine.TensorBroadcastTo(selectionWeights, [batch * seq, d]));
        }

        // 3. Static enrichment.
        var gated = _enrichmentGrn.Forward(selected, Drop); // [B*L, d]

        // 4-5. NumLayers × (interpretable multi-head self-attention, post-attention gated skip connection over
        // attention + residual).
        for (int layer = 0; layer < _attentionLayers.Count; layer++)
        {
            var attnOut = _attentionLayers[layer].Forward(gated, batch, seq, Drop); // [B*L, d]
            gated = _postAttentionGrns[layer].Forward(Engine.TensorAdd(gated, attnOut), Drop);
        }

        // 6. Pool over the sequence and project to the H-step forecast.
        var gated3 = Engine.Reshape(gated, [batch, seq, d]);
        var pooled = Engine.ReduceMean(gated3, [1], keepDims: false); // [batch, d]
        return MatMulBias(pooled, _forecastWeight, _forecastBias);    // [batch, horizon*Q]
    }

    // Inference forward for a single lookback window using the SAME Engine ops as training.
    // Full quantile forecast for a single lookback window: [H*Q] denormalized (index = qi*H + h).
    private Tensor<T> ForwardEngineQuantiles(Vector<T> input)
    {
        int horizon = _options.ForecastHorizon;
        int numQuantiles = _options.QuantileLevels.Length;
        int outDim = horizon * numQuantiles;
        int seqLen = Math.Min(input.Length, _options.LookbackWindow);
        if (seqLen <= 0) return new Tensor<T>([outDim]);
        var inData = TimeSeriesEngineOps<T>.Standardize(input.GetSubVector(input.Length - seqLen, seqLen), _normMean, _normStd);
        var batchInput = new Tensor<T>([1, seqLen], inData);
        var outBHQ = ForwardBatch(batchInput, 1, seqLen); // [1, H*Q]

        return Tensor<T>.FromVector(
            TimeSeriesEngineOps<T>.Destandardize(outBHQ.Contiguous().ToVector().GetSubVector(0, outDim), _normStd, _normMean));
    }

    // Point forecast = the median (closest-to-0.5) quantile's H-step forecast.
    private Tensor<T> ForwardEngine(Vector<T> input)
    {
        int horizon = _options.ForecastHorizon;
        var all = ForwardEngineQuantiles(input); // [H*Q]
        int medQi = MedianQuantileIndex();
        return Tensor<T>.FromVector(all.ToVector().GetSubVector(medQi * horizon, horizon));
    }

    // Index of the quantile level nearest 0.5 — used as the point forecast.
    private int MedianQuantileIndex()
    {
        var levels = _options.QuantileLevels;
        int best = 0;
        double bestDist = double.MaxValue;
        for (int qi = 0; qi < levels.Length; qi++)
        {
            double dist = Math.Abs(levels[qi] - 0.5);
            if (dist < bestDist) { bestDist = dist; best = qi; }
        }
        return best;
    }

    // ── Prediction ──────────────────────────────────────────────────────────────────
    /// <inheritdoc />
    public override Vector<T> Predict(Matrix<T> input)
    {
        // A one-column time index: the model's own forecasts (in-sample one-step, or past the training series).
        if (TryForecastTimeIndex(input, _trainingSeries, _options.LookbackWindow, NextStep, out var forecasts))
            return forecasts;

        int n = input.Rows;
        int lookback = _options.LookbackWindow;
        var predictions = new Vector<T>(n);

        // In-sample: forecast each position from its proper lookback window of the observed
        // series (a genuine one-step forecast, not a memorized target).
        bool inSample = _trainingSeries.Length == n && n > 0;
        var windows = Enumerable.Range(0, n)
            .Select(i => inSample && Math.Min(lookback, i) > 0
                ? _trainingSeries.GetSubVector(i - Math.Min(lookback, i), Math.Min(lookback, i))
                : input.GetRow(i))
            .ToArray();

        // A window is raw values given without a time, and is taken to end where training ended, as PredictSingle
        // takes it (so a row's prediction is PredictSingle's of its window). The trend of its times comes out
        // here and that of the predicted time goes back below.
        int[] windowEnds = windows.Select(window => EndOf(window.Length)).ToArray();
        windows = windows.Select((window, i) => WithoutTrend(window, windowEnds[i])).ToArray();

        // One batched forward per (effective window length, chunk) instead of one ForwardEngine call per row:
        // AiModelBuilder predicts the whole dataset after fitting, which made per-row inference a large share of a
        // production fit. ForwardEngineQuantiles reads the LAST min(length, LookbackWindow) values of a window, and
        // every op of ForwardBatch acts on each batch row independently, so the values match PredictSingle row by
        // row (TftBatchedPredictTests). Empty windows keep the per-row path.
        int horizon = _options.ForecastHorizon;
        int outDim = horizon * _options.QuantileLevels.Length;
        int pointCol = MedianQuantileIndex() * horizon;
        foreach (var group in Enumerable.Range(0, n)
                     .Where(i => windows[i].Length > 0)
                     .GroupBy(i => Math.Min(windows[i].Length, lookback)))
        {
            int len = group.Key;
            var all = group.ToArray();
            for (int c0 = 0; c0 < all.Length; c0 += PredictChunkRows)
            {
                int rows = Math.Min(PredictChunkRows, all.Length - c0);
                // A nested arena per chunk: its scratch is recycled when the chunk ends without touching any arena
                // the caller has open (whose tensors may still be live).
                using var chunkArena = AiDotNet.Tensors.Helpers.TensorArena.Create();
                int[] chunkRows = all.Skip(c0).Take(rows).ToArray();
                // The last len values of each window
                var data = TimeSeriesEngineOps<T>.Standardize(
                    Vector<T>.Concatenate(chunkRows.Select(r => windows[r].GetSubVector(windows[r].Length - len, len)).ToArray()),
                    _normMean, _normStd);
                var outBHQ = ForwardBatch(new Tensor<T>([rows, len], data), rows, len); // [rows, H*Q]
                var pointForecast = Engine.StridedGather(outBHQ.Contiguous().ToVector(), pointCol, outDim, rows);
                predictions = TimeSeriesEngineOps<T>.Scatter(
                    predictions, chunkRows, TimeSeriesEngineOps<T>.Destandardize(pointForecast, _normStd, _normMean));
            }
        }

        // Empty windows keep the per-row path (ascending row order)
        int[] emptyRows = Enumerable.Range(0, n).Where(i => windows[i].Length == 0).ToArray();
        var emptyPredictions = new Vector<T>(emptyRows.Select(i => NextStep(windows[i])).ToArray());
        return (Vector<T>)Engine.Add(
            TimeSeriesEngineOps<T>.Scatter(predictions, emptyRows, emptyPredictions),
            ArimaEstimation.ToVector<T>(windowEnds.Select(end => TrendOffsetAt(end)).ToArray()));
    }

    // Rows per batched predict forward; bounds activation memory (rows x length x HiddenSize per GRN).
    private const int PredictChunkRows = 256;

    /// <inheritdoc />
    /// <param name="input">A window of the most recent values, oldest first, taken to end where training ended (or where it ends itself, when it is longer); the network reads its last LookbackWindow values. Use <c>Forecast(history, steps)</c> for several steps after a history.</param>
    public override T PredictSingle(Vector<T> input)
    {
        // A window on its own ends where training ended (or where it ends itself, when it is longer).
        if (input is null) throw new ArgumentNullException(nameof(input));
        int end = Math.Max(_trainingSeries.Length, input.Length);
        return WithTrend(new Vector<T>(new[] { NextStep(WithoutTrend(input, end)) }), end)[0];
    }

    // Predict(lookback, horizon) is Forecast of the lookback: the direct horizon, with the trend of each step's own
    // time (the base recursion read every slid window as ending where training ended, so the trend stood still).
    private protected override bool LookbackPredictIsForecast => true;

    // The first forecast step after a window that is already in the model's own terms (the fitted trend and
    // season taken out), in the same terms.
    private T NextStep(Vector<T> window)
    {
        var output = ForwardEngine(window);
        return output.Length > 0 ? output[0] : NumOps.Zero;
    }

    /// <summary>
    /// Forecasts <paramref name="steps"/> values past the end of <paramref name="history"/>, a series taken to
    /// end where the training series ended (or to run past it, when it is longer): the model's forecast of its
    /// horizon, continued from its own forecasts for as long as asked.
    /// </summary>
    /// <param name="history">The series to continue.</param>
    /// <param name="steps">The number of steps to forecast.</param>
    public override Vector<T> Forecast(Vector<T> history, int steps)
    {
        if (history is null) throw new ArgumentNullException(nameof(history), "History cannot be null.");
        if (_trainingSeries.Length == 0) throw new InvalidOperationException("The model must be trained before forecasting.");
        if (steps <= 0) throw new ArgumentException("Number of forecast steps must be positive.", nameof(steps));
        if (history.Length == 0) throw new ArgumentException("The history must hold at least one value.", nameof(history));

        // (The base forecast handed PredictSingle lag features, newest first with a step counter, and
        // PredictSingle read them as a history.)
        int end = EndOf(history.Length);
        Vector<T> extended = WithoutTrend(history, end);
        int start = extended.Length;
        while (extended.Length - start < steps)
        {
            Vector<T> forecast = GuardPredictions(ForwardEngine(extended));
            int taken = Math.Min(forecast.Length, steps - (extended.Length - start));
            if (taken <= 0) throw new InvalidOperationException("The model produced no forecast to continue from.");
            extended = Vector<T>.Concatenate(extended, forecast.GetSubVector(0, taken));
        }

        return WithTrend(extended.GetSubVector(start, steps), end);
    }

    /// <summary>
    /// Multi-horizon forecast for a single lookback window (H denormalized future values).
    /// </summary>
    public Vector<T> ForecastHorizon(Vector<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        int end = Math.Max(_trainingSeries.Length, input.Length);
        var output = ForwardEngine(WithoutTrend(input, end));
        return WithTrend(new Vector<T>(output.ToArray()), end);
    }

    /// <summary>
    /// Returns per-quantile forecasts as a flat vector laid out quantile-major:
    /// <c>[q0_h0..q0_h(H-1), q1_h0..q1_h(H-1), ...]</c> (index = <c>qi*ForecastHorizon + h</c>), in the same
    /// order as <see cref="TemporalFusionTransformerOptions{T}.QuantileLevels"/>. Each level is produced by a
    /// dedicated head column trained with the pinball loss, so the levels give a genuine predictive spread.
    /// </summary>
    public Vector<T> PredictQuantiles(Vector<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        int end = Math.Max(_trainingSeries.Length, input.Length);
        var all = ForwardEngineQuantiles(WithoutTrend(input, end)); // [H*Q] denormalized, index = qi*H + h
        int horizon = _options.ForecastHorizon;
        var offsets = new double[all.Length];
        for (int k = 0; k < offsets.Length; k++) offsets[k] = TrendOffsetAt(end + k % horizon);
        return (Vector<T>)Engine.Add(new Vector<T>(all.ToArray()), ArimaEstimation.ToVector<T>(offsets));
    }

    // ── Helpers ───────────────────────────────────────────────────────────────────
    private void ComputeNormStats(Vector<T> y)
    {
        // The mean and variance in double, rounded once: in Half the sum of squared deviations passes 65504 long
        // before the std does, and the infinite std scaled every target to 0.
        var (mean, variance) = TensorReductionHelper.MeanAndPopulationVarianceAsDouble(Engine, y.AsTensor());
        _normMean = NumOps.FromDouble(mean);
        _normStd = NumOps.FromDouble(Math.Max(Math.Sqrt(variance), 1e-8));
    }

    private Tensor<T> CreateRandomTensor(int[] shape, double stddev)
    {
        int size = 1;
        foreach (var s in shape) size *= s;
        var data = new T[size];
        SeededNoiseTensors.WriteStandardNormal<T>(data, _random, stddev);
        return new Tensor<T>(shape, new Vector<T>(data));
    }

    private Tensor<T> CreateSinusoidalPositionalEncoding(int maxLen, int embeddingDim)
    {
        var encoding = new Tensor<T>([maxLen, embeddingDim]);
        for (int pos = 0; pos < maxLen; pos++)
            for (int i = 0; i < embeddingDim; i++)
            {
                double angle = pos / Math.Pow(10000, (2.0 * (i / 2.0)) / embeddingDim);
                double value = (i % 2 == 0) ? Math.Sin(angle) : Math.Cos(angle);
                encoding[pos * embeddingDim + i] = NumOps.FromDouble(value);
            }
        return encoding;
    }

    // ── Serialization ───────────────────────────────────────────────────────────────
    // The base writes every trainable tensor through the parameter registry. This section used to write
    // them again, so a saved model carried its weights twice. Payloads that start with this marker carry
    // only the configuration and fitted series; an older payload starts with the (positive) lookback window
    // and still carries the tensors, which are read and applied as before.
    private const int RegistryOwnedWeightsMarker = unchecked((int)0xA1D07F72);

    /// <inheritdoc />
    protected override void SerializeCore(BinaryWriter writer)
    {
        writer.Write(RegistryOwnedWeightsMarker);
        writer.Write(_options.LookbackWindow);
        writer.Write(_options.ForecastHorizon);
        writer.Write(_options.HiddenSize);
        writer.Write(_options.NumAttentionHeads);
        writer.Write(_options.NumLayers);

        writer.Write(_trainingSeries.Length);
        for (int i = 0; i < _trainingSeries.Length; i++)
            writer.Write(NumOps.ToDouble(_trainingSeries[i]));

        writer.Write(NumOps.ToDouble(_normMean));
        writer.Write(NumOps.ToDouble(_normStd));
    }

    /// <inheritdoc />
    protected override void DeserializeCore(BinaryReader reader)
    {
        int first = reader.ReadInt32();
        bool legacyCarriesWeights = first != RegistryOwnedWeightsMarker;
        _options.LookbackWindow = legacyCarriesWeights ? first : reader.ReadInt32();
        _options.ForecastHorizon = reader.ReadInt32();
        _options.HiddenSize = reader.ReadInt32();
        _options.NumAttentionHeads = reader.ReadInt32();
        _options.NumLayers = reader.ReadInt32();

        int seriesLen = reader.ReadInt32();
        _trainingSeries = new Vector<T>(seriesLen);
        for (int i = 0; i < seriesLen; i++)
            _trainingSeries[i] = NumOps.FromDouble(reader.ReadDouble());

        _normMean = NumOps.FromDouble(reader.ReadDouble());
        _normStd = NumOps.FromDouble(reader.ReadDouble());

        if (!legacyCarriesWeights) return;

        // Restore parameter values into the freshly-initialized tensors (shapes fixed by options).
        foreach (var p in CollectAllTrainableParameters())
        {
            var loaded = DeserializeTensor(reader);
            for (int k = 0; k < Math.Min(loaded.Length, p.Length); k++) p[k] = loaded[k];
        }
    }

    private Tensor<T> DeserializeTensor(BinaryReader reader)
    {
        int rank = reader.ReadInt32();
        var shape = new int[rank];
        for (int i = 0; i < rank; i++) shape[i] = reader.ReadInt32();
        int size = 1;
        foreach (var s in shape) size *= s;
        var data = new T[size];
        for (int i = 0; i < size; i++) data[i] = NumOps.FromDouble(reader.ReadDouble());
        return new Tensor<T>(shape, new Vector<T>(data));
    }

    // ── Metadata ──────────────────────────────────────────────────────────────────
    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            Name = "TemporalFusionTransformer",
            Description = "TFT (Lim et al. 2021) with GRN gating, variable selection, and interpretable attention; tape-trained point forecast.",
            Complexity = ParameterCount,
            AdditionalInfo = new Dictionary<string, object>
            {
                ["HiddenSize"] = _options.HiddenSize,
                ["NumAttentionHeads"] = _options.NumAttentionHeads,
                ["NumLayers"] = _options.NumLayers,
                ["DropoutRate"] = _options.DropoutRate,
                ["UseVariableSelection"] = _options.UseVariableSelection,
                ["LookbackWindow"] = _options.LookbackWindow,
                ["ForecastHorizon"] = _options.ForecastHorizon,
                ["Architecture"] = "Embedding + VariableSelection(GRN) + Enrichment(GRN) + InterpretableMHA + PostGRN + ForecastHead"
            }
        };
    }

    /// <inheritdoc />
    protected override IFullModel<T, Matrix<T>, Vector<T>> CreateInstance()
    {
        return new TemporalFusionTransformer<T>(new TemporalFusionTransformerOptions<T>(_options));
    }

    // ParameterCount restated a fold the base now derives from generated component registration.
    // Removed under AIDN082.
}
