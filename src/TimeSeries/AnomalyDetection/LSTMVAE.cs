using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Extensions;
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.TimeSeries.AnomalyDetection;

/// <summary>
/// Implements LSTM-VAE (Long Short-Term Memory Variational Autoencoder) for anomaly detection.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// LSTM-VAE combines the sequential modeling capabilities of LSTMs with the probabilistic
/// framework of Variational Autoencoders. It learns a compressed latent representation
/// of normal time series patterns and detects anomalies as points with high reconstruction error.
/// </para>
/// <para>
/// Key components:
/// - LSTM Encoder: an LSTM run over the window, one value per step; its last hidden state gives the latent mean and log-variance
/// - Latent Space: Probabilistic representation (mean and variance)
/// - LSTM Decoder: an LSTM fed the latent sample at every step, with a linear head per step reconstructing the window
/// - Training: the negative ELBO (reconstruction MSE + KLWeight * KL) with Adam on the gradient tape
/// - Anomaly Detection: the reconstruction error of the window decoded from the posterior mean
/// </para>
/// <para><b>For Beginners:</b> LSTM-VAE is like a compression and decompression system for time series:
/// 1. The encoder "compresses" your time series into a simpler representation
/// 2. The decoder tries to "decompress" it back to the original
/// 3. For normal patterns, this works well (low reconstruction error)
/// 4. For anomalies, the reconstruction is poor (high error) because the model hasn't seen such patterns
///
/// Think of it like a photocopier that's been trained on normal documents - it copies normal
/// pages perfectly but produces poor copies of unusual documents, making them easy to identify.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var normalTrainingData = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// var normalLabels = new Vector&lt;double&gt;(new double[] { 0.0, 1.0, 0.0, 1.0 });
/// var testData = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// // Create an LSTM-VAE model for detecting anomalies via reconstruction error
/// var options = new LSTMVAEOptions&lt;double&gt;();
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new LSTMVAE&lt;double&gt;(options))
///     .Build(normalTrainingData, normalLabels);
/// Vector&lt;double&gt; reconstructionErrors = result.Predict(testData);
/// </code>
/// </example>
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.RecurrentNetwork)]
[ModelCategory(ModelCategory.Autoencoder)]
[ModelCategory(ModelCategory.AnomalyDetection)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("A Multimodal Anomaly Detector for Robot-Assisted Feeding Using an LSTM-Based Variational Autoencoder", "https://arxiv.org/abs/1711.00614", Year = 2018, Authors = "Daehyung Park, Yuuna Hoshi, Charles C. Kemp")]
public partial class LSTMVAE<T> : TimeSeriesModelBase<T>
{
    private readonly LSTMVAEOptions<T> _options;

    private static readonly INumericOperations<T> _numOps = MathHelper.GetNumericOperations<T>();

    // Log-variance bounds applied before exponentiating (see Forward).
    private const double LogVarianceFloor = -30.0;
    private const double LogVarianceCeiling = 20.0;

    // Windows scored per forward pass when calibrating the threshold: bounds the recurrent state and reconstruction
    // tensors whatever the number of training rows.
    private const int CalibrationChunkRows = 1024;

    // The window width the encoder and decoder were built for. The options object stays caller-owned and mutable, so
    // training, padding and scoring read this construction-time value: a later edit of WindowSize cannot make the
    // windows narrower or wider than the decoder's reconstruction.
    private readonly int _windowSize;

    // Encoder: an LSTM over the window's values, then the mean and log-variance heads on its last hidden state.
    private LSTMEncoderTensor<T> _encoder;

    // Decoder: an LSTM fed the latent at every step, with a linear head per step.
    private LSTMDecoderTensor<T> _decoder;

    // Anomaly threshold
    private T _reconstructionThreshold;

    /// <summary>
    /// Initializes a new instance of the LSTMVAE class.
    /// </summary>
    public LSTMVAE(LSTMVAEOptions<T>? options = null)
        : base(options ??= new LSTMVAEOptions<T>())
    {
        _options = options;
        Options = _options;
        if (_options.WindowSize <= 0) throw new ArgumentException("WindowSize must be positive.", nameof(options));
        if (_options.LatentDim <= 0) throw new ArgumentException("LatentDim must be positive.", nameof(options));
        if (_options.HiddenSize <= 0) throw new ArgumentException("HiddenSize must be positive.", nameof(options));
        if (_options.BatchSize <= 0) throw new ArgumentException("BatchSize must be positive.", nameof(options));

        _windowSize = _options.WindowSize;
        _encoder = new LSTMEncoderTensor<T>(_windowSize, _options.LatentDim, _options.HiddenSize, SeedOr(42));
        _decoder = new LSTMDecoderTensor<T>(_options.LatentDim, _windowSize, _options.HiddenSize, SeedOr(43));

        _reconstructionThreshold = _numOps.FromDouble(0.1);
    }

    /// <summary>
    /// Trains the encoder and decoder by minimizing the negative evidence lower bound with Adam, one batch of
    /// windows (the input's rows) per step.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The per-window loss is <c>(1/n) Σ_t (x_t − x̂_t)² + KLWeight · KL</c> with
    /// <c>KL = −½ Σ_j (1 + logσ²_j − μ_j² − σ²_j)</c>, averaged over the batch. The reconstruction term is the
    /// Gaussian negative log-likelihood of a fixed-variance decoder up to constants (Park et al. 2018 score the same
    /// reconstruction error), taken as a per-value mean so it does not grow with the window, and the KL term is the
    /// closed-form divergence of the diagonal posterior from N(0, I) (Kingma &amp; Welling 2014), weighted by
    /// <see cref="LSTMVAEOptions{T}.KLWeight"/> (β of β-VAE).
    /// </para>
    /// <para>
    /// The decoder reads the reparametrised sample z = μ + exp(½ logσ²) · ε, ε ~ N(0, I) drawn from the model's
    /// seeded random generator. ε travels in the batch tensor itself, so a compiled training plan sees a fresh
    /// draw on every replay. After training the anomaly threshold is the 95th percentile of the training windows'
    /// (deterministic) scores, scored in bounded chunks.
    /// </para>
    /// <para>
    /// A callback or patience stop ends the epochs early and still calibrates the threshold for the weights reached.
    /// A cancellation (the caller's token or MaxTrainingTimeSeconds) stops the run before calibration, and the weights
    /// and threshold are rolled back to the detector the run started from, so the model never pairs partially
    /// updated weights with a threshold calibrated for other weights.
    /// </para>
    /// </remarks>
    protected override void TrainCore(Matrix<T> x, Vector<T> y)
    {
        int window = _windowSize, latent = _options.LatentDim;
        if (x.Rows == 0) throw new ArgumentException("LSTM-VAE needs at least one training window.", nameof(x));
        int observed = Math.Min(x.Columns, window);

        // The dataset is allocated outside the base training TensorArena (as DeepANT's): the first step's tape
        // disposal resets that arena, and a padded window tensor built inside it would be overwritten before the
        // second batch and the threshold calibration read it.
        Tensor<T> windows;
        using (AiDotNet.Tensors.Helpers.TensorArena.Suspend())
        {
            windows = ToWindows(Tensor<T>.FromMatrix(x));
        }

        var optimizer = new AdamOptimizer<T, Tensor<T>, Tensor<T>>(null, new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = _options.LearningRate,
            UseAdaptiveLearningRate = false,
            UseAdaptiveBetas = false,
            EnableGradientClipping = false,
        });
        var parameters = Training.TapeTrainingStep<T>.CollectParameters(new ILayer<T>[] { _encoder, _decoder });
        var random = RandomHelper.CreateSeededRandom(SeedOr(42));

        // The detector this run starts from (Train does not reinitialize the weights): restored together with its
        // threshold if a cancellation stops the run before the new threshold is calibrated.
        var startWeights = SnapshotParameters(parameters, null);
        T startThreshold = _reconstructionThreshold;

        try
        {
            for (int epoch = 0; epoch < _options.Epochs; epoch++)
            {
                TrainingCancellationToken.ThrowIfCancellationRequested();
                var batchSizes = new List<int>();
                var batchLosses = new List<T>();
                for (int start = 0; start < x.Rows; start += _options.BatchSize)
                {
                    int batch = Math.Min(_options.BatchSize, x.Rows - start);
                    // One step's data [B, WindowSize + LatentDim]: the windows, then their ε. Outside the arena, like
                    // the windows it is cut from, so the step's own arena reset cannot recycle it mid-step.
                    Tensor<T> data;
                    using (AiDotNet.Tensors.Helpers.TensorArena.Suspend())
                    {
                        data = Engine.TensorConcatenate(new[]
                        {
                            Engine.TensorSlice(windows, new[] { start, 0 }, new[] { batch, window }),
                            StandardNormal(random, batch, latent),
                        }, 1);
                    }
                    T loss = TrainTapeBatch(Array.Empty<ITrainableLayer<T>>(), data, data,
                        step => Forward(
                            Engine.TensorSlice(step, new[] { 0, 0 }, new[] { step.Shape[0], window }),
                            Engine.TensorSlice(step, new[] { 0, window }, new[] { step.Shape[0], latent }),
                            observed).Loss,
                        static (value, _) => value, optimizer, extraParameters: parameters);
                    batchSizes.Add(batch);
                    batchLosses.Add(loss);
                }
                if (!ReportEpoch(epoch, _options.Epochs, _numOps.FromDouble(EpochLoss(batchSizes, ArimaEstimation.ToDoubles(new Vector<T>(batchLosses)))))) break;
            }

            // ReportEpoch returns false for a cancellation as well as for a callback or patience stop; only the latter
            // two leave weights worth calibrating.
            TrainingCancellationToken.ThrowIfCancellationRequested();

            // Threshold: the 95th percentile of the training windows' scores, scored as DetectAnomalies scores them.
            _reconstructionThreshold = CalibrateThreshold(windows, observed);
        }
        catch (OperationCanceledException)
        {
            RestoreParameters(parameters, startWeights);
            _reconstructionThreshold = startThreshold;
            ModelParameters = new Vector<T>(1);
            ModelParameters[0] = _reconstructionThreshold;
            throw;
        }

        // Populate ModelParameters
        ModelParameters = new Vector<T>(1);
        ModelParameters[0] = _reconstructionThreshold;
    }

    /// <summary>
    /// The 95th percentile of the windows' anomaly scores, scored with the current weights
    /// <see cref="CalibrationChunkRows"/> windows at a time so only the scalar errors are retained.
    /// </summary>
    private T CalibrateThreshold(Tensor<T> windows, int observed)
    {
        int rows = windows.Shape[0];
        var errors = new double[rows];
        for (int start = 0; start < rows; start += CalibrationChunkRows)
        {
            TrainingCancellationToken.ThrowIfCancellationRequested();
            int count = Math.Min(CalibrationChunkRows, rows - start);
            // A nested arena per chunk recycles the chunk's scratch without touching the training arena.
            using var chunkArena = AiDotNet.Tensors.Helpers.TensorArena.Create();
            var chunk = Engine.TensorSlice(windows, new[] { start, 0 }, new[] { count, _windowSize });
            var chunkErrors = ArimaEstimation.ToDoubles(Forward(chunk, null, observed).ReconstructionError.ToVector());
            Array.Copy(chunkErrors, 0, errors, start, count);
        }
        Array.Sort(errors);
        int idx = (int)(0.95 * rows);
        return _numOps.FromDouble(errors[Math.Min(idx, rows - 1)]);
    }

    /// <summary>
    /// Rejects a training matrix with no columns before <c>Train</c> resets the model: a window with no observed
    /// values has no reconstruction error to minimize (its mean over zero values is undefined), and zero padding does
    /// not make it one. A one-column matrix stays valid.
    /// </summary>
    protected override void ValidateTrainingInputs(Matrix<T> x, Vector<T> y)
    {
        base.ValidateTrainingInputs(x, y);
        if (x.Columns == 0)
            throw new ArgumentException("LSTM-VAE needs at least one value per training window; the input has no columns.", nameof(x));
    }

    /// <summary>
    /// One pass of the LSTM-VAE over a batch of windows.
    /// </summary>
    /// <param name="windows">The windows, <c>[B, WindowSize]</c>.</param>
    /// <param name="epsilon">ε for the reparametrised sample, <c>[B, LatentDim]</c>; null decodes the posterior
    /// mean (z = μ), as scoring does.</param>
    /// <param name="observed">How many leading values of each window are data; the reconstruction error is the mean
    /// over those (the rest is zero padding of a shorter input).</param>
    /// <returns>The encoder's last hidden state, μ, logσ², z, the reconstruction <c>[B, WindowSize]</c>, each
    /// window's reconstruction error and KL divergence <c>[B]</c>, and the batch loss (their β-weighted sum,
    /// averaged over the batch).</returns>
    internal (Tensor<T> Hidden, Tensor<T> Mean, Tensor<T> LogVar, Tensor<T> Latent, Tensor<T> Reconstruction,
        Tensor<T> ReconstructionError, Tensor<T> KL, Tensor<T> Loss) Forward(Tensor<T> windows, Tensor<T>? epsilon, int observed)
    {
        var (hidden, mean, logVar) = _encoder.Encode(windows);

        // CLAMP THE LOG-VARIANCE BEFORE EXPONENTIATING. logσ² is a free network output; past ~710 exp overflows and
        // z becomes Infinity/NaN. [-30, 20] is CompVis latent-diffusion's DiagonalGaussianDistribution bound
        // (torch.clamp(logvar, -30.0, 20.0)): wide enough that a healthy encoder never reaches it. The KL term reads
        // the same bounded value, so its exp(logσ²) cannot overflow either.
        var boundedLogVar = Engine.TensorClamp(logVar, _numOps.FromDouble(LogVarianceFloor), _numOps.FromDouble(LogVarianceCeiling));

        var latent = epsilon is null
            ? mean
            : Engine.TensorAdd(mean, Engine.TensorMultiply(
                Engine.TensorExp(Engine.TensorMultiplyScalar(boundedLogVar, _numOps.FromDouble(0.5))), epsilon));

        var reconstruction = _decoder.Decode(latent);

        int batch = windows.Shape[0];
        var target = windows;
        var predicted = reconstruction;
        if (observed < _windowSize)
        {
            target = Engine.TensorSlice(windows, new[] { 0, 0 }, new[] { batch, observed });
            predicted = Engine.TensorSlice(reconstruction, new[] { 0, 0 }, new[] { batch, observed });
        }
        var diff = Engine.TensorSubtract(target, predicted);
        var reconstructionError = Engine.ReduceMean(Engine.TensorMultiply(diff, diff), new[] { 1 }, keepDims: false);

        // KL = -1/2 Σ_j (1 + logσ²_j - μ_j² - exp(logσ²_j)). Outside [floor, ceiling] exp(logσ²) is continued by its
        // tangent at the bound, exp(b)·(1 + logσ² - b) with b the clamped value: exp still only sees the bounded value,
        // but the KL keeps a bounded, nonzero gradient -1/2 (1 - exp(b)) there, which pulls a saturated coordinate back
        // into range (the clamp alone has zero adjoint outside it, so that coordinate would stop learning). Inside
        // the range logσ² - b is exactly 0 and the term is exactly exp(logσ²).
        var expBounded = Engine.TensorExp(boundedLogVar);
        var variance = Engine.TensorAdd(expBounded, Engine.TensorMultiply(expBounded, Engine.TensorSubtract(logVar, boundedLogVar)));
        var klTerms = Engine.TensorSubtract(
            Engine.TensorSubtract(Engine.TensorAddScalar(logVar, _numOps.One), Engine.TensorMultiply(mean, mean)),
            variance);
        var kl = Engine.TensorMultiplyScalar(Engine.ReduceSum(klTerms, new[] { 1 }, keepDims: false), _numOps.FromDouble(-0.5));

        var perWindow = Engine.TensorAdd(reconstructionError, Engine.TensorMultiplyScalar(kl, _numOps.FromDouble(_options.KLWeight)));
        var loss = Engine.ReduceMean(perWindow, new[] { 0 }, keepDims: false);

        return (hidden, mean, logVar, latent, reconstruction, reconstructionError, kl, loss);
    }

    /// <summary>
    /// The epoch's loss for reporting: the mean per-window loss, Σ_b n_b·loss_b / Σ_b n_b over its batches, so a short
    /// last batch carries the weight of its own windows only. Equal-size batches give the plain mean of their losses.
    /// </summary>
    internal static double EpochLoss(IReadOnlyList<int> batchSizes, IReadOnlyList<double> batchLosses)
    {
        double sum = 0.0;
        long windows = 0;
        for (int b = 0; b < batchSizes.Count; b++)
        {
            sum += batchSizes[b] * batchLosses[b];
            windows += batchSizes[b];
        }
        return windows == 0 ? 0.0 : sum / windows;
    }

    // Rows [B, n] as windows [B, WindowSize]: truncated past WindowSize, zero-padded on the right below it.
    private Tensor<T> ToWindows(Tensor<T> rows)
    {
        int batch = rows.Shape[0], columns = rows.Shape[1], window = _windowSize;
        if (columns == window) return rows;
        if (columns > window) return Engine.TensorSlice(rows, new[] { 0, 0 }, new[] { batch, window });
        var padding = new Tensor<T>(new[] { batch, window - columns });
        return columns == 0 ? padding : Engine.TensorConcatenate(new[] { rows, padding }, 1);
    }

    // ε ~ N(0, I) of shape [rows, columns], drawn in row-major order from the training generator.
    [AiDotNet.Attributes.ScalarKernel("one Gaussian draw per latent coordinate from the model's seeded System.Random; there is no engine op for a host RNG stream")]
    private static Tensor<T> StandardNormal(Random random, int rows, int columns)
    {
        var values = new T[rows * columns];
        for (int i = 0; i < values.Length; i++) values[i] = _numOps.FromDouble(random.NextGaussian());
        return new Tensor<T>(new[] { rows, columns }, new Vector<T>(values));
    }

    /// <inheritdoc />
    public override Vector<T> Predict(Matrix<T> input)
    {
        // A one-column input is the series to score: the anomaly score of each value's window.
        if (TryScoreSeries(input, _windowSize, PredictSingle, out var scores))
        {
            return scores;
        }

        // Reconstruct every row from its own input window (see DeepARModel.Predict: the prior
        // i < _trainingSeries.Length shortcut returned memorized training values for OOS rows).
        return TimeSeriesEngineOps<T>.PredictRows(input, PredictSingle);
    }

    /// <summary>
    /// Scores <paramref name="horizon"/> future steps from <paramref name="lookback"/> without feeding
    /// reconstruction error back into the data window: at each step the window is scored via the posterior
    /// mean and advanced by the decoder's reconstructed value (data units, not squared error).
    /// </summary>
    internal override Vector<T>? TryForecastFromLookback(Vector<T> lookback, int horizon)
    {
        if (lookback.Length == 0)
            throw new ArgumentException("Lookback window cannot be empty.", nameof(lookback));

        int observed = Math.Min(lookback.Length, _windowSize);
        var window = lookback.Length > _windowSize
            ? lookback.GetSubVector(lookback.Length - _windowSize, _windowSize)
            : lookback.Clone();
        var scores = new T[horizon];
        for (int h = 0; h < horizon; h++)
        {
            var windows = ToWindows(Engine.Reshape(Tensor<T>.FromVector(window), new[] { 1, window.Length }));
            var (_, _, _, _, reconstruction, error, _, _) = Forward(windows, null, observed);
            scores[h] = error.Data.Span[0];
            T nextValue = reconstruction.Data.Span[observed - 1];
            window = window.Length > 1
                ? Vector<T>.Concatenate(window.GetSubVector(1, window.Length - 1), new Vector<T>(new[] { nextValue }))
                : new Vector<T>(new[] { nextValue });
        }

        return new Vector<T>(scores);
    }

    /// <summary>
    /// The anomaly score of one window: the mean squared error of its reconstruction from the posterior mean
    /// (z = μ, no sampling, so the score is deterministic).
    /// </summary>
    public override T PredictSingle(Vector<T> input)
    {
        int observed = Math.Min(input.Length, _windowSize);
        if (observed == 0) return _numOps.Zero;
        var windows = ToWindows(Engine.Reshape(Tensor<T>.FromVector(input), new[] { 1, input.Length }));
        return Forward(windows, null, observed).ReconstructionError[0];
    }

    /// <summary>
    /// Detects anomalies in a time series using reconstruction error.
    /// </summary>
    public bool[] DetectAnomalies(Matrix<T> data)
    {
        var reconstructionErrors = TimeSeriesEngineOps<T>.PredictRows(data, PredictSingle);
        return TimeSeriesEngineOps<T>.GreaterThan(reconstructionErrors, _reconstructionThreshold);
    }

    /// <summary>
    /// Computes anomaly scores for a time series.
    /// </summary>
    public Vector<T> ComputeAnomalyScores(Matrix<T> data)
    {
        return TimeSeriesEngineOps<T>.PredictRows(data, PredictSingle);
    }

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            Name = "LSTM-VAE",
            Description = "LSTM Variational Autoencoder for time series anomaly detection",
            Complexity = ParameterCount,
            FeatureCount = _windowSize,
            AdditionalInfo = new Dictionary<string, object>
            {
                { "LatentDim", _options.LatentDim },
                { "WindowSize", _windowSize },
                { "HiddenSize", _options.HiddenSize },
                { "ReconstructionThreshold", _numOps.ToDouble(_reconstructionThreshold) }
            }
        };
    }

    /// <inheritdoc />
    protected override IFullModel<T, Matrix<T>, Vector<T>> CreateInstance()
    {
        return new LSTMVAE<T>(new LSTMVAEOptions<T>(_options));
    }

    /// <inheritdoc />
    protected override Vector<T> GetLayerParameterGradients()
    {
        var encoderGrads = _encoder.GetParameterGradients();
        var decoderGrads = _decoder.GetParameterGradients();
        return Vector<T>.Concatenate(encoderGrads, decoderGrads);
    }

    // Marks the stacked-gate LSTM encoder layout (bias [4H], input weights [4H, 1], hidden weights [4H, H]).
    // Checkpoints written before it held a differently shaped and named encoder recurrence; the stable-ID restore
    // skips those slots while the mean and log-variance heads still match.
    internal const int StateFormatMarker = 0x4C564145; // "LVAE"
    internal const int CurrentStateFormat = 1;

    /// <summary>Writes the state-format marker after the base payload.</summary>
    protected override void SerializeCore(BinaryWriter writer)
    {
        writer.Write(StateFormatMarker);
        writer.Write(CurrentStateFormat);
    }

    /// <summary>
    /// Refuses a trained checkpoint from an earlier state format: its encoder recurrence cannot be restored into the
    /// current layout, so loading it would score with freshly initialized encoder gates while reporting a trained
    /// detector. It must be retrained and saved again. An untrained checkpoint carries no fitted state and loads as
    /// before.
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
                "loaded. Earlier formats stored a differently shaped LSTM encoder, so its gates cannot be restored into " +
                "the current layout. Retrain the model and save it again.");
        }
    }
}

/// <summary>
/// Options for LSTM-VAE model.
/// </summary>
public class LSTMVAEOptions<T> : TimeSeriesRegressionOptions<T>
{
    public int WindowSize { get; set; } = 50;
    [AiDotNet.Attributes.PaperDefault(3, Source = "Park et al. 2018, Sec. V: 3-dimensional latent variables")]
    public int LatentDim { get; set; } = 3;
    public int HiddenSize { get; set; } = 64;
    [AiDotNet.Attributes.PaperDefault(0.001, Source = "Park et al. 2018, Sec. V: Adam with a learning rate of 0.001")]
    public double LearningRate { get; set; } = 0.001;
    public int Epochs { get; set; } = 50;
    public int BatchSize { get; set; } = 32;

    /// <summary>
    /// Weight for KL divergence term in the loss function (beta in β-VAE).
    /// Higher values encourage more regularized latent space.
    /// </summary>
    public double KLWeight { get; set; } = 0.001;

    public LSTMVAEOptions() { }

    public LSTMVAEOptions(LSTMVAEOptions<T> other)
        : base(other)
    {
        if (other == null) throw new ArgumentNullException(nameof(other));
        WindowSize = other.WindowSize;
        LatentDim = other.LatentDim;
        HiddenSize = other.HiddenSize;
        LearningRate = other.LearningRate;
        Epochs = other.Epochs;
        BatchSize = other.BatchSize;
        KLWeight = other.KLWeight;
    }
}

/// <summary>
/// The LSTM-VAE encoder: an LSTM run over the window one value per step, and two linear heads on its final hidden
/// state giving the posterior mean and log-variance.
/// </summary>
/// <remarks>
/// The cell is the standard LSTM (gate order i, f, g, o): with <c>a = W_x x_t + W_h h_{t-1} + b</c> split into four
/// H-wide blocks, <c>c_t = σ(a_f) ⊙ c_{t-1} + σ(a_i) ⊙ tanh(a_g)</c> and <c>h_t = σ(a_o) ⊙ tanh(c_t)</c>, from
/// <c>h_0 = c_0 = 0</c>. Then <c>μ = W_μ h_n + b_μ</c> and <c>logσ² = W_σ h_n + b_σ</c>. Trained on the gradient tape.
/// </remarks>
// Rank 1 at the layer surface, as CONSTRUCTED: `base(new[] { inputSize }, new[] { latentDim * 2 })`. ForwardTraced
// encodes one window [W] into [mean | logVar]; the model drives the batched Encode directly.
[TensorLayout(TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal partial class LSTMEncoderTensor<T> : NeuralNetworks.Layers.LayerBase<T>, IShapeContract
{
    /// <inheritdoc />
    /// <remarks>
    /// HAND-WRITTEN because the emitted width is the VAE's [mean | logVar] packing, <c>2 · latentDim</c>, set by the
    /// latent size alone and independent of how long the window was.
    /// </remarks>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        if (inputRank != 1 || _latentDim <= 0) return null;

        return new[]
        {
            new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_latentDim * 2)),
        };
    }

    private readonly int _windowSize;
    private readonly int _latentDim;
    private readonly int _hiddenSize;

    // LSTM weights, the four gates stacked in the order (i, f, g, o).
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T> _inputWeights;   // [4H, 1]
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T> _hiddenWeights;  // [4H, H]
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T> _bias;           // [4H]

    // Mean head
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T> _meanWeights;    // [L, H]
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T> _meanBias;       // [L]

    // Log-variance head
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T> _logVarWeights;  // [L, H]
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T> _logVarBias;     // [L]

    public override bool SupportsTraining => true;

    public override void ResetState() { }

    /// <summary>
    /// Encodes one window <c>[W]</c>; the output is [mean | logVar] concatenated (2 · latentDim).
    /// </summary>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        var (_, mean, logVar) = Encode(Engine.Reshape(input, new[] { 1, input.Length }));
        return Engine.Reshape(Engine.TensorConcatenate(new[] { mean, logVar }, 1), new[] { _latentDim * 2 });
    }

    public LSTMEncoderTensor(int inputSize, int latentDim, int hiddenSize, int seed = 42)
        : base(new[] { inputSize }, new[] { latentDim * 2 })
    {
        _windowSize = inputSize;
        _latentDim = latentDim;
        _hiddenSize = hiddenSize;

        var random = RandomHelper.CreateSeededRandom(seed);
        (_inputWeights, _hiddenWeights, _bias) = LstmInitialization<T>.Create(Engine, 1, hiddenSize, random);

        double stddev = Math.Sqrt(2.0 / Math.Max(1, hiddenSize));
        _meanWeights = LstmInitialization<T>.Uniform(Engine, new[] { latentDim, hiddenSize }, stddev, random);
        _meanBias = new Tensor<T>(new[] { latentDim });
        _logVarWeights = LstmInitialization<T>.Uniform(Engine, new[] { latentDim, hiddenSize }, stddev, random);
        _logVarBias = new Tensor<T>(new[] { latentDim });
    }

    /// <summary>
    /// Runs the LSTM over each window, one value per step, and applies the two heads to its last hidden state.
    /// </summary>
    /// <param name="windows">The windows, <c>[B, T]</c>.</param>
    /// <returns>The last hidden state <c>[B, H]</c>, μ and logσ² <c>[B, L]</c>.</returns>
    public (Tensor<T> Hidden, Tensor<T> Mean, Tensor<T> LogVar) Encode(Tensor<T> windows)
    {
        if (windows.Rank != 2)
            throw new ArgumentException("Expected windows of shape [batch, steps].", nameof(windows));
        int batch = windows.Shape[0];
        var hidden = new Tensor<T>(new[] { batch, _hiddenSize });
        var cell = new Tensor<T>(new[] { batch, _hiddenSize });
        for (int t = 0; t < windows.Shape[1]; t++)
        {
            var step = Engine.Reshape(Engine.TensorNarrow(windows, 1, t, 1), new[] { batch, 1 });
            (hidden, cell) = Engine.TensorLstmCell(step, hidden, cell, _inputWeights, _hiddenWeights, _bias);
        }

        var mean = Engine.TensorAdd(Engine.TensorMatMul(hidden, Engine.TensorTranspose(_meanWeights)), _meanBias);
        var logVar = Engine.TensorAdd(Engine.TensorMatMul(hidden, Engine.TensorTranspose(_logVarWeights)), _logVarBias);
        return (hidden, mean, logVar);
    }
}

/// <summary>
/// The LSTM-VAE decoder: an LSTM that reads the latent z at every one of the window's steps, and a linear head
/// mapping each step's hidden state to that step's reconstructed value.
/// </summary>
/// <remarks>
/// The same cell as the encoder's (gate order i, f, g, o) from <c>h_0 = c_0 = 0</c> with input z at every step;
/// <c>x̂_t = w_o · h_t + b_o</c>. Trained on the gradient tape.
/// </remarks>
// Rank 1 at the layer surface, as CONSTRUCTED: `base(new[] { latentDim }, new[] { outputSize })`.
[TensorLayout(TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal partial class LSTMDecoderTensor<T> : NeuralNetworks.Layers.LayerBase<T>, IShapeContract
{
    /// <inheritdoc />
    /// <remarks>
    /// HAND-WRITTEN because the width is the number of reconstructed steps (the window size), not the latent size
    /// it was handed.
    /// </remarks>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        if (inputRank != 1 || _outputSize <= 0) return null;

        return new[]
        {
            new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_outputSize)),
        };
    }

    private readonly int _latentDim;
    private readonly int _outputSize;
    private readonly int _hiddenSize;

    // LSTM weights, the four gates stacked in the order (i, f, g, o).
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T> _inputWeights;   // [4H, L]
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T> _hiddenWeights;  // [4H, H]
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T> _bias;           // [4H]

    // Per-step output head (shared over steps)
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T> _outputWeights;  // [1, H]
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T> _outputBias;     // [1]

    public override bool SupportsTraining => true;

    public override void ResetState() { }

    /// <summary>Decodes one latent <c>[L]</c> into a window <c>[outputSize]</c>.</summary>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
        => Engine.Reshape(Decode(Engine.Reshape(input, new[] { 1, input.Length })), new[] { _outputSize });

    public LSTMDecoderTensor(int latentDim, int outputSize, int hiddenSize, int seed = 42)
        : base(new[] { latentDim }, new[] { outputSize })
    {
        _latentDim = latentDim;
        _outputSize = outputSize;
        _hiddenSize = hiddenSize;

        var random = RandomHelper.CreateSeededRandom(seed);
        (_inputWeights, _hiddenWeights, _bias) = LstmInitialization<T>.Create(Engine, latentDim, hiddenSize, random);
        _outputWeights = LstmInitialization<T>.Uniform(Engine, new[] { 1, hiddenSize }, Math.Sqrt(2.0 / Math.Max(1, hiddenSize)), random);
        _outputBias = new Tensor<T>(new[] { 1 });
    }

    /// <summary>
    /// Reconstructs a window from each latent.
    /// </summary>
    /// <param name="latent">z, <c>[B, L]</c>.</param>
    /// <returns>The reconstruction <c>[B, outputSize]</c>.</returns>
    public Tensor<T> Decode(Tensor<T> latent)
    {
        if (latent.Rank != 2 || latent.Shape[1] != _latentDim)
            throw new ArgumentException($"Expected latents of shape [batch, {_latentDim}].", nameof(latent));
        int batch = latent.Shape[0];
        var hidden = new Tensor<T>(new[] { batch, _hiddenSize });
        var cell = new Tensor<T>(new[] { batch, _hiddenSize });
        var head = Engine.TensorTranspose(_outputWeights);                      // [H, 1]
        var steps = new Tensor<T>[_outputSize];
        for (int t = 0; t < _outputSize; t++)
        {
            (hidden, cell) = Engine.TensorLstmCell(latent, hidden, cell, _inputWeights, _hiddenWeights, _bias);
            steps[t] = Engine.TensorAdd(Engine.TensorMatMul(hidden, head), _outputBias); // [B, 1]
        }
        return Engine.TensorConcatenate(steps, 1);
    }
}

/// <summary>Initialization shared by the LSTM-VAE encoder and decoder cells.</summary>
internal static class LstmInitialization<T>
{
    /// <summary>
    /// Stacked (i, f, g, o) LSTM weights: W_x [4H, input] and W_h [4H, H] uniform in ±sqrt(2 / (fan-in + H)) and
    /// ±sqrt(2 / 2H) (as DeepARLstmCellTape), and a bias of zero but for a forget-gate bias of one.
    /// </summary>
    public static (Tensor<T> InputWeights, Tensor<T> HiddenWeights, Tensor<T> Bias) Create(
        IEngine engine, int inputSize, int hiddenSize, Random random)
    {
        // Weights are persistent model state: build them outside any active TensorArena (a model constructed or
        // retrained inside a caller's arena would otherwise hold weights the arena reissues after Reset/Dispose).
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        var numOps = MathHelper.GetNumericOperations<T>();
        var inputWeights = Uniform(engine, new[] { 4 * hiddenSize, inputSize }, Math.Sqrt(2.0 / (inputSize + hiddenSize)), random);
        var hiddenWeights = Uniform(engine, new[] { 4 * hiddenSize, hiddenSize }, Math.Sqrt(2.0 / (2 * hiddenSize)), random);
        var forgetBias = new Tensor<T>(new[] { hiddenSize });
        engine.TensorFill(forgetBias, numOps.One);
        var bias = engine.TensorConcatenate(new[]
        {
            new Tensor<T>(new[] { hiddenSize }),
            forgetBias,
            new Tensor<T>(new[] { 2 * hiddenSize }),
        }, 0);
        return (inputWeights, hiddenWeights, bias);
    }

    /// <summary>(u · 2 − 1) · stddev with u uniform in [0, 1), drawn in row-major order.</summary>
    public static Tensor<T> Uniform(IEngine engine, int[] shape, double stddev, Random random)
    {
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        var numOps = MathHelper.GetNumericOperations<T>();
        return engine.TensorMultiplyScalar(
            engine.TensorSubtractScalar(
                engine.TensorMultiplyScalar(Tensor<T>.CreateRandom(random, shape), numOps.FromDouble(2.0)),
                numOps.One),
            numOps.FromDouble(stddev));
    }
}
