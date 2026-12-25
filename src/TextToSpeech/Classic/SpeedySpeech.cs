using AiDotNet.LearningRateSchedulers;
using AiDotNet.Enums;
using AiDotNet.Attributes;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models.Options;
using AiDotNet.ActivationFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.TextToSpeech.Interfaces;

namespace AiDotNet.TextToSpeech.Classic;

/// <summary>
/// SpeedySpeech: a fully convolutional non-autoregressive text-to-speech student network trained on durations from a
/// teacher's attention.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>References:</b> "SpeedySpeech: Efficient Neural Speech Synthesis" (Vainer &amp; Dušek, Interspeech 2020), and
/// the authors' implementation (github.com/janvainer/speedyspeech) for what the paper leaves unstated.</para>
/// <para>
/// The student (§3.2, Fig. 3) has three convolutional modules built from <see cref="DilatedResidualConvBlock{T}"/>:
/// a phoneme encoder (embedding, a fully connected layer with ReLU, 13 two-convolution residual blocks with dilations
/// 1, 2, 4 repeated, a long residual connection, and a normalized output projection), a duration predictor reading the
/// encodings with their gradient detached ("we detach gradient flow from the duration predictor to the encoder"), and
/// a decoder (17 blocks with dilations 1, 2, 4, 8 repeated) that turns the expanded encodings, plus a positional
/// encoding restarted at every phoneme, into a log-mel spectrogram. Training uses teacher durations for the expansion
/// and minimizes MAE + (1 − SSIM) on the standardized log-mel spectrogram plus the Huber loss of the log durations.
/// </para>
/// <para>
/// Training data: durations come from the teacher network (§3.1), so a plain <c>Train(tokens, mel)</c> throws; pass a
/// <see cref="TtsTrainingSample{T}"/> with <see cref="TtsTrainingSample{T}.Durations"/>.
/// </para>
/// <para><b>For Beginners:</b> SpeedySpeech decides how long each phoneme lasts, stretches the phonemes to that many
/// frames, and paints the whole spectrogram at once with stacks of convolutions — no attention, so it is fast.</para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputSize: 200, outputSize: 80);
/// var model = new SpeedySpeech&lt;double&gt;(architecture, new SpeedySpeechOptions());
/// Tensor&lt;double&gt; mel = model.TextToMel("Hello there.");   // mel spectrogram; a vocoder turns it into audio
/// // Untrained native layers; the SpeedySpeech(architecture, modelPath) constructor runs an exported ONNX checkpoint.
/// </code>
/// </example>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "SpeedySpeech: Efficient Neural Speech Synthesis",
    "https://arxiv.org/abs/2008.03802",
    Year = 2020,
    Authors = "Vainer and Dušek"
)]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 0.002, MaxGradientNorm = 1.0,
                Schedule = LearningRateSchedulerType.ReduceOnPlateau,
                Source = "Vainer and Dusek 2020, Sec. 4: the Adam optimizer with its default "
                        + "parameters, gradient clipping at 1, and a base learning rate of 0.002. The "
                        + "paper tried inverse-square-root decay and reduce-on-plateau and settled on "
                        + "reduce-on-plateau.")]
public partial class SpeedySpeech<T> : TtsModelBase<T>, IAcousticModel<T>
{
    private readonly SpeedySpeechOptions _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;

    // Encoder: Embedding -> FC + ReLU (prenet) -> residual blocks -> FC (+ prenet output) -> ReLU -> BN -> FC.
    private EmbeddingLayer<T>? _embedding;
    private DenseLayer<T>? _prenet;
    private readonly List<DilatedResidualConvBlock<T>> _encoderBlocks = new();
    private DenseLayer<T>? _encoderPost1;
    private BatchNormalizationLayer<T>? _encoderPostNorm;
    private DenseLayer<T>? _encoderPost2;

    // Decoder: residual blocks -> FC (+ input) -> residual block -> FC to mel.
    private readonly List<DilatedResidualConvBlock<T>> _decoderBlocks = new();
    private DenseLayer<T>? _decoderPost1;
    private DilatedResidualConvBlock<T>? _decoderPostBlock;
    private DenseLayer<T>? _melProjection;

    // Duration predictor: residual blocks with kernels 4, 3, 1 -> FC to one log duration per phoneme.
    private readonly List<DilatedResidualConvBlock<T>> _durationBlocks = new();
    private DenseLayer<T>? _durationProjection;

    public SpeedySpeech(NeuralNetworkArchitecture<T> architecture, string modelPath, SpeedySpeechOptions? options = null)
        : base(architecture)
    {
        _options = options ?? new SpeedySpeechOptions();
        Options = _options;
        _useNativeMode = false;
        base.SampleRate = _options.SampleRate;
        base.MelChannels = _options.MelChannels;
        base.HopSize = _options.HopSize;
        base.HiddenDim = _options.HiddenDim;
        if (string.IsNullOrWhiteSpace(modelPath))
            throw new ArgumentException("Model path required.", nameof(modelPath));
        if (!File.Exists(modelPath))
            throw new FileNotFoundException($"ONNX model not found: {modelPath}", modelPath);
        FrontEnd.SymbolTextEncoder.Validate(nameof(SpeedySpeechOptions), _options.TextSymbols, _options.VocabSize);
        _options.ModelPath = modelPath;
        OnnxModel = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    public SpeedySpeech(
        NeuralNetworkArchitecture<T> architecture,
        SpeedySpeechOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture)
    {
        _options = options ?? new SpeedySpeechOptions();
        Options = _options;
        _useNativeMode = true;
        base.SampleRate = _options.SampleRate;
        base.MelChannels = _options.MelChannels;
        base.HopSize = _options.HopSize;
        base.HiddenDim = _options.HiddenDim;
        // Adam with default parameters at a base rate of 0.002, gradients clipped to norm 1 (§4.3).
        _optimizer = optimizer ?? PaperOptimizerFactory.VerifyHandBuilt(this,
            new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
                new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>> { InitialLearningRate = _options.LearningRate, UseAdaptiveBetas = false }));
        MaxGradNorm = NumOps.FromDouble(_options.GradientClipNorm);
        InitializeLayers();
    }

    int ITtsModel<T>.SampleRate => _options.SampleRate;
    /// <inheritdoc />
    public int MaxTextLength => _options.MaxTextLength;

    /// <inheritdoc/>
    private protected override List<int> ReadText(string text)
        => FrontEnd.ModelText.SpeedySpeech(new FrontEnd.TextTable(nameof(SpeedySpeech<T>), _options.TextSymbols ?? FrontEnd.TextSymbolTables.SpeedySpeech,
            _options.VocabSize, MaxTextTokens), text);
    /// <inheritdoc />
    public new int MelChannels => _options.MelChannels;
    /// <inheritdoc />
    public new int HopSize => _options.HopSize;
    /// <inheritdoc />
    public int FftSize => _options.FftSize;

    /// <summary>Generates a log-mel spectrogram from text (pair it with a vocoder; the paper uses MelGAN).</summary>
    public Tensor<T> TextToMel(string text) => Synthesize(text);

    /// <inheritdoc />
    /// <remarks>Durations come from the teacher network's attention (§3.1), outside the student.</remarks>
    protected override TtsSupervision RequiredSupervision => TtsSupervision.Durations;

    protected override void InitializeLayers()
    {
        FrontEnd.SymbolTextEncoder.Validate(nameof(SpeedySpeechOptions), _options.TextSymbols, _options.VocabSize);
        if (!_useNativeMode)
            return;
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            AddUnsplitLayers(Architecture.Layers);
            return;
        }

        int c = _options.HiddenDim;
        IActivationFunction<T> identity = new IdentityActivation<T>();
        _embedding = TorchStart<T>.Embedding(_options.VocabSize, c);
        _prenet = new DenseLayer<T>(c, new ReLUActivation<T>() as IActivationFunction<T>);
        foreach (int d in _options.EncoderDilations)
            _encoderBlocks.Add(new DilatedResidualConvBlock<T>(c, _options.EncoderKernelSize, d, 2));
        _encoderPost1 = new DenseLayer<T>(c, identity);
        _encoderPostNorm = new BatchNormalizationLayer<T>(c, epsilon: 1e-5, momentum: 0.9);
        _encoderPost2 = new DenseLayer<T>(c, identity);

        foreach (int d in _options.DecoderDilations)
            _decoderBlocks.Add(new DilatedResidualConvBlock<T>(c, _options.DecoderKernelSize, d, 2));
        _decoderPost1 = new DenseLayer<T>(c, identity);
        _decoderPostBlock = new DilatedResidualConvBlock<T>(c, _options.DecoderKernelSize, 1, 2);
        _melProjection = new DenseLayer<T>(_options.MelChannels, identity);

        foreach (int k in _options.DurationPredictorKernelSizes)
            _durationBlocks.Add(new DilatedResidualConvBlock<T>(c, k, 1, 1));
        _durationProjection = new DenseLayer<T>(1, identity);

        var encoder = new List<ILayer<T>> { _embedding, _prenet };
        encoder.AddRange(_encoderBlocks);
        encoder.Add(_encoderPost1);
        encoder.Add(_encoderPostNorm);
        encoder.Add(_encoderPost2);
        var decoder = new List<ILayer<T>>(_decoderBlocks) { _decoderPost1, _decoderPostBlock, _melProjection };
        AddEncoderDecoderLayers(encoder, decoder);
        ComponentLayers.AddRange(_durationBlocks);
        ComponentLayers.Add(_durationProjection);
    }

    private bool HasPaperLayers => _embedding is not null;

    /// <summary>The phoneme encoder (Fig. 3): <c>[tokens] → [tokens, channels]</c>.</summary>
    private Tensor<T> Encode(Tensor<T> tokens)
    {
        var prenet = _prenet!.Forward(_embedding!.Forward(tokens));
        var x = prenet;
        foreach (var block in _encoderBlocks) x = block.Forward(x);
        x = Engine.TensorAdd(_encoderPost1!.Forward(x), prenet);
        x = _encoderPostNorm!.Forward(Engine.ReLU(x));
        return _encoderPost2!.Forward(x);
    }

    /// <summary>Log durations per phoneme, from encodings whose gradient is detached (§3.2).</summary>
    private Tensor<T> PredictLogDurations(Tensor<T> encodings)
    {
        var x = DetachTensor(encodings);
        foreach (var block in _durationBlocks) x = block.Forward(x);
        return Engine.Reshape(_durationProjection!.Forward(x), new[] { encodings.Shape[0] });
    }

    /// <summary>The decoder (Fig. 3) on expanded encodings with phoneme-local positions: <c>[frames, channels] → [frames, mel]</c>.</summary>
    private Tensor<T> Decode(Tensor<T> expanded)
    {
        var x = expanded;
        foreach (var block in _decoderBlocks) x = block.Forward(x);
        x = Engine.TensorAdd(_decoderPost1!.Forward(x), expanded);
        return _melProjection!.Forward(_decoderPostBlock!.Forward(x));
    }

    /// <summary>
    /// Copies each phoneme encoding <c>d</c> times and adds a sinusoidal positional encoding that restarts at every
    /// phoneme (§3.2: "we reset the encoding for each phoneme"), interleaving sine and cosine channels as the authors'
    /// implementation does.
    /// </summary>
    private Tensor<T> Expand(Tensor<T> encodings, int[] durations)
    {
        var expanded = LengthRegulator.Expand(encodings, durations);
        return Engine.TensorAdd(expanded, PhonemePositions(durations, expanded.Shape[1]));
    }

    /// <summary>
    /// The positional encoding <c>[sum(durations), channels]</c> that restarts at every phoneme: frame p of a phoneme has
    /// sin(p / 10000^(2i/channels)) in channel 2i and the cosine in 2i + 1 (an odd last channel stays 0). It is a constant
    /// of the durations, formed in double and rounded to T once; forming the angles in T moves the sines by more than T's
    /// own rounding.
    /// </summary>
    internal static Tensor<T> PhonemePositions(int[] durations, int channels)
    {
        Validation.Guard.NotNull(durations);
        int frames = durations.Sum();
        var table = new double[frames * channels];
        int frame = 0;
        foreach (int d in durations)
            for (int p = 0; p < d; p++, frame++)
                for (int i = 0; i < channels / 2; i++)
                {
                    double angle = p / Math.Pow(10000.0, 2.0 * i / channels);
                    table[frame * channels + 2 * i] = Math.Sin(angle);
                    table[frame * channels + 2 * i + 1] = Math.Cos(angle);
                }
        return new Tensor<double>(table, new[] { frames, channels }).Cast<T>();
    }

    /// <summary>
    /// Round exp(log duration) with a one-frame minimum. Only predictions above MaxMelLength are
    /// shortened. Preserve one frame per phoneme and share the remaining frames proportionally.
    /// Teacher durations used in training stay exact.
    /// </summary>
    internal int[] InferenceDurations(Tensor<T> logDurations)
    {
        int limit = _options.MaxMelLength;
        if (limit < 1 || limit < logDurations.Length)
            throw new ArgumentOutOfRangeException(nameof(_options.MaxMelLength), limit,
                $"SpeedySpeech requires at least one frame for each of {logDurations.Length} phonemes.");

        // Bound before exponentiation and conversion to int. A large prediction can otherwise wrap
        // either an individual duration or the allocation size in the length regulator.
        var bounded = Engine.TensorMin(logDurations, NumOps.FromDouble(Math.Log(limit)));
        int[] durations = RoundedIds(Engine.TensorMax(Engine.TensorExp(bounded), NumOps.One));
        long extra = 0;
        foreach (int duration in durations)
        {
            if (duration < 1) throw new InvalidOperationException("Invalid SpeedySpeech duration prediction.");
            extra += duration - 1;
        }

        int budget = limit - durations.Length;
        if (extra <= budget) return durations;

        // Rounding cumulative boundaries keeps the sum exact even for many short phonemes.
        long cumulative = 0;
        int assigned = 0;
        for (int i = 0; i < durations.Length; i++)
        {
            cumulative += durations[i] - 1;
            int boundary = (int)Math.Round((decimal)cumulative * budget / extra);
            durations[i] = 1 + boundary - assigned;
            assigned = boundary;
        }
        return durations;
    }

    /// <inheritdoc />
    internal override bool ChoosesNextStepWhilePredicting => HasPaperLayers;

    /// <inheritdoc />
    /// <remarks>Returns the log-mel spectrogram, de-standardized with the dataset statistics the targets were
    /// standardized with.</remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxModel is not null)
            return OnnxModel.Run(input);
        SetTrainingMode(false);
        if (!HasPaperLayers)
        {
            var x = input;
            foreach (var layer in Layers) x = layer.Forward(x);
            return x;
        }
        if (input.Rank == 1)
            return SynthesizeOne(input);
        if (input.Rank != 2)
            throw new ArgumentException($"Expected tokens [tokens] or [batch, tokens], got [{string.Join(", ", input.Shape)}].", nameof(input));

        // Each utterance runs alone (batch normalization uses running statistics at inference, so this matches a padded
        // batch); outputs are zero-padded to the longest.
        int batch = input.Shape[0], tokens = input.Shape[1];
        var outputs = new List<Tensor<T>>(batch);
        for (int b = 0; b < batch; b++)
            outputs.Add(SynthesizeOne(BatchRow(input, b)));
        return PadAndStack(outputs, _options.MelChannels);
    }

    private Tensor<T> SynthesizeOne(Tensor<T> tokens)
    {
        var encodings = Encode(tokens);
        var durations = InferenceDurations(PredictLogDurations(encodings));
        var standardized = Decode(Expand(encodings, durations));
        return Engine.TensorAddScalar(Engine.TensorMultiplyScalar(standardized, NumOps.FromDouble(_options.MelStd)),
            NumOps.FromDouble(_options.MelMean));
    }

    /// <inheritdoc />
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> expectedOutput)
    {
        // A token/mel pair does not carry the supervision this model trains on; Train(TtsTrainingSample) does.
        ThrowIfTokenMelTrainingUnsupported();
        return false;
    }

    /// <inheritdoc />
    // Train refuses token/mel pairs when the model needs more supervision than they carry.
    private protected override bool LearningRuleTakesStep(Tensor<T> input, Tensor<T> expectedOutput)
        => RequiredSupervision != TtsSupervision.None;

    /// <inheritdoc />
    protected override T TrainOnSample(TtsTrainingSample<T> sample)
    {
        ThrowIfDisposed();
        if (IsOnnxMode)
            throw new NotSupportedException("Training is not supported in ONNX mode.");
        var (target, objective) = BuildObjective(sample);
        return TrainWithCustomObjective(sample.Tokens, target, objective, _optimizer);
    }

    /// <inheritdoc />
    public override T EvaluateTrainingObjective(TtsTrainingSample<T> sample)
    {
        ThrowIfDisposed();
        var (target, objective) = BuildObjective(sample);
        bool wasTraining = IsTrainingMode;
        SetTrainingMode(false);
        try
        {
            using var _ = new NoGradScope<T>();
            return objective(sample.Tokens, target)[0];
        }
        finally
        {
            SetTrainingMode(wasTraining);
        }
    }

    /// <summary>
    /// The student's objective (§3.2): MAE plus <c>1 − SSIM</c> on the standardized log-mel spectrogram, and the Huber
    /// loss of the predicted log durations against <c>log(max(d, 1))</c>, with ground-truth durations driving the
    /// expansion.
    /// </summary>
    private (Tensor<T> Target, Func<Tensor<T>, Tensor<T>, Tensor<T>> Objective) BuildObjective(TtsTrainingSample<T> sample)
    {
        Guard.NotNull(sample);
        if (!HasPaperLayers)
            throw new NotSupportedException("The paper objective needs the paper's layers; this model was built from caller-supplied layers.");
        var durations = sample.Durations ?? throw new ArgumentException(
            $"{nameof(SpeedySpeech<T>)} trains on teacher-extracted durations; set {nameof(sample.Durations)}.", nameof(sample));
        var mel = DeriveAcousticTargets(sample).Mel;
        if (durations.Sum() != mel.Shape[0])
            throw new ArgumentException(
                $"The durations sum to {durations.Sum()} frames but the mel spectrogram has {mel.Shape[0]}.", nameof(sample));

        var standardized = Engine.TensorDivideScalar(Engine.TensorAddScalar(mel, NumOps.FromDouble(-_options.MelMean)),
            NumOps.FromDouble(_options.MelStd));
        var logDurationTarget = Engine.TensorLog(Engine.TensorMax(IdTensor(durations), NumOps.One));

        Tensor<T> Objective(Tensor<T> tokens, Tensor<T> target)
        {
            var encodings = Encode(tokens);
            var predicted = Decode(Expand(encodings, durations));
            var l1 = Mean(Engine.TensorAbs(Engine.TensorSubtract(predicted, target)));
            var ssim = SpectrogramSsim.Ssim(Engine, predicted, target);
            var dissimilarity = Engine.TensorAddScalar(Engine.TensorNegate(ssim), NumOps.One);
            var huber = Mean(SmoothL1(Engine.TensorSubtract(PredictLogDurations(encodings), logDurationTarget)));
            return Engine.TensorAdd(Engine.TensorAdd(l1, dissimilarity), huber);
        }

        return (standardized, Objective);
    }

    private Tensor<T> Mean(Tensor<T> x) => Engine.ReduceMean(x, Enumerable.Range(0, x.Rank).ToArray(), keepDims: false);

    /// <summary>PyTorch's smooth L1 (Huber with δ = 1): <c>0.5 x²</c> where <c>|x| &lt; 1</c>, else <c>|x| − 0.5</c>.</summary>
    private Tensor<T> SmoothL1(Tensor<T> diff)
    {
        var abs = Engine.TensorAbs(diff);
        var quadratic = Engine.TensorMultiplyScalar(Engine.TensorMultiply(diff, diff), NumOps.FromDouble(0.5));
        var linear = Engine.TensorAddScalar(abs, NumOps.FromDouble(-0.5));
        Tensor<T> mask;
        using (new NoGradScope<T>()) mask = Engine.TensorLessThan(abs, NumOps.One);
        var inverse = Engine.TensorAddScalar(Engine.TensorNegate(mask), NumOps.One);
        return Engine.TensorAdd(Engine.TensorMultiply(mask, quadratic), Engine.TensorMultiply(inverse, linear));
    }

    /// <inheritdoc/>
    protected override Tensor<T> PostprocessAudio(Tensor<T> output) => output;

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph. The base refuses the
    /// write on every parameter surface, so the guard is stated once here instead of being
    /// repeated -- and cannot be applied to one surface and forgotten on another.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "SpeedySpeech-Native" : "SpeedySpeech-ONNX",
            Description = "SpeedySpeech: Efficient Neural Speech Synthesis (Vainer & Dusek, 2020)",
            FeatureCount = _options.HiddenDim,
            Complexity = _options.EncoderDilations.Length + _options.DecoderDilations.Length,
        };
        m.AdditionalInfo["Architecture"] = "SpeedySpeech";
        m.AdditionalInfo["SampleRate"] = _options.SampleRate.ToString();
        m.AdditionalInfo["MelChannels"] = _options.MelChannels.ToString();
        return m;
    }

    private void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(GetType().FullName ?? nameof(SpeedySpeech<T>));
    }

    /// <inheritdoc />
    protected override void Dispose(bool disposing)
    {
        if (_disposed)
            return;
        _disposed = true;
        base.Dispose(disposing);
    }
}
