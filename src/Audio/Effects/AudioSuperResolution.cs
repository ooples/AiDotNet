using AiDotNet.ActivationFunctions;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;

namespace AiDotNet.Audio.Effects;

/// <summary>
/// Audio Super-Resolution model for upsampling low-resolution audio to high-resolution
/// (Kuleshov et al., 2017; Li et al., 2021).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Audio Super-Resolution uses deep neural networks to predict missing high-frequency
/// content in low-resolution audio. Given input at a low sample rate (e.g., 8 kHz telephone
/// quality), it reconstructs audio at a higher sample rate (e.g., 44.1 kHz studio quality)
/// by predicting the missing frequency bands. The architecture uses residual blocks with
/// attention modules to capture both local and global spectral patterns.
/// </para>
/// <para>
/// <b>For Beginners:</b> Audio Super-Resolution is like AI-powered upscaling for sound.
/// Just as image super-resolution makes blurry photos sharper, this model makes low-quality
/// audio sound clearer and more detailed.
///
/// Common uses:
/// - Upscaling old telephone recordings (8 kHz to 44.1 kHz)
/// - Recovering quality from heavily compressed audio (MP3 at 64 kbps)
/// - Enhancing voice recordings from cheap microphones
/// - Restoring bandwidth-limited historical recordings
///
/// How it works:
/// 1. Takes a low-resolution audio waveform as input
/// 2. Passes through residual blocks that learn to predict missing high-frequency content
/// 3. Outputs a high-resolution waveform with restored detail
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 1, outputSize: 1);
/// var model = new AudioSuperResolution&lt;float&gt;(arch, "audio_sr.onnx");
/// var highRes = model.Enhance(lowResAudio);
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelTask(ModelTask.SuperResolution)]
[ModelTask(ModelTask.Restoration)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Audio Super Resolution using Neural Networks", "https://arxiv.org/abs/1708.00853", Year = 2017, Authors = "Volodymyr Kuleshov, S. Zayd Enam, Stefano Ermon")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 1e-4, Beta1 = 0.99, Beta2 = 0.999,
                Source = "Kuleshov et al. 2017, Sec. 4.1: the ADAM optimizer with a learning rate of 1e-4, trained for 400 epochs on patches of "
                        + "length 6000. The betas are those of the authors' code.")]
public partial class AudioSuperResolution<T> : AudioNeuralNetworkBase<T>, IAudioEnhancer<T>
{
    #region Fields

    private readonly AudioSuperResolutionOptions _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;

    // Conv-U-Net block references (Kuleshov et al. 2017), re-derived from Layers each forward so
    // they survive clone/deserialize. Null when Layers came from a custom Architecture.Layers list,
    // in which case the forward falls back to a plain sequential pass.
    private Conv1DLayer<T>[]? _convolutions;
    private DropoutLayer<T>[]? _dropout;

    #endregion

    #region IAudioEnhancer Properties

    /// <inheritdoc />
    public int NumChannels { get; } = 1;

    /// <inheritdoc />
    public double EnhancementStrength { get; set; } = 1.0;

    /// <inheritdoc />
    public int LatencySamples => _options.InputSampleRate; // one second of input latency

    #endregion

    #region Constructors

    /// <summary>Creates an Audio Super-Resolution model in ONNX inference mode.</summary>
    public AudioSuperResolution(NeuralNetworkArchitecture<T> architecture, string modelPath, AudioSuperResolutionOptions? options = null)
        : base(architecture, new ClipDistanceLoss<T>())
    {
        if (string.IsNullOrWhiteSpace(modelPath))
            throw new ArgumentException("Model path cannot be null or empty.", nameof(modelPath));
        if (!File.Exists(modelPath))
            throw new FileNotFoundException($"ONNX model not found: {modelPath}", modelPath);
        _options = options ?? new AudioSuperResolutionOptions();
        Options = _options;
        _useNativeMode = false;
        base.SampleRate = _options.OutputSampleRate;
        _options.ModelPath = modelPath;
        OnnxEncoder = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    /// <summary>Creates an Audio Super-Resolution model in native training mode.</summary>
    public AudioSuperResolution(NeuralNetworkArchitecture<T> architecture, AudioSuperResolutionOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture, new ClipDistanceLoss<T>())
    {
        _options = options ?? new AudioSuperResolutionOptions();
        Options = _options;
        _useNativeMode = true;
        _optimizer = optimizer ?? PaperOptimizerFactory.CreateFor(this, learningRateOverride: _options.LearningRate);
        if (optimizer is not null) SetBaseTrainOptimizer(optimizer);
        else if (_optimizer is not null) AdoptConfiguredOptimizer(_optimizer);
        base.SampleRate = _options.OutputSampleRate;
        InitializeLayers();
    }

    internal static async Task<AudioSuperResolution<T>> CreateAsync(AudioSuperResolutionOptions? options = null, IProgress<double>? progress = null, CancellationToken cancellationToken = default)
    {
        options ??= new AudioSuperResolutionOptions();
        string mp = options.ModelPath ?? string.Empty;
        if (string.IsNullOrEmpty(mp))
        {
            var dl = new OnnxModelDownloader();
            mp = await dl.DownloadAsync("audio_super_resolution", $"audio_sr_{options.Variant}.onnx", progress: progress, cancellationToken).ConfigureAwait(false);
            options.ModelPath = mp;
        }
        var arch = new NeuralNetworkArchitecture<T>(inputFeatures: 1, outputSize: 1);
        return new AudioSuperResolution<T>(arch, mp, options);
    }

    #endregion

    #region IAudioEnhancer

    /// <inheritdoc />
    public Tensor<T> Enhance(Tensor<T> audio)
    {
        ThrowIfDisposed();
        var features = PreprocessAudio(audio);
        var output = IsOnnxMode && OnnxEncoder is not null ? OnnxEncoder.Run(features) : Predict(features);
        return ApplyStrength(features, output);
    }

    /// <inheritdoc />
    public Tensor<T> EnhanceWithReference(Tensor<T> audio, Tensor<T> reference)
    {
        // For super-resolution, the reference can serve as a quality target but
        // the core upsampling doesn't change. Apply the same enhancement.
        return Enhance(audio);
    }

    /// <inheritdoc />
    public Tensor<T> ProcessChunk(Tensor<T> audioChunk) => Enhance(audioChunk);

    /// <inheritdoc />
    public void EstimateNoiseProfile(Tensor<T> noiseOnlyAudio)
    {
        // Super-resolution focuses on bandwidth extension, not noise reduction.
        // This method is intentionally minimal as noise profiling is not applicable.
    }

    #endregion

    #region NeuralNetworkBase

    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            return;
        }

        int blocks = _options.NumResBlocks;
        if (blocks <= 0) throw new ArgumentOutOfRangeException(nameof(_options.NumResBlocks));
        if (_options.Filters is not { Length: > 0 } filters) throw new ArgumentException("At least one number of filters is needed.", nameof(_options.Filters));
        if (_options.KernelSizes is not { Length: > 0 } kernels) throw new ArgumentException("At least one kernel size is needed.", nameof(_options.KernelSizes));
        int Filters(int block) => filters[Math.Min(block, filters.Length - 1)];
        int Kernel(int block) => kernels[Math.Min(block, kernels.Length - 1)];
        // The authors start from orthogonal kernels. These draws have the same scale, and are close to orthogonal at these widths.
        Conv1DLayer<T> Convolution(int from, int to, int kernel, int stride, IActivationFunction<T>? activation, double? deviation = null)
            => new(inputChannels: from, outputChannels: to, kernelSize: kernel, stride: stride, padding: 0, activation: activation,
                initializationStrategy: new AiDotNet.Initialization.NormalInitializationStrategy<T>(0, deviation ?? (1 / Math.Sqrt(Math.Max(to, from * kernel)))));

        var leaky = new LeakyReLUActivation<T>(0.2);
        int width = 1;
        for (int b = 0; b < blocks; b++)
        {
            Layers.Add(Convolution(width, Filters(b), Kernel(b), stride: 2, leaky));
            width = Filters(b);
        }

        Layers.Add(Convolution(width, width, Kernel(blocks), stride: 2, leaky));
        Layers.Add(new DropoutLayer<T>(_options.DropoutRate));
        for (int b = blocks - 1; b >= 0; b--)
        {
            Layers.Add(Convolution(width, 2 * Filters(b), Kernel(b), stride: 1, new ReLUActivation<T>()));
            Layers.Add(new DropoutLayer<T>(_options.DropoutRate));
            width = 2 * Filters(b);
        }

        Layers.Add(Convolution(width, 2, kernel: 9, stride: 1, activation: null, deviation: 1e-3));
        ExtractLayerReferences();
    }

    /// <summary>
    /// Finds the convolutions (the downsampling blocks, the bottleneck, the upsampling blocks, the last) and the dropout in
    /// <see cref="NeuralNetworkBase{T}.Layers"/>, which cloning and loading fill again.
    /// </summary>
    private void ExtractLayerReferences()
    {
        _convolutions = null;
        _dropout = null;
        if (Architecture.Layers is { Count: > 0 } || Layers.Count == 0) return;
        _convolutions = Layers.OfType<Conv1DLayer<T>>().ToArray();
        _dropout = Layers.OfType<DropoutLayer<T>>().ToArray();
    }

    internal IReadOnlyList<Conv1DLayer<T>> Convolutions => Layers.OfType<Conv1DLayer<T>>().ToArray();

    /// <summary>
    /// Loads weights of the authors' TensorFlow network. The names are <c>{downsc_conv0..|bottleneck_conv|upsc_conv0..|lastconv}.{kernel|bias}</c>, the
    /// shapes those of Keras.
    /// </summary>
    internal void LoadKerasWeights(Func<string, int[], double[]> read)
    {
        var convolutions = Convolutions;
        int blocks = (convolutions.Count - 2) / 2;
        for (int i = 0; i < convolutions.Count; i++)
        {
            string name = i < blocks ? $"downsc_conv{i}" : i == blocks ? "bottleneck_conv" : i <= 2 * blocks ? $"upsc_conv{(2 * blocks) - i}" : "lastconv";
            var weights = convolutions[i].GetTrainableParameters();
            void Set(Tensor<T> target, Tensor<T> values)
            {
                values.AsSpan().CopyTo(target.AsWritableSpan());
                Engine.InvalidatePersistentTensor(target);
            }

            int[] shape = { weights[0].Shape[3], weights[0].Shape[1], weights[0].Shape[0] };
            var kernel = new Tensor<double>(read(name + ".kernel", shape), shape).Cast<T>();
            Set(weights[0], Engine.TensorPermute(kernel, new[] { 2, 1, 0 }).Contiguous());
            Set(weights[1], new Tensor<double>(read(name + ".bias", new[] { shape[2] }), new[] { shape[2] }).Cast<T>());
        }
    }

    // The published pixel shuffle [B, 2C, L] -> [B, C, 2L]: the first half of the channels are the even samples.
    private Tensor<T> SubPixelShuffle1D(Tensor<T> x)
    {
        int batch = x.Shape[0], channels = x.Shape[1] / 2, length = x.Shape[2];
        var halves = Engine.Reshape(x, new[] { batch, 2, channels, length });
        return Engine.Reshape(Engine.TensorPermute(halves, new[] { 0, 2, 3, 1 }).Contiguous(), new[] { batch, channels, 2 * length });
    }

    // TensorFlow's SAME padding: what does not divide evenly goes to the end.
    private Tensor<T> Same(Conv1DLayer<T> layer, Tensor<T> x, int stride)
    {
        int kernel = layer.GetTrainableParameters()[0].Shape[3], length = x.Shape[2];
        int padding = Math.Max(0, ((((length + stride - 1) / stride) - 1) * stride) + kernel - length), before = padding / 2;
        return layer.Forward(Engine.PadNd(x, new[] { before, padding - before }, AiDotNet.Tensors.Engines.PadMode.Constant, NumOps.Zero));
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxEncoder is not null) return OnnxEncoder.Run(input);
        return RunUNet(input);
    }

    /// <summary>
    /// The published network over clips <c>[.., samples]</c> that already have the higher rate: blocks that halve the length, a bottleneck, blocks that
    /// double it and take over the features of the block of the same length, and a sum with the input.
    /// </summary>
    private Tensor<T> RunUNet(Tensor<T> input, Dictionary<string, Tensor<T>>? activations = null)
    {
        ExtractLayerReferences();
        if (_convolutions is not { Length: >= 4 } convolutions || _dropout is null)
        {
            // Layers the caller supplied run in their order.
            var output = input;
            foreach (var layer in Layers) output = layer.Forward(output);
            return output;
        }

        int blocks = (convolutions.Length - 2) / 2, samples = input.Shape[^1], batch = input.Length / samples, multiple = 2 << blocks;
        var x = Engine.Reshape(input, new[] { batch, 1, samples });
        int length = (samples + multiple - 1) / multiple * multiple;
        if (length > samples) x = Engine.PadNd(x, new[] { 0, length - samples }, AiDotNet.Tensors.Engines.PadMode.Constant, NumOps.Zero);
        Tensor<T> Noted(string name, Tensor<T> value)
        {
            if (activations is not null) activations[name] = value.Clone();
            return value;
        }

        var skips = new Tensor<T>[blocks];
        var h = x;
        for (int b = 0; b < blocks; b++) h = skips[b] = Noted($"Down_{b}", Same(convolutions[b], h, stride: 2));
        h = Noted("Bottleneck", _dropout[0].Forward(Same(convolutions[blocks], h, stride: 2)));
        for (int b = 0; b < blocks; b++)
        {
            h = SubPixelShuffle1D(_dropout[b + 1].Forward(Same(convolutions[blocks + 1 + b], h, stride: 1)));
            h = Noted($"Up_{b}", Engine.TensorConcatenate(new[] { h, skips[blocks - 1 - b] }, axis: 1));
        }

        h = Noted("Final", Engine.TensorAdd(SubPixelShuffle1D(Same(convolutions[^1], h, stride: 1)), x));
        if (length > samples) h = Engine.TensorSlice(h, new[] { 0, 0, 0 }, new[] { batch, 1, samples });
        return Engine.Reshape(h, input._shape);
    }

    /// <inheritdoc />
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => RunUNet(input);

    /// <inheritdoc />
    /// <remarks>The forward is not a fold of <c>Layers</c>; the activations are those of the blocks.</remarks>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        ThrowIfDisposed();
        ExtractLayerReferences();
        if (_convolutions is not { Length: >= 4 }) return base.GetNamedLayerActivations(input);
        var activations = new Dictionary<string, Tensor<T>>();
        RunUNet(input, activations);
        return activations;
    }

    /// <summary>
    /// The cubic spline through the samples of each clip <c>[.., samples]</c>, read <see cref="AudioSuperResolutionOptions.UpsampleFactor"/> times as
    /// often. The network adds what this cannot know.
    /// </summary>
    internal Tensor<T> Upsampled(Tensor<T> audio)
    {
        int factor = _options.UpsampleFactor;
        if (factor <= 0) throw new ArgumentOutOfRangeException(nameof(_options.UpsampleFactor));
        int samples = audio.Shape[^1], clips = audio.Length / samples;
        double[] source = audio.Cast<double>().ToArray(), result = new double[source.Length * factor], bend = new double[samples], ratio = new double[samples];
        for (int clip = 0; clip < clips; clip++)
        {
            var y = source.AsSpan(clip * samples, samples);
            Array.Clear(bend, 0, samples);
            if (samples > 3)
            {
                // Second derivatives. That the third does not jump at the second and the last but one sample (not-a-knot, as FITPACK) fixes both
                // of theirs; between them they solve b[i-1] + 4 b[i] + b[i+1] = 6 (y[i-1] - 2 y[i] + y[i+1]).
                int last = samples - 2;
                bend[1] = y[0] - (2 * y[1]) + y[2];
                bend[last] = y[last - 1] - (2 * y[last]) + y[last + 1];
                ratio[1] = 0;
                for (int i = 2; i < last; i++)
                {
                    double pivot = 4 - ratio[i - 1];
                    ratio[i] = 1 / pivot;
                    bend[i] = ((6 * (y[i - 1] - (2 * y[i]) + y[i + 1])) - bend[i - 1]) / pivot;
                }

                for (int i = last - 1; i >= 2; i--) bend[i] -= ratio[i] * bend[i + 1];
                bend[0] = (2 * bend[1]) - bend[2];
                bend[samples - 1] = (2 * bend[last]) - bend[last - 1];
            }

            // After the last sample its piece goes on.
            for (int k = 0; k < samples * factor; k++)
            {
                int i = Math.Max(0, Math.Min(k / factor, samples - 2));
                double u = (k / (double)factor) - i, v = 1 - u;
                result[(clip * samples * factor) + k] = samples == 1 ? y[0]
                    : (v * y[i]) + (u * y[i + 1]) + ((((v * v * v) - v) * bend[i]) + (((u * u * u) - u) * bend[i + 1])) / 6;
            }
        }

        var shape = audio.Shape.ToArray();
        shape[^1] = samples * factor;
        return new Tensor<double>(result, shape).Cast<T>();
    }

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph. The base refuses the
    /// write on every parameter surface, so the guard is stated once here instead of being
    /// repeated -- and cannot be applied to one surface and forgotten on another.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;
    /// <inheritdoc />
    protected override Tensor<T> PreprocessAudio(Tensor<T> rawAudio) => Upsampled(rawAudio);
    /// <inheritdoc />
    protected override Tensor<T> PostprocessOutput(Tensor<T> o) => o;

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "AudioSuperResolution-Native" : "AudioSuperResolution-ONNX",
            Description = $"Audio Super-Resolution {_options.Variant} ({_options.InputSampleRate / 1000}kHz -> {_options.OutputSampleRate / 1000}kHz)",
        };
        m.AdditionalInfo["Variant"] = _options.Variant;
        m.AdditionalInfo["UpsampleFactor"] = _options.UpsampleFactor.ToString();
        return m;
    }





    #endregion

    #region Private Helpers

    private Tensor<T> ApplyStrength(Tensor<T> original, Tensor<T> enhanced)
    {
        double strength = EnhancementStrength;
        if (Math.Abs(strength - 1.0) < 1e-9) return enhanced;

        // Blend original and enhanced based on strength.
        // For super-resolution, enhanced may be longer than original (upsampled).
        // Blend only the overlapping region; keep enhanced-only samples intact.
        int blendLen = Math.Min(original.Length, enhanced.Length);
        if (blendLen == 0) return enhanced.Clone();

        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var flatOriginal = AudioEngineOps.Flatten(Engine, original);
        var flatEnhanced = AudioEngineOps.Flatten(Engine, enhanced);
        var orig = Engine.TensorSlice(flatOriginal, [0], [blendLen]);
        var enh = Engine.TensorSlice(flatEnhanced, [0], [blendLen]);
        // orig + (enh - orig) * strength over the overlap.
        var blended = Engine.TensorAdd(orig, Engine.TensorMultiplyScalar(Engine.TensorSubtract(enh, orig), NumOps.FromDouble(strength)));
        var result = blendLen < enhanced.Length
            ? Engine.Concat([blended, Engine.TensorSlice(flatEnhanced, [blendLen], [enhanced.Length - blendLen])], 0)
            : blended;
        return Engine.Reshape(result, enhanced.Shape.ToArray());
    }

    #endregion

    #region Disposal

    private void ThrowIfDisposed() { if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(AudioSuperResolution<T>)); }

    /// <inheritdoc />
    protected override void Dispose(bool disposing) { if (_disposed) return; if (disposing) OnnxEncoder?.Dispose(); _disposed = true; base.Dispose(disposing); }

    #endregion
}
