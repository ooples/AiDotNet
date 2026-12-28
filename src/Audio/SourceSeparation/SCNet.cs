using AiDotNet.Attributes;
using AiDotNet.Diffusion.Audio;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.NeuralNetworks;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Audio.SourceSeparation;

/// <summary>
/// SCNet (Sparse Compression Network) music source separation model (Tong et al., 2024).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The network reads the complex spectrogram of a mixture, splits it into a low, a middle and a high frequency band, and
/// compresses the higher bands more, since they carry less information. Dual-path LSTMs model the compressed bands, and the
/// decoder writes the complex spectrogram of every source.
/// </para>
/// <para>
/// <see cref="Separate"/> takes a mono recording <c>[samples]</c> or one with a row for each channel,
/// <c>[channels, samples]</c>, and returns every source in the same shape. <c>Predict</c> and <c>Train</c> take the
/// spectrogram <c>[batch, 2 x channels, frequency, time]</c>, the real and imaginary parts of each channel in turn, and give
/// the sources' spectrograms <c>[batch, 2 x channels x sources, frequency, time]</c>.
/// </para>
/// <para>
/// <b>For Beginners:</b> SCNet takes a finished song and hands back the drums, bass, vocals and everything else as separate
/// recordings.
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 2049, outputSize: 2049);
/// var model = new SCNet&lt;float&gt;(arch);
/// var result = model.Separate(mixedAudio);
/// var vocals = result.GetSource("vocals");
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.SourceSeparation)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[PreprocessesInput("The waveform becomes a spectrogram before the network runs, so Layers[0] never sees the raw samples.")]
[StackInputLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width)]
[ResearchPaper("SCNet: Sparse Compression Network for Music Source Separation", "https://doi.org/10.48550/arXiv.2401.13276", Year = 2024, Authors = "Weinan Tong, Jiaxu Zhu, Jun Chen, Shiyin Kang, Tao Jiang, Yang Li, Zhiyong Wu, Helen Meng")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 5e-4, Beta1 = 0.9, Beta2 = 0.999,
                Schedule = LearningRateSchedulerType.Step, ScheduleStepMode = SchedulerStepMode.StepPerEpoch,
                StepSize = 10, DecayRate = 0.98, ReferenceBatchSize = 4,
                Source = "Tong et al. 2024 and the authors' config.yaml: Adam with an initial learning rate of 5e-4, multiplied by 0.98 every 10 epochs, batch size 4 on each GPU.")]
public partial class SCNet<T> : AudioNeuralNetworkBase<T>, IMusicSourceSeparator<T>
{
    /// <inheritdoc/>
    /// <remarks>Its layers are sized from its options, not its architecture (#2147).</remarks>
    protected override bool SizesLayersFromOptions => true;

    /// <inheritdoc />
    /// <remarks>Zero: the output's last axis is time, which follows the input.</remarks>
    protected override int OutputFeatureWidth => 0;

    #region Fields

    private readonly SCNetOptions _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly SpectrogramSeparation<T> _separation;
    private bool _useNativeMode;
    private bool _disposed;

    #endregion

    #region Constructors

    public SCNet(NeuralNetworkArchitecture<T> architecture, string modelPath, SCNetOptions? options = null)
        : base(architecture, new SCNetLoss<T>((options ?? new SCNetOptions()).NumStems))
    {
        _options = options is null ? new SCNetOptions() : new SCNetOptions(options);
        Options = _options;
        _useNativeMode = false;
        base.SampleRate = _options.SampleRate;
        _options.ModelPath = modelPath;
        _separation = CreateSeparation();
        OnnxEncoder = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    public SCNet(NeuralNetworkArchitecture<T> architecture, SCNetOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture, new SCNetLoss<T>((options ?? new SCNetOptions()).NumStems))
    {
        _options = options is null ? new SCNetOptions() : new SCNetOptions(options);
        Options = _options;
        _useNativeMode = true;
        _optimizer = optimizer
            ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this,
                learningRateOverride: _options.LearningRate, weightDecayOverride: _options.WeightDecay)
            ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
                new Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>> { InitialLearningRate = _options.LearningRate });
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);
        base.SampleRate = _options.SampleRate;
        _separation = CreateSeparation();
        InitializeLayers();
    }

    internal static async Task<SCNet<T>> CreateAsync(SCNetOptions? options = null, IProgress<double>? progress = null, CancellationToken cancellationToken = default)
    {
        options ??= new SCNetOptions();
        string mp = options.ModelPath ?? string.Empty;
        if (string.IsNullOrEmpty(mp))
        {
            var dl = new OnnxModelDownloader();
            mp = await dl.DownloadAsync("scnet", "scnet.onnx", progress: progress, cancellationToken).ConfigureAwait(false);
            options.ModelPath = mp;
        }
        var arch = new NeuralNetworkArchitecture<T>(inputFeatures: options.NumFreqBins, outputSize: options.NumFreqBins);
        return new SCNet<T>(arch, mp, options);
    }

    #endregion

    #region IMusicSourceSeparator Properties

    /// <inheritdoc />
    public IReadOnlyList<string> SupportedSources => _options.Sources;
    /// <inheritdoc />
    public int NumStems => _options.NumStems;

    #endregion

    #region IMusicSourceSeparator Methods

    /// <inheritdoc />
    public SourceSeparationResult<T> Separate(Tensor<T> audio)
    {
        ThrowIfDisposed();
        return _separation.Separate(audio);
    }

    /// <inheritdoc />
    public Task<SourceSeparationResult<T>> SeparateAsync(Tensor<T> audio, CancellationToken ct = default)
        => Task.Run(() => Separate(audio), ct);

    /// <inheritdoc />
    public Tensor<T> ExtractSource(Tensor<T> audio, string source) => Separate(audio).GetSource(source);

    /// <inheritdoc />
    public Tensor<T> RemoveSource(Tensor<T> audio, string source)
    {
        ThrowIfDisposed();
        return _separation.Remove(audio, source);
    }

    /// <inheritdoc />
    /// <remarks>The network predicts spectrograms; the ratio of the source's magnitude to the mixture's is the mask it implies.</remarks>
    public Tensor<T> GetSourceMask(Tensor<T> audio, string source)
    {
        ThrowIfDisposed();
        return _separation.Mask(audio, source);
    }

    /// <inheritdoc />
    public Tensor<T> Remix(SourceSeparationResult<T> separationResult, IReadOnlyDictionary<string, double> sourceVolumes)
        => AudioEngineOps.Remix(Engine, separationResult, sourceVolumes);

    #endregion

    #region NeuralNetworkBase

    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0) Layers.AddRange(Architecture.Layers);
        else Layers.AddRange(LayerHelper<T>.CreateSCNetLayers(
            audioChannels: _options.AudioChannels, sources: _options.NumStems, channels: _options.Channels,
            lowRatio: _options.LowBandRatio, midRatio: _options.MidBandRatio, bandStrides: _options.BandStrides,
            bandKernels: _options.BandKernels, bandDepths: _options.BandDepths, compression: _options.CompressionFactor,
            kernelSize: _options.ConvKernelSize, dualPathLayers: _options.NumDualPathLayers, expansion: _options.LstmExpansion));
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxEncoder is not null) return OnnxEncoder.Run(input);

        return ForwardNative(input);
    }

    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxEncoder is not null) return OnnxEncoder.Run(input);

        EnsureLayerRandomSeedsWired();
        return ForwardNative(input);
    }

    private Tensor<T> ForwardNative(Tensor<T> input)
    {
        if (input.Rank < 2 || input.Shape[input.Rank - 2] != _options.NumFreqBins)
            throw new ArgumentException($"Expected [batch, {2 * _options.AudioChannels}, {_options.NumFreqBins}, frames], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        var x = input;
        foreach (var layer in Layers) x = layer.Forward(x);
        return x;
    }

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph. The base refuses the
    /// write on every parameter surface, so the guard is stated once here instead of being
    /// repeated -- and cannot be applied to one surface and forgotten on another.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;
    /// <inheritdoc />
    protected override Tensor<T> PreprocessAudio(Tensor<T> rawAudio) => _separation.Spectrogram(rawAudio);
    /// <inheritdoc />
    protected override Tensor<T> PostprocessOutput(Tensor<T> o) => o;

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "SCNet-Native" : "SCNet-ONNX",
            Description = "SCNet Sparse Compression Network (Tong et al., 2024)",
            Complexity = (2 * _options.Channels.Length) + _options.NumDualPathLayers
        };
        m.AdditionalInfo["Channels"] = string.Join(",", _options.Channels);
        m.AdditionalInfo["NumStems"] = _options.NumStems.ToString();
        return m;
    }

    #endregion

    #region Helpers

    private Tensor<T> Run(Tensor<T> spectrogram)
        => IsOnnxMode && OnnxEncoder is not null ? OnnxEncoder.Run(spectrogram) : Predict(spectrogram);

    private SpectrogramSeparation<T> CreateSeparation()
    {
        int nFft = NextPowerOfTwo(_options.FftSize);
        var stft = new ShortTimeFourierTransform<T>(nFft: nFft, hopLength: _options.HopLength,
            windowFunction: new WindowFunctions.RectangularWindow<T>());   // the authors pass torch.stft no window
        // As in the authors' apply_model: spectrograms over the root of their length, pieces that fade toward their ends.
        return new SpectrogramSeparation<T>(stft, _options.HopLength, Run, _options.Sources, _options.NumStems, _options.AudioChannels,
            _options.SampleRate, _options.SegmentSeconds, _options.SegmentOverlap, scale: 1 / Math.Sqrt(nFft), fade: true, evenFrames: true);
    }

    private static int NextPowerOfTwo(int v)
    {
        v--;
        v |= v >> 1;
        v |= v >> 2;
        v |= v >> 4;
        v |= v >> 8;
        v |= v >> 16;
        return v + 1;
    }

    #endregion

    #region Disposal

    private void ThrowIfDisposed() { if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(SCNet<T>)); }
    /// <inheritdoc />
    protected override void Dispose(bool disposing) { if (_disposed) return; if (disposing) OnnxEncoder?.Dispose(); _disposed = true; base.Dispose(disposing); }

    #endregion
}
