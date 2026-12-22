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
/// Mel-Band RoFormer music source separation model (Wang et al., 2023).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The network is BS-RoFormer with other bands: they follow the mel scale, which matches how we hear pitch, and overlap by
/// half. Transformers with rotary positions attend over the frames of each band and over the bands of each frame in turn, and a
/// small network per source and band returns a complex mask. Masks are averaged where bands overlap.
/// </para>
/// <para>
/// <see cref="Separate"/> takes a mono recording <c>[samples]</c> or one with a row for each channel,
/// <c>[channels, samples]</c>, and returns every source in the same shape. <c>Predict</c> and <c>Train</c> take the
/// spectrogram <c>[batch, 2 x channels, frequency, time]</c>, the real and imaginary parts of each channel in turn, and give
/// the sources' spectrograms <c>[batch, 2 x channels x sources, frequency, time]</c>.
/// </para>
/// <para>
/// <b>For Beginners:</b> This model splits a song into pitch ranges the way our ears do, follows each one through time,
/// compares them with each other, and hands back the vocals, drums, bass and everything else as separate recordings.
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 1025, outputSize: 1025);
/// var model = new MelBandRoFormer&lt;float&gt;(arch);
/// var result = model.Separate(mixedAudio);
/// var vocals = result.GetSource("vocals");
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.SourceSeparation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Mel-Band RoFormer for Music Source Separation", "https://doi.org/10.48550/arXiv.2310.01809", Year = 2023, Authors = "Ju-Chiang Wang, Wei-Tsung Lu, Minz Won")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 5e-4,
                Schedule = LearningRateSchedulerType.Step, ScheduleStepMode = SchedulerStepMode.StepPerBatch,
                StepSize = 40000, DecayRate = 0.9,
                Source = "Wang et al. 2023, configured as Lu et al. 2023: AdamW with a learning rate of 5e-4, reduced by 0.9 every 40k steps.")]
public partial class MelBandRoFormer<T> : AudioNeuralNetworkBase<T>, IMusicSourceSeparator<T>
{
    /// <inheritdoc/>
    /// <remarks>Its layers are sized from its options, not its architecture (#2147).</remarks>
    protected override bool SizesLayersFromOptions => true;

    /// <inheritdoc />
    /// <remarks>Zero: the output's last axis is time, which follows the input.</remarks>
    protected override int OutputFeatureWidth => 0;

    #region Fields

    private readonly MelBandRoFormerOptions _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly SpectrogramSeparation<T> _separation;
    private bool _useNativeMode;
    private bool _disposed;

    #endregion

    #region Constructors

    public MelBandRoFormer(NeuralNetworkArchitecture<T> architecture, string modelPath, MelBandRoFormerOptions? options = null)
        : base(architecture, CreateLoss(options ?? new MelBandRoFormerOptions()))
    {
        _options = options is null ? new MelBandRoFormerOptions() : new MelBandRoFormerOptions(options);
        Options = _options;
        _useNativeMode = false;
        base.SampleRate = _options.SampleRate;
        _options.ModelPath = modelPath;
        OnnxEncoder = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        _separation = CreateSeparation();
        InitializeLayers();
    }

    public MelBandRoFormer(NeuralNetworkArchitecture<T> architecture, MelBandRoFormerOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture, CreateLoss(options ?? new MelBandRoFormerOptions()))
    {
        _options = options is null ? new MelBandRoFormerOptions() : new MelBandRoFormerOptions(options);
        Options = _options;
        _useNativeMode = true;
        _optimizer = optimizer
            ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this,
                learningRateOverride: _options.LearningRate, weightDecayOverride: _options.WeightDecay)
            ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this, new Models.Options.AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
                { InitialLearningRate = _options.LearningRate, WeightDecay = _options.WeightDecay });
        base.SampleRate = _options.SampleRate;
        _separation = CreateSeparation();
        InitializeLayers();
    }

    internal static async Task<MelBandRoFormer<T>> CreateAsync(MelBandRoFormerOptions? options = null, IProgress<double>? progress = null, CancellationToken cancellationToken = default)
    {
        options ??= new MelBandRoFormerOptions();
        string mp = options.ModelPath ?? string.Empty;
        if (string.IsNullOrEmpty(mp))
        {
            var dl = new OnnxModelDownloader();
            mp = await dl.DownloadAsync("melbandroformer", "melband_roformer.onnx", progress: progress, cancellationToken).ConfigureAwait(false);
            options.ModelPath = mp;
        }
        var arch = new NeuralNetworkArchitecture<T>(inputFeatures: options.NumFreqBins, outputSize: options.NumFreqBins);
        return new MelBandRoFormer<T>(arch, mp, options);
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
        else
        {
            var (starts, lengths) = Bands();
            Layers.AddRange(LayerHelper<T>.CreateBandRoFormerLayers(
                audioChannels: _options.AudioChannels, sources: _options.NumStems, bandStarts: starts, bandLengths: lengths,
                channels: _options.TransformerDim, depth: _options.NumTransformerLayers, heads: _options.NumAttentionHeads,
                headDim: _options.HeadDim, feedForward: _options.FeedForwardDim, rotary: _options.UseRotaryEmbedding,
                dropoutRate: _options.DropoutRate, maskHidden: _options.MaskHiddenDim, maskHiddenLayers: _options.NumMaskHiddenLayers,
                normalizeEachBlock: true));
        }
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
            Name = _useNativeMode ? "MelBandRoFormer-Native" : "MelBandRoFormer-ONNX",
            Description = "Mel-Band RoFormer (Wang et al., 2023)",
            Complexity = 2 * _options.NumTransformerLayers
        };
        m.AdditionalInfo["TransformerDim"] = _options.TransformerDim.ToString();
        m.AdditionalInfo["NumStems"] = _options.NumStems.ToString();
        return m;
    }

    #endregion

    #region Helpers

    private Tensor<T> Run(Tensor<T> spectrogram)
        => IsOnnxMode && OnnxEncoder is not null ? OnnxEncoder.Run(spectrogram) : Predict(spectrogram);

    private SpectrogramSeparation<T> CreateSeparation()
    {
        var stft = new ShortTimeFourierTransform<T>(nFft: NextPowerOfTwo(_options.FftSize), hopLength: _options.HopLength);
        return new SpectrogramSeparation<T>(stft, _options.HopLength, Run, _options.Sources, _options.NumStems, _options.AudioChannels,
            _options.SampleRate, _options.SegmentSeconds, _options.SegmentOverlap, scale: 1, fade: false, evenFrames: false);
    }

    private static BandRoFormerLoss<T> CreateLoss(MelBandRoFormerOptions options)
        => new(NextPowerOfTwo(options.FftSize), options.HopLength, options.LossWindowSizes, options.LossHopLength);

    /// <summary>The first frequency of every mel band, and how many it has.</summary>
    private (int[] Starts, int[] Lengths) Bands()
    {
        int bands = _options.NumMelBands, bins = _options.NumFreqBins;
        var filters = Features.MelFilterbanks.Slaney(_options.SampleRate, 2 * (bins - 1), bands, 0, _options.SampleRate / 2.0);
        // The first and the last filter are zero at the very ends, which still have to belong to a band.
        filters[0, 0] = 1;
        filters[bands - 1, bins - 1] = 1;
        var starts = new int[bands];
        var lengths = new int[bands];
        for (int b = 0; b < bands; b++)
        {
            var inside = Enumerable.Range(0, bins).Where(f => filters[b, f] > 0).ToArray();
            if (inside.Length == 0)
                throw new ArgumentException($"{bands} mel bands are too many for {bins} frequencies: band {b} has none.");
            starts[b] = inside[0];
            lengths[b] = inside.Length;
        }

        return (starts, lengths);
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

    private void ThrowIfDisposed() { if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(MelBandRoFormer<T>)); }
    /// <inheritdoc />
    protected override void Dispose(bool disposing) { if (_disposed) return; if (disposing) OnnxEncoder?.Dispose(); _disposed = true; base.Dispose(disposing); }

    #endregion
}
