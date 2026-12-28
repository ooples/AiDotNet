using AiDotNet.LearningRateSchedulers;
using AiDotNet.Attributes;
using AiDotNet.Diffusion.Audio;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Audio.SourceSeparation;

/// <summary>
/// BandSplitRNN for music source separation (Luo and Yu, 2023).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// BandSplitRNN splits the complex spectrogram of a mixture into bands of frequencies, runs residual bidirectional LSTMs in turn
/// over the frames of each band and over the bands of each frame, and multiplies the spectrogram by a complex mask. As in the
/// paper, every source has a network of its own, with bands chosen for that instrument.
/// </para>
/// <para>
/// <b>For Beginners:</b> BandSplitRNN separates a mixed song into individual instruments (vocals,
/// drums, bass, other) by dividing audio frequencies into bands, like splitting an equalizer into
/// sections. Each section is cleaned up by one specialist RNN, then a second RNN checks that the
/// sections work together consistently. The result is clean, separated audio for each instrument.
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 1025, outputSize: 1025);
/// var model = new BandSplitRNN&lt;float&gt;(arch, "bandsplit_rnn.onnx");
/// var result = model.Separate(mixedAudio);
/// var vocals = result.GetSource("vocals");
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.RecurrentNetwork)]
[ModelTask(ModelTask.SourceSeparation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[PreprocessesInput("The waveform becomes a spectrogram before the network runs, so Layers[0] never sees the raw samples.")]
[StackInputLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width)]
[ResearchPaper("Music Source Separation with Band-Split RNN", "https://doi.org/10.48550/arXiv.2209.15174", Year = 2023, Authors = "Yi Luo, Jianwei Yu")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 1e-3, ReferenceBatchSize = 16, MaxGradientNorm = 5,
                Schedule = LearningRateSchedulerType.Step, ScheduleStepMode = SchedulerStepMode.StepPerBatch,
                StepSize = 20000, DecayRate = 0.98,
                Source = "Luo and Yu 2023, Sec. IV-A: Adam at 1e-3, decayed by 0.98 every two epochs of 10000 batches; two samples on each of 8 GPUs; gradient norm clipped at 5.")]
public partial class BandSplitRNN<T> : AudioNeuralNetworkBase<T>, IMusicSourceSeparator<T>
{
    /// <inheritdoc/>
    /// <remarks>Its layers are sized from its options, not its architecture (#2147).</remarks>
    protected override bool SizesLayersFromOptions => true;

    /// <inheritdoc />
    /// <remarks>Zero: the output's last axis is time, which follows the input.</remarks>
    protected override int OutputFeatureWidth => 0;

    // "gradient clipping by a maximum gradient norm of 5 is applied"
    private const double PublishedGradientNorm = 5;

    #region Fields

    private readonly BandSplitRNNOptions _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly SpectrogramSeparation<T> _separation;
    private bool _useNativeMode;
    private bool _disposed;

    #endregion

    #region Constructors

    public BandSplitRNN(NeuralNetworkArchitecture<T> architecture, string modelPath, BandSplitRNNOptions? options = null)
        : base(architecture, CreateLoss(options ?? new BandSplitRNNOptions()), PublishedGradientNorm)
    {
        _options = options is null ? new BandSplitRNNOptions() : new BandSplitRNNOptions(options);
        Options = _options;
        _useNativeMode = false;
        base.SampleRate = _options.SampleRate;
        _options.ModelPath = modelPath;
        _separation = CreateSeparation();
        OnnxEncoder = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    public BandSplitRNN(NeuralNetworkArchitecture<T> architecture, BandSplitRNNOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture, CreateLoss(options ?? new BandSplitRNNOptions()), PublishedGradientNorm)
    {
        _options = options is null ? new BandSplitRNNOptions() : new BandSplitRNNOptions(options);
        Options = _options;
        _useNativeMode = true;
        _optimizer = optimizer
            ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this,
                learningRateOverride: _options.LearningRate)
            ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this, new Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
                { InitialLearningRate = _options.LearningRate });
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);
        base.SampleRate = _options.SampleRate;
        _separation = CreateSeparation();
        InitializeLayers();
    }

    internal static async Task<BandSplitRNN<T>> CreateAsync(BandSplitRNNOptions? options = null, IProgress<double>? progress = null, CancellationToken cancellationToken = default)
    {
        options ??= new BandSplitRNNOptions();
        string mp = options.ModelPath ?? string.Empty;
        if (string.IsNullOrEmpty(mp))
        {
            var dl = new OnnxModelDownloader();
            mp = await dl.DownloadAsync("bandsplit_rnn", "bandsplit_rnn.onnx", progress: progress, cancellationToken).ConfigureAwait(false);
            options.ModelPath = mp;
        }
        var arch = new NeuralNetworkArchitecture<T>(inputFeatures: options.NumFreqBins, outputSize: options.NumFreqBins);
        return new BandSplitRNN<T>(arch, mp, options);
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
            Layers.AddRange(LayerHelper<T>.CreateBandSplitRNNLayers(
                audioChannels: _options.AudioChannels, bandWidths: Bands(), channels: _options.FusionDim, depth: _options.NumBandRnnLayers,
                bandUnits: _options.BandRnnHiddenSize, frameUnits: _options.SequenceRnnHiddenSize, maskHidden: _options.MaskHiddenDim,
                residual: false));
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

    /// <inheritdoc />
    /// <remarks>The networks run side by side, not one after the other.</remarks>
    protected override Tensor<T> PredictEager(Tensor<T> input) => ForwardNative(input);

    private Tensor<T> ForwardNative(Tensor<T> input)
    {
        // The published networks each separate one source; layers the architecture brings run in sequence.
        if (Layers.Count > 0 && Layers.All(l => l is BandSplitRNNNetworkLayer<T>))
        {
            var sources = Layers.Select(l => l.Forward(input)).ToArray();
            return sources.Length == 1 ? sources[0] : Engine.TensorConcatenate(sources, 1);
        }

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
            Name = _useNativeMode ? "BandSplitRNN-Native" : "BandSplitRNN-ONNX",
            Description = "BandSplitRNN (Luo and Yu, 2023)",
            Complexity = 2 * _options.NumBandRnnLayers
        };
        m.AdditionalInfo["FusionDim"] = _options.FusionDim.ToString();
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

    private static BandRoFormerLoss<T> CreateLoss(BandSplitRNNOptions options)
        => new(NextPowerOfTwo(options.FftSize), options.HopLength, Array.Empty<int>(), 1, parts: true);

    /// <summary>Every source's bands.</summary>
    private int[][] Bands()
    {
        if (_options.NumStems <= 0) throw new ArgumentException("There must be a source to separate.");
        var bands = Enumerable.Range(0, _options.NumStems)
            .Select(s => _options.BandWidthsFor(s < _options.Sources.Length ? _options.Sources[s] : string.Empty)).ToArray();
        if (bands[0].Sum() != _options.NumFreqBins)
            throw new ArgumentException($"The bands hold {bands[0].Sum()} frequencies, but a spectrogram has {_options.NumFreqBins}. Set BandWidths to match FftSize.");
        return bands;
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

    private void ThrowIfDisposed() { if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(BandSplitRNN<T>)); }
    /// <inheritdoc />
    protected override void Dispose(bool disposing) { if (_disposed) return; if (disposing) OnnxEncoder?.Dispose(); _disposed = true; base.Dispose(disposing); }

    #endregion
}
