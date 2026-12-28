using AiDotNet.LearningRateSchedulers;
using AiDotNet.Attributes;
using AiDotNet.Diffusion.Audio;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Audio.SourceSeparation;

/// <summary>
/// HTDemucs (Hybrid Transformer Demucs) for music source separation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// HTDemucs (Rouard et al., ICASSP 2023) is Meta's hybrid architecture combining a temporal
/// convolutional encoder with cross-domain Transformer attention, operating on both waveform
/// and spectrogram simultaneously. Achieves 9.0 dB SDR on MUSDB18-HQ.
/// </para>
/// <para>
/// <b>For Beginners:</b> HTDemucs is Meta's best music separator. It processes audio in two
/// ways at once: as raw sound waves and as a frequency picture (spectrogram). A Transformer
/// helps both paths share information, getting the best of both worlds.
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 2, outputSize: 0);
/// var model = new HTDemucs&lt;float&gt;(arch, "htdemucs.onnx");
/// var result = model.Separate(mixedSong);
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
[ResearchPaper("Hybrid Transformers for Music Source Separation", "https://doi.org/10.1109/ICASSP49357.2023.10096956", Year = 2023, Authors = "Simon Rouard, Francisco Massa, Alexandre Défossez")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 3e-4, Beta1 = 0.9, Beta2 = 0.999,
                WeightDecay = 0, ReferenceBatchSize = 32,
                Phase = TrainingPhase.PreTraining,
                Source = "Rouard et al. 2023, Sec. 4: an L1 waveform loss optimized with Adam without "
                        + "weight decay, a learning rate of 3e-4, beta1 0.9, beta2 0.999 and a batch "
                        + "size of 32. The absence of weight decay is stated outright, so it is declared "
                        + "as zero.")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 1e-4,
                Phase = TrainingPhase.FineTuning,
                Source = "Rouard et al. 2023, Sec. 4: one copy of the multi-target model is fine-tuned "
                        + "on a single target for 50 epochs at a learning rate of 1e-4, without "
                        + "remixing, repitching or rescaling.")]
public partial class HTDemucs<T> : AudioNeuralNetworkBase<T>, IMusicSourceSeparator<T>
{
    /// <inheritdoc />
    /// <remarks>The options set the number of channels.</remarks>
    protected override bool SizesLayersFromOptions => true;

    /// <inheritdoc />
    protected override int OutputFeatureWidth => 0;

    #region Fields

    private readonly HTDemucsOptions _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly SpectrogramSeparation<T> _separation;
    private bool _useNativeMode;
    private bool _disposed;

    #endregion

    #region Constructors

    public HTDemucs(NeuralNetworkArchitecture<T> architecture, string modelPath, HTDemucsOptions? options = null)
        : base(architecture, new MeanAbsoluteErrorLoss<T>())
    {
        _options = options ?? new HTDemucsOptions(); Options = _options; _useNativeMode = false;
        base.SampleRate = _options.SampleRate;
        _options.ModelPath = modelPath;
        _separation = CreateSeparation();
        OnnxEncoder = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    public HTDemucs(NeuralNetworkArchitecture<T> architecture, HTDemucsOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture, new MeanAbsoluteErrorLoss<T>())
    {
        _options = options ?? new HTDemucsOptions(); Options = _options; _useNativeMode = true;
        _optimizer = optimizer
            ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this, learningRateOverride: _options.LearningRate, weightDecayOverride: _options.WeightDecay)
            ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this, new AiDotNet.Models.Options.AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
                { InitialLearningRate = _options.LearningRate, WeightDecay = _options.WeightDecay });
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);
        base.SampleRate = _options.SampleRate;
        _separation = CreateSeparation();
        InitializeLayers();
    }

    internal static async Task<HTDemucs<T>> CreateAsync(HTDemucsOptions? options = null, IProgress<double>? progress = null, CancellationToken cancellationToken = default)
    {
        options ??= new HTDemucsOptions(); string mp = options.ModelPath ?? string.Empty;
        if (string.IsNullOrEmpty(mp)) { var dl = new OnnxModelDownloader(); mp = await dl.DownloadAsync("htdemucs", "htdemucs.onnx", progress: progress, cancellationToken).ConfigureAwait(false); options.ModelPath = mp; }
        var arch = new NeuralNetworkArchitecture<T>(inputFeatures: options.NumChannels, outputSize: 0);
        return new HTDemucs<T>(arch, mp, options);
    }

    #endregion

    #region IMusicSourceSeparator

    /// <inheritdoc />
    public IReadOnlyList<string> SupportedSources => _options.Sources;
    /// <inheritdoc />
    public int NumStems => _options.NumStems;

    /// <inheritdoc />
    public SourceSeparationResult<T> Separate(Tensor<T> audio)
    {
        ThrowIfDisposed();
        return _separation.Separate(audio);
    }

    /// <inheritdoc />
    public Task<SourceSeparationResult<T>> SeparateAsync(Tensor<T> audio, CancellationToken ct = default) => Task.Run(() => Separate(audio), ct);
    /// <inheritdoc />
    public Tensor<T> ExtractSource(Tensor<T> audio, string source) => Separate(audio).GetSource(source);

    /// <inheritdoc />
    public Tensor<T> RemoveSource(Tensor<T> audio, string source)
    {
        ThrowIfDisposed();
        return _separation.Remove(audio, source);
    }

    /// <inheritdoc />
    public Tensor<T> GetSourceMask(Tensor<T> audio, string source)
    {
        ThrowIfDisposed();
        return _separation.Mask(audio, source);
    }

    /// <inheritdoc />
    public Tensor<T> Remix(SourceSeparationResult<T> sep, IReadOnlyDictionary<string, double> vols)
    {
        return AudioEngineOps.Remix(Engine, sep, vols);
    }

    #endregion

    #region NeuralNetworkBase

    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0) Layers.AddRange(Architecture.Layers);
        else Layers.AddRange(LayerHelper<T>.CreateHTDemucsLayers(
            _options.NumChannels, _options.NumStems, _options.FftSize, _options.EncoderChannels, _options.TemporalKernelSize, _options.TemporalStride,
            _options.ResidualCompression, _options.ResidualDepth, _options.DecoderResidualBranches, _options.NumTransformerLayers,
            _options.TransformerDim, _options.NumAttentionHeads, _options.DropoutRate));
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input) { ThrowIfDisposed(); if (IsOnnxMode && OnnxEncoder is not null) return OnnxEncoder.Run(input); var c = input; foreach (var l in Layers) c = l.Forward(c); return c; }

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph. The base refuses the
    /// write on every parameter surface, so the guard is stated once here instead of being
    /// repeated -- and cannot be applied to one surface and forgotten on another.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;
    /// <inheritdoc />
    protected override Tensor<T> PreprocessAudio(Tensor<T> rawAudio) => _separation.Batch(rawAudio);
    /// <inheritdoc />
    protected override Tensor<T> PostprocessOutput(Tensor<T> o) => o;

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T> { Name = _useNativeMode ? "HTDemucs-Native" : "HTDemucs-ONNX", Description = "HTDemucs Hybrid Transformer Demucs (Rouard et al., ICASSP 2023)", FeatureCount = _options.NumChannels, Complexity = _options.NumTransformerLayers };
        m.AdditionalInfo["NumStems"] = _options.NumStems.ToString(); m.AdditionalInfo["TransformerDim"] = _options.TransformerDim.ToString();
        return m;
    }





    #endregion

    #region Helpers

    private Tensor<T> Run(Tensor<T> pieces) => IsOnnxMode && OnnxEncoder is not null ? OnnxEncoder.Run(pieces) : Predict(pieces);

    private SpectrogramSeparation<T> CreateSeparation()
    {
        if (_options.HopLength * 4 != _options.FftSize)
            throw new ArgumentException($"HTDemucs needs a hop of a quarter of the transform, not {_options.HopLength} for {_options.FftSize}.");
        // The spectrogram is only for the masks. As in the authors' apply_model, pieces fade toward their ends.
        return new SpectrogramSeparation<T>(new ShortTimeFourierTransform<T>(nFft: _options.FftSize, hopLength: _options.HopLength), _options.HopLength, Run,
            _options.Sources, _options.NumStems, _options.NumChannels, _options.SampleRate, _options.SegmentSeconds, _options.SegmentOverlap,
            scale: 1, fade: true, evenFrames: false, waveform: true);
    }

    #endregion

    #region Disposal

    private void ThrowIfDisposed() { if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(HTDemucs<T>)); }
    /// <inheritdoc />
    protected override void Dispose(bool disposing) { if (_disposed) return; if (disposing) OnnxEncoder?.Dispose(); _disposed = true; base.Dispose(disposing); }

    #endregion
}
