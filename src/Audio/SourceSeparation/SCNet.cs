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
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly ShortTimeFourierTransform<T> _stft;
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
        OnnxEncoder = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        int nFft = NextPowerOfTwo(_options.FftSize);
        _stft = new ShortTimeFourierTransform<T>(nFft: nFft, hopLength: _options.HopLength,
            windowFunction: new WindowFunctions.RectangularWindow<T>());   // the authors pass torch.stft no window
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
        base.SampleRate = _options.SampleRate;
        int nFft = NextPowerOfTwo(_options.FftSize);
        _stft = new ShortTimeFourierTransform<T>(nFft: nFft, hopLength: _options.HopLength,
            windowFunction: new WindowFunctions.RectangularWindow<T>());   // the authors pass torch.stft no window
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
        var mixture = Mixture(audio);
        var separated = SeparatePieces(mixture);
        int samples = mixture.Shape[1];
        var sources = new Dictionary<string, Tensor<T>>();
        for (int s = 0; s < _options.NumStems && s < _options.Sources.Length; s++)
        {
            var source = Engine.Reshape(Engine.TensorSlice(separated, new[] { s * _options.AudioChannels, 0 },
                new[] { _options.AudioChannels, samples }), new[] { _options.AudioChannels, samples });
            // A mono recording was copied to every channel, so its sources are the channels' average.
            sources[_options.Sources[s]] = audio.Rank == 1 ? Engine.ReduceMean(source, new[] { 0 }, keepDims: false) : source;
        }

        return new SourceSeparationResult<T>
        {
            Sources = sources,
            OriginalMix = audio,
            SampleRate = _options.SampleRate,
            Duration = samples / (double)_options.SampleRate
        };
    }

    /// <inheritdoc />
    public Task<SourceSeparationResult<T>> SeparateAsync(Tensor<T> audio, CancellationToken ct = default)
        => Task.Run(() => Separate(audio), ct);

    /// <inheritdoc />
    public Tensor<T> ExtractSource(Tensor<T> audio, string source)
    {
        var result = Separate(audio);
        return result.GetSource(source);
    }

    /// <inheritdoc />
    public Tensor<T> RemoveSource(Tensor<T> audio, string source)
    {
        var result = Separate(audio);
        var output = new Tensor<T>(audio.Shape.ToArray());
        foreach (var kvp in result.Sources)
        {
            if (!string.Equals(kvp.Key, source, StringComparison.OrdinalIgnoreCase))
                output = Engine.TensorAdd(output, kvp.Value);
        }
        return output;
    }

    /// <inheritdoc />
    public Tensor<T> GetSourceMask(Tensor<T> audio, string source)
    {
        ThrowIfDisposed();
        int index = Array.IndexOf(_options.Sources, source);
        if (index < 0 || index >= _options.NumStems) throw new ArgumentException($"Unknown source: {source}", nameof(source));
        var spectrogram = Spectrogram(Mixture(audio), out _);
        int width = 2 * _options.AudioChannels, bins = spectrogram.Shape[2], frames = spectrogram.Shape[3];
        var shape = new[] { width, bins, frames };
        Tensor<T> Power(Tensor<T> x) => Engine.ReduceSum(Engine.TensorSquare(Engine.Reshape(x, shape)), new[] { 0 }, keepDims: false);

        // SCNet predicts spectrograms; the ratio of the source's magnitude to the mixture's is the mask it implies.
        var estimate = Engine.TensorSlice(Run(spectrogram), new[] { 0, index * width, 0, 0 }, new[] { 1, width, bins, frames });
        var ratio = Engine.TensorDivide(Power(estimate), Engine.TensorAddScalar(Power(spectrogram), NumOps.FromDouble(1e-10)));
        return Engine.TensorTranspose(Engine.TensorClamp(Engine.TensorSqrt(ratio), NumOps.Zero, NumOps.One));
    }

    /// <inheritdoc />
    public Tensor<T> Remix(SourceSeparationResult<T> separationResult, IReadOnlyDictionary<string, double> sourceVolumes)
    {
        return AudioEngineOps.Remix(Engine, separationResult, sourceVolumes);
    }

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
    protected override Tensor<T> PreprocessAudio(Tensor<T> rawAudio) => Spectrogram(Mixture(rawAudio), out _);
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

    /// <summary>The recording with a row for each of the network's channels: <c>[channels, samples]</c>.</summary>
    private Tensor<T> Mixture(Tensor<T> audio)
    {
        if (audio is null) throw new ArgumentNullException(nameof(audio));
        int channels = _options.AudioChannels;
        if (audio.Length == 0) throw new ArgumentException("The recording is empty.", nameof(audio));
        if (audio.Rank == 1)
            return Engine.TensorBroadcastTo(Engine.Reshape(audio, new[] { 1, audio.Length }), new[] { channels, audio.Length }).Contiguous();
        if (audio.Rank != 2 || audio.Shape[0] != channels)
            throw new ArgumentException($"Expected [samples] or [{channels}, samples], got [{string.Join(",", audio.Shape.ToArray())}].", nameof(audio));
        return audio;
    }

    private Tensor<T> Run(Tensor<T> spectrogram)
        => IsOnnxMode && OnnxEncoder is not null ? OnnxEncoder.Run(spectrogram) : Predict(spectrogram);

    /// <summary>Every source of the mixture, <c>[sources x channels, samples]</c>: separated in overlapping pieces whose
    /// weight falls off toward their ends, as in the authors' <c>apply_model</c>.</summary>
    private Tensor<T> SeparatePieces(Tensor<T> mixture)
    {
        int channels = _options.AudioChannels, samples = mixture.Shape[1], rows = _options.NumStems * channels;
        int segment = Math.Max(2, (int)(_options.SegmentSeconds * _options.SampleRate));
        int stride = Math.Max(1, (int)((1 - _options.SegmentOverlap) * segment));
        var output = new Tensor<T>(new[] { rows, samples });
        var total = new Tensor<T>(new[] { 1, samples });
        for (int start = 0; start < samples; start += stride)
        {
            int length = Math.Min(segment, samples - start);
            var piece = SeparatePiece(Engine.TensorSlice(mixture, new[] { 0, start }, new[] { channels, length }));
            var ramp = new double[length];
            int half = segment / 2;
            for (int i = 0; i < length; i++) ramp[i] = (i < half ? i + 1 : segment - i) / (double)(segment - half);
            var weight = new Tensor<double>(ramp, new[] { 1, length }).Cast<T>();
            var around = new[] { start, samples - start - length };
            output = Engine.TensorAdd(output, Engine.TensorConstantPad(
                Engine.TensorMultiply(piece, Engine.TensorBroadcastTo(weight, new[] { rows, length })), around, NumOps.Zero));
            total = Engine.TensorAdd(total, Engine.TensorConstantPad(weight, around, NumOps.Zero));
        }

        return Engine.TensorDivide(output, Engine.TensorBroadcastTo(total, new[] { rows, samples }));
    }

    private Tensor<T> SeparatePiece(Tensor<T> piece)
    {
        int samples = piece.Shape[1], width = 2 * _options.AudioChannels, rows = _options.NumStems * _options.AudioChannels;
        var spectra = Run(Spectrogram(piece, out int padded));
        int bins = spectra.Shape[2], frames = spectra.Shape[3];
        if (spectra.Shape[1] != _options.NumStems * width)
            throw new InvalidOperationException($"The network returned {spectra.Shape[1]} channels instead of {_options.NumStems * width}.");
        var scale = NumOps.FromDouble(Math.Sqrt(_stft.NFft));
        var signals = new Tensor<T>[rows];
        for (int r = 0; r < rows; r++)
        {
            Tensor<T> Part(int index) => Engine.TensorMultiplyScalar(Engine.TensorTranspose(Engine.Reshape(
                Engine.TensorSlice(spectra, new[] { 0, index, 0, 0 }, new[] { 1, 1, bins, frames }), new[] { bins, frames })), scale);
            Tensor<T> real = Part(2 * r), imaginary = Part((2 * r) + 1);
            var magnitude = Engine.TensorSqrt(Engine.TensorAdd(Engine.TensorSquare(real), Engine.TensorSquare(imaginary)));
            var signal = _stft.InverseFromMagnitudeAndPhase(magnitude, Engine.TensorAtan2(imaginary, real), padded);
            signals[r] = Engine.Reshape(Engine.TensorSlice(Engine.Reshape(signal, new[] { signal.Length }), new[] { 0 }, new[] { samples }), new[] { 1, samples });
        }

        return Engine.TensorConcatenate(signals, 0);
    }

    /// <summary>The normalized complex spectrogram <c>[1, 2 x channels, frequency, time]</c> of <c>[channels, samples]</c>,
    /// padded at the end to an even number of frames.</summary>
    private Tensor<T> Spectrogram(Tensor<T> mixture, out int padded)
    {
        int channels = mixture.Shape[0], samples = mixture.Shape[1], hop = _options.HopLength;
        padded = samples + hop - (samples % hop);
        if (padded / hop % 2 == 0) padded += hop;
        while (padded <= _stft.NFft / 2) padded += 2 * hop;   // the centered transform reflects half a window
        var audio = Engine.TensorConstantPad(mixture, new[] { 0, padded - samples }, NumOps.Zero);
        var scale = NumOps.FromDouble(1.0 / Math.Sqrt(_stft.NFft));
        var parts = new Tensor<T>[2 * channels];
        for (int c = 0; c < channels; c++)
        {
            _stft.MagnitudeAndPhase(Engine.Reshape(Engine.TensorSlice(audio, new[] { c, 0 }, new[] { 1, padded }), new[] { padded }),
                out var magnitude, out var phase);
            int frames = magnitude.Shape[0], bins = magnitude.Shape[1];
            Tensor<T> Part(Tensor<T> direction) => Engine.Reshape(Engine.TensorTranspose(Engine.TensorMultiplyScalar(
                Engine.TensorMultiply(magnitude, direction), scale)), new[] { 1, 1, bins, frames });
            parts[2 * c] = Part(Engine.TensorCos(phase));
            parts[(2 * c) + 1] = Part(Engine.TensorSin(phase));
        }

        return Engine.TensorConcatenate(parts, 1);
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
