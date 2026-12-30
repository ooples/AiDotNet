using AiDotNet.Enums;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.TextToSpeech.Vocoders;

/// <summary>
/// PriorGrad vocoder: DiffWave whose diffusion prior is a data-dependent diagonal Gaussian N(0, Σ_c) with the
/// standard deviation of each frame taken from the mel spectrogram's normalized frame energy.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>References:</b> "PriorGrad: Improving Conditional Denoising Diffusion Models with Data-Dependent Adaptive
/// Prior" (Lee et al., ICLR 2022) and microsoft/NeuralSpeech PriorGrad-vocoder for what the paper leaves unstated.</para>
/// <para>
/// Training (Algorithm 1): ε ~ N(0, Σ), t uniform, <c>x_t = √ᾱ_t x₀ + √(1 − ᾱ_t) ε</c> and the Mahalanobis loss
/// <c>‖ε − ε_θ(x_t, c, t)‖²_{Σ⁻¹}</c>. Sampling (Algorithm 2): x_T ~ N(0, Σ) and every step's noise z ~ N(0, Σ). Σ is
/// the frame energy √Σ_bands exp(mel) normalized to (0, 1], clipped below at 0.1 and repeated over each frame's hop
/// (§4). The network is DiffWave's, unchanged.
/// </para>
/// <para><b>For Beginners:</b> DiffWave starts every synthesis from the same plain noise; PriorGrad starts from noise
/// that is already loud where the speech is loud and quiet where it is quiet, so there is less left to learn.</para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputSize: 80, outputSize: 1);
/// var model = new PriorGrad&lt;double&gt;(architecture, new PriorGradOptions());
/// var mel = Tensor&lt;double&gt;.CreateRandom(model.MelChannels, 100);   // stands in for a [mel bins, frames] spectrogram
/// Tensor&lt;double&gt; waveform = model.MelToWaveform(mel);
/// // Untrained native layers; the PriorGrad(architecture, modelPath) constructor runs an exported ONNX checkpoint.
/// </code>
/// </example>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "PriorGrad: Improving Conditional Denoising Diffusion Models with Data-Dependent Adaptive Prior",
    "https://arxiv.org/abs/2106.06406",
    Year = 2022,
    Authors = "Lee et al."
)]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 2e-4, Beta1 = 0.9, Beta2 = 0.999, Epsilon = 1e-8, ReferenceBatchSize = 16,
                Source = "Lee et al. 2022, Sec. 4: Adam at 2e-4 for 1M iterations; batch 16 from the PriorGrad-vocoder params.py.")]
public partial class PriorGrad<T> : DiffusionVocoderBase<T>
{
    private DiffWaveNetwork<T>? _network;
    private DiffWaveNetwork<T> RequiredNetwork => _network ?? throw new InvalidOperationException("The network has not been created.");
    private DifferentiableMel<T>? _features;
    private DifferentiableMel<T> RequiredFeatures => _features ?? throw new InvalidOperationException("The network has not been created.");

    /// <summary>Creates a PriorGrad that runs an exported ONNX graph.</summary>
    public PriorGrad(NeuralNetworkArchitecture<T> architecture, string modelPath, PriorGradOptions? options = null)
        : base(architecture, modelPath, options ?? new PriorGradOptions(), options?.SamplingSeed ?? 0)
    {
    }

    /// <summary>Creates a trainable PriorGrad.</summary>
    public PriorGrad(NeuralNetworkArchitecture<T> architecture, PriorGradOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture, options ?? new PriorGradOptions(), optimizer, options?.SamplingSeed ?? 0)
    {
    }

    private PriorGradOptions PaperOptions => (PriorGradOptions)VocoderSettings;

    /// <inheritdoc />
    public override int UpsampleFactor => PaperOptions.UpsampleStrides.Aggregate(1, (a, b) => a * b);

    /// <inheritdoc />
    protected override int SegmentSize => PaperOptions.CropFrames * UpsampleFactor;

    /// <inheritdoc />
    protected override double[] TrainingBetas => PaperOptions.NoiseSchedule;

    /// <inheritdoc />
    protected override double[]? InferenceBetas => PaperOptions.UseFastSampling ? PaperOptions.InferenceNoiseSchedule : null;

    /// <inheritdoc />
    protected override bool ClampEachStep => true;

    /// <inheritdoc />
    protected override IReadOnlyList<LayerBase<T>> CreateNetwork()
    {
        var o = PaperOptions;
        if (o.Conditioner != DiffWaveConditioner.MelSpectrogram)
            throw new ArgumentException("PriorGrad's vocoder prior requires mel-spectrogram conditioning.", nameof(o.Conditioner));
        if (o.NumClasses != 0)
            throw new ArgumentException("PriorGrad's published vocoder has no discrete-label conditioner.", nameof(o.NumClasses));
        if (o.UpsampleStrides.Length < 1 || o.UpsampleStrides.Any(s => s < 2 || s % 2 != 0))
            throw new ArgumentException("PriorGrad's transposed-convolution strides must be positive and even.", nameof(o.UpsampleStrides));
        if (UpsampleFactor != o.HopSize)
            throw new ArgumentException($"The upsampler's strides ({string.Join("x", o.UpsampleStrides)}) must multiply to the hop ({o.HopSize}).");
        // Weights without the reference's Kaiming draw (biases, the step encoder, the upsampler) follow the same seeds.
        _network = VocoderOps.Seeded(AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(InitializationSeed + 13), () =>
            new DiffWaveNetwork<T>(Engine, AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(InitializationSeed + 7),
                o.MelChannels, o.ResChannels, o.NumResLayers, o.DilationCycle, o.NoiseSchedule.Length, o.UpsampleStrides));
        _features = new DifferentiableMel<T>(Engine, o.SampleRate, o.FftSize, o.HopSize, o.WindowSize, o.MelChannels,
            o.MelMinFrequency, o.MelMaxFrequency, singlePrecisionBasis: true);
        return _network.Layers;
    }

    /// <inheritdoc />
    protected override Tensor<T> Denoise(Tensor<T> noisy, double level, Tensor<T> mel) => RequiredNetwork.Forward(noisy, level, mel);

    /// <inheritdoc />
    /// <remarks>The natural-log mel spectrogram <c>ln(max(mel, 1e-5))</c> of the HiFi-GAN pipeline.</remarks>
    protected override Tensor<T> ComputeInputMel(Tensor<T> audio)
    {
        var rows = RequiredFeatures.Forward(audio);
        return Engine.Reshape(Engine.TensorTranspose(rows), new[] { 1, PaperOptions.MelChannels, rows.Shape[0] });
    }

    /// <inheritdoc />
    protected override (Tensor<T> Condition, Tensor<T> Audio) RecordingPair(TtsTrainingSample<T> sample, Tensor<T> audio, Random random)
        => PrepareRecording(audio, random);

    internal (Tensor<T> Condition, Tensor<T> Audio) PrepareRecording(Tensor<T> audio, Random random)
        => NormalizedCrop(audio, checked(PaperOptions.CropFrames * UpsampleFactor), random);

    /// <summary>The prior's standard deviation per sample <c>[1, 1, samples]</c> for a mel spectrogram
    /// <c>[1, mel, frames]</c>: each frame's energy normalized to (0, 1], clipped below at the minimum standard deviation,
    /// repeated over the hop.</summary>
    public Tensor<T> PriorStd(Tensor<T> mel)
    {
        mel = MelInput(mel);
        var o = PaperOptions;
        double min = o.EnergyMin ?? Math.Sqrt(o.MelChannels * 1e-5);
        double max = o.EnergyMax;
        if (!(max > min))
            throw new InvalidOperationException($"The energy range is empty (min {min}, max {max}).");

        int frames = mel.Shape[2];
        // Frame energies √Σ_bands exp(mel) expressed with engine ops so graph tracing stays on-graph.
        var energy = Engine.TensorSqrt(Engine.ReduceSum(Engine.TensorExp(mel), new[] { 1 }, keepDims: false));
        var capped = Engine.TensorClamp(energy, NumOps.Zero, NumOps.FromDouble(max));
        var normalized = Engine.TensorMultiplyScalar(
            Engine.TensorAddScalar(capped, NumOps.FromDouble(-min)),
            NumOps.FromDouble(1.0 / (max - min)));
        var levels = Engine.TensorClamp(normalized, NumOps.FromDouble(o.MinStd), NumOps.FromDouble(Math.Max(1.0, o.MinStd)));
        var tiled = Engine.TensorTile(Engine.Reshape(levels, new[] { 1, frames, 1 }), new[] { 1, 1, UpsampleFactor });
        return Engine.Reshape(tiled, new[] { 1, 1, frames * UpsampleFactor });
    }

    /// <summary>Sets <see cref="PriorGradOptions.EnergyMin"/> (and, with <paramref name="useDataMaximum"/>,
    /// <see cref="PriorGradOptions.EnergyMax"/>) to the extremes of the recordings' frame energies, as the reference
    /// computes them over the training set.</summary>
    /// <param name="recordings">The training waveforms.</param>
    /// <param name="useDataMaximum">Whether the maximum also comes from the data rather than the override of 4.</param>
    public void FitEnergyStatistics(IEnumerable<Tensor<T>> recordings, bool useDataMaximum = false)
    {
        if (recordings is null) throw new ArgumentNullException(nameof(recordings));
        EnergyPrior.Fit(recordings.Select(audio => ComputeMel(NormalizeRecording(audio))), PaperOptions, useDataMaximum);
    }

    /// <inheritdoc />
    /// <remarks>ε ~ N(0, Σ_c): standard-normal noise scaled by the prior's standard deviation.</remarks>
    protected override Tensor<T> PriorNoise(Tensor<T> mel, int samples, Random random)
        => Engine.TensorMultiply(Gaussian(new[] { 1, 1, samples }, random), PriorStd(mel));

    /// <inheritdoc />
    /// <remarks>The Mahalanobis distance under the diagonal prior, <c>mean(((ε − ε_θ) / σ)²)</c>.</remarks>
    protected override Tensor<T> NoiseLoss(Tensor<T> noise, Tensor<T> predicted, Tensor<T> mel)
    {
        Tensor<T> inverse;
        using (new NoGradScope<T>())
            inverse = Engine.TensorReciprocal(PriorStd(mel));
        var d = Engine.TensorMultiply(Engine.TensorSubtract(noise, predicted), inverse);
        return Mean(Engine.TensorMultiply(d, d));
    }

    /// <inheritdoc />
    protected override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreatePaperOptimizer()
    {
        var optimizer = PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this,
            learningRateOverride: PaperOptions.LearningRate, weightDecayOverride: PaperOptions.WeightDecay)
            ?? throw new InvalidOperationException("PriorGrad's native Adam recipe could not be created.");
        // The released learner uses max_grad_norm=None; the paper's Adam has no additional clip.
        if (optimizer.GetOptions() is GradientBasedOptimizerOptions<T, Tensor<T>, Tensor<T>> settings)
            settings.EnableGradientClipping = false;
        return optimizer;
    }

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var o = PaperOptions;
        var m = new ModelMetadata<T>
        {
            Name = IsOnnxMode ? "PriorGrad-ONNX" : "PriorGrad-Native",
            Description = "PriorGrad: Improving Conditional Denoising Diffusion Models with Data-Dependent Adaptive Prior (Lee et al., 2022)",
            FeatureCount = o.MelChannels,
            Complexity = o.NumResLayers,
        };
        m.AdditionalInfo["Architecture"] = "PriorGrad";
        m.AdditionalInfo["SampleRate"] = o.SampleRate.ToString();
        return m;
    }
}

/// <summary>
/// PriorGrad's data-dependent prior (Lee et al. 2022, §4; reference <c>dataset.py</c>), shared with FreGrad: the frame
/// energy √Σ exp(mel) over a range of mel bands, normalized by the training-set extremes to (0, 1], clipped below at the
/// minimum standard deviation and repeated over the frame's samples.
/// </summary>
internal static class EnergyPrior
{
    /// <summary>The frame energies √Σ_{bands from..to} exp(mel) of a mel spectrogram <c>[1, mel, frames]</c>.</summary>
    public static double[] FrameEnergies<T>(Tensor<T> mel, int fromBand, int toBand)
    {
        int frames = mel.Shape[2];
        var values = ConversionsHelper.ToDoubles<T>(mel.ToArray());
        var energy = new double[frames];
        for (int f = 0; f < frames; f++)
        {
            double sum = 0;
            for (int m = fromBand; m < toBand; m++) sum += Math.Exp(values[m * frames + f]);
            energy[f] = Math.Sqrt(sum);
        }
        return energy;
    }

    /// <summary>The standard deviation <c>[1, 1, frames · repeat]</c> of the frame energies: (min(e, max) − min) /
    /// (max − min), at least the minimum standard deviation, each repeated <paramref name="repeat"/> times. Without a
    /// fitted minimum it is the energy of silence over every band, √(bands · 1e-5).</summary>
    /// <param name="energy">The frame energies.</param>
    /// <param name="o">The options.</param>
    /// <param name="repeat">Samples per frame.</param>
    /// <param name="clipToMaximum">Whether energies above the maximum count as the maximum; otherwise the deviation can
    /// exceed 1.</param>
    /// <param name="filter">Applied to the clipped deviations, which are then clipped from below again.</param>
    public static Tensor<T> Std<T>(double[] energy, PriorGradOptions o, int repeat, bool clipToMaximum = true, Action<double[]>? filter = null)
    {
        double min = o.EnergyMin ?? Math.Sqrt(o.MelChannels * 1e-5), max = o.EnergyMax;
        if (!(max > min))
            throw new InvalidOperationException($"The energy range is empty (min {min}, max {max}).");
        var levels = new double[energy.Length];
        for (int f = 0; f < energy.Length; f++) levels[f] = Math.Max(((clipToMaximum ? Math.Min(energy[f], max) : energy[f]) - min) / (max - min), o.MinStd);
        if (filter is not null)
        {
            filter(levels);
            for (int f = 0; f < levels.Length; f++) levels[f] = Math.Max(levels[f], o.MinStd);
        }
        var converted = ConversionsHelper.FromDoubles<T>(levels);
        var std = new T[energy.Length * repeat];
        for (int f = 0; f < energy.Length; f++) std.AsSpan(f * repeat, repeat).Fill(converted[f]);
        return new Tensor<T>(std, new[] { 1, 1, energy.Length * repeat });
    }

    /// <summary>Sets the options' energy minimum (and, with <paramref name="useDataMaximum"/>, maximum) to the extremes
    /// of the full-band frame energies of <paramref name="mels"/>.</summary>
    public static void Fit<T>(IEnumerable<Tensor<T>> mels, PriorGradOptions o, bool useDataMaximum)
    {
        double min = double.PositiveInfinity, max = double.NegativeInfinity;
        foreach (var mel in mels)
            foreach (var e in FrameEnergies(mel, 0, mel.Shape[1]))
            {
                min = Math.Min(min, e);
                max = Math.Max(max, e);
            }
        if (double.IsInfinity(min))
            throw new ArgumentException("No frames to measure.", nameof(mels));
        o.EnergyMin = min;
        if (useDataMaximum) o.EnergyMax = max;
    }
}
