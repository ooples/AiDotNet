using System.IO;
using AiDotNet.Attributes;
using AiDotNet.ComputerVision.Segmentation.Medical;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Inference;
using AiDotNet.LossFunctions;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using Microsoft.ML.OnnxRuntime;

namespace AiDotNet.ComputerVision.Segmentation.Diffusion;

/// <summary>
/// MedSegDiff-V2 (Wu et al., AAAI 2024): a conditional denoising diffusion model that generates a segmentation mask
/// from noise, guided by the image.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> The model learns to remove noise from a noisy mask while looking at the image. To segment,
/// it starts from pure noise and denoises step by step; several such samples are fused into the final mask.
/// </para>
/// <para>
/// <b>Architecture</b> (KidsWithTokens/MedSegDiff, <c>guided_diffusion/unet.py</c>, <c>UNetModel_newpreview</c>): an
/// improved-DDPM UNet over the concatenated image and noisy mask (residual blocks with timestep embeddings,
/// self-attention at the configured resolutions), with the anchor condition: a highway UNet over the image whose
/// localization maps are added to the input features, and whose anchor output is the calibration map. The network
/// predicts the noise (or the clean mask when configured) and the learned-range variance.
/// </para>
/// <para>
/// <b>Training</b> (the repository's <c>SpacedDiffusion</c>, 1000 linear-schedule steps): the chosen prediction loss
/// (the paper's MSE unless another loss is given), the variational bound of the learned variance, and ten times the
/// calibration MSE against the mask, at a timestep drawn uniformly per sample. Optimizer: AdamW, rate 1e-4, no weight
/// decay, EMA 0.9999 (<c>segmentation_train.py</c>).
/// </para>
/// <para>
/// <b>Prediction</b>: the reverse diffusion from noise, <see cref="MedSegDiffV2SegmentationOptions.EnsembleSize"/> samples fused by the STAPLE
/// stand-in the repository uses (the mean), giving per-channel foreground probabilities <c>[(B,) classes, H, W]</c>.
/// With one class the mask is binary (the repository's setting); with several, each class has a channel.
/// </para>
/// <para>
/// <b>Reference:</b> Wu et al., "MedSegDiff-V2: Diffusion-based Medical Image Segmentation with Transformer", AAAI 2024.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Healthcare)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("MedSegDiff-V2: Diffusion-based Medical Image Segmentation with Transformer", "https://arxiv.org/abs/2301.11798", Year = 2024, Authors = "Junde Wu, Wei Ji, Huazhu Fu, Min Xu, Yueming Jin, Yanwu Xu")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 0.0001, WeightDecay = 0.0, EmaDecay = 0.9999,
                Source = "KidsWithTokens/MedSegDiff segmentation_train.py and train_util.py: AdamW, lr 1e-4, weight_decay 0, ema_rate 0.9999.")]
public partial class MedSegDiffV2Segmentation<T> : Common.MedicalSegmentationBase<T>, ITrainingObjectiveProvider<T>, ICompiledPredictionLoop<T>
{
    private static readonly string[] ModalitiesSupported = ["CT", "MRI_T1", "MRI_T2", "Ultrasound"];
    private readonly MedSegDiffV2SegmentationOptions _options;
    private MedSegDiffV2Diffusion<T>? _diffusion;
    private Random _trainingRandom = Tensors.Helpers.RandomHelper.CreateSeededRandom(43);

    /// <inheritdoc />
    public override bool Supports3D => false;

    internal bool UseNativeMode => _useNativeMode;

    /// <summary>The diffusion over the native network.</summary>
    internal MedSegDiffV2Diffusion<T> Diffusion => _diffusion ?? throw new InvalidOperationException("MedSegDiff-V2 has no native network in ONNX mode.");

    /// <summary>The native network.</summary>
    internal MedSegDiffV2Network<T> Network => Diffusion.Network;

    /// <inheritdoc />
    protected override void OnMutableConstructorConfigurationRestored()
    {
        base.OnMutableConstructorConfigurationRestored();
        if (_diffusion is null || _options is null) return;
        _options.Validate();
        _diffusion.Network.RestoreDropoutRates(_options.DropRate, _options.HighwayDropoutRate);
        // A caller can open a saved result on a builder with different catalog defaults.
        // Keep the restored layers and rebuild only the schedule and target interpretation.
        if (_diffusion.Steps != _options.DiffusionSteps || _diffusion.PredictionType != _options.PredictionType)
            _diffusion = new MedSegDiffV2Diffusion<T>(Engine, _diffusion.Network, _options.DiffusionSteps, _options.PredictionType);
    }

    /// <summary>
    /// Initializes MedSegDiff-V2 in native (trainable) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="optimizer">Gradient-based optimizer (default: the paper's AdamW recipe).</param>
    /// <param name="lossFunction">The prediction loss (default: <see cref="MeanSquaredErrorLoss{T}"/>, the paper's
    /// MSE); the variational-bound and calibration terms are always added.</param>
    /// <param name="options">Optional model options.</param>
    public MedSegDiffV2Segmentation(NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        MedSegDiffV2SegmentationOptions? options = null)
        : base(architecture, optimizer, lossFunction ?? new MeanSquaredErrorLoss<T>(),
            (options = Snapshot(options)).NumClasses, ModalitiesSupported)
    {
        // The model keeps a validated copy of the caller's options and reports that copy.
        _options = options; Options = _options;
        AiDotNet.Models.CloneEngine.KeepAsBuilt(_options);
        _height = architecture.InputHeight > 0 ? architecture.InputHeight : 256;
        _width = architecture.InputWidth > 0 ? architecture.InputWidth : 256;
        InitializeLayers();
    }

    /// <summary>
    /// Initializes MedSegDiff-V2 in ONNX (inference-only) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="onnxModelPath">Path to the pre-trained ONNX model file.</param>
    /// <param name="options">Optional model options.</param>
    /// <exception cref="ArgumentException">Thrown if the ONNX model path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    /// <exception cref="InvalidOperationException">Thrown if the ONNX runtime fails to load the model.</exception>
    public MedSegDiffV2Segmentation(NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        MedSegDiffV2SegmentationOptions? options = null)
        // The options are checked before the base opens the session.
        : base(architecture, onnxModelPath, (options = Snapshot(options)).NumClasses, ModalitiesSupported)
    {
        // The model keeps a validated copy of the caller's options and reports that copy.
        _options = options; Options = _options;
        AiDotNet.Models.CloneEngine.KeepAsBuilt(_options);
        _height = architecture.InputHeight > 0 ? architecture.InputHeight : 256;
        _width = architecture.InputWidth > 0 ? architecture.InputWidth : 256;
        InitializeLayers();
    }

    // A validated copy: the model keeps the settings it was built with.
    private static MedSegDiffV2SegmentationOptions Snapshot(MedSegDiffV2SegmentationOptions? options)
    {
        var copy = new MedSegDiffV2SegmentationOptions(options ?? new MedSegDiffV2SegmentationOptions());
        copy.Validate();
        return copy;
    }

    /// <summary>Loads a KidsWithTokens/MedSegDiff <c>UNetModel_newpreview</c> state dict.</summary>
    internal void LoadTorchWeights(TorchTensorSource source) => Network.LoadTorchWeights(source);

    bool ICompiledPredictionLoop<T>.CompilePerStep => _useNativeMode;

    Tensor<T> ICompiledPredictionLoop<T>.PredictWithCompiledSteps(Tensor<T> input, bool throwOnFailure)
        => Diffusion.PredictWithCompiledSteps(() => Predict(input), throwOnFailure);

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input) => _useNativeMode ? Forward(input) : PredictOnnx(input);

    /// <inheritdoc />
    /// <remarks>The fused foreground probabilities <c>[(B,) classes, H, W]</c> of the reverse diffusion, sampled with a
    /// generator seeded by the options' seed (42 when unset), so a prediction is reproducible.</remarks>
    protected override Tensor<T> Forward(Tensor<T> input)
    {
        // GetOptions() reports the live options, so the size may have changed since they were validated.
        int ensemble = _options.EnsembleSize;
        if (ensemble < 1)
            throw new ArgumentException($"MedSegDiffV2SegmentationOptions.EnsembleSize is {ensemble}, but a prediction needs at least one sample.",
                nameof(MedSegDiffV2SegmentationOptions.EnsembleSize));
        return MedSegDiffV2Runtime<T>.Segment(Engine, Diffusion, input, ensemble, _options.Seed ?? 42);
    }

    /// <inheritdoc />
    /// <remarks>A diffusion model's training forward is the denoising objective, which
    /// <see cref="DefineTrainingObjectives"/> declares; a plain training forward samples as prediction does.</remarks>
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => Forward(input);

    /// <summary>The native output has the input's resolution already; an ONNX export's is resampled as before.</summary>
    private protected override bool ResamplesToInputResolution => !_useNativeMode;

    /// <inheritdoc />
    /// <remarks>Every layer is sized when the network is built.</remarks>
    protected override void ResolveLazyLayerShapes()
    {
    }

    /// <inheritdoc />
    /// <remarks>The network is not a chain of its layers, so the activations are those a forward pass records.</remarks>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input) => ObservedLayerActivations(input);

    /// <summary>
    /// One training step: the target masks are binarized (see the class remarks), a timestep is drawn uniformly per
    /// sample and the mask noised, and the step minimizes the prediction loss plus the variational bound plus ten times the
    /// calibration loss.
    /// </summary>
    protected override IReadOnlyList<AiDotNet.Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> expectedOutput)
    {
        if (!_useNativeMode) return null;
        var diffusion = Diffusion;
        var (image, mask) = MedSegDiffV2Runtime<T>.TrainingPair(Engine, Network.Configuration, input, expectedOutput);
        int batch = image.Shape[0];
        var timesteps = new int[batch];
        for (int b = 0; b < batch; b++) timesteps[b] = _trainingRandom.Next(diffusion.Steps);
        var noise = MedSegDiffV2Diffusion<T>.Gaussian(mask.Shape.ToArray(), _trainingRandom);
        var data = diffusion.TrainingData(image, mask, timesteps, noise);
        var loss = LossFunction;
        return new[] { new AiDotNet.Training.TrainingObjective<T>(data.ToArray(), d => diffusion.Loss(d, loss)) };
    }

    TrainingObjectiveKind ITrainingObjectiveProvider<T>.TrainingObjectiveKind => TrainingObjectiveKind.DiffusionDenoising;

    /// <summary>The supplied mask is the x_0 the denoiser learns to recover.</summary>
    Tensor<T> ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget) => proposedTarget;

    /// <summary>The training objective over a fixed quadrature of timesteps with seeded noise, in evaluation mode, so
    /// two evaluations of an unchanged model agree.</summary>
    T ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
    {
        if (!_useNativeMode) throw new InvalidOperationException("The training objective is only defined in native mode.");
        bool wasTraining = IsTrainingMode;
        SetTrainingMode(false);
        try
        {
            using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            var (image, mask) = MedSegDiffV2Runtime<T>.TrainingPair(Engine, Network.Configuration, input, target);
            return NumOps.FromDouble(Diffusion.DeterministicObjective(image, mask, LossFunction));
        }
        finally
        {
            SetTrainingMode(wasTraining);
        }
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictOnnx(Tensor<T> input)
    {
        if (_onnxSession is null) throw new InvalidOperationException("ONNX session is not initialized.");
        return MedicalUNetIO<T>.RunOnnx(_onnxSession, input, 2);
    }

    /// <inheritdoc />
    protected override void InitializeLayers()
    {
        // The base constructor calls this before the options exist; the constructors call it again.
        if (_options is null || _diffusion is not null) return;
        if (!_useNativeMode) { ClearLayers(); return; }
        if (Architecture.Layers is { Count: > 0 })
            throw new NotSupportedException("MedSegDiff-V2 builds the paper's network; custom layers are not supported.");
        var configuration = MedSegDiffV2Settings.Configuration(_options, Math.Max(1, _channels), _numClasses, _height, _options.DropRate);
        var layers = new List<LayerBase<T>>();
        var network = new MedSegDiffV2Network<T>(Engine, layers, configuration);
        int seed = _options.Seed ?? 42;
        network.Initialize(Tensors.Helpers.RandomHelper.CreateSeededRandom(seed));
        _trainingRandom = Tensors.Helpers.RandomHelper.CreateSeededRandom(seed + 1);
        _diffusion = new MedSegDiffV2Diffusion<T>(Engine, network, _options.DiffusionSteps, _options.PredictionType);
        Layers.AddRange(layers);
        _encoderLayerEnd = layers.Count;
    }

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata() => new()
    {
        AdditionalInfo = new Dictionary<string, object>
        {
            { "ModelName", "MedSegDiffV2Segmentation" }, { "InputHeight", _height }, { "InputWidth", _width }, { "NumClasses", _numClasses },
            { "ModelChannels", _options.ModelChannels }, { "DiffusionSteps", _options.DiffusionSteps },
            { "PredictionType", _options.PredictionType.ToString() },
            { "HighwayDropoutRate", _options.HighwayDropoutRate },
            { "EnsembleSize", _options.EnsembleSize }, { "UseNativeMode", _useNativeMode }, { "NumLayers", Layers.Count },
        },
        ModelDataProvider = () => SerializeForMetadata()
    };

    /// <inheritdoc />
    public override MedicalSegmentationResult<T> SegmentSlice(Tensor<T> slice)
        => MedSegDiffV2Runtime<T>.SliceResult(Engine, Predict(slice), logits: !_useNativeMode);

    /// <inheritdoc />
    public override MedicalSegmentationResult<T> SegmentVolume(Tensor<T> volume) => SegmentSlice(volume);

    /// <inheritdoc />
    public override MedicalSegmentationResult<T> SegmentFewShot(Tensor<T> queryImage, Tensor<T> supportImages, Tensor<T> supportMasks)
        => SegmentSlice(queryImage);
}
