using AiDotNet.LearningRateSchedulers;
using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Configuration;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Validation;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Implements the MobileNetV2 architecture for efficient mobile inference.
/// </summary>
/// <remarks>
/// <para>
/// MobileNetV2 (Sandler et al., 2018) introduced the inverted residual structure with
/// linear bottlenecks, making it highly efficient for mobile and embedded vision applications.
/// </para>
/// <para>
/// Architecture overview:
/// <code>
/// Input (3x224x224)
///   ↓
/// Conv 3x3, 32, stride 2 → BN → ReLU6
///   ↓
/// InvertedResidual (t=1, c=16, n=1, s=1)
///   ↓
/// InvertedResidual (t=6, c=24, n=2, s=2)
///   ↓
/// InvertedResidual (t=6, c=32, n=3, s=2)
///   ↓
/// InvertedResidual (t=6, c=64, n=4, s=2)
///   ↓
/// InvertedResidual (t=6, c=96, n=3, s=1)
///   ↓
/// InvertedResidual (t=6, c=160, n=3, s=2)
///   ↓
/// InvertedResidual (t=6, c=320, n=1, s=1)
///   ↓
/// Conv 1x1, 1280 → BN → ReLU6
///   ↓
/// Global Average Pool (1x1)
///   ↓
/// FC (num_classes)
/// </code>
/// Where t=expansion, c=output channels, n=repeat count, s=stride.
/// </para>
/// <para>
/// <b>For Beginners:</b> MobileNetV2 is designed to be efficient on mobile devices.
///
/// Key innovations:
/// - Inverted Residuals: Expand → Depthwise Conv → Project (opposite of traditional bottlenecks)
/// - Linear Bottlenecks: No activation after the projection layer (preserves information)
/// - ReLU6: Activation capped at 6 for better quantization on mobile devices
/// - Depthwise Separable Convolutions: Much fewer parameters than standard convolutions
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("MobileNetV2: Inverted Residuals and Linear Bottlenecks", "https://arxiv.org/abs/1801.04381", Year = 2018, Authors = "Mark Sandler, Andrew Howard, Menglong Zhu, Andrey Zhmoginov, Liang-Chieh Chen")]
[PaperOptimizer(OptimizerKind.RmsProp, Momentum = 0.9, Rho = 0.9,
                LearningRate = 0.045, WeightDecay = 0.00004, ReferenceBatchSize = 96,
                Schedule = LearningRateSchedulerType.Exponential, DecayRate = 0.98,
                ScheduleStepMode = SchedulerStepMode.StepPerEpoch,
                Source = "Sandler et al. 2018, Training setup: RMSProp with both decay and momentum set to 0.9, weight decay 0.00004, initial learning rate 0.045 decayed by 0.98 per epoch, batch size 96. Built by the model rather than by the factory because it constructs explicit options; the declaration verifies those values instead of replacing them.")]
public partial class MobileNetV2Network<T> : ImageClassifierModelLayoutBase<T>
{
    /// <inheritdoc/>
    private protected override bool RowsPredictIndependently(int sampleRank)
        => InferenceForwardDeclaredBy(typeof(MobileNetV2Network<T>)) && LayersKeepRowsApart(sampleRank);

    /// <inheritdoc/>
    /// <remarks>Its layers are sized from its options, not its architecture (#2147).</remarks>
    protected override bool SizesLayersFromOptions => true;

    /// <inheritdoc/>
    /// <remarks>An architecture may state the image it is configured for, height x width x channels (#2147).</remarks>
    protected override IReadOnlyCollection<int>? ArchitectureInputSizesFromOptions =>
        new[] { _configuration.InputHeight * _configuration.InputWidth * _configuration.InputChannels };

    private readonly MobileNetV2Options _options;

    /// <inheritdoc/>
    protected override bool FusedTrainingDisabledByConfiguration => _options is not null && _options.DisableFusedOptimizerStep;

    private readonly ILossFunction<T> _lossFunction;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly MobileNetV2Configuration _configuration;

    /// <summary>
    /// Gets the width multiplier used by this network.
    /// </summary>
    public MobileNetV2WidthMultiplier WidthMultiplier => _configuration.WidthMultiplier;

    /// <summary>
    /// Gets the number of output classes.
    /// </summary>
    public int NumClasses => _configuration.NumClasses;

    /// <summary>
    /// Initializes a new instance of the <see cref="MobileNetV2Network{T}"/> class.
    /// </summary>
    /// <param name="architecture">The architecture defining the structure of the neural network.</param>
    /// <param name="configuration">The MobileNetV2-specific configuration.</param>
    /// <param name="optimizer">Optional optimizer for training (default: Adam).</param>
    /// <param name="lossFunction">Optional loss function (default: cross-entropy with logits).</param>
    /// <summary>
    /// Initializes a new instance with default settings.
    /// </summary>
    public MobileNetV2Network()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.ThreeDimensional,
            taskType: Enums.NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: 224, inputWidth: 224, inputDepth: 3,
            outputSize: 1000),
            configuration: MobileNetV2Configuration.CreateStandard(1000))
    {
    }

    public MobileNetV2Network(NeuralNetworkArchitecture<T> architecture,
        MobileNetV2Configuration configuration,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        MobileNetV2Options? options = null)
        : base(architecture, lossFunction ?? new CrossEntropyWithLogitsLoss<T>(), (options ??= new MobileNetV2Options()).MaxGradNorm)
    {
        _options = options;
        Options = _options;
        // The configured value itself, not the virtual FusedTrainingDisabledByConfiguration: a subclass override would
        // run here before that subclass is initialized. The base's later resets read the virtual, after construction.
        IsFusedTrainingDisabled = options.DisableFusedOptimizerStep;
        Guard.NotNull(configuration);
        _configuration = configuration;

        ArchitectureValidator.ValidateInputType(
            architecture,
            InputType.ThreeDimensional,
            nameof(MobileNetV2Network<T>));

        _optimizer = optimizer ?? CreateDefaultOptimizer();
        _lossFunction = LossFunction;

        EnsureDeterministicBlas();

        InitializeLayers();
    }

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateDefaultOptimizer()
    {
        return PaperOptimizerFactory.VerifyHandBuilt(this,
            new AdamOptimizer<T, Tensor<T>, Tensor<T>>(
                this,
                new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
                {
                    InitialLearningRate = 1e-4,
                    Epsilon = 1e-6,
                    UseAMSGrad = true
                }));
    }

    private static bool _determinismSet;
    private static void EnsureDeterministicBlas()
    {
        if (_determinismSet) return;
        _determinismSet = true;
        AiDotNet.Tensors.Helpers.BlasProvider.SetDeterministicMode(true);
    }

    /// <summary>
    /// Initializes a new MobileNetV2 with width multiplier 1.0.
    /// </summary>
    /// <param name="numClasses">The number of output classes.</param>
    /// <param name="inputChannels">The number of input channels (default: 3 for RGB).</param>
    /// <returns>A configured MobileNetV2 network.</returns>
    public static MobileNetV2Network<T> MobileNetV2_100(int numClasses = 1000, int inputChannels = 3)
    {
        var config = new MobileNetV2Configuration(MobileNetV2WidthMultiplier.Alpha100, numClasses, inputChannels: inputChannels);
        var architecture = CreateArchitectureFromConfig(config);
        return new MobileNetV2Network<T>(architecture, config);
    }

    /// <summary>
    /// Initializes a new MobileNetV2 with width multiplier 0.35 (smallest).
    /// </summary>
    public static MobileNetV2Network<T> MobileNetV2_035(int numClasses = 1000, int inputChannels = 3)
    {
        var config = new MobileNetV2Configuration(MobileNetV2WidthMultiplier.Alpha035, numClasses, inputChannels: inputChannels);
        var architecture = CreateArchitectureFromConfig(config);
        return new MobileNetV2Network<T>(architecture, config);
    }

    /// <summary>
    /// Initializes a new MobileNetV2 with width multiplier 0.5.
    /// </summary>
    public static MobileNetV2Network<T> MobileNetV2_050(int numClasses = 1000, int inputChannels = 3)
    {
        var config = new MobileNetV2Configuration(MobileNetV2WidthMultiplier.Alpha050, numClasses, inputChannels: inputChannels);
        var architecture = CreateArchitectureFromConfig(config);
        return new MobileNetV2Network<T>(architecture, config);
    }

    /// <summary>
    /// Initializes a new MobileNetV2 with width multiplier 0.75.
    /// </summary>
    public static MobileNetV2Network<T> MobileNetV2_075(int numClasses = 1000, int inputChannels = 3)
    {
        var config = new MobileNetV2Configuration(MobileNetV2WidthMultiplier.Alpha075, numClasses, inputChannels: inputChannels);
        var architecture = CreateArchitectureFromConfig(config);
        return new MobileNetV2Network<T>(architecture, config);
    }

    /// <summary>
    /// Initializes a new MobileNetV2 with width multiplier 1.3.
    /// </summary>
    public static MobileNetV2Network<T> MobileNetV2_130(int numClasses = 1000, int inputChannels = 3)
    {
        var config = new MobileNetV2Configuration(MobileNetV2WidthMultiplier.Alpha130, numClasses, inputChannels: inputChannels);
        var architecture = CreateArchitectureFromConfig(config);
        return new MobileNetV2Network<T>(architecture, config);
    }

    /// <summary>
    /// Initializes a new MobileNetV2 with width multiplier 1.4 (largest).
    /// </summary>
    public static MobileNetV2Network<T> MobileNetV2_140(int numClasses = 1000, int inputChannels = 3)
    {
        var config = new MobileNetV2Configuration(MobileNetV2WidthMultiplier.Alpha140, numClasses, inputChannels: inputChannels);
        var architecture = CreateArchitectureFromConfig(config);
        return new MobileNetV2Network<T>(architecture, config);
    }

    private static NeuralNetworkArchitecture<T> CreateArchitectureFromConfig(MobileNetV2Configuration config)
    {
        return new NeuralNetworkArchitecture<T>(
            inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputSize: config.InputChannels * config.InputHeight * config.InputWidth,
            inputHeight: config.InputHeight,
            inputWidth: config.InputWidth,
            inputDepth: config.InputChannels,
            outputSize: config.NumClasses,
            layers: null
        );
    }

    /// <inheritdoc />
    /// <summary>
    /// The generated MobileNetV2 stack keeps nothing between calls, so each Predict frees its GPU intermediates when it
    /// ends instead of leaving them to the finalizer (a b16 inference loop held 1,300+ dead convolution outputs, about
    /// 450 MB at peak). Caller-supplied <c>Architecture.Layers</c> may carry a tensor between calls, so they keep the
    /// default; so do layers added afterwards and derived types, as for <see cref="ResNetNetwork{T}"/>.
    /// </summary>
    protected override bool ReleasesInferenceIntermediates =>
        GetType() == typeof(MobileNetV2Network<T>) && Architecture.Layers is not { Count: > 0 }
        && LayersMatchTheGeneratedStack();

    /// <inheritdoc/>
    protected sealed override void InitializeLayers()
    {
        if (Architecture.Layers != null && Architecture.Layers.Count > 0)
        {
            // Use the layers provided by the user
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayers(Layers);
        }
        else
        {
            // Use MobileNetV2-specific layer configuration
            Layers.AddRange(LayerHelper<T>.CreateDefaultMobileNetV2Layers(_configuration));
            RecordGeneratedLayerTypes();
        }

        SetAllLayersEvalMode();
    }

    private void SetAllLayersEvalMode()
    {
        foreach (var layer in Layers)
            layer.SetTrainingMode(false);
    }

    /// <summary>
    /// Performs a forward pass through the network.
    /// </summary>
    /// <param name="input">The input tensor [C, H, W] or [B, C, H, W].</param>
    /// <returns>The output class logits.</returns>
    public Tensor<T> Forward(Tensor<T> input)
    {

        // Accept 3D [C, H, W] (single unbatched sample) or 4D [B, C, H, W].
        // Internal layers — especially BatchNormalizationLayer —
        // broadcast their channel-scale/shift tensors as [1, C, 1, 1] and
        // require the input to be 4D for that broadcast to apply along the
        // channel dimension. A 3D input would otherwise line up the 16-channel
        // scale tensor against the spatial H=32 dimension and throw
        //   "Tensors with shapes [16, 32, 32] and [1, 16, 1] cannot be
        //    broadcast: dimension 1 has sizes 32 and 16 (must be equal or
        //    one must be 1)."
        // inside BatchNormalizationLayer.ApplyInferenceAnyRank. The fix
        // mirrors ResNet/VGG's input-shape contract.
        bool addedBatch = false;
        Tensor<T> output = input;
        if (input.Rank == 3)
        {
            output = PromoteToBatchedTensor(input);
            addedBatch = true;
        }

        foreach (var layer in Layers)
        {
            output = layer.Forward(output);
        }

        // If the caller passed a 3D input we expanded to 4D; squeeze the
        // leading batch dim off so the output shape matches the input's
        // un-batched contract.
        if (addedBatch && output.Rank >= 1 && output.Shape[0] == 1)
        {
            int[] squeezed = new int[output.Rank - 1];
            for (int i = 0; i < squeezed.Length; i++) squeezed[i] = output.Shape[i + 1];
            output = Engine.Reshape(output, squeezed);
        }
        return output;
    }

    /// <inheritdoc />
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        // Mirror Forward's 3D → 4D expansion so the channel-broadcasted
        // BatchNormalizationLayer inside every InvertedResidualBlock sees
        // the 4D tensor it requires. Without this, callers that probe
        // activations layer-by-layer with a 3D test input hit the same
        // "[16,32,32] vs [1,16,1] cannot be broadcast" failure that the
        // Forward override already handles.
        Tensor<T> probeInput = input.Rank == 3 ? PromoteToBatchedTensor(input) : input;
        return base.GetNamedLayerActivations(probeInput);
    }

    /// <inheritdoc />
    /// <summary>
    /// Routes inference through <see cref="NeuralNetworkBase{T}.PredictCompiled"/> for
    /// compiled-plan replay; <see cref="Forward"/> remains the eager fallback.
    /// </summary>
    protected override Tensor<T> PredictEager(Tensor<T> input) => Forward(input);

    /// <inheritdoc />
    /// <remarks>
    /// Bypasses the base-class <see cref="NeuralNetworkBase{T}.PredictCompiled"/>
    /// auto-compiler and routes directly through <see cref="Forward"/>. Sandler
    /// et al. 2018's MobileNetV2 has a non-sequential topology (per-block
    /// expansion → depthwise → squeeze-excitation? → projection → residual add
    /// inside every <see cref="InvertedResidualBlock{T}"/>, plus the
    /// transpose-NCHW-to-NHWC hops around the SE module and the rank-3 →
    /// rank-4 input promotion around the whole stack). The generic tracer
    /// in <see cref="CompiledModelHost{T}"/> captures the top-level
    /// <c>foreach (layer in Layers)</c> sequential replay from
    /// <see cref="Forward"/>, but the tracer's inspection of the inverted-
    /// residual block's internal tensors corrupts the parameter references
    /// (verified locally: Predict zeros the output AND subsequent direct
    /// Forward calls on the same instance also return zero, so the compiled
    /// plan is writing back into the shared weight buffers on replay).
    /// Eager replay keeps weights read-only per forward pass, matches
    /// ResNet/VGG's contract, and avoids the compile-host's coupling to the
    /// block's internal layer layout. Training (<see cref="Train"/>) still
    /// runs through the tape for gradient flow; only inference bypasses the
    /// plan cache.
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        SetAllLayersEvalMode();
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        // #1622 verify-then-trust compiled gate; no-op unless acceleration is engaged.
        return Accelerate(input, () => Forward(input));
    }

    /// <inheritdoc/>
    /// <remarks>A single <c>[C, H, W]</c> image is batched for training; its target is batched with it when it is a label vector.</remarks>
    protected override (Tensor<T> Input, Tensor<T>? Target) PrepareTrainingPair(Tensor<T> input, Tensor<T>? target, long draw)
    {
        if (target is null) return (input.Rank == 3 ? PromoteToBatchedTensor(input) : input, null);
        var (batchedInput, batchedTarget) = EnsureBatchForCnnTraining(input, target);
        return (batchedInput, batchedTarget);
    }

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NetworkType", "MobileNetV2Network" },
                { "WidthMultiplier", _configuration.Alpha },
                { "NumClasses", _configuration.NumClasses },
                { "InputShape", $"{_configuration.InputChannels}x{_configuration.InputHeight}x{_configuration.InputWidth}" },
                { "LayerCount", Layers.Count },
                { "ParameterCount", GetParameterCount() }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    /// <inheritdoc />


    /// <summary>
    /// Deserializes and validates network-specific configuration data.
    /// </summary>
    /// <param name="reader">The binary reader to read from.</param>
    /// <exception cref="InvalidDataException">
    /// Thrown when the serialized configuration does not match the current instance's configuration.
    /// </exception>
    /// <remarks>
    /// <para>
    /// This method performs validation-only deserialization. The serialized configuration values
    /// are read and compared against the current instance's configuration to ensure compatibility.
    /// </para>
    /// <para>
    /// <b>Design rationale:</b> The network's layer structure is created during construction based
    /// on the configuration. Changing the configuration during deserialization would not recreate
    /// the layers, leading to an inconsistent state. Therefore, deserialization requires that the
    /// target instance was created with a matching configuration.
    /// </para>
    /// <para>
    /// To load a model with a different configuration, create a new network instance with the
    /// desired configuration, then call <see cref="NeuralNetworkBase{T}.Load"/> on that instance.
    /// </para>
    /// </remarks>


    /// <summary>
    /// Gets the layer at the specified index.
    /// </summary>
    public ILayer<T> GetLayer(int index)
    {
        if (index < 0 || index >= Layers.Count)
        {
            throw new ArgumentOutOfRangeException(nameof(index), $"Index must be between 0 and {Layers.Count - 1}.");
        }
        return Layers[index];
    }
}
