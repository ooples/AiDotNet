using AiDotNet.LearningRateSchedulers;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Validation;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Implements the MobileNetV3 architecture for efficient mobile inference.
/// </summary>
/// <remarks>
/// <para>
/// MobileNetV3 (Howard et al., 2019) builds on MobileNetV2 with three key improvements:
/// 1. Hard-Swish activation: x * min(max(0, x+3), 6) / 6 - computationally efficient
/// 2. Squeeze-and-Excitation blocks: Adaptive channel weighting
/// 3. Efficient network head: Reduced computational cost in final layers
/// </para>
/// <para>
/// <b>For Beginners:</b> MobileNetV3 is the latest in the MobileNet family, optimized for
/// both accuracy and latency on mobile devices.
///
/// Key innovations over V2:
/// - Hard-Swish: A faster activation function that works better with quantization
/// - SE blocks: Helps the network learn which channels are most important
/// - Network search: The architecture was found using neural architecture search (NAS)
/// - Two variants: "Large" for higher accuracy, "Small" for extreme efficiency
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var input = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 3, 224, 224 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new MobileNetV3Network&lt;float&gt;())
///     .Build(trainX, trainY);
/// var output = result.Predict(input);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Searching for MobileNetV3", "https://arxiv.org/abs/1905.02244", Year = 2019, Authors = "Andrew Howard, Mark Sandler, Grace Chu, Liang-Chieh Chen, Bo Chen, Mingxing Tan, Weijun Wang, Yukun Zhu, Ruoming Pang, Vijay Vasudevan, Quoc V. Le, Hartwig Adam")]
[PaperOptimizer(OptimizerKind.RmsProp, Momentum = 0.9, Rho = 0.9, Epsilon = 1e-3, WeightDecay = 1e-5,
                VelocityIncludesLearningRate = true, MaxGradientNorm = 0,
                LearningRate = 0.1, ReferenceBatchSize = 4096,
                ExcludeBiasAndNormFromWeightDecay = true,
                Schedule = LearningRateSchedulerType.Step, StepSize = 3, DecayRate = 0.99,
                ScheduleStepMode = SchedulerStepMode.StepPerEpoch,
                Source = "Howard et al. 2019, Sec. 6: TensorFlow's RMSPropOptimizer with 0.9 momentum, an initial learning rate of 0.1 at batch size 4096, a decay rate of 0.01 every 3 epochs, and l2 weight decay of 1e-5. The authors' training settings (tensorflow/models, slim/nets/mobilenet) multiply the rate by 0.99 every 3 epochs, so the 0.01 is the part taken off. The paper states neither the decay of the mean square nor the epsilon; 0.9 and 1e-3 are those of the same group's MnasNet and EfficientNet training code, whose accumulator starts at 1 and which does not clip gradients.")]
public partial class MobileNetV3Network<T> : ImageClassifierModelLayoutBase<T>
{
    /// <inheritdoc/>
    private protected override bool FitsPaperRateToBatch => true;

    /// <inheritdoc/>
    private protected override bool RowsPredictIndependently(int sampleRank)
        => InferenceForwardDeclaredBy(typeof(MobileNetV3Network<T>)) && LayersKeepRowsApart(sampleRank);

    /// <inheritdoc/>
    /// <remarks>Its layers are sized from its options, not its architecture (#2147).</remarks>
    protected override bool SizesLayersFromOptions => true;

    /// <inheritdoc/>
    /// <remarks>An architecture may state the image it is configured for, height x width x channels (#2147).</remarks>
    protected override IReadOnlyCollection<int>? ArchitectureInputSizesFromOptions =>
        new[] { _options.InputHeight * _options.InputWidth * _options.InputChannels };

    private readonly MobileNetV3Options _options;

    private readonly ILossFunction<T> _lossFunction;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;

    /// <summary>
    /// Initializes a new instance with default settings.
    /// </summary>
    public MobileNetV3Network()
        : this(new MobileNetV3Options())
    {
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="MobileNetV3Network{T}"/> class from options.
    /// </summary>
    public MobileNetV3Network(MobileNetV3Options options)
        : this(
            CreateArchitectureFromOptions(options ?? throw new ArgumentNullException(nameof(options))),
            optimizer: null,
            lossFunction: null,
            options: options)
    {
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="MobileNetV3Network{T}"/> class from options and a loss function.
    /// </summary>
    public MobileNetV3Network(MobileNetV3Options options, ILossFunction<T> lossFunction)
        : this(
            CreateArchitectureFromOptions(options ?? throw new ArgumentNullException(nameof(options))),
            optimizer: null,
            lossFunction: lossFunction,
            options: options)
    {
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="MobileNetV3Network{T}"/> class.
    /// </summary>
    /// <param name="architecture">The architecture defining the structure of the neural network.</param>
    /// <param name="optimizer">Optional optimizer for training (default: Adam).</param>
    /// <param name="lossFunction">Optional loss function. The network ends in raw scores, as torchvision's mobilenet_v3
    /// does, so the default for classification applies the softmax or sigmoid inside the loss.</param>
    /// <param name="options">Optional settings of the network.</param>
    public MobileNetV3Network(
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        MobileNetV3Options? options = null)
        : base(architecture, lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossForGeneratedLogitsHead(architecture), (options ??= new MobileNetV3Options()).MaxGradNorm)
    {
        options.Validate();
        if (options.Pretrained)
            throw new NotSupportedException("Pretrained weights for MobileNetV3Network are not yet bundled. Leave Pretrained = false or load a checkpoint explicitly.");

        _options = options;
        Options = _options;

        ArchitectureValidator.ValidateInputType(
            architecture,
            InputType.ThreeDimensional,
            nameof(MobileNetV3Network<T>));

        _optimizer = optimizer ?? TensorFlowRmsProp.CreateFor(this);
        _lossFunction = lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossForGeneratedLogitsHead(architecture);

        // Per Howard et al. ICCV 2019: ensure deterministic BLAS for reproducible
        // inference. MKL single-threaded is deterministic and still fast.
        EnsureDeterministicBlas();

        InitializeLayers();
    }

    // Layout 1 has the paper's squeeze-and-excitation and batch norm. Earlier files would give other answers.
    private const string LayoutEntry = "MobileNetV3Network.$layers";

    /// <inheritdoc />
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        if (Architecture.Layers is { Count: > 0 }) return;
        state.DeclareLayoutVersion(LayoutEntry, 1, _ => { });
        state.RefuseLayoutsBelow(LayoutEntry, 1, _ => SavedModelFormat.EarlierVersion(GetType(),
            "Its squeeze-and-excitation and batch normalization differed from the published network.").Message);
    }

    /// <summary>Loads a torchvision MobileNetV3 state dict (<c>features.N</c>, <c>classifier.0</c> and <c>classifier.3</c>).</summary>
    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source)
    {
        var blocks = Layers.OfType<InvertedResidualBlock<T>>().ToList();
        var convolutions = Layers.OfType<ConvolutionalLayer<T>>().ToList();
        var norms = Layers.OfType<BatchNormalizationLayer<T>>().ToList();
        if (convolutions.Count != 3 || norms.Count != 2 || Layers[^1] is not DenseLayer<T> head)
            throw new InvalidOperationException("Weights can only be loaded into the generated MobileNetV3 layers.");

        void Load(ConvolutionalLayer<T> conv, string weight, string? bias)
            => TextToSpeech.CodecBased.TorchParameters.Conv2d(conv, source, weight, conv.GetFilters().Shape.ToArray(), bias);
        void Stage(int index, string prefix)
        {
            Load(convolutions[index], prefix + ".0.weight", null);
            TextToSpeech.CodecBased.TorchParameters.BatchNorm(norms[index], source, prefix + ".1.", convolutions[index].OutputDepth);
        }

        Stage(0, "features.0");
        for (int i = 0; i < blocks.Count; i++) blocks[i].LoadTorchWeights(source, $"features.{i + 1}");
        Stage(1, $"features.{blocks.Count + 1}");
        int inputs = convolutions[1].OutputDepth, hidden = convolutions[2].OutputDepth;
        // torchvision writes the first classifier layer as nn.Linear, this network as a convolution of one pixel.
        var weights = source.Read("classifier.0.weight", new[] { hidden, inputs });
        var biases = source.Read("classifier.0.bias", new[] { hidden });
        var linear = AiDotNet.ModelLoading.TorchTensorSource.From((name, _) => name == "w" ? weights : biases);
        TextToSpeech.CodecBased.TorchParameters.Conv2d(convolutions[2], linear, "w", new[] { hidden, inputs, 1, 1 }, "b");
        TextToSpeech.CodecBased.TorchParameters.Linear(Engine, head, hidden, _options.NumClasses, source, "classifier.3.weight", "classifier.3.bias");
    }

    private static bool _determinismSet;
    private static void EnsureDeterministicBlas()
    {
        if (_determinismSet) return;
        _determinismSet = true;
        AiDotNet.Tensors.Helpers.BlasProvider.SetDeterministicMode(true);
    }

    /// <summary>
    /// Creates a MobileNetV3-Large network.
    /// </summary>
    public static MobileNetV3Network<T> MobileNetV3Large(int numClasses = 1000, int inputChannels = 3)
        => new(new MobileNetV3Options { Variant = MobileNetV3Variant.Large, NumClasses = numClasses, InputChannels = inputChannels });

    /// <summary>
    /// Creates a MobileNetV3-Small network.
    /// </summary>
    public static MobileNetV3Network<T> MobileNetV3Small(int numClasses = 1000, int inputChannels = 3)
        => new(new MobileNetV3Options { Variant = MobileNetV3Variant.Small, NumClasses = numClasses, InputChannels = inputChannels });

    private static NeuralNetworkArchitecture<T> CreateArchitectureFromOptions(MobileNetV3Options options)
    {
        options.Validate();
        return new NeuralNetworkArchitecture<T>(
            inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputSize: options.InputChannels * options.InputHeight * options.InputWidth,
            inputHeight: options.InputHeight,
            inputWidth: options.InputWidth,
            inputDepth: options.InputChannels,
            outputSize: options.NumClasses,
            layers: null
        );
    }

    /// <inheritdoc />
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
            // Use MobileNetV3-specific layer configuration
            Layers.AddRange(LayerHelper<T>.CreateDefaultMobileNetV3Layers(_options));
            MobileNetInitialization.Initialize(Layers, _options.InputChannels, _options.InputHeight, _options.InputWidth, _options.NumClasses,
                Tensors.Helpers.RandomHelper.CreateSeededRandom(_options.Seed ?? 42));
        }

        // Set eval mode: BN with constant spatial input in training mode normalizes to zero
        // (variance=0), destroying information. Eval mode uses running stats which preserves input.
        SetAllLayersEvalMode();
    }

    /// <inheritdoc/>
    public override void SetTrainingMode(bool isTrainingMode)
    {
        base.SetTrainingMode(isTrainingMode);
        if (isTrainingMode && _options.FreezeBackbone && Layers.Count > 1)
        {
            for (int i = 0; i < Layers.Count - 1; i++)
                Layers[i].SetTrainingMode(false);
            Layers[^1].SetTrainingMode(true);
        }
    }

    /// <inheritdoc/>
    protected override IReadOnlyList<Tensor<T>> SelectTrainableParametersForTraining(IReadOnlyList<Tensor<T>> parameters)
    {
        if (!_options.FreezeBackbone || Layers.Count == 0)
            return parameters;
        return Layers[^1] is LayerBase<T> head ? head.GetTrainableParameters() : parameters;
    }

    private void SetAllLayersEvalMode()
    {
        foreach (var layer in Layers)
            layer.SetTrainingMode(false);
    }

    /// <summary>
    /// Performs a forward pass through the network.
    /// </summary>
    public Tensor<T> Forward(Tensor<T> input)
    {


        Tensor<T> output = input;
        foreach (var layer in Layers)
        {
            output = layer.Forward(output);
        }
        return output;
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        // Set eval mode on all layers for inference (BN uses running stats)
        foreach (var layer in Layers)
            layer.SetTrainingMode(false);

        // MobileNetV3's stem-and-blocks pipeline expects rank-4
        // [B, C, H, W] (Howard et al. 2019 §3, NCHW). When a caller
        // hands us a single-sample rank-3 [C, H, W] tensor (the
        // integration test passes <c>[3, 32, 32]</c>), the SE block
        // inside InvertedResidualBlock global-pools to [B, C, 1, 1]
        // and broadcasts back against the spatial input — without a
        // batch axis the rank-3 collapse produced shapes like
        // <c>[16, 32, 32]</c> vs <c>[1, 16, 1]</c> that can't
        // broadcast (#1224 Cluster F:
        // <c>MobileNetV3Network_Predict_ProducesOutput</c>). Mirror
        // the EfficientNet override: promote rank-3 → rank-4 and
        // squeeze the unit batch axis off scalar outputs to preserve
        // the per-sample inference contract.
        bool promoted = input.Rank == 3;
        var processed = promoted ? PromoteToBatchedTensor(input) : input;
        // #1622 verify-then-trust compiled gate; no-op unless acceleration is engaged.
        var output = Accelerate(processed, () => Forward(processed));
        if (promoted && output.Rank > 1 && output.Shape[0] == 1)
        {
            var squeezed = new int[output.Rank - 1];
            for (int i = 0; i < squeezed.Length; i++) squeezed[i] = output.Shape[i + 1];
            output = output.Reshape(squeezed);
        }
        return output;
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
                { "NetworkType", "MobileNetV3Network" },
                { "Variant", _options.Variant.ToString() },
                { "WidthMultiplier", _options.Alpha },
                { "NumClasses", _options.NumClasses },
                { "InputShape", $"{_options.InputChannels}x{_options.InputHeight}x{_options.InputWidth}" },
                { "LayerCount", Layers.Count },
                { "ParameterCount", GetParameterCount() }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    /// <inheritdoc />


    /// <inheritdoc />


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
