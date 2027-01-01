using AiDotNet.Optimizers;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Validation;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Represents a VGG (Visual Geometry Group) neural network architecture for image classification.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// VGG networks are deep convolutional neural networks developed by the Visual Geometry Group at
/// Oxford University. They are characterized by their use of small (3x3) convolution filters stacked
/// in increasing depth, which allows them to learn complex hierarchical features.
/// </para>
/// <para>
/// <b>For Beginners:</b> VGG networks are one of the foundational architectures in deep learning for
/// image recognition. Despite being developed in 2014, they remain popular because:
/// <list type="bullet">
/// <item>They're simple to understand - just stacked convolutions and pooling</item>
/// <item>They serve as excellent baselines for comparing new architectures</item>
/// <item>They're great for transfer learning (using a pre-trained network as a starting point)</item>
/// <item>The features they learn are highly transferable to other visual tasks</item>
/// </list>
/// </para>
/// <para>
/// <b>Architecture:</b> VGG networks consist of:
/// <list type="bullet">
/// <item>Multiple blocks of 3x3 convolutional layers with ReLU activation</item>
/// <item>Max pooling (2x2, stride 2) after each block to reduce spatial dimensions</item>
/// <item>Optional batch normalization after each convolution (in _BN variants)</item>
/// <item>Three fully connected layers (4096 -> 4096 -> num_classes)</item>
/// <item>Dropout regularization in the fully connected layers</item>
/// </list>
/// </para>
/// <para>
/// <b>Typical Usage:</b>
/// <code>
/// // Create VGG16 with batch normalization for 10-class classification
/// var config = new VGGConfiguration(VGGVariant.VGG16_BN, numClasses: 10);
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(
///     inputType: InputType.ThreeDimensional,
///     inputHeight: 224,
///     inputWidth: 224,
///     inputDepth: 3,
///     outputSize: 10,
///     taskType: NeuralNetworkTaskType.MultiClassClassification);
/// var network = new VGGNetwork&lt;float&gt;(architecture, config);
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Very Deep Convolutional Networks for Large-Scale Image Recognition", "https://arxiv.org/abs/1409.1556", Year = 2015, Authors = "Karen Simonyan, Andrew Zisserman")]
[PaperOptimizer(OptimizerKind.SgdMomentum, LearningRate = 0.01, Momentum = 0.9, WeightDecay = 5e-4, ReferenceBatchSize = 256,
                VelocityIncludesLearningRate = true, MaxGradientNorm = 0,
                Schedule = LearningRateSchedulerType.ReduceOnPlateau,
                Source = "Simonyan and Zisserman 2015, Sec. 3.1 (Training): SGD, initial lr 0.01 divided by 10 on plateau, momentum 0.9, weight decay 5e-4. Sec. 3.3: the implementation is derived from Caffe, whose velocity carries the learning rate. The paper names no gradient clipping, and torchvision's reference training has none.")]
public partial class VGGNetwork<T> : ImageClassifierModelLayoutBase<T>
{
    /// <inheritdoc/>
    private protected override bool FitsPaperRateToBatch => true;

    /// <summary>
    /// Loads a torchvision VGG state dict: <c>features.N</c> counts every convolution, batch norm, ReLU and pooling, and
    /// <c>classifier.0</c>, <c>.3</c> and <c>.6</c> are the fully connected layers.
    /// </summary>
    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source)
    {
        int index = 0, dense = 0, inputs = 0, channels = _options.InputChannels;
        int height = _options.InputHeight, width = _options.InputWidth;
        foreach (var layer in Layers)
        {
            switch (layer)
            {
                case ConvolutionalLayer<T> conv:
                    conv.ResolveFromShape(new[] { 1, channels, height, width });
                    TextToSpeech.CodecBased.TorchParameters.Conv2d(conv, source, $"features.{index}.weight",
                        new[] { conv.OutputDepth, channels, 3, 3 }, $"features.{index}.bias");
                    channels = conv.OutputDepth;
                    // The ReLU is part of the convolution when no batch norm stands between them.
                    index += _options.UseBatchNormalization ? 1 : 2;
                    break;
                case BatchNormalizationLayer<T> norm:
                    norm.ResolveFromShape(new[] { 1, channels, height, width });
                    TextToSpeech.CodecBased.TorchParameters.BatchNorm(norm, source, $"features.{index}.", channels);
                    index += 2;
                    break;
                case MaxPoolingLayer<T>:
                    index++;
                    height /= 2;
                    width /= 2;
                    inputs = channels * height * width;
                    break;
                case DenseLayer<T> linear:
                    int outputs = dense == 2 ? _options.NumClasses : 4096;
                    TextToSpeech.CodecBased.TorchParameters.Linear(Engine, linear, inputs, outputs, source,
                        $"classifier.{3 * dense}.weight", $"classifier.{3 * dense}.bias");
                    dense++;
                    inputs = outputs;
                    break;
            }
        }
    }

    /// <inheritdoc/>
    private protected override bool RowsPredictIndependently(int sampleRank)
        => InferenceForwardDeclaredBy(typeof(VGGNetwork<T>)) && LayersKeepRowsApart(sampleRank);

    /// <summary>
    /// The generated feed-forward CNN keeps nothing between calls, so each Predict frees its GPU intermediates when it
    /// ends. Caller-supplied <c>Architecture.Layers</c> may carry a tensor between calls, so they keep the default.
    /// So do layers added to the generated stack afterwards, and a derived model may override Predict and keep a result
    /// itself: only this exact type, holding the stack it generated, opts in.
    /// </summary>
    protected override bool ReleasesInferenceIntermediates =>
        GetType() == typeof(VGGNetwork<T>) && Architecture.Layers is not { Count: > 0 } && LayersMatchTheGeneratedStack();

    private readonly VGGOptions _options;

    /// <summary>
    /// The loss function used to calculate the error between predicted and expected outputs.
    /// </summary>
    private readonly ILossFunction<T> _lossFunction;

    /// <summary>
    /// The optimization algorithm used to update the network's parameters during training.
    /// </summary>
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;

    /// <summary>
    /// Initializes a new instance with default settings.
    /// </summary>
    public VGGNetwork()
        : this(new VGGOptions())
    {
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="VGGNetwork{T}"/> class from options.
    /// </summary>
    public VGGNetwork(VGGOptions options)
        : this(
            CreateArchitectureFromOptions(options ?? throw new ArgumentNullException(nameof(options))),
            optimizer: null,
            lossFunction: null,
            options: options)
    {
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="VGGNetwork{T}"/> class.
    /// </summary>
    public VGGNetwork(
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        VGGOptions? options = null)
        : base(architecture, lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossForGeneratedLogitsHead(architecture), (options ??= new VGGOptions()).MaxGradNorm)
    {
        options.Validate();
        if (options.Pretrained)
            throw new NotSupportedException("Pretrained weights for VGGNetwork are not yet bundled. Leave Pretrained = false or load a checkpoint explicitly.");

        _options = options;
        Options = _options;

        ArchitectureValidator.ValidateInputType(
            architecture,
            InputType.ThreeDimensional,
            nameof(VGGNetwork<T>));

        // Validate that architecture matches options
        ValidateArchitectureMatchesOptions(architecture, options);

        _optimizer = optimizer
            ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this)
            ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);
        _lossFunction = lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossForGeneratedLogitsHead(architecture);

        InitializeLayers();
    }

    private static NeuralNetworkArchitecture<T> CreateArchitectureFromOptions(VGGOptions options)
    {
        options.Validate();
        return new NeuralNetworkArchitecture<T>(
            inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputSize: options.TotalInputSize,
            inputHeight: options.InputHeight,
            inputWidth: options.InputWidth,
            inputDepth: options.InputChannels,
            outputSize: options.NumClasses,
            layers: null);
    }

    /// <summary>
    /// Validates that the architecture parameters match the options.
    /// </summary>
    private static void ValidateArchitectureMatchesOptions(
        NeuralNetworkArchitecture<T> architecture,
        VGGOptions options)
    {
        if (architecture.OutputSize != options.NumClasses)
        {
            throw new ArgumentException(
                $"Architecture output size ({architecture.OutputSize}) does not match " +
                $"options NumClasses ({options.NumClasses}).",
                nameof(architecture));
        }

        var inputShape = architecture.GetInputShape();
        var expectedInputShape = options.InputShape;
        if (inputShape[0] != expectedInputShape[0] ||
            inputShape[1] != expectedInputShape[1] ||
            inputShape[2] != expectedInputShape[2])
        {
            throw new ArgumentException(
                $"Architecture input shape [{inputShape[0]}, {inputShape[1]}, {inputShape[2]}] " +
                $"does not match options input shape " +
                $"[{expectedInputShape[0]}, {expectedInputShape[1]}, {expectedInputShape[2]}].",
                nameof(architecture));
        }
    }

    /// <summary>
    /// Initializes the layers of the VGG network based on the configuration.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method either uses custom layers provided in the architecture or creates
    /// the standard VGG layers based on the configuration.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This method builds the VGG network layer by layer. If you've
    /// provided custom layers, it uses those. Otherwise, it creates the standard VGG
    /// architecture with the appropriate number of convolutional blocks for your chosen variant.
    /// </para>
    /// </remarks>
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
            // Use VGG-specific layer configuration
            Layers.AddRange(LayerHelper<T>.CreateDefaultVGGLayers(Architecture, _options));
            RecordGeneratedLayerTypes();
        }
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

    /// <summary>
    /// Performs a forward pass through the VGG network with the given input tensor.
    /// </summary>
    /// <param name="input">The input tensor to process (shape: [channels, height, width] for a single example, or [batch, channels, height, width] for a batch; a missing batch dimension is added internally).</param>
    /// <returns>The output tensor after processing through all layers.</returns>
    /// <exception cref="TensorShapeMismatchException">Thrown when the input shape doesn't match expected shape.</exception>
    /// <remarks>
    /// <para>
    /// The forward pass sequentially processes the input through each layer of the network:
    /// convolution blocks, pooling, and fully connected layers. Generated heads produce raw logits.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This is how the network makes predictions. You give it an image
    /// (as a tensor), and it processes it through all the VGG layers to produce a prediction.
    /// Generated heads return raw logits. For mutually exclusive classes, softmax gives probabilities and
    /// the largest score selects the class. For binary or multi-label tasks, apply sigmoid to each logit
    /// and threshold each probability independently. Supplied layers define their own output contract and
    /// may already return probabilities; do not apply an activation twice.
    /// </para>
    /// </remarks>
    public Tensor<T> Forward(Tensor<T> input)
    {


        var expectedShape = Architecture.GetInputShape();

        // Validate input shape - accept both 3D [C,H,W] and 4D [B,C,H,W]
        bool addedBatch = false;
        Tensor<T> processedInput;

        if (input.Rank == 3)
        {
            // 3D input: validate against expected shape directly
            TensorValidator.ValidateShape(
                input,
                expectedShape,
                nameof(VGGNetwork<T>),
                "forward pass");
            addedBatch = true;
            processedInput = PromoteToBatchedTensor(input);
        }
        else if (input.Rank == 4)
        {
            // 4D input: validate the non-batch dimensions [C,H,W] match expected shape
            var actualNonBatch = new int[] { input.Shape[1], input.Shape[2], input.Shape[3] };
            if (!actualNonBatch.SequenceEqual(expectedShape))
            {
                throw new TensorShapeMismatchException(
                    $"Shape mismatch in VGGNetwork during forward pass: Expected non-batch dimensions [{string.Join(", ", expectedShape)}], but got [{string.Join(", ", actualNonBatch)}].");
            }
            processedInput = input;
        }
        else
        {
            throw new TensorShapeMismatchException(
                $"Shape mismatch in VGGNetwork during forward pass: Expected 3D [C,H,W] or 4D [B,C,H,W] input, but got rank {input.Rank}.");
        }

        Tensor<T> output = processedInput;
        for (int i = 0; i < Layers.Count; i++)
        {
            // Each convolution, batch norm and ReLU runs as one folded convolution in inference
            // (InferenceFusionSettings.FoldBatchNormIntoConvolution).
            if (ConvolutionBatchNormFolding<T>.TryForwardSequence(Layers, i, output, out var folded, out int consumed))
            {
                output = folded;
                i += consumed - 1;
                continue;
            }
            output = Layers[i].Forward(output);
        }

        // Remove batch dimension if we added it
        if (addedBatch && output.Rank == 2 && output.Shape[0] == 1)
        {
            output = output.Reshape([output.Shape[1]]);
        }

        return output;
    }

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
    /// <summary>
    /// Makes a prediction using the VGG network for the given input.
    /// </summary>
    /// <param name="input">The input tensor to make a prediction for.</param>
    /// <returns>The output tensor: raw logits for generated heads; the supplied head's output otherwise.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This is the main method you'll use after training. Give it an
    /// image and interpret the output according to the task and head, as described in <see cref="Forward"/>.
    /// </para>
    /// </remarks>
    /// <summary>
    /// Routes inference through <see cref="NeuralNetworkBase{T}.PredictCompiled"/> for
    /// compiled-plan replay; <see cref="Forward"/> remains the eager fallback.
    /// </summary>
    protected override Tensor<T> PredictEager(Tensor<T> input) => Forward(input);

    // Hotfix: bypass the compiled-replay path in NeuralNetworkBase.Predict
    // because Forward has shape-conditional control flow (batch-dim
    // promotion, post-pipeline reshape) that the tracer does not capture
    // correctly — routing through PredictCompiled returned an intermediate
    // feature-map shape instead of the final logits, and also cached the
    // first input so Predict(x2) returned Predict(x1)'s output. Tracked at
    // ooples/AiDotNet.Tensors#228; remove this override once that lands.
    //
    // Also force eval mode here (matches PyTorch model.eval() before
    // inference). NeuralNetworkBase defaults IsTrainingMode=true at
    // construction, so a fresh-out-of-ctor VGG runs Predict with the
    // classifier-head DropoutLayers actively dropping random units —
    // Clone()'s deserialized copy ends up in eval mode (the deserializer
    // calls SetTrainingMode(false)), so original and clone diverge by the
    // dropout mask.
    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        SetTrainingMode(false);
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
    /// <summary>
    /// Calculates the gradient of the loss with respect to the network's output.
    /// </summary>
    private Vector<T> CalculateOutputGradient(Tensor<T> prediction, Tensor<T> expectedOutput)
    {
        return _lossFunction.ComputeGradient(prediction.ToVector(), expectedOutput.ToVector());
    }

    /// <summary>
    /// Gets the total number of trainable parameters in the network.
    /// </summary>
    /// <returns>The total parameter count.</returns>
    /// <remarks>
    /// <para>
    /// VGG networks are known for having a large number of parameters, primarily in the
    /// fully connected layers. For example:
    /// <list type="bullet">
    /// <item>VGG16: ~138 million parameters</item>
    /// <item>VGG19: ~144 million parameters</item>
    /// </list>
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Parameters are the learnable weights in the network. More
    /// parameters means more capacity to learn complex patterns, but also requires more
    /// memory and training data. VGG networks have many parameters because of their
    /// large fully connected layers.
    /// </para>
    /// </remarks>
    public new long GetParameterCount()
    {
        return base.GetParameterCount();
    }

    /// <summary>
    /// Retrieves metadata about the VGG network model.
    /// </summary>
    /// <returns>A ModelMetaData object containing information about the network.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This returns a summary of the network's structure and configuration,
    /// including the VGG variant, input/output shapes, and layer information.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NetworkType", "VGG" },
                { "Variant", _options.Variant.ToString() },
                { "NumClasses", _options.NumClasses },
                { "UseBatchNormalization", _options.UseBatchNormalization },
                { "InputShape", Architecture.GetInputShape() },
                { "OutputShape", Layers.Count > 0 ? Layers[Layers.Count - 1].GetOutputShape() : Array.Empty<int>() },
                { "LayerCount", Layers.Count },
                { "LayerTypes", Layers.Select(l => l.GetType().Name).ToArray() },
                { "NumConvLayers", _options.NumConvLayers },
                { "NumWeightLayers", _options.NumWeightLayers },
                { "DropoutRate", _options.DropoutRate }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    /// <summary>
    /// Serializes VGG network-specific data to a binary writer.
    /// </summary>


    /// <summary>
    /// Deserializes VGG network-specific data from a binary reader.
    /// </summary>

}
