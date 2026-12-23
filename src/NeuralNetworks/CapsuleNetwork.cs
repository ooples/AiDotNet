using AiDotNet.LossFunctions;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Represents a Capsule Network, a type of neural network that preserves spatial relationships between features.
/// </summary>
/// <remarks>
/// <para>
/// A Capsule Network is a neural network architecture designed to address limitations of traditional convolutional
/// neural networks. Instead of using scalar-output feature detectors (neurons), Capsule Networks use vector-output
/// capsules. Each capsule's output vector represents the presence of an entity and its instantiation parameters
/// (like position, orientation, and scale). This architecture helps to preserve hierarchical relationships
/// between features, making it particularly effective for tasks requiring understanding of spatial relationships.
/// </para>
/// <para><b>For Beginners:</b> A Capsule Network is like a more advanced version of traditional neural networks.
/// 
/// Think of it this way:
/// - Traditional networks detect features like edges or textures, but lose information about how these features relate to each other
/// - Capsule Networks not only detect features, but also understand their relationships, orientations, and positions
/// - This is like the difference between recognizing individual puzzle pieces versus understanding how they fit together
/// 
/// For example, a traditional network might recognize an eye, a nose, and a mouth separately, but a Capsule Network
/// can better understand that these features need to be in a specific arrangement to make a face. This makes
/// Capsule Networks particularly good at recognizing objects from different angles or when parts are arranged differently.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.MultiClassClassification,
///     inputHeight: 28, inputWidth: 28, inputDepth: 1, outputSize: 10);
/// // Images with pixels in [0, 1] and one-hot labels.
/// var result = await new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new CapsuleNetwork&lt;float&gt;(architecture))
///     .ConfigureDataLoader(DataLoaders.FromTensors(images, oneHotLabels))
///     .BuildAsync();
/// var classScores = result.Predict(images);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Dynamic Routing Between Capsules", "https://arxiv.org/abs/1710.09829", Year = 2017, Authors = "Sara Sabour, Nicholas Frosst, Geoffrey E. Hinton")]
[PaperOptimizer(OptimizerKind.Adam,
                Source = "Sabour et al. 2017, Sec. 4: Adam with its TensorFlow defaults and an exponentially "
                        + "decaying learning rate. The paper states no values; the defaults here are those of "
                        + "the authors' code (0.001, times 0.96 every 2000 steps).")]
public partial class CapsuleNetwork<T> : ImageClassifierModelLayoutBase<T>, IDiagnosticsProvider
{
    private readonly CapsuleNetworkOptions _options;
    private readonly bool _usesDefaultOptimizer;

    // Says how this instance was built, so a file must not restore it: it would replace a loss the caller gave.
    [Scratch]
    private bool _usesDefaultLoss;

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;

    /// <summary>The last training batch, for <see cref="GetDiagnostics"/>.</summary>
    [Scratch]
    private Tensor<T>? _lastInput;

    /// <summary>The targets of <see cref="_lastInput"/>.</summary>
    [Scratch]
    private Tensor<T>? _lastTarget;

    // Set while a file of a release that kept these settings on the model is being read.
    private bool? _savedUseAuxiliaryLoss;

    /// <summary>
    /// Creates a capsule network with the paper's settings for 28x28 grey images and 10 classes.
    /// </summary>
    public CapsuleNetwork()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.ThreeDimensional,
            taskType: Enums.NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: 28, inputWidth: 28, inputDepth: 1,
            outputSize: 10))
    {
    }

    /// <summary>
    /// Creates a capsule network.
    /// </summary>
    /// <param name="architecture">The input image size and the number of classes. Layers given here replace the default
    /// ones; they must end in class capsules, optionally followed by a <see cref="ReconstructionLayer{T}"/>.</param>
    /// <param name="lossFunction">The classification loss on the class scores. Null uses the paper's margin loss.</param>
    /// <param name="options">The model's settings; null uses the paper's.</param>
    /// <param name="optimizer">The optimizer; null uses Adam with the authors' decaying learning rate.</param>
    public CapsuleNetwork(
        NeuralNetworkArchitecture<T> architecture,
        ILossFunction<T>? lossFunction = null,
        CapsuleNetworkOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture, lossFunction ?? CreateMarginLoss(options ??= new CapsuleNetworkOptions()),
            (options ??= new CapsuleNetworkOptions()).MaxGradNorm)
    {
        _options = options ?? new CapsuleNetworkOptions();
        _options.Validate();
        Options = _options;

        InitializeLayers();

        _usesDefaultLoss = lossFunction is null;
        _usesDefaultOptimizer = optimizer is null;
        _optimizer = optimizer;
    }

    /// <inheritdoc />
    protected internal override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? TrainingOptimizer =>
        _optimizer ??= PaperOptimizerFactory.VerifyHandBuilt(this,
            new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
                new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
                {
                    InitialLearningRate = _options.LearningRate,
                    EnableGradientClipping = false,
                    LearningRateScheduler = new ExponentialLRScheduler(
                        _options.LearningRate,
                        Math.Pow(_options.LearningRateDecayRate, 1.0 / _options.LearningRateDecaySteps),
                        Math.Min(1e-6, _options.LearningRate)),
                    SchedulerStepMode = SchedulerStepMode.StepPerBatch,
                }));

    private protected override bool AccumulatesDeclaredObjective => true;

    /// <inheritdoc />
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        // Releases up to 0.237.1 kept these two on the model; they are read from such files, never written.
        state.DeclareBoolean("CapsuleNetwork.UseAuxiliaryLoss", () => _options.UseReconstruction, value =>
        {
            _savedUseAuxiliaryLoss = value;
            _options.UseReconstruction = value;
        });
        state.ReadOnlyFromLegacyPayloads("CapsuleNetwork.UseAuxiliaryLoss");
        state.DeclareScalar("CapsuleNetwork.AuxiliaryLossWeight", () => NumOps.FromDouble(_options.ReconstructionWeight),
            value => _options.ReconstructionWeight = NumOps.ToDouble(value));
        state.ReadOnlyFromLegacyPayloads("CapsuleNetwork.AuxiliaryLossWeight");
    }

    /// <inheritdoc />
    protected override void OnMutableConstructorConfigurationRestored()
    {
        base.OnMutableConstructorConfigurationRestored();
        if (_savedUseAuxiliaryLoss.HasValue)
        {
            // Those releases saved a LearningRate of 0.01 that nothing read; they trained at Adam's 0.001.
            _options.LearningRate = new CapsuleNetworkOptions().LearningRate;
            _savedUseAuxiliaryLoss = null;
        }

        _options.Validate();
        // Rebuild only defaults derived from the saved options. Preserve caller-supplied losses and optimizers.
        if (_usesDefaultLoss) LossFunction = CreateMarginLoss(_options);
        if (_usesDefaultOptimizer) _optimizer = null;
    }

    /// <inheritdoc />
    private protected override void OnLossFunctionConfigured(ILossFunction<T> lossFunction)
    {
        base.OnLossFunctionConfigured(lossFunction);
        _usesDefaultLoss = false;
    }

    /// <inheritdoc />
    protected override void OnTrainingStepStarting(Tensor<T> input, Tensor<T> target)
    {
        base.OnTrainingStepStarting(input, target);
        _lastInput = input;
        _lastTarget = target;
    }

    /// <summary>
    /// The parts of the training loss on the last training batch, with the current weights.
    /// </summary>
    /// <returns><c>MarginLoss</c>; <c>ReconstructionLoss</c>, the squared error summed over an image's pixels and
    /// averaged over the batch; <c>ReconstructionWeight</c>; <c>UseReconstruction</c>; and <c>TotalLoss</c>, which is
    /// the margin loss plus the weighted reconstruction loss. The losses are missing before the first training step.</returns>
    public Dictionary<string, string> GetDiagnostics()
    {
        var culture = System.Globalization.CultureInfo.InvariantCulture;
        var diagnostics = new Dictionary<string, string>
        {
            { "ReconstructionWeight", _options.ReconstructionWeight.ToString("R", culture) },
            { "UseReconstruction", TrainsDecoder.ToString() },
        };
        if (_lastInput is null || _lastTarget is null) return diagnostics;

        bool wasTraining = IsTrainingMode;
        SetTrainingMode(false);
        try
        {
            using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            var images = ToImageBatch(_lastInput, out _);
            var labels = ToOneHot(_lastTarget, images.Shape[0]);
            var capsules = ClassCapsules(images);
            double margin = NumOps.ToDouble(Engine.TensorSum(ClassificationLoss(capsules, labels)));
            double total = margin;
            diagnostics["MarginLoss"] = margin.ToString("R", culture);
            if (TrainsDecoder)
            {
                double error = NumOps.ToDouble(Engine.TensorSum(ReconstructionError(capsules, labels, images)));
                total += _options.ReconstructionWeight * error;
                diagnostics["ReconstructionLoss"] = error.ToString("R", culture);
            }

            diagnostics["TotalLoss"] = total.ToString("R", culture);
            return diagnostics;
        }
        finally
        {
            SetTrainingMode(wasTraining);
        }
    }

    private static ILossFunction<T> CreateMarginLoss(CapsuleNetworkOptions options)
    {
        options.Validate();
        return new MarginLoss<T>(options.PositiveMargin, options.NegativeMargin, options.AbsentClassWeight);
    }

    /// <inheritdoc />
    protected override void InitializeLayers()
    {
        if (Architecture.Layers != null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayers(Layers);
        }
        else
        {
            Layers.AddRange(LayerHelper<T>.CreateDefaultCapsuleNetworkLayers(Architecture, _options));
        }
    }

    /// <inheritdoc />
    /// <remarks>Returns the length of each class capsule: a score between 0 and 1 per class.</remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
        => Accelerate(input, () =>
        {
            var images = ToImageBatch(input, out bool batched);
            return Unbatch(ClassScores(ClassCapsules(images)), batched);
        });

    /// <inheritdoc />
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        var images = ToImageBatch(input, out bool batched);
        return Unbatch(ClassScores(TrainingCapsules(images)), batched);
    }

    /// <inheritdoc />
    /// <remarks>
    /// The paper's Eq. 4 summed over the classes and averaged over the batch, plus the weighted reconstruction error of
    /// the decoder, which reads only the capsule of the true class.
    /// </remarks>
    protected override IReadOnlyList<Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> target)
    {
        var images = ToImageBatch(input, out _);
        var labels = ToOneHot(target, images.Shape[0]);
        return new[]
        {
            new Training.TrainingObjective<T>(new[] { images, labels }, data => Objective(data[0], data[1])),
        };
    }

    /// <summary>
    /// Draws the images the decoder makes from the capsule of one class each.
    /// </summary>
    /// <param name="input">The images, [channels, height, width] or [batch, channels, height, width].</param>
    /// <param name="labels">The class to draw for each image, as class indices or one-hot rows. Null uses the class with
    /// the longest capsule.</param>
    /// <returns>Images of the input's shape.</returns>
    /// <exception cref="InvalidOperationException">The network was built without a decoder.</exception>
    public Tensor<T> Reconstruct(Tensor<T> input, Tensor<T>? labels = null)
    {
        if (Decoder is null)
            throw new InvalidOperationException(
                $"This capsule network has no decoder. Set {nameof(CapsuleNetworkOptions)}.{nameof(CapsuleNetworkOptions.UseReconstruction)} to true.");

        bool wasTraining = IsTrainingMode;
        SetTrainingMode(false);
        try
        {
            using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            var images = ToImageBatch(input, out _);
            int batch = images.Shape[0];
            var capsules = ClassCapsules(images);
            var selected = labels is null
                ? Engine.TensorOneHot<T>(Engine.TensorArgMax(ClassScores(capsules), 1), Architecture.OutputSize)
                : ToOneHot(labels, batch);
            return Engine.Reshape(Decode(capsules, selected), input._shape);
        }
        finally
        {
            SetTrainingMode(wasTraining);
        }
    }

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "InputShape", Architecture.GetInputShape() },
                { "OutputShape", Architecture.GetOutputShape() },
                { "LayerCount", Layers.Count },
                { "LayerTypes", Layers.Select(l => l.GetType().Name).ToArray() },
                { "ParameterCount", GetParameterCount() },
                { "RoutingIterations", _options.RoutingIterations },
                { "UseReconstruction", TrainsDecoder }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    private ReconstructionLayer<T>? Decoder
        => Layers.Count > 1 ? Layers[Layers.Count - 1] as ReconstructionLayer<T> : null;

    private int CapsuleLayerCount => Decoder is null ? Layers.Count : Layers.Count - 1;

    private Tensor<T> TrainingCapsules(Tensor<T> images)
        => ToClassCapsules(ForwardForTrainingPrefix(images, CapsuleLayerCount), images.Shape[0]);

    // The class capsules outside the training forward.
    private Tensor<T> ClassCapsules(Tensor<T> images)
    {
        Tensor<T> current = images;
        for (int i = 0; i < CapsuleLayerCount; i++) current = Layers[i].Forward(current);
        return ToClassCapsules(current, images.Shape[0]);
    }

    private bool TrainsDecoder => Decoder is not null && _options.UseReconstruction && _options.ReconstructionWeight > 0.0;

    private Tensor<T> Objective(Tensor<T> images, Tensor<T> labels)
    {
        var capsules = TrainingCapsules(images);
        var loss = ClassificationLoss(capsules, labels);
        if (!TrainsDecoder) return loss;

        var weighted = Engine.TensorMultiplyScalar(
            ReconstructionError(capsules, labels, images), NumOps.FromDouble(_options.ReconstructionWeight));
        return Engine.TensorAdd(loss, Engine.Reshape(weighted, loss._shape));
    }

    private Tensor<T> ClassificationLoss(Tensor<T> capsules, Tensor<T> labels)
    {
        var loss = LossFunction.ComputeTapeLoss(ClassScores(capsules), labels);
        // MarginLoss averages over the classes as well; the paper adds them up.
        return LossFunction is MarginLoss<T>
            ? Engine.TensorMultiplyScalar(loss, NumOps.FromDouble(Architecture.OutputSize))
            : loss;
    }

    // The squared error summed over an image's pixels, averaged over the batch.
    private Tensor<T> ReconstructionError(Tensor<T> capsules, Tensor<T> labels, Tensor<T> images)
    {
        int batch = images.Shape[0];
        var pixels = Engine.Reshape(images, new[] { batch, images.Length / batch });
        var difference = Engine.TensorSubtract(Decode(capsules, labels), pixels);
        return Engine.TensorMultiplyScalar(
            Engine.ReduceSum(Engine.TensorMultiply(difference, difference), new[] { 0, 1 }, keepDims: false),
            NumOps.FromDouble(1.0 / batch));
    }

    // [batch, classes, dimension] capsules, all but the selected class set to zero, through the decoder.
    private Tensor<T> Decode(Tensor<T> capsules, Tensor<T> selected)
    {
        var decoder = Decoder ?? throw new InvalidOperationException("This capsule network has no decoder.");
        int batch = capsules.Shape[0];
        int classes = capsules.Shape[1];
        int dimension = capsules.Shape[2];
        var mask = Engine.TensorBroadcastTo(Engine.Reshape(selected, new[] { batch, classes, 1 }), new[] { batch, classes, dimension });
        return decoder.Forward(Engine.Reshape(Engine.TensorMultiply(capsules, mask), new[] { batch, classes * dimension }));
    }

    private Tensor<T> ToClassCapsules(Tensor<T> output, int batch)
    {
        int classes = Architecture.OutputSize;
        if (output.Length % (batch * classes) != 0)
            throw new InvalidOperationException(
                $"The capsule layers returned [{string.Join(", ", output._shape)}] for {batch} image(s), which does not split into {classes} class capsules.");
        return Engine.Reshape(output, new[] { batch, classes, output.Length / (batch * classes) });
    }

    private Tensor<T> ClassScores(Tensor<T> capsules)
        => Engine.TensorSqrt(Engine.TensorAddScalar(
            Engine.ReduceSum(Engine.TensorMultiply(capsules, capsules), new[] { 2 }, keepDims: false),
            NumOps.FromDouble(1e-12)));

    private Tensor<T> Unbatch(Tensor<T> scores, bool batched)
        => batched ? scores : Engine.Reshape(scores, new[] { scores.Shape[1] });

    private Tensor<T> ToImageBatch(Tensor<T> input, out bool batched)
    {
        int channels = Math.Max(1, Architecture.InputDepth);
        int height = Architecture.InputHeight;
        int width = Architecture.InputWidth;
        int rank = input.Rank;
        if (rank < 2 || input.Shape[rank - 2] != height || input.Shape[rank - 1] != width)
            throw new ArgumentException(
                $"Expected images of {channels}x{height}x{width}, got [{string.Join(", ", input._shape)}].", nameof(input));

        batched = rank == 4 || (rank == 3 && channels == 1 && input.Shape[0] != 1);
        int batch = batched ? input.Shape[0] : 1;
        if (rank > 4 || input.Length != batch * channels * height * width)
            throw new ArgumentException(
                $"Expected images of {channels}x{height}x{width}, got [{string.Join(", ", input._shape)}].", nameof(input));
        return rank == 4 ? input : Engine.Reshape(input, new[] { batch, channels, height, width });
    }

    private Tensor<T> ToOneHot(Tensor<T> labels, int batch)
    {
        int classes = Architecture.OutputSize;
        if (labels.Length == batch * classes)
        {
            var rows = Engine.Reshape(labels, new[] { batch, classes });
            RequireClassRows(rows);
            return rows;
        }


        if (labels.Length != batch)
            throw new ArgumentException(
                $"Expected {batch} class indices or {batch} rows of {classes} class values, got [{string.Join(", ", labels._shape)}].", nameof(labels));

        double lowest = NumOps.ToDouble(Engine.TensorMinValue(labels));
        double highest = NumOps.ToDouble(Engine.TensorMaxValue(labels));
        if (!(lowest >= 0) || !(highest < classes))
            throw new ArgumentException($"Class indices must lie between 0 and {classes - 1}.", nameof(labels));
        return Engine.TensorOneHot<T>(Engine.Reshape(labels, new[] { batch }).Cast<int>(), classes);
    }

    // Every value must be 0 or 1. A row marks exactly one class, except in multi-label tasks, where the margin loss
    // allows several (Sabour et al. 2017, Sec. 3), and with a single class, which is present or not.
    private void RequireClassRows(Tensor<T> labels)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        // Between 0 and 1, v - v * v is never negative, and it is zero only at 0 and 1.
        double between = NumOps.ToDouble(Engine.TensorSum(Engine.TensorSubtract(labels, Engine.TensorMultiply(labels, labels))));
        if (!(NumOps.ToDouble(Engine.TensorMinValue(labels)) >= 0) || !(NumOps.ToDouble(Engine.TensorMaxValue(labels)) <= 1) || between != 0)
            throw new ArgumentException("Class rows must hold only zeros and ones.", nameof(labels));

        if (labels.Shape[1] == 1 || Architecture.TaskType == Enums.NeuralNetworkTaskType.MultiLabelClassification) return;

        var marked = Engine.ReduceSum(labels, new[] { 1 }, keepDims: false);
        if (NumOps.ToDouble(Engine.TensorMinValue(marked)) != 1 || NumOps.ToDouble(Engine.TensorMaxValue(marked)) != 1)
            throw new ArgumentException("Each class row must mark exactly one class.", nameof(labels));
    }
}
