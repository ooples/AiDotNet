using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.ComputerVision.Segmentation.Common;
using AiDotNet.ComputerVision.Segmentation.Medical;
using AiDotNet.Enums;
using AiDotNet.Exceptions;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Represents a 3D U-Net neural network for volumetric semantic segmentation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// A 3D U-Net extends the classic U-Net architecture to three dimensions for processing volumetric data.
/// It uses an encoder-decoder structure with skip connections to produce dense, per-voxel predictions
/// while preserving both local details and global context.
/// </para>
/// <para>
/// <b>For Beginners:</b> A 3D U-Net is like an intelligent 3D scanner that can identify and label
/// every single voxel (3D pixel) in a 3D volume.
///
/// Think of it like this:
/// - The encoder (left side of "U") looks at the big picture by progressively zooming out
/// - The decoder (right side of "U") zooms back in to produce detailed predictions
/// - Skip connections (horizontal lines in "U") preserve fine details from encoder to decoder
///
/// This is useful for:
/// - Medical imaging: Finding organs or tumors in CT/MRI scans
/// - 3D scene understanding: Segmenting objects in point clouds
/// - Part segmentation: Identifying different parts of 3D shapes
///
/// The "U" shape comes from the symmetric encoder-decoder design with skip connections.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Which of 3 structures does each voxel of a 32x32x32 scan belong to?
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(
///     InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification,
///     inputDepth: 32, inputHeight: 32, inputWidth: 32, outputSize: 3);
/// var options = new UNet3DOptions { ClassWeights = new[] { 1.0, 1.0, 0.2 }, IgnoredLabel = 3 };
/// var scans = new Tensor&lt;float&gt;(new[] { 8, 1, 32, 32, 32 });
/// var labels = new Tensor&lt;float&gt;(new[] { 8, 32, 32, 32 });    // 0, 1, 2, or 3 where nobody labeled the voxel
/// var result = await new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new UNet3D&lt;float&gt;(architecture, options: options))
///     .ConfigureDataLoader(DataLoaders.FromTensors(scans, labels))
///     .BuildAsync();
/// var probabilities = result.Predict(scans);                  // [8, 3, 32, 32, 32]
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.ThreeD)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("3D U-Net: Learning Dense Volumetric Segmentation from Sparse Annotation", "https://arxiv.org/abs/1606.06650", Year = 2016, Authors = "Ozgun Cicek, Ahmed Abdulkadir, Soeren S. Lienkamp, Thomas Brox, Olaf Ronneberger")]
[PaperOptimizer(OptimizerKind.SgdMomentum, LearningRate = 1e-3, Momentum = 0.99,
                Source = "Cicek et al. 2016, Section 3.2: Caffe's stochastic gradient descent. The momentum is that of the U-Net it extends (Ronneberger et al. 2015, Section 3); neither paper states the learning rate, so 1e-3 is this library's.")]
public partial class UNet3D<T> : VolumetricModelLayoutBase<T>
{
    private const double DefaultLearningRate = 1e-3;

    private readonly UNet3DOptions _options;

    /// <summary>
    /// The loss function used to compute the error between predictions and targets.
    /// </summary>
    private readonly ILossFunction<T> _lossFunction;

    /// <summary>
    /// The optimizer used to update network parameters during training.
    /// </summary>
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;

    /// <summary>
    /// Gets the voxel grid resolution used by this network.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The voxel resolution determines the spatial dimensions of the input and output 3D grids.
    /// A resolution of 32 means the network processes 32×32×32 voxel grids.
    /// Volumes of another size work as well, as long as every side can be halved at each step.
    /// </para>
    /// </remarks>
    public int VoxelResolution { get; private set; }

    /// <summary>
    /// Gets the number of encoder blocks in the network.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Each encoder block consists of two 3x3x3 convolutions, followed by a maximum pooling
    /// except in the last block. More blocks allow deeper feature extraction
    /// but require higher input resolution and more computation.
    /// </para>
    /// </remarks>
    public int NumEncoderBlocks { get; private set; }

    /// <summary>
    /// Gets the base number of filters in the first encoder block.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The second convolution of a block has twice as many, and so does every next block. With 32
    /// and 4 blocks, the filter counts are 32-64, 64-128, 128-256 and 256-512.
    /// </para>
    /// </remarks>
    public int BaseFilters { get; private set; }

    /// <summary>
    /// Gets the number of output classes (segmentation categories).
    /// </summary>
    /// <remarks>
    /// <para>
    /// For binary segmentation (foreground/background), this is 1.
    /// For multi-class segmentation, this equals the number of categories.
    /// </para>
    /// </remarks>
    public int NumClasses { get; private set; }

    /// <summary>
    /// Initializes a new instance with default architecture settings.
    /// </summary>
    public UNet3D()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.ThreeDimensional,
            taskType: Enums.NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: 32, inputWidth: 32, inputDepth: 32,
            outputSize: 3))
    {
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="UNet3D{T}"/> class.
    /// </summary>
    /// <param name="architecture">The architecture defining the structure of the neural network.</param>
    /// <param name="optimizer">The optimizer; null for stochastic gradient descent with momentum 0.99 at the options' learning rate.</param>
    /// <param name="lossFunction">The loss; null for the weighted softmax cross-entropy of a network with several classes, the
    /// binary cross-entropy for yes/no labels, and the squared error for regression.</param>
    /// <param name="options">The sizes of the network and the settings of its loss; null for the defaults.</param>
    public UNet3D(
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        UNet3DOptions? options = null)
        : this(options ?? new UNet3DOptions(), architecture, optimizer, lossFunction)
    {
    }

    /// <summary>
    /// Initializes the model from an already-resolved options instance.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The base initializer needs MaxGradNorm and runs before the body, so the options must be
    /// resolved first. Options come first in the parameter list because a nullable and a
    /// non-nullable reference type are the same type to the compiler.
    /// </para>
    /// </remarks>
    private UNet3D(
        UNet3DOptions options,
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer,
        ILossFunction<T>? lossFunction)
        : base(architecture ?? throw new ArgumentNullException(nameof(architecture)), lossFunction = ResolveLoss(architecture, options, lossFunction), options.MaxGradNorm)
    {
        options.Validate();
        _options = new UNet3DOptions(options);
        Options = _options;

        VoxelResolution = options.VoxelResolution;
        NumEncoderBlocks = options.NumEncoderBlocks;
        BaseFilters = options.BaseFilters;
        NumClasses = architecture.OutputSize;
        _lossFunction = lossFunction;
        _optimizer = optimizer ?? PublishedRecipe();

        InitializeLayers();
    }

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> PublishedRecipe()
    {
        var optimizer = Optimizers.PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this,
            learningRateOverride: _options.LearningRate == DefaultLearningRate ? null : _options.LearningRate)
            ?? throw new InvalidOperationException("The network declares its training recipe.");
        // MaxGradNorm of the options decides about clipping.
        if (optimizer.GetOptions() is GradientBasedOptimizerOptions<T, Tensor<T>, Tensor<T>> settings)
            settings.EnableGradientClipping = false;
        return optimizer;
    }

    // What the network's outputs are: one class per voxel, independent labels, or plain numbers.
    private static bool UsesSoftmax(NeuralNetworkArchitecture<T> architecture) =>
        architecture.OutputSize > 1 && architecture.TaskType is NeuralNetworkTaskType.MultiClassClassification or NeuralNetworkTaskType.ImageSegmentation;

    private static bool UsesSigmoid(NeuralNetworkArchitecture<T> architecture) =>
        architecture.TaskType is NeuralNetworkTaskType.BinaryClassification or NeuralNetworkTaskType.MultiLabelClassification
        || (architecture.OutputSize == 1 && architecture.TaskType is NeuralNetworkTaskType.MultiClassClassification or NeuralNetworkTaskType.ImageSegmentation);

    private static ILossFunction<T> ResolveLoss(NeuralNetworkArchitecture<T> architecture, UNet3DOptions options, ILossFunction<T>? loss)
    {
        if (architecture.Layers is { Count: > 0 })
            return options.ClassWeights is null && options.IgnoredLabel is null
                ? loss ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType)
                : throw new ArgumentException("ClassWeights and IgnoredLabel belong to the loss of the generated network, not to custom layers.", nameof(options));
        bool softmax = UsesSoftmax(architecture);
        if (!softmax && (options.ClassWeights is not null || options.IgnoredLabel is not null))
            throw new ArgumentException("ClassWeights and IgnoredLabel need a network with several exclusive classes.", nameof(options));
        if (loss is null)
            return softmax ? new VoxelCrossEntropyLoss<T>(architecture.OutputSize, options.ClassWeights, options.IgnoredLabel)
                : UsesSigmoid(architecture) ? new BinaryCrossEntropyWithLogitsLoss<T>()
                : NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType);
        if (!softmax || loss is VoxelCrossEntropyLoss<T>) return loss;
        if (options.ClassWeights is not null)
            throw new ArgumentException("ClassWeights belong to the default loss. Give your own loss its weights, or leave lossFunction out.", nameof(options));
        // These read the classes from the last axis, which is the width of a volume.
        if (loss is CategoricalCrossEntropyLoss<T> or CrossEntropyWithLogitsLoss<T> or CrossEntropyLoss<T>)
            loss = new ClassAxisLastLoss<T>((LossFunctionBase<T>)loss);
        return IgnoreIndexMaskedLoss<T>.Apply(loss, options.IgnoredLabel, 3) ?? loss;
    }

    private bool TrainsOnProbabilities()
    {
        var loss = LossFunction;
        if (loss is IgnoreIndexMaskedLoss<T> masked) loss = masked.Inner;
        if (loss is ClassAxisLastLoss<T> rows) loss = rows.Inner;
        return ClassificationHeadContract.RequiresProbabilities(loss);
    }

    /// <summary>
    /// Initializes the layers of the 3D U-Net.
    /// </summary>
    /// <remarks>
    /// <para>
    /// If the architecture provides custom layers, those are used. Otherwise,
    /// default layers are created using <see cref="LayerHelper{T}.CreateDefaultUNet3DLayers"/>.
    /// </para>
    /// </remarks>
    protected override void InitializeLayers()
    {
        if (UsesCallerLayers)
        {
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayers(Layers);
        }
        else
        {
            Layers.AddRange(LayerHelper<T>.CreateDefaultUNet3DLayers(Architecture, _options));
        }
    }

    /// <summary>
    /// Labels every voxel of a volume.
    /// </summary>
    /// <param name="input">One volume <c>[channels, depth, height, width]</c> or a batch <c>[batch, channels, depth, height, width]</c>.</param>
    /// <returns>
    /// <c>[classes, depth, height, width]</c>, with the batch axis if the input has one: the probability of each class for a
    /// network with several classes (they add up to 1 at each voxel) or with yes/no labels, and the plain outputs for
    /// regression. Without padding (<see cref="UNet3DOptions.UsePadding"/>) the output covers the center of the volume.
    /// </returns>
    public Tensor<T> Forward(Tensor<T> input) => UsesCallerLayers ? RunCallerLayers(input) : Run(input, probabilities: true);

    /// <inheritdoc/>
    /// <remarks>Returns the scores before the softmax or sigmoid, unless the loss takes probabilities.</remarks>
    public override Tensor<T> ForwardForTraining(Tensor<T> input) =>
        UsesCallerLayers ? RunCallerLayers(input) : Run(input, TrainsOnProbabilities());

    // Custom layers have no way down and up to join, so they run in order.
    private Tensor<T> RunCallerLayers(Tensor<T> input)
    {
        foreach (var layer in Layers) input = layer.Forward(input);
        return input;
    }

    private Tensor<T> Run(Tensor<T> input, bool probabilities)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        bool single = input.Rank == 4;
        if ((!single && input.Rank != 5) || input.Shape[input.Rank - 4] != _options.InputChannels)
            throw new TensorShapeMismatchException(
                $"The network takes volumes [{_options.InputChannels}, depth, height, width] or a batch of them, not [{string.Join(", ", input.Shape.ToArray())}].");
        for (int axis = input.Rank - 3; axis < input.Rank; axis++)
            if (_options.OutputSide(input.Shape[axis]) is null)
                throw new TensorShapeMismatchException(_options.UnfittingSide(input.Shape[axis]));

        // Files of release 0.236.1 hold that release's network: narrower, with one more convolution at the lowest
        // resolution, biases in the up-convolutions, and the averages of the training for normalization.
        bool old = Layers.Count == GeneratedLayerCount(NumEncoderBlocks) + 3;
        if (!old && Layers.Count != GeneratedLayerCount(NumEncoderBlocks))
            throw new InvalidOperationException(
                $"The network has {Layers.Count} layers, not the {GeneratedLayerCount(NumEncoderBlocks)} of a 3D U-Net with {NumEncoderBlocks} resolution steps.");
        bool ownStatistics = !IsTrainingMode && !old && _options.NormalizeWithCurrentStatistics;

        var x = single ? Engine.Reshape(input, new[] { 1 }.Concat(input.Shape.ToArray()).ToArray()) : input;
        int next = 0;
        void Convolve()
        {
            x = Layers[next++].Forward(x);
            var norm = (BatchNormalizationLayer<T>)Layers[next++];
            x = ownStatistics ? NormalizeEachVolume(norm, x) : norm.Forward(x);
            x = Layers[next++].Forward(x);
        }

        var skips = new Tensor<T>[NumEncoderBlocks];
        for (int step = 0; step < NumEncoderBlocks; step++)
        {
            Convolve();
            Convolve();
            skips[step] = x;
            if (step < NumEncoderBlocks - 1) x = Layers[next++].Forward(x);
        }
        if (old) Convolve();
        for (int step = NumEncoderBlocks - 2; step >= 0; step--)
        {
            x = Layers[next++].Forward(x);
            x = Engine.TensorConcatenate(new[] { x, Center(skips[step], x.Shape.ToArray()) }, axis: 1);
            Convolve();
            Convolve();
        }

        x = Scores((Conv3DLayer<T>)Layers[next], x);
        if (probabilities)
            x = UsesSoftmax(Architecture) ? Engine.Softmax(x, 1) : UsesSigmoid(Architecture) ? Engine.Sigmoid(x) : x;
        return single ? Engine.Reshape(x, x.Shape.ToArray().Skip(1).ToArray()) : x;
    }

    /// <inheritdoc/>
    private protected override void OnDeserialized()
    {
        base.OnDeserialized();
        if (!UsesCallerLayers && Layers.Count > 0) RefuseSoftmaxOverTheWidth(Layers[Layers.Count - 1]);
    }

    private static void RefuseSoftmaxOverTheWidth(ILayer<T> last)
    {
        if (ClassificationHeadContract.AppliesSoftmax(last))
            throw new NotSupportedException(
                "This 3D U-Net with several classes was saved by release 0.236.1 or older. That release divided the class scores by "
                + "their sum over the width of the volume instead of over the classes, in training too, so its outputs were not "
                + "probabilities of the classes and the weights were fitted to them. Train the network again with this version.");
    }

    // The last layer of a file of release 0.236.1 with yes/no labels has a sigmoid of its own; this network needs its scores.
    private Tensor<T> Scores(Conv3DLayer<T> layer, Tensor<T> x)
    {
        RefuseSoftmaxOverTheWidth(layer);
        if (layer.VectorActivation is null && layer.ScalarActivation is null or IdentityActivation<T>) return layer.Forward(x);
        var biases = layer.GetBiases();
        return Engine.TensorBroadcastAdd(
            Engine.Conv3D(x, layer.GetFilters(), new[] { 1, 1, 1 }, new[] { 0, 0, 0 }, new[] { 1, 1, 1 }),
            Engine.Reshape(biases, new[] { 1, biases.Length, 1, 1, 1 }));
    }

    // Batch normalization with the mean and variance of each volume alone, as in a batch of one.
    private Tensor<T> NormalizeEachVolume(BatchNormalizationLayer<T> norm, Tensor<T> x)
    {
        int channels = x.Shape[1];
        var flat = Engine.Reshape(x, new[] { x.Shape[0], channels, x.Shape[2] * x.Shape[3] * x.Shape[4], 1 });
        return Engine.Reshape(
            Engine.GroupNorm(flat, channels, norm.GetGamma(), norm.GetBeta(), NumOps.ToDouble(norm.GetEpsilon()), out _, out _),
            x.Shape.ToArray());
    }

    // The part of a [batch, channels, depth, height, width] tensor around its center that has the size of shape.
    private Tensor<T> Center(Tensor<T> x, int[] shape)
    {
        var from = x.Shape.ToArray();
        if (from[2] == shape[2] && from[3] == shape[3] && from[4] == shape[4]) return x;
        return Engine.TensorSlice(x,
            new[] { 0, 0, (from[2] - shape[2]) / 2, (from[3] - shape[3]) / 2, (from[4] - shape[4]) / 2 },
            new[] { from[0], from[1], shape[2], shape[3], shape[4] });
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Adds the batch axis to a single volume and its target, the channel axis to the labels of a network with one output,
    /// and takes the center of a target with the size of the input when the convolutions don't pad.
    /// </remarks>
    protected override (Tensor<T> Input, Tensor<T>? Target) PrepareTrainingPair(Tensor<T> input, Tensor<T>? target, long draw)
    {
        if (UsesCallerLayers) return base.PrepareTrainingPair(input, target, draw);
        if (input.Rank == 4)
        {
            input = Engine.Reshape(input, new[] { 1 }.Concat(input.Shape.ToArray()).ToArray());
            if (target is { Rank: < 5 }) target = Engine.Reshape(target, new[] { 1 }.Concat(target.Shape.ToArray()).ToArray());
        }
        if (target is null || input.Rank != 5) return (input, target);
        if (target.Rank == 4)   // [batch, depth, height, width]
            target = Engine.Reshape(target, new[] { target.Shape[0], 1, target.Shape[1], target.Shape[2], target.Shape[3] });
        if (_options.UsePadding || target.Rank != 5) return (input, target);
        var size = target.Shape.ToArray();
        for (int axis = 2; axis < 5; axis++)
        {
            if (size[axis] != input.Shape[axis]) return (input, target);   // already the size of the output
            size[axis] = _options.OutputSide(size[axis]) ?? throw new TensorShapeMismatchException(_options.UnfittingSide(size[axis]));
        }
        return (input, Center(target, size));
    }

    private bool UsesCallerLayers => Architecture.Layers != null && Architecture.Layers.Count > 0;

    private static int GeneratedLayerCount(int steps) => (6 * steps) + (steps - 1) + (7 * (steps - 1)) + 1;

    /// <summary>Latches the one-time lazy shape resolution.</summary>
    private bool _lazyShapesResolved;

    /// <summary>
    /// Resolves the lazy convolutions through the real skip topology.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Conv3DLayer is built with placeholder shapes and pins its kernel's input channel count to
    /// whatever first reaches it. The base class resolves that by walking <see cref="Layers"/>
    /// sequentially, which cannot model the concatenations: it would size the first decoder
    /// convolution against its non-concatenated predecessor (256) rather than the concatenated
    /// 256 + 128 = 384, and then fail the first real forward.
    /// </para>
    /// <para>
    /// One inference-mode forward through the actual topology materialises every layer with its
    /// true channel count, and leaves ParameterCount non-zero before the first user forward, which
    /// is the contract the base method upholds.
    /// </para>
    /// </remarks>
    protected override void ResolveLazyLayerShapes()
    {
        if (_lazyShapesResolved) return;
        if (Layers is null || Layers.Count == 0) return;

        using (InferenceMode.Enter())
        {
            Forward(new Tensor<T>([_options.InputChannels, VoxelResolution, VoxelResolution, VoxelResolution]));
        }

        _lazyShapesResolved = true;
    }

    /// <inheritdoc/>
    protected override Tensor<T> PredictEager(Tensor<T> input) => Forward(input);

    /// <summary>
    /// Gets metadata about this model for serialization and inspection.
    /// </summary>
    /// <returns>A <see cref="ModelMetadata{T}"/> object containing model information.</returns>
    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "VoxelResolution", VoxelResolution },
                { "NumEncoderBlocks", NumEncoderBlocks },
                { "BaseFilters", BaseFilters },
                { "NumClasses", NumClasses },
                { "InputShape", Architecture.GetInputShape() },
                { "OutputShape", Layers.Count > 0 ? Layers[Layers.Count - 1].GetOutputShape() : Array.Empty<int>() },
                { "LayerCount", Layers.Count },
                { "LayerTypes", Layers.Select(l => l.GetType().Name).ToArray() }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    // Weights by PyTorch's conventions: encoder.{step}.{0|1}.conv/norm, up.{i}, decoder.{i}.{0|1}.conv/norm, head.
    internal void LoadTorchWeights(ModelLoading.TorchTensorSource source)
    {
        if (UsesCallerLayers) throw new InvalidOperationException("The weights of a 3D U-Net don't fit custom layers.");
        ResolveLazyLayerShapes();
        int next = 0;
        void Read(string name)
        {
            UNetLayerFactory<T>.LoadConvolution(source, (LayerBase<T>)Layers[next++], name + ".conv");
            var norm = (BatchNormalizationLayer<T>)Layers[next++];
            TextToSpeech.CodecBased.TorchParameters.BatchNorm(norm, source, name + ".norm.", norm.GetGamma().Length);
            next++;
        }
        for (int step = 0; step < NumEncoderBlocks; step++)
        {
            Read($"encoder.{step}.0");
            Read($"encoder.{step}.1");
            if (step < NumEncoderBlocks - 1) next++;
        }
        for (int i = 0; i < NumEncoderBlocks - 1; i++)
        {
            UNetLayerFactory<T>.LoadConvolution(source, (LayerBase<T>)Layers[next++], $"up.{i}");
            Read($"decoder.{i}.0");
            Read($"decoder.{i}.1");
        }
        UNetLayerFactory<T>.LoadConvolution(source, (LayerBase<T>)Layers[next], "head");
    }
}
