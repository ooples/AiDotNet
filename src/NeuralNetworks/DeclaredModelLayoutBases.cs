using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;

namespace AiDotNet.NeuralNetworks;

/// <summary>Shared constructor surface for model families whose layouts are declared on a measured base.</summary>
public abstract class DeclaredModelLayoutBase<T> : NeuralNetworkBase<T>
{
    protected DeclaredModelLayoutBase(
        NeuralNetworkArchitecture<T> architecture,
        ILossFunction<T> lossFunction,
        double maxGradNorm = 1.0)
        : base(architecture, lossFunction, maxGradNorm)
    {
    }

    protected DeclaredModelLayoutBase(ILossFunction<T> lossFunction, double maxGradNorm = 1.0)
        : base(lossFunction, maxGradNorm)
    {
    }

    /// <summary>
    /// The input type this model was built for, read back from the architecture that carries it.
    /// </summary>
    /// <remarks>
    /// Exists so the clone plan can source an <c>inputType</c> constructor argument. Seven models in
    /// this family -- the GANs and the image translators -- pass that argument straight into the
    /// architecture they construct and keep no copy of their own, so every one of them was reported
    /// unrebuildable over a value it still holds: one level down, where the lookup cannot see it,
    /// because a member is sourced from a type's own members and its bases, never from a member OF a
    /// member. Deriving it in the shared base keeps the value in one place instead of adding a second
    /// copy to each model, which could then disagree with the architecture it was built from.
    /// </remarks>
    private InputType _inputType => Architecture.InputType;

    /// <summary>
    /// Runs <paramref name="forward"/> on a batch: a single picture <c>[C, H, W]</c> goes in as a batch of one and its
    /// batch axis is dropped from the output, so the layers never read the channels as a batch. Other inputs pass as they are.
    /// </summary>
    private protected Tensor<T> ForwardPictures(Tensor<T> input, Func<Tensor<T>, Tensor<T>> forward)
    {
        if (Architecture.InputType != InputType.ThreeDimensional || input.Rank != 3) return forward(input);
        var output = forward(PromoteToBatchedTensor(input));
        return output.Rank > 1 && output.Shape[0] == 1
            ? Engine.Reshape(output, output.Shape.ToArray().Skip(1).ToArray())
            : output;
    }

    /// <summary>
    /// Builds the sub-network a composite model trains for one of its architectures: a convolutional
    /// network for image-shaped (three-dimensional) input and a feed-forward network otherwise.
    /// </summary>
    /// <remarks>
    /// A convolutional network cannot take flat input: its default layers reject a one-dimensional shape
    /// outright ("CNN requires 2D or 3D input"). GANs that always built one were unconstructible on flat
    /// data unless the caller supplied explicit layers, and a clone then shares those layers with its
    /// source because replaying the constructor hands it the same layer objects. WGAN, CycleGAN and
    /// InfoGAN already chose by input type; this is that rule in one place.
    /// </remarks>
    protected static NeuralNetworkBase<T> CreateSubNetworkForInputType(
        NeuralNetworkArchitecture<T> architecture, InputType inputType)
        => inputType == InputType.ThreeDimensional
            ? new ConvolutionalNeuralNetwork<T>(architecture, lossFunction: NeuralNetworkHelper<T>.GetRawScoreLoss(architecture))
            : new FeedForwardNeuralNetwork<T>(architecture);
}

[TensorLayout(TensorAxis.Batch, TensorAxis.Features,
    Direction = TensorLayoutDirection.Input, BatchOptional = true)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features,
    Direction = TensorLayoutDirection.Output, BatchOptional = true)]
public abstract class VectorModelLayoutBase<T> : DeclaredModelLayoutBase<T>
{
    protected VectorModelLayoutBase(NeuralNetworkArchitecture<T> architecture, ILossFunction<T> lossFunction,
        double maxGradNorm = 1.0) : base(architecture, lossFunction, maxGradNorm) { }
    protected VectorModelLayoutBase(ILossFunction<T> lossFunction, double maxGradNorm = 1.0)
        : base(lossFunction, maxGradNorm) { }
}

/// <summary>
/// Base class for vector models whose declared <see cref="NeuralNetworkBase{T}.Layers"/> collection is
/// the complete, literal inference graph in execution order.
/// </summary>
/// <remarks>
/// <para>
/// This is an execution-topology contract, not a shape guess. Models opt in by choosing this base only
/// after their forward has been verified to apply every declared layer exactly once in list order. The
/// base then supplies framework services that are safe only for a true sequential graph, including the
/// allocation-efficient named-activation fold.
/// </para>
/// <para>
/// The capability is intentionally limited to a model that directly chooses this base. A subclass of
/// such a model falls back to tracing its actual forward because it may override inference and introduce
/// branches, shared stages, input transforms, or generation loops. A still-sequential subclass can opt
/// in explicitly after verifying its own forward contract.
/// </para>
/// </remarks>
public abstract class SequentialVectorModelLayoutBase<T> : VectorModelLayoutBase<T>
{
    protected SequentialVectorModelLayoutBase(
        NeuralNetworkArchitecture<T> architecture,
        ILossFunction<T> lossFunction,
        double maxGradNorm = 1.0)
        : base(architecture, lossFunction, maxGradNorm) { }

    protected SequentialVectorModelLayoutBase(ILossFunction<T> lossFunction, double maxGradNorm = 1.0)
        : base(lossFunction, maxGradNorm) { }

    /// <inheritdoc/>
    protected override bool SupportsSequentialActivationFold
        => GetType().BaseType == typeof(SequentialVectorModelLayoutBase<T>);
}

[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    Direction = TensorLayoutDirection.Input, BatchOptional = true)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features,
    Direction = TensorLayoutDirection.Output, BatchOptional = true)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    Direction = TensorLayoutDirection.Output)]
public abstract class SequenceModelLayoutBase<T> : DeclaredModelLayoutBase<T>
{
    protected SequenceModelLayoutBase(NeuralNetworkArchitecture<T> architecture, ILossFunction<T> lossFunction,
        double maxGradNorm = 1.0) : base(architecture, lossFunction, maxGradNorm) { }
    protected SequenceModelLayoutBase(ILossFunction<T> lossFunction, double maxGradNorm = 1.0)
        : base(lossFunction, maxGradNorm) { }
}

[TensorLayout(TensorAxis.Batch, TensorAxis.Time,
    Direction = TensorLayoutDirection.Input, BatchOptional = true)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Classes,
    Direction = TensorLayoutDirection.Output, BatchOptional = true)]
public abstract class TokenLanguageModelLayoutBase<T> : DeclaredModelLayoutBase<T>
{
    protected TokenLanguageModelLayoutBase(NeuralNetworkArchitecture<T> architecture, ILossFunction<T> lossFunction,
        double maxGradNorm = 1.0) : base(architecture, lossFunction, maxGradNorm) { }
    protected TokenLanguageModelLayoutBase(ILossFunction<T> lossFunction, double maxGradNorm = 1.0)
        : base(lossFunction, maxGradNorm) { }
}

[TensorLayout(TensorAxis.Batch, TensorAxis.Time,
    Direction = TensorLayoutDirection.Input, BatchOptional = true)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features,
    Direction = TensorLayoutDirection.Output, BatchOptional = true)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    Direction = TensorLayoutDirection.Output)]
public abstract class TextEmbeddingModelLayoutBase<T> : DeclaredModelLayoutBase<T>
{
    protected TextEmbeddingModelLayoutBase(NeuralNetworkArchitecture<T> architecture, ILossFunction<T> lossFunction,
        double maxGradNorm = 1.0) : base(architecture, lossFunction, maxGradNorm) { }
    protected TextEmbeddingModelLayoutBase(ILossFunction<T> lossFunction, double maxGradNorm = 1.0)
        : base(lossFunction, maxGradNorm) { }
}

[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Input, BatchOptional = true)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Classes,
    Direction = TensorLayoutDirection.Output, BatchOptional = true)]
public abstract class ImageClassifierModelLayoutBase<T> : DeclaredModelLayoutBase<T>
{
    protected ImageClassifierModelLayoutBase(NeuralNetworkArchitecture<T> architecture, ILossFunction<T> lossFunction,
        double maxGradNorm = 1.0) : base(architecture, lossFunction, maxGradNorm) { }
    protected ImageClassifierModelLayoutBase(ILossFunction<T> lossFunction, double maxGradNorm = 1.0)
        : base(lossFunction, maxGradNorm) { }

    /// <summary>
    /// Promotes an unbatched image to the canonical NCHW training layout.
    /// </summary>
    /// <remarks>
    /// Image classifiers commonly replace <c>PredictCore</c> only to install a fused inference fast
    /// path, while their trainable layer graph still requires the same unit-batch promotion as the
    /// base eager path. State that family contract here so objective probes and public training use
    /// identical shapes without repeating it in every ResNet/MobileNet/EfficientNet implementation.
    /// </remarks>
    protected override Tensor<T> PrepareInputForTraining(Tensor<T> input)
        => NormalizeInputBatchDim(input);
}

[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Input, BatchOptional = true)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Output, BatchOptional = true)]
public abstract class ImageTranslationModelLayoutBase<T> : DeclaredModelLayoutBase<T>
{
    protected ImageTranslationModelLayoutBase(NeuralNetworkArchitecture<T> architecture, ILossFunction<T> lossFunction,
        double maxGradNorm = 1.0) : base(architecture, lossFunction, maxGradNorm) { }
    protected ImageTranslationModelLayoutBase(ILossFunction<T> lossFunction, double maxGradNorm = 1.0)
        : base(lossFunction, maxGradNorm) { }
}

[TensorLayout(TensorAxis.Batch, TensorAxis.Features,
    Direction = TensorLayoutDirection.Input, BatchOptional = true)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Output, BatchOptional = true)]
public abstract class ImageGeneratorModelLayoutBase<T> : DeclaredModelLayoutBase<T>
{
    protected ImageGeneratorModelLayoutBase(NeuralNetworkArchitecture<T> architecture, ILossFunction<T> lossFunction,
        double maxGradNorm = 1.0) : base(architecture, lossFunction, maxGradNorm) { }
    protected ImageGeneratorModelLayoutBase(ILossFunction<T> lossFunction, double maxGradNorm = 1.0)
        : base(lossFunction, maxGradNorm) { }
}

[TensorLayout(TensorAxis.Batch, TensorAxis.Length, TensorAxis.Features,
    Direction = TensorLayoutDirection.Input, BatchOptional = true)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Length, TensorAxis.Features,
    Direction = TensorLayoutDirection.Output)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Classes,
    Direction = TensorLayoutDirection.Output, BatchOptional = true)]
public abstract class GraphModelLayoutBase<T> : DeclaredModelLayoutBase<T>
{
    protected GraphModelLayoutBase(NeuralNetworkArchitecture<T> architecture, ILossFunction<T> lossFunction,
        double maxGradNorm = 1.0) : base(architecture, lossFunction, maxGradNorm) { }
    protected GraphModelLayoutBase(ILossFunction<T> lossFunction, double maxGradNorm = 1.0)
        : base(lossFunction, maxGradNorm) { }

    /// <summary>
    /// L2 on the first graph convolution's weights only, as Kipf and Welling 2017 (Sec. 5.2) state it. The weights are
    /// resolved on first use, because an optimizer is built before the layers exist.
    /// </summary>
    private protected Interfaces.IRegularization<T, Tensor<T>, Tensor<T>> FirstGraphConvolutionL2(double strength)
        => new FirstLayerWeightsL2Regularization<T>(
            strength, ResolveFirstGraphConvWeightRange, ResolveFirstGraphConvWeights, () => ParameterCount);

    /// <summary>
    /// Locates the first graph-convolution weight matrix inside the flat parameter vector, as the
    /// half-open range <c>[start, start + count)</c>.
    /// </summary>
    /// <remarks>
    /// <c>GraphConvolutionalLayer</c> lays its parameters out as weights then bias, and
    /// <c>InputFeatures * OutputFeatures</c> is the weight block, so the bias is excluded by taking
    /// only that prefix of the layer's own slice. An empty range means no graph convolution is
    /// present -- possible with a fully custom layer list -- and regularizing nothing is the correct
    /// reading of a rule that names a layer this network does not have.
    /// </remarks>
    private (int Start, int Count) ResolveFirstGraphConvWeightRange()
    {
        int start = 0;
        foreach (var layer in Layers)
        {
            if (layer is GraphConvolutionalLayer<T> graphConv)
            {
                return (start, checked(graphConv.InputFeatures * graphConv.OutputFeatures));
            }

            start = checked(start + (int)layer.ParameterCount);
        }

        return (0, 0);
    }

    /// <summary>The first graph convolution's weight tensor, or null when the network has none.</summary>
    private Tensor<T>? ResolveFirstGraphConvWeights()
    {
        foreach (var layer in Layers)
        {
            if (layer is GraphConvolutionalLayer<T> graphConv)
            {
                var parameters = graphConv.GetTrainableParameters();
                return parameters.Count > 0 ? parameters[0] : null;
            }
        }

        return null;
    }

    /// <summary>
    /// Runs <paramref name="train"/> with the loss restricted to the nodes in <paramref name="trainMask"/>.
    /// </summary>
    /// <remarks>
    /// The mask is applied to the loss, not to the labels, so a held-out node is not on the tape and contributes no
    /// gradient, whatever the loss does with an all-zero target row. The forward pass still covers the whole graph,
    /// which is what lets the training nodes see their unlabelled neighbours.
    /// </remarks>
    private protected void TrainOnMaskedNodes(Tensor<T> labels, bool[]? trainMask, Action train)
    {
        if (trainMask is null)
        {
            train();
            return;
        }

        if (labels.Rank < 2 || trainMask.Length != labels.Shape[0])
            throw new ArgumentException("The training mask must contain one entry per labeled node.", nameof(trainMask));
        if (LossFunction is not LossFunctions.LossFunctionBase<T> maskable)
        {
            throw new InvalidOperationException(
                "Masked graph training needs a loss derived from LossFunctionBase<T> so the held-out " +
                $"rows can be excluded from the tape; '{LossFunction.GetType().Name}' does not derive " +
                "from it. Train without a mask, or supply a loss that does.");
        }

        // Restored whatever happens: a mask-bound loss left installed would apply this call's split to later training.
        var original = LossFunction;
        LossFunction = new LossFunctions.MaskedRowLoss<T>(maskable, trainMask);
        try { train(); }
        finally { LossFunction = original; }
    }

    /// <summary>Points every graph layer at <paramref name="adjacency"/>.</summary>
    protected void SetGraphLayerAdjacency(Tensor<T> adjacency)
    {
        foreach (var layer in Layers)
        {
            if (layer is IGraphConvolutionLayer<T> graphLayer)
                graphLayer.SetAdjacencyMatrix(adjacency);
        }
    }

    /// <summary>
    /// The training step of a model whose graph layers propagate over <paramref name="adjacency"/>: the loss of
    /// <paramref name="forward"/> on the node features against the target.
    /// </summary>
    /// <remarks>
    /// The adjacency is part of the step's data. The graph layers read it in the forward, and a compiled plan freezes
    /// anything its forward reads other than its input, so packed with the features it reaches the layers from each
    /// step's own data: a plan traced on one graph trains the next graph on its own structure. The layers get
    /// <paramref name="adjacency"/> back after the step.
    /// </remarks>
    protected IReadOnlyList<Training.TrainingObjective<T>> GraphTrainingObjective(
        Tensor<T> features, Tensor<T> adjacency, Tensor<T> target, Func<Tensor<T>, Tensor<T>> forward,
        LossFunctions.LossFunctionBase<T> loss)
        => new[]
        {
            new Training.TrainingObjective<T>(
                new[] { features, adjacency, target },
                data =>
                {
                    // Marked as step data, so a layer that derives host-side structure from its graph records it from
                    // this tensor instead while a plan traces the step.
                    using var stepGraph = NeuralNetworks.Layers.GraphStepAdjacency<T>.Enter(data[1]);
                    SetGraphLayerAdjacency(data[1]);
                    return loss.ComputeTapeLoss(forward(data[0]), data[2]);
                })
            {
                Parameters = () => Training.TapeTrainingStep<T>.CollectParameters(Layers, LayerStructureVersion),
                AfterStep = () => SetGraphLayerAdjacency(adjacency),
            },
        };
}

[TensorLayout(TensorAxis.Batch, TensorAxis.Features,
    Direction = TensorLayoutDirection.Input, BatchOptional = true)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Frames, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features,
    Direction = TensorLayoutDirection.Output, BatchOptional = true)]
public abstract class MultimodalModelLayoutBase<T> : DeclaredModelLayoutBase<T>
{
    /// <summary>
    /// Gets the immutable loaded-graph configuration when this model uses ONNX, or null in
    /// native mode. Unlike requested options, these signatures come from the loaded sessions.
    /// </summary>
    public AiDotNet.Onnx.OnnxMultimodalConfiguration? OnnxConfiguration { get; protected set; }

    protected MultimodalModelLayoutBase(NeuralNetworkArchitecture<T> architecture, ILossFunction<T> lossFunction,
        double maxGradNorm = 1.0) : base(architecture, lossFunction, maxGradNorm) { }
    protected MultimodalModelLayoutBase(ILossFunction<T> lossFunction, double maxGradNorm = 1.0)
        : base(lossFunction, maxGradNorm) { }
}

[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Depth, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Input, BatchOptional = true)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Depth, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Output, BatchOptional = true)]
public abstract class VolumetricModelLayoutBase<T> : DeclaredModelLayoutBase<T>
{
    protected VolumetricModelLayoutBase(NeuralNetworkArchitecture<T> architecture, ILossFunction<T> lossFunction,
        double maxGradNorm = 1.0) : base(architecture, lossFunction, maxGradNorm) { }
    protected VolumetricModelLayoutBase(ILossFunction<T> lossFunction, double maxGradNorm = 1.0)
        : base(lossFunction, maxGradNorm) { }
}
