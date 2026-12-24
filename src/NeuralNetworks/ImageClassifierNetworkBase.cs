using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.ModelLoading;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// An image classifier that gives one score (logit) per class. It starts from the published random weights, or from a
/// checkpoint in torchvision's format.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public abstract class ImageClassifierNetworkBase<T> : ImageClassifierModelLayoutBase<T>
{
    private protected ImageClassifierNetworkBase(NeuralNetworkArchitecture<T> architecture, ILossFunction<T> lossFunction, double maxGradNorm)
        : base(architecture, lossFunction, maxGradNorm)
    {
    }

    private protected abstract ImageClassifierOptions Settings { get; }

    private protected abstract int ClassCount { get; }

    /// <summary>The configured image, <c>[channels, height, width]</c>.</summary>
    private protected abstract int[] ImageShape { get; }

    private protected abstract IEnumerable<ILayer<T>> BuildLayers();

    /// <summary>Reads every weight from <paramref name="source"/> under torchvision's names.</summary>
    private protected abstract void ReadWeights(TorchTensorSource source);

    /// <summary>The first part of the final layer's names in torchvision, such as <c>classifier.1.</c></summary>
    private protected abstract string ClassifierName { get; }

    /// <summary>Whether the layers draw the published starting weights themselves when they are first used, instead of in
    /// the constructor.</summary>
    private protected virtual bool StartsOnFirstUse => false;

    /// <summary>The name under which a published checkpoint stores the tensor that torchvision's module calls
    /// <paramref name="name"/>, if it is not that name.</summary>
    private protected virtual string? PublishedName(string name) => null;

    /// <summary>Whether the network, as configured, has no place for this tensor of a published checkpoint.</summary>
    private protected virtual bool HasNoPlaceFor(string name) => false;

    /// <inheritdoc/>
    protected sealed override void InitializeLayers()
    {
        if (Architecture.Layers is { Count: > 0 })
        {
            if (Settings.WeightsFile is not null)
                throw new InvalidOperationException("WeightsFile holds the published network's weights; it doesn't fit custom layers.");
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayersWithOwnershipRollback(Layers);
        }
        else
        {
            Layers.AddRange(BuildLayers());
            RecordGeneratedLayerTypes();
            if (!StartsOnFirstUse)
            {
                SizeLayers();
                var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(Settings.Seed ?? 42);
                ReadWeights(TorchTensorSource.Generated((name, shape, _, values) => Start(random, name, shape, values)));
            }
            LoadWeightsFile();
        }
        UseEvaluationMode();
    }

    // One pass gives every layer its size.
    private void SizeLayers()
    {
        UseEvaluationMode();
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        Forward(new Tensor<T>(new[] { 1 }.Concat(ImageShape).ToArray()));
    }

    // The published starting weights: convolutions N(0, 2 / fan-out), linear layers N(0, 0.01²), batch normalization the
    // identity, biases 0. The fan-out of a grouped convolution counts all its output channels, as in torch.
    private protected virtual void Start(Random random, string name, int[] shape, Span<double> values)
    {
        if (shape.Length == 1)
        {
            values.Fill(name.EndsWith(".weight", StringComparison.Ordinal) || name.EndsWith(".running_var", StringComparison.Ordinal) ? 1 : 0);
            return;
        }
        double deviation = shape.Length == 4 ? Math.Sqrt(2.0 / ((double)shape[0] * shape[2] * shape[3])) : 0.01;
        for (int i = 0; i < values.Length; i++)
            values[i] = deviation * Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble());
    }

    private void LoadWeightsFile()
    {
        if (Settings.WeightsFile is not { } path) return;
        using var file = TorchCheckpointFile.Open(path);
        var source = file.WithNames(name => !file.Contains(name) && PublishedName(name) is { } other && file.Contains(other) ? other : name);
        bool Final(string name) => name.StartsWith(ClassifierName, StringComparison.Ordinal);
        if (Settings.LoadClassifier) LoadTorchWeights(source);
        else
        {
            var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(unchecked((Settings.Seed ?? 42) + 1));
            var fresh = TorchTensorSource.Generated((name, shape, _, values) => Start(random, name, shape, values));
            if (StartsOnFirstUse) SizeLayers();
            ReadWeights(source.WithNames(name => Final(name) ? "\0" + name : name).Or(fresh));
        }
        file.RequireAllUsed(GetType().Name.Split('`')[0], name =>
            name.EndsWith("num_batches_tracked", StringComparison.Ordinal) || (!Settings.LoadClassifier && Final(name)) || HasNoPlaceFor(name));
        // From here on the weights belong to the network: a copy or a saved network must not read the file again.
        Settings.WeightsFile = null;
    }

    /// <summary>Loads a torchvision state dict.</summary>
    internal void LoadTorchWeights(TorchTensorSource source)
    {
        if (StartsOnFirstUse) SizeLayers();
        ReadWeights(source);
    }

    private void UseEvaluationMode()
    {
        foreach (var layer in Layers) layer.SetTrainingMode(false);
    }

    /// <summary>
    /// Performs a forward pass through the network.
    /// </summary>
    /// <param name="input">The input tensor [C, H, W] or [B, C, H, W].</param>
    /// <returns>The output class logits.</returns>
    public Tensor<T> Forward(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        bool single = input.Rank == 3;
        if (!single && input.Rank != 4 || input.Shape[input.Rank - 3] != ImageShape[0])
            throw new TensorShapeMismatchException(
                $"The network takes images [{ImageShape[0]}, height, width] or a batch of them, not [{string.Join(", ", input.Shape.ToArray())}].");
        var output = single ? PromoteToBatchedTensor(input) : input;
        output = Compute(output);
        return single && output.Rank > 1 && output.Shape[0] == 1 ? Engine.Reshape(output, output.Shape.ToArray().Skip(1).ToArray()) : output;
    }

    /// <summary>The scores of a batch of images; the layers in order, unless the network overrides it.</summary>
    private protected virtual Tensor<T> Compute(Tensor<T> images) =>
        AiDotNetEngine.Current is DirectGpuTensorEngine gpu && ReleasesLayerOutputsAtLastUse()
            ? RunReleasingConsumedOutputs(images, gpu)
            : Run(images);

    private Tensor<T> Run(Tensor<T> output)
    {
        for (int i = 0; i < Layers.Count; i++) output = RunNext(output, ref i);
        return output;
    }

    // Runs layer i, and moves i to the last layer that ran: in inference a convolution, its batch normalization and a ReLU
    // run as one convolution (InferenceFusionSettings.FoldBatchNormIntoConvolution).
    private Tensor<T> RunNext(Tensor<T> input, ref int i)
    {
        if (!ConvolutionBatchNormFolding<T>.TryForwardSequence(Layers, i, input, out var folded, out int consumed))
            return Layers[i].Forward(input);
        i += consumed - 1;
        return folded;
    }

    // Only in inference: a tape or a trace keeps the layers' outputs, and an observer reads them afterwards.
    private bool ReleasesLayerOutputsAtLastUse() =>
        !IsTrainingMode
        && ReleasesInferenceIntermediates
        && !GradientRecording.IsRecording<T>()
        && !AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive
        && Graph.LayerForwardObserver<T>.Current is null;

    /// <summary>Frees each layer's output on the GPU as soon as the next layer has read it.</summary>
    private Tensor<T> RunReleasingConsumedOutputs(Tensor<T> input, DirectGpuTensorEngine gpu)
    {
        long activationsBefore = gpu.ActivationCacheTimestampSnapshot();
        var current = input;
        Tensor<T>? consumed = null;
        for (int i = 0; i < Layers.Count; i++)
        {
            Tensor<T> produced;
            using (var scope = TensorScope.Begin()) produced = scope.Keep(RunNext(current, ref i));

            // Never the input, which is the caller's, and never storage the new output still views (a reshape).
            if (consumed is not null)
                DeviceIntermediates.ReleaseConsumed(gpu, consumed, activationsBefore, produced, input);
            consumed = produced;
            current = produced;
        }
        return current;
    }

    /// <inheritdoc/>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input) =>
        base.GetNamedLayerActivations(input.Rank == 3 ? PromoteToBatchedTensor(input) : input);

    /// <inheritdoc/>
    protected override Tensor<T> PredictEager(Tensor<T> input) => Forward(input);

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        SetTrainingMode(false);
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        // #1622 verify-then-trust compiled gate; no-op unless acceleration is engaged.
        return Accelerate(input, () => Forward(input));
    }

    /// <inheritdoc/>
    /// <remarks>A single <c>[C, H, W]</c> image is batched for training; its target is batched with it when it is a label
    /// vector. <see cref="ImageClassifierOptions.LabelSmoothing"/> is applied to the target here.</remarks>
    protected override (Tensor<T> Input, Tensor<T>? Target) PrepareTrainingPair(Tensor<T> input, Tensor<T>? target, long draw)
    {
        if (target is null) return (input.Rank == 3 ? PromoteToBatchedTensor(input) : input, null);
        var (images, labels) = EnsureBatchForCnnTraining(input, target);
        double smoothing = Settings.LabelSmoothing;
        if (smoothing > 0 && ClassCount > 1 && LossFunction is CrossEntropyWithLogitsLoss<T> && labels.Shape[labels.Rank - 1] == ClassCount)
            labels = Engine.TensorAddScalar(Engine.TensorMultiplyScalar(labels, NumOps.FromDouble(1 - smoothing)), NumOps.FromDouble(smoothing / ClassCount));
        return (images, labels);
    }

    /// <summary>The declared recipe. It clips no gradients, as published.</summary>
    private protected IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> PublishedRecipe()
    {
        var optimizer = PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this)
            ?? throw new InvalidOperationException("The network declares its published training recipe.");
        if (optimizer.GetOptions() is GradientBasedOptimizerOptions<T, Tensor<T>, Tensor<T>> settings)
            settings.EnableGradientClipping = false;
        return optimizer;
    }

    /// <summary>The declared RMSProp recipe as the official TensorFlow code runs it.</summary>
    private protected IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> TensorFlowRmsProp()
    {
        var optimizer = PublishedRecipe();
        // TensorFlow 1's RMSProp starts its mean square at 1 and adds epsilon inside the root. From 0, the first steps
        // divide by almost nothing and move every weight by several times the learning rate.
        if (optimizer.GetOptions() is RootMeanSquarePropagationOptimizerOptions<T, Tensor<T>, Tensor<T>> rmsProp)
        {
            rmsProp.InitialMeanSquare = 1.0;
            rmsProp.EpsilonInsideRoot = true;
        }
        // Its weight decay is part of the loss, so a clip that the caller turns on bounds the decay too.
        if (optimizer.GetOptions() is GradientBasedOptimizerOptions<T, Tensor<T>, Tensor<T>> settings)
            settings.RegularizationOrder = RegularizationOrder.RegularizeThenClip;
        return optimizer;
    }

    /// <summary>Whether the published recipe decays every parameter, instead of the weights of ordinary convolutions and
    /// linear layers only.</summary>
    private protected virtual bool DecaysEveryParameter => false;

    /// <inheritdoc/>
    /// <remarks>Most of the published recipes decay the weights of convolutions and linear layers only: not batch
    /// normalization, depthwise convolutions or biases. DenseNet's decays every parameter.</remarks>
    protected override bool ExcludesFromWeightDecay(ILayer<T> layer) =>
        !DecaysEveryParameter && layer is BatchNormalizationLayer<T> or ConvolutionalLayer<T> { Groups: > 1 };

    private protected override HashSet<Tensor<T>> DecayExcludedParameters()
    {
        var excluded = base.DecayExcludedParameters();
        if (DecaysEveryParameter) return excluded;
        foreach (var layer in Layers.OfType<DenseLayer<T>>()) excluded.Add(layer.GetBiases());
        foreach (var layer in Layers.OfType<ConvolutionalLayer<T>>())
            if (layer.GetBiases() is { } biases) excluded.Add(biases);
        foreach (var block in Layers.OfType<InvertedResidualBlock<T>>())
            if (block.SqueezeAndExcitation is { } gate) excluded.UnionWith(gate.Biases);
        return excluded;
    }

    /// <summary>
    /// Gets the layer at the specified index.
    /// </summary>
    /// <param name="index">The layer's position, from 0.</param>
    /// <returns>The layer.</returns>
    public ILayer<T> GetLayer(int index) => index >= 0 && index < Layers.Count
        ? Layers[index]
        : throw new ArgumentOutOfRangeException(nameof(index), $"Index must be between 0 and {Layers.Count - 1}.");

    // ---- torchvision's modules ----

    /// <summary>A convolution without a bias, and the batch normalization after it.</summary>
    private protected static void ReadConvolution(TorchTensorSource source, ILayer<T> convolution, ILayer<T> norm, string name, string normName)
    {
        ReadConvolution(source, convolution, name);
        ReadNorm(source, norm, normName, ((ConvolutionalLayer<T>)convolution).OutputDepth);
    }

    /// <summary>A convolution without a bias.</summary>
    private protected static void ReadConvolution(TorchTensorSource source, ILayer<T> convolution, string name)
    {
        var layer = (ConvolutionalLayer<T>)convolution;
        TorchParameters.Conv2d(layer, source, name + "weight",
            new[] { layer.OutputDepth, layer.InputDepth / layer.Groups, layer.KernelSize, layer.KernelSize }, null);
    }

    private protected static void ReadNorm(TorchTensorSource source, ILayer<T> norm, string name, int channels) =>
        TorchParameters.BatchNorm((BatchNormalizationLayer<T>)norm, source, name, channels);

    private protected void ReadLinear(TorchTensorSource source, ILayer<T> layer, string name)
    {
        var dense = (DenseLayer<T>)layer;
        TorchParameters.Linear(Engine, dense, dense.GetInputShape()[^1], dense.GetOutputShape()[^1], source, name + "weight", name + "bias");
    }
}
