using System.IO;
using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors;
using AiDotNet.Tensors.LinearAlgebra;
using System.Linq;

namespace AiDotNet.ComputerVision.Detection.Backbones;

/// <summary>
/// VGG-16 with batch normalization as a feature-pyramid backbone, cut the way CRAFT cuts it.
/// </summary>
/// <remarks>
/// <para>
/// Thirteen 3x3 convolutions in five blocks (64, 128, 256, 512, 512 channels), each followed by batch norm
/// and ReLU, with 2x2 max pooling after the first four blocks (Simonyan and Zisserman 2015, configuration D).
/// CRAFT (Baek et al. 2019) replaces pool5 and the classifier with fc6/fc7 as convolutions: a 3x3 stride-1
/// max pool, a 3x3 convolution with dilation 6 to 1024 channels, and a 1x1 convolution to 1024 channels.
/// </para>
/// <para>
/// The trunk is cut exactly as clovaai/CRAFT-pytorch's <c>basenet/vgg16_bn.py</c> slices torchvision's
/// <c>vgg16_bn().features</c> at modules 12, 19, 29 and 39: the taps are the second convolution of blocks 2-5
/// (conv2_2, conv3_2, conv4_2 and conv5_2), and slice5 pools the conv5_2 map. Each slice ends at a batch norm,
/// but slice2-slice4 open with torchvision's in-place ReLU, which rectifies the previous tap in place, so the
/// conv2_2, conv3_2 and conv4_2 taps are post-ReLU while the conv5_2 tap (and the map slice5 pools) is the raw
/// batch-norm output. conv5_3 is not part of CRAFT's trunk and is not built. Features are returned finest first,
/// [conv2_2, conv3_2, conv4_2, conv5_2, fc7], at strides 2, 4, 8, 16 and 16, the five taps CRAFT's U-Net
/// decoder merges.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Very Deep Convolutional Networks for Large-Scale Image Recognition",
    "https://arxiv.org/abs/1409.1556",
    Year = 2015,
    Authors = "Karen Simonyan, Andrew Zisserman")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Input, BatchOptional = true)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Output, BatchOptional = true)]
public partial class VGG16BNBackbone<T> : NeuralNetworkBase<T>, IDetectionBackbone<T>
{
    private static readonly int[][] BlockChannels =
    {
        new[] { 64, 64 },
        new[] { 128, 128 },
        new[] { 256, 256, 256 },
        new[] { 512, 512, 512 },
        new[] { 512, 512 }, // conv5_1, conv5_2: CRAFT's slice4 ends at conv5_2's batch norm; conv5_3 is unused
    };

    private readonly List<(ConvolutionalLayer<T> Conv, BatchNormalizationLayer<T> Norm)[]> _blocks;
    private readonly List<MaxPoolingLayer<T>> _pools;
    private readonly DilatedConvolutionalLayer<T> _fc6;
    private readonly ConvolutionalLayer<T> _fc7;
    private readonly IActivationFunction<T> _relu = new ReLUActivation<T>();

    /// <summary>Whether the backbone's weights are frozen.</summary>
    public bool IsFrozen { get; private set; }

    /// <summary>The backbone name.</summary>
    public string Name => "VGG16-BN";

    /// <summary>Channels of each returned feature map, finest first.</summary>
    public IReadOnlyList<int> OutputChannels { get; } = new[] { 128, 256, 512, 512, 1024 };

    /// <summary>Stride of each returned feature map, finest first.</summary>
    public IReadOnlyList<int> Strides => new[] { 2, 4, 8, 16, 16 };

    /// <summary>Creates the backbone.</summary>
    /// <param name="options">Input channels; defaults to three.</param>
    public VGG16BNBackbone(VGG16BNBackboneOptions? options = null)
        : base(DetectionBackboneArchitecture<T>.Create(VGG16BNBackboneOptions.OrDefault(options).InChannels,
                  VGG16BNBackboneOptions.OrDefault(options).Seed),
              new MeanSquaredErrorLoss<T>(), maxGradNorm: VGG16BNBackboneOptions.OrDefault(options).MaxGradNorm)
    {
        var resolved = VGG16BNBackboneOptions.OrDefault(options);
        Options = resolved;
        resolved.Validate();
        IActivationFunction<T>? linear = null; // the ReLU follows the batch norm, not the conv
        _blocks = BlockChannels
            .Select(block => block
                .Select(channels => (new ConvolutionalLayer<T>(channels, 3, 1, 1, linear),
                                     new BatchNormalizationLayer<T>()))
                .ToArray())
            .ToList();
        _pools = Enumerable.Range(0, 4).Select(_ => new MaxPoolingLayer<T>(2, 2)).ToList();
        // fc6 has no activation: CRAFT's slice5 is MaxPool(3, 1, 1), Conv(dilation 6), Conv(1x1) with nothing between.
        _fc6 = new DilatedConvolutionalLayer<T>(1024, 3, 6, 1, 6, activation: new IdentityActivation<T>());
        _fc7 = new ConvolutionalLayer<T>(1024, 1, 1, 0, linear);
        EnsureArchitectureInitialized();
        if (_blocks.Count > 0 && _blocks[0].Length > 0)
        {
            _blocks[0][0].Conv.ResolveFromShape(new[] { resolved.InChannels, 4, 4 });
        }

        // Layers are created in training mode; a new backbone predicts, so its batch norms must start on
        // running statistics. Otherwise a rebuilt copy (Clone, Deserialize) normalizes with batch
        // statistics and disagrees with the model it was copied from.
        SetTrainingMode(false);
    }

    /// <inheritdoc/>
    public List<Tensor<T>> ExtractFeatures(Tensor<T> input)
    {
        var features = new List<Tensor<T>>(5);
        var x = input;
        for (int b = 0; b < _blocks.Count; b++)
        {
            if (b > 0) x = _pools[b - 1].Forward(x);
            var block = _blocks[b];
            for (int i = 0; i < block.Length; i++)
            {
                x = block[i].Norm.Forward(block[i].Conv.Forward(x));
                // The trunk ends at conv5_2's batch norm: slice5 pools that map, without a ReLU.
                bool lastOfTrunk = b == _blocks.Count - 1 && i == block.Length - 1;
                if (!lastOfTrunk) x = _relu.Activate(x);
                // CRAFT taps the second convolution of blocks 2-5. slice2-slice4 each open with torchvision's
                // in-place ReLU, which rectifies the tensor the previous tap returned, so the conv2_2, conv3_2 and
                // conv4_2 taps are post-ReLU; the conv5_2 tap ends slice4 and stays the raw batch-norm output.
                if (b >= 1 && i == 1) features.Add(x);
            }
        }

        // CRAFT's slice5: pool5 at stride 1 keeps the resolution; fc6 and fc7 follow without activation.
        x = CvTensorOps<T>.MaxPoolPadded(x, 3, 1, 1);
        features.Add(_fc7.Forward(_fc6.Forward(x)));
        return features;
    }

    /// <summary>
    /// Loads CRAFT-pytorch's <c>basenet</c> state dict (names relative to it: <c>slice1.0.weight</c> ...
    /// <c>slice4.38.running_var</c>, <c>slice5.1</c> for fc6 and <c>slice5.2</c> for fc7). The slices keep
    /// torchvision's <c>vgg16_bn().features</c> indices, so convolution k of the trunk is <c>features.{i}</c> and its
    /// batch norm <c>features.{i + 1}</c>. A forward pass must have run first, so the lazy layers have their shapes.
    /// </summary>
    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source)
    {
        static string Slice(int index) => index < 12 ? "slice1" : index < 19 ? "slice2" : index < 29 ? "slice3" : "slice4";

        if (!_fc7.IsShapeResolved)
            throw new InvalidOperationException(
                "Run one forward pass before loading weights: the backbone's lazy layers take their shapes from it.");

        int index = 0;
        for (int b = 0; b < _blocks.Count; b++)
        {
            if (b > 0) index++; // the max pool between blocks
            foreach (var (conv, norm) in _blocks[b])
            {
                conv.MaterializeParameters();
                var shape = conv.GetFilters().Shape.ToArray();
                AiDotNet.TextToSpeech.CodecBased.TorchParameters.Conv2d(conv, source, $"{Slice(index)}.{index}.weight", shape,
                    $"{Slice(index)}.{index}.bias");
                AiDotNet.TextToSpeech.CodecBased.TorchParameters.BatchNorm(norm, source, $"{Slice(index + 1)}.{index + 1}.", shape[0]);
                index += 3; // convolution, batch norm, ReLU
            }
        }

        // slice5: 0 is the stride-1 max pool, 1 is fc6 (dilated 3x3), 2 is fc7 (1x1).
        _fc6.MaterializeParameters();
        var fc6 = _fc6.GetTrainableParameters();
        source.CopyTo("slice5.1.weight", fc6[0].Shape.ToArray(), fc6[0]);
        source.CopyTo("slice5.1.bias", new[] { fc6[1].Length }, fc6[1]);
        Engine.InvalidatePersistentTensor(fc6[0]);
        Engine.InvalidatePersistentTensor(fc6[1]);
        _fc7.MaterializeParameters();
        AiDotNet.TextToSpeech.CodecBased.TorchParameters.Conv2d(_fc7, source, "slice5.2.weight", _fc7.GetFilters().Shape.ToArray(),
            "slice5.2.bias");
    }

    /// <inheritdoc/>
    public IReadOnlyList<Tensor<T>> GetFeatureMaps(Tensor<T> input) => ExtractFeatures(input);

    /// <inheritdoc/>
    public void WriteParameters(BinaryWriter writer)
    {
        foreach (var layer in Layers.OfType<LayerBase<T>>()) BackboneSerialization.WriteLayerParameters(writer, layer);
    }

    /// <inheritdoc/>
    public void ReadParameters(BinaryReader reader)
    {
        foreach (var layer in Layers.OfType<LayerBase<T>>()) BackboneSerialization.ReadLayerParameters(reader, layer);
    }

    /// <summary>Freezes the backbone.</summary>
    public virtual void Freeze() => IsFrozen = true;

    /// <summary>Unfreezes the backbone.</summary>
    public virtual void Unfreeze() => IsFrozen = false;

    /// <summary>CRAFT's canonical training resolution.</summary>
    public (int Height, int Width) GetExpectedInputSize() => (768, 768);

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input) => ExtractFeatures(input)[^1];

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        foreach (var (conv, norm) in _blocks.SelectMany(block => block)) { Layers.Add(conv); Layers.Add(norm); }
        Layers.Add(_fc6);
        Layers.Add(_fc7);
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata() => new ModelMetadata<T>
    {
        Name = Name,
        AdditionalInfo = new Dictionary<string, object>
        {
            ["BackboneName"] = Name,
            ["OutputChannels"] = OutputChannels,
            ["Strides"] = Strides
        }
    };

    /// <inheritdoc/>
    public override IFullModel<T, Tensor<T>, Tensor<T>> WithParameters(Vector<T> parameters) =>
        throw new NotSupportedException($"{GetType().Name}: WithParameters(Vector<T>) is unsupported on backbones.");
}
