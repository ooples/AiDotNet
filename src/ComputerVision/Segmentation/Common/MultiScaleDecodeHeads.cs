using AiDotNet.Helpers;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.ComputerVision.Segmentation.Common;

/// <summary>
/// Runs a sequential encoder layer list and keeps the output at the end of each stage, so a decode head can read the
/// multi-scale pyramid (the four stage outputs of a hierarchical backbone) instead of only the last map.
/// </summary>
internal static class StagedEncoder
{
    /// <summary>
    /// Resolves every lazily sized encoder layer from the running <c>[C, H, W]</c> shape, so the model's parameter
    /// count and parameter vector are complete before the first forward. Each layer is probed with a batch of one,
    /// <c>[1, C, H, W]</c>, the input its forward receives (the models add the batch axis first): a layer whose contract
    /// is batch-leading (InternImage's channels-last TransposeLayer) rejects an unbatched probe.
    /// </summary>
    public static void ResolveShapes<T>(IReadOnlyList<ILayer<T>> layers, int count, int[] chw)
    {
        var shape = chw.ToArray();
        for (int i = 0; i < count; i++)
        {
            if (layers[i] is LayerBase<T> layer)
            {
                layer.ResolveFromShape(new[] { 1 }.Concat(shape).ToArray());
                var output = layer.GetOutputShape();
                if (output.Length == 3 && output.All(d => d > 0)) shape = output.ToArray();
                else if (output.Length == 4 && output.All(d => d > 0)) shape = output.Skip(1).ToArray();
            }
        }
    }

    /// <summary>The outputs of the layers whose indices end a stage (<paramref name="stageEnds"/> are exclusive ends).</summary>
    public static List<Tensor<T>> Run<T>(IReadOnlyList<ILayer<T>> layers, IReadOnlyList<int> stageEnds, Tensor<T> input)
    {
        var outputs = new List<Tensor<T>>(stageEnds.Count);
        var x = input;
        int next = 0;
        for (int i = 0; i < stageEnds[^1]; i++)
        {
            x = layers[i].Forward(x);
            while (next < stageEnds.Count && stageEnds[next] == i + 1) { outputs.Add(x); next++; }
        }
        return outputs;
    }
}

/// <summary>
/// SegFormer's All-MLP decode head (Xie et al. 2021, Sec. 3.2; NVlabs/SegFormer <c>SegFormerHead</c>): a linear layer
/// per encoder stage to the decoder width, every stage upsampled to the 1/4 map, the four concatenated (stage 4 first)
/// and fused by a 1×1 convolution with BatchNorm and ReLU, then dropout 0.1 and a 1×1 classifier.
/// </summary>
/// <remarks>The per-stage <c>nn.Linear</c> over tokens is a 1×1 convolution with a bias on the map.</remarks>
internal sealed class SegFormerHead<T>
{
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;

    public SegFormerHead(IEngine engine, List<LayerBase<T>> layers, int[] inputChannels, int embedDim, int classes,
        double dropout = 0.1)
    {
        if (inputChannels is null || inputChannels.Length != 4) throw new ArgumentException("SegFormer's head reads four stages.", nameof(inputChannels));
        _constructionEngine = engine;
        LayerBase<T> Own(LayerBase<T> layer)
        {
            layers.Add(layer);
            return layer;
        }
        // Registered as the reference module order: linear_c4, linear_c3, linear_c2, linear_c1, linear_fuse, linear_pred.
        Linears = new ConvolutionalLayer<T>[4];
        for (int i = 3; i >= 0; i--)
            Linears[i] = (ConvolutionalLayer<T>)Own(ConvolutionalLayer<T>.WithInputDepth(inputChannels[i], embedDim, 1, 1, padding: 0,
                initializationStrategy: new Initialization.ZeroInitializationStrategy<T>()));
        Fuse = ConvModule<T>.Create(Own, 4 * embedDim, embedDim, 1);
        Classifier = new SegmentationClassifier<T>(engine, Own, embedDim, classes, dropout);
    }

    /// <summary>The per-stage projections, indexed by stage (0 = 1/4).</summary>
    public ConvolutionalLayer<T>[] Linears { get; }
    public ConvModule<T> Fuse { get; }
    public SegmentationClassifier<T> Classifier { get; }

    /// <summary>Class logits at the first (1/4) stage's resolution.</summary>
    public Tensor<T> Forward(IReadOnlyList<Tensor<T>> stages, bool training, Random random)
    {
        int h = stages[0].Shape[2], w = stages[0].Shape[3];
        var parts = new Tensor<T>[4];
        for (int i = 3; i >= 0; i--)
        {
            var projected = Linears[i].Forward(stages[i]);
            parts[3 - i] = i == 0 ? projected : SpatialResampling.Resize(_engine, projected, h, w);
        }
        return Classifier.Forward(Fuse.Forward(_engine, _engine.TensorConcatenate(parts, 1)), training, random);
    }

    /// <summary>
    /// The reference initialization: PyTorch's default <c>nn.Linear</c> init for the projections (uniform in
    /// ±1/√fan_in for weight and bias), mmcv's Kaiming init for the fusion module and N(0, 0.01²) for the classifier.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("One-time host initialization draws, in the reference's order, from a seeded Random.")]
    public void Initialize(Random random)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        foreach (var linear in Linears)
        {
            int inputs = linear.InputDepth, outputs = linear.OutputDepth;
            double bound = 1.0 / Math.Sqrt(inputs);
            var values = new Vector<T>(inputs * outputs + outputs);
            for (int i = 0; i < values.Length; i++) values[i] = ops.FromDouble((random.NextDouble() * 2 - 1) * bound);
            linear.SetParameters(values);
        }
        Fuse.Initialize(random);
        Classifier.Initialize(random);
    }

    /// <summary>The head's parameter count: four biased projections, a bias-free fusion conv, its BatchNorm and the classifier.</summary>
    public static long ParameterCount(int[] inputChannels, int embedDim, int classes)
        => inputChannels.Sum(c => (long)c * embedDim + embedDim)
           + 4L * embedDim * embedDim + 2L * embedDim
           + (long)embedDim * classes + classes;
}

/// <summary>Analytic parameter counts of mmseg's <c>UPerHead</c> and <c>FCNHead</c>, mirroring <see cref="UPerNetHead{T}"/>.</summary>
internal static class UPerNetParameterCount
{
    private static long Module(long inputs, long outputs, int kernel) => inputs * outputs * kernel * kernel + 2 * outputs;

    /// <summary><c>UPerHead(in_channels, channels, pool_scales)</c> with a <paramref name="classes"/>-way classifier.</summary>
    public static long Head(int[] inputChannels, int channels, int classes, int poolScaleCount)
    {
        int last = inputChannels[^1];
        long count = poolScaleCount * Module(last, channels, 1)
            + Module(last + (long)poolScaleCount * channels, channels, 3);
        for (int i = 0; i < inputChannels.Length - 1; i++)
            count += Module(inputChannels[i], channels, 1) + Module(channels, channels, 3);
        count += Module((long)inputChannels.Length * channels, channels, 3);
        return count + (long)channels * classes + classes;
    }

    /// <summary>The auxiliary <c>FCNHead(num_convs=1, concat_input=False)</c> of the reference UperNet configs.</summary>
    public static long AuxiliaryHead(int inputChannels, int channels, int classes)
        => Module(inputChannels, channels, 3) + (long)channels * classes + classes;
}
