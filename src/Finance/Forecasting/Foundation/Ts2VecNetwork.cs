using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;

namespace AiDotNet.Finance.Forecasting.Foundation;

/// <summary>
/// The TS2Vec encoder (Yue et al. 2022) after the authors' models/encoder.py, models/dilated_conv.py and models/losses.py
/// (https://github.com/zhihanyue/ts2vec, MIT licence), with a linear forecast on the last step's representation; from
/// [B, context, 1] to [B, horizon, 1].
/// </summary>
/// <remarks>
/// A linear layer lifts each step to the hidden width, a mask zeroes random steps in training, residual blocks of two
/// kernel-3 convolutions follow with GELU before each and dilation 2^i, the last block widens to the representation (its
/// shortcut is a 1x1 convolution), and dropout ends the encoder. The authors fit the forecast on that representation with
/// ridge regression after the encoder is trained; here a linear layer is trained next to the encoder.
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
internal sealed partial class Ts2VecNetwork<T> : PublishedNetworkLayer<T>, IShapeContract
{
    private const int KernelSize = 3;

    private readonly int _contextLength;
    private readonly int _hiddenDimension;
    private readonly int _outputDimension;
    private readonly int _numLayers;
    private readonly int _horizon;
    private readonly double _dropout;

    /// <param name="contextLength">Steps of the window.</param>
    /// <param name="hiddenDimension">Width of the residual blocks.</param>
    /// <param name="outputDimension">Width of a step's representation.</param>
    /// <param name="numLayers">Residual blocks before the last one, which widens to the representation.</param>
    /// <param name="horizon">Steps to forecast.</param>
    /// <param name="dropout">Dropout of the representation in training.</param>
    public Ts2VecNetwork([LayerState] int contextLength, [LayerState] int hiddenDimension, [LayerState] int outputDimension,
        [LayerState] int numLayers, [LayerState] int horizon, [LayerState] double dropout)
        : base(new[] { contextLength, 1 }, new[] { horizon, 1 })
    {
        _contextLength = contextLength;
        _hiddenDimension = hiddenDimension;
        _outputDimension = outputDimension;
        _numLayers = numLayers;
        _horizon = horizon;
        _dropout = dropout;

        RegisterLinear("input_fc", 1, hiddenDimension);
        for (int i = 0; i <= numLayers; i++)
        {
            int outputs = i == numLayers ? outputDimension : hiddenDimension;
            RegisterConvolution(Block(i) + "conv1.conv", hiddenDimension, outputs, KernelSize);
            RegisterConvolution(Block(i) + "conv2.conv", outputs, outputs, KernelSize);
            if (i == numLayers) RegisterConvolution(Block(i) + "projector", hiddenDimension, outputs, 1);
        }
        RegisterLinear("forecast_head", outputDimension, horizon);
        NoteConstructorInitialization();
    }

    private static string Block(int index) => $"feature_extractor.net.{index}.";

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        if (inputRank != 3) return null;
        return new[]
        {
            new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new OutputAxisContract(TensorAxis.Time, AxisRelation.Fixed(_horizon)),
            new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(1)),
        };
    }

    /// <inheritdoc />
    private protected override PublishedNetworkLayer<T> CreateTwin()
        => new Ts2VecNetwork<T>(_contextLength, _hiddenDimension, _outputDimension, _numLayers, _horizon, _dropout);

    // torch.nn.Conv1d's default initialization, uniform in +-1/sqrt(inputs * kernel) for weight and bias.
    private void RegisterConvolution(string name, int inputs, int outputs, int kernel)
    {
        double bound = 1.0 / Math.Sqrt(inputs * kernel);
        Register(name + ".weight", Uniform(new[] { outputs, inputs, kernel }, bound));
        Register(name + ".bias", Uniform(new[] { outputs }, bound));
    }

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 3 || input.Shape[1] != _contextLength || input.Shape[2] != 1)
            throw new ArgumentException(
                $"TS2Vec expects [batch, {_contextLength}, 1]; got [{string.Join(", ", input.Shape.ToArray())}].", nameof(input));
        return Forecast(Encode(input, mask: null, dropout: 0.0));
    }

    /// <summary>[B, horizon, 1] from the last step of representations [B, L, outputDimension].</summary>
    internal Tensor<T> Forecast(Tensor<T> representation)
    {
        int batch = representation.Shape[0];
        var last = Engine.Reshape(Steps(representation, representation.Shape[1] - 1, 1), new[] { batch, _outputDimension });
        return Engine.Reshape(Linear(last, "forecast_head"), new[] { batch, _horizon, 1 });
    }

    /// <summary>
    /// The representation [B, L, outputDimension] of every step of [B, L, 1]; <paramref name="mask"/> [B, L, 1] holds a zero
    /// for each step to hide.
    /// </summary>
    internal Tensor<T> Encode(Tensor<T> series, Tensor<T>? mask, double dropout)
    {
        var x = Linear(series, "input_fc");
        if (mask is not null) x = Engine.TensorMultiply(x, Engine.TensorBroadcastTo(mask, x.Shape.ToArray()));
        x = Engine.TensorPermute(x, new[] { 0, 2, 1 });
        for (int i = 0; i <= _numLayers; i++)
        {
            var shortcut = i == _numLayers ? Convolve(x, Block(i) + "projector", 0, 1) : x;
            int dilation = 1 << i;
            x = Convolve(Gelu(x), Block(i) + "conv1.conv", dilation, dilation);
            x = Convolve(Gelu(x), Block(i) + "conv2.conv", dilation, dilation);
            x = Engine.TensorAdd(x, shortcut);
        }
        return Drop(Engine.TensorPermute(x, new[] { 0, 2, 1 }), dropout);
    }

    private Tensor<T> Convolve(Tensor<T> x, string name, int padding, int dilation)
    {
        var y = Engine.Conv1D(x, Weight(name + ".weight"), 1, padding, dilation);
        var bias = Engine.Reshape(Weight(name + ".bias"), new[] { 1, y.Shape[1], 1 });
        return Engine.TensorAdd(y, Engine.TensorBroadcastTo(bias, y.Shape.ToArray()));
    }

    /// <summary>
    /// The hierarchical contrastive loss of two crops [B, L1, 1] and [B, L2, 1] that share <paramref name="overlap"/> steps:
    /// the last of the first crop and the first of the second (ts2vec.py, fit).
    /// </summary>
    internal Tensor<T> ContrastiveLoss(Tensor<T> first, Tensor<T> firstMask, Tensor<T> second, Tensor<T> secondMask, int overlap,
        double instanceWeight, double temporalWeight)
    {
        var z1 = Encode(first, firstMask, _dropout);
        var z2 = Encode(second, secondMask, _dropout);
        return HierarchicalLoss(Engine, Steps(z1, z1.Shape[1] - overlap, overlap), Steps(z2, 0, overlap), instanceWeight, temporalWeight);
    }

    /// <summary>
    /// hierarchical_contrastive_loss: the instance-wise and the temporal contrast of two views [B, L, C], summed over the
    /// scales that max pooling by two gives until one step is left, and divided by the number of scales.
    /// </summary>
    internal static Tensor<T> HierarchicalLoss(IEngine engine, Tensor<T> z1, Tensor<T> z2, double instanceWeight, double temporalWeight)
    {
        var total = new Tensor<T>(new[] { 1 });
        int scales = 0;
        while (true)
        {
            int batch = z1.Shape[0], length = z1.Shape[1];
            // One series has no other to be told from, and one step no other step.
            if (instanceWeight != 0.0 && batch > 1)
            {
                var byStep = engine.TensorPermute(engine.TensorConcatenate(new[] { z1, z2 }, 0), new[] { 1, 0, 2 });
                total = engine.TensorAdd(total, engine.TensorMultiplyScalar(Contrast(engine, byStep, batch), Ops.FromDouble(instanceWeight)));
            }
            if (temporalWeight != 0.0 && length > 1)
            {
                var bySeries = engine.TensorConcatenate(new[] { z1, z2 }, 1);
                total = engine.TensorAdd(total, engine.TensorMultiplyScalar(Contrast(engine, bySeries, length), Ops.FromDouble(temporalWeight)));
            }
            scales++;
            if (length == 1) break;
            z1 = Halve(engine, z1);
            z2 = Halve(engine, z2);
        }
        return engine.TensorMultiplyScalar(total, Ops.FromDouble(1.0 / scales));
    }

    private static Tensor<T> Halve(IEngine engine, Tensor<T> z) => engine.TensorPermute(
        engine.TensorMaxPool1D(engine.TensorPermute(z, new[] { 0, 2, 1 }), 2, 2), new[] { 0, 2, 1 });

    // Cross-entropy of picking entry i's other view, i + n or i - n, among the 2n - 1 other entries by dot product; the
    // mean over the entries of [groups, 2n, C].
    private static Tensor<T> Contrast(IEngine engine, Tensor<T> z, int n)
    {
        int groups = z.Shape[0], size = 2 * n;
        var notItself = new double[size * size];
        var partner = new double[size * size];
        for (int i = 0; i < size; i++)
        {
            notItself[(i * size) + i] = -1e9; // leaves the entry's similarity to itself out of the softmax
            partner[(i * size) + ((i + n) % size)] = -1.0 / ((double)groups * size);
        }
        var shape = new[] { groups, size, size };
        var similarity = engine.BatchMatMul(z, engine.TensorPermute(z, new[] { 0, 2, 1 }));
        var logits = engine.TensorAdd(similarity, engine.TensorBroadcastTo(FromValues(notItself, 1, size, size), shape));
        var picked = engine.TensorMultiply(engine.TensorLogSoftmax(logits, -1),
            engine.TensorBroadcastTo(FromValues(partner, 1, size, size), shape));
        return engine.Reshape(engine.ReduceSum(picked, new[] { 0, 1, 2 }, false), new[] { 1 });
    }
}
