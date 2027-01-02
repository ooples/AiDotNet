using AiDotNet.Augmentation.Image;
using System.IO;
using AiDotNet.ComputerVision.Detection.Backbones;
using AiDotNet.Models.Parameters;
using AiDotNet.Tensors;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.ComputerVision.Detection.ObjectDetection.DETR;

/// <summary>
/// A linear layer that owns its weight <c>[in, out]</c> and bias <c>[out]</c>, initialized like
/// <c>torch.nn.Linear</c> (uniform in <c>+-1/sqrt(in)</c>) from the model's seed scope, so DINO can apply the
/// reference's explicit re-initializations (zeroed box-head output, prior-probability class bias).
/// </summary>
internal sealed class DetrLinear<T> : CvParameterModule<T>
{
    private readonly INumericOperations<T> _numOps = MathHelper.GetNumericOperations<T>();

    public DetrLinear(int inFeatures, int outFeatures)
    {
        if (inFeatures <= 0) throw new ArgumentOutOfRangeException(nameof(inFeatures));
        if (outFeatures <= 0) throw new ArgumentOutOfRangeException(nameof(outFeatures));
        InFeatures = inFeatures;
        OutFeatures = outFeatures;
        Weight = new Tensor<T>(new[] { inFeatures, outFeatures });
        Bias = new Tensor<T>(new[] { outFeatures });
        var random = AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.NextRandom();
        double bound = 1.0 / Math.Sqrt(inFeatures);
        CvTensorOps<T>.FillUniform(Weight, random, bound);
        CvTensorOps<T>.FillUniform(Bias, random, bound);
    }

    public int InFeatures { get; }
    public int OutFeatures { get; }
    public Tensor<T> Weight { get; }
    public Tensor<T> Bias { get; }

    /// <summary>Xavier-uniform weight and zero bias (the reference's attention and projection init).</summary>
    /// <param name="fanOut">The outputs of the matrix this one is a part of, or 0 for its own.</param>
    public void XavierUniformZeroBias(int fanOut = 0)
    {
        var random = AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.NextRandom();
        double bound = Math.Sqrt(6.0 / (InFeatures + (fanOut > 0 ? fanOut : OutFeatures)));
        CvTensorOps<T>.FillUniform(Weight, random, bound);
        Bias.Fill(_numOps.Zero);
    }

    /// <summary>
    /// Xavier-uniform weight, bias unchanged: DeformableTransformer._reset_parameters re-initializes every
    /// parameter with more than one dimension this way and leaves Linear biases at their defaults.
    /// </summary>
    public void XavierUniformWeight()
    {
        var random = AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.NextRandom();
        double bound = Math.Sqrt(6.0 / (InFeatures + OutFeatures));
        CvTensorOps<T>.FillUniform(Weight, random, bound);
    }

    /// <summary>Loads a PyTorch <c>nn.Linear</c>, or with <paramref name="convolution"/> a 1x1 <c>nn.Conv2d</c>.</summary>
    public void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source, string prefix, bool convolution = false)
    {
        source.CopyTransposedTo(prefix + ".weight",
            convolution ? new[] { OutFeatures, InFeatures, 1, 1 } : new[] { OutFeatures, InFeatures }, OutFeatures, InFeatures, Weight);
        source.CopyTo(prefix + ".bias", new[] { OutFeatures }, Bias);
    }

    /// <summary>Zero weight and bias.</summary>
    public void Zero()
    {
        Weight.Fill(_numOps.Zero);
        Bias.Fill(_numOps.Zero);
    }

    /// <summary>Copies another linear layer's values (the reference deep-copies its heads).</summary>
    public void CopyFrom(DetrLinear<T> other)
    {
        other.Weight.AsSpan().CopyTo(Weight.AsWritableSpan());
        other.Bias.AsSpan().CopyTo(Bias.AsWritableSpan());
    }

    public Tensor<T> Forward(Tensor<T> input)
    {
        var engine = AiDotNetEngine.Current;
        int rows = input.Length / InFeatures;
        var outShape = (int[])input._shape.Clone();
        outShape[outShape.Length - 1] = OutFeatures;
        var product = engine.TensorMatMul(engine.Reshape(input, new[] { rows, InFeatures }), Weight);
#if NET5_0_OR_GREATER
        if (engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(float) || typeof(T) == typeof(double))
            && product is not SparseTensor<T> && product.IsContiguous && !product.HasPendingGpuData
            && Bias is not SparseTensor<T> && Bias.IsContiguous && !Bias.HasPendingGpuData)
        {
            MultiScaleDeformableAttention<T>.AddBiasInPlaceDirectCpu(product.AsWritableSpan(), Bias.AsSpan(), rows, OutFeatures);
            return engine.Reshape(product, outShape);
        }
#endif
        var biased = engine.TensorAdd(product, engine.TensorBroadcastTo(engine.Reshape(Bias, new[] { 1, OutFeatures }), new[] { rows, OutFeatures }));
        return engine.Reshape(biased, outShape);
    }

    public void Write(BinaryWriter writer)
    {
        foreach (var tensor in OwnParameterTensors())
            CvTensorOps<T>.WriteTensorDoubles(writer, tensor);
    }

    public void Read(BinaryReader reader)
    {
        foreach (var tensor in OwnParameterTensors())
            CvTensorOps<T>.ReadTensorDoubles(reader, tensor);
    }

    protected override IEnumerable<IParameterSource<T>?> ParameterChildren() => Array.Empty<IParameterSource<T>?>();

    protected override IEnumerable<Tensor<T>> OwnParameterTensors()
    {
        yield return Weight;
        yield return Bias;
    }
}

/// <summary>The reference <c>MLP</c>: linear layers with ReLU between them (none after the last).</summary>
internal sealed class DetrMlp<T> : CvParameterModule<T>
{
    public DetrMlp(int inputDim, int hiddenDim, int outputDim, int numLayers)
    {
        if (numLayers <= 0) throw new ArgumentOutOfRangeException(nameof(numLayers));
        Layers = new List<DetrLinear<T>>();
        for (int i = 0; i < numLayers; i++)
            Layers.Add(new DetrLinear<T>(i == 0 ? inputDim : hiddenDim, i == numLayers - 1 ? outputDim : hiddenDim));
    }

    public List<DetrLinear<T>> Layers { get; }

    public Tensor<T> Forward(Tensor<T> input)
    {
        var x = input;
        for (int i = 0; i < Layers.Count; i++)
        {
            x = Layers[i].Forward(x);
            if (i < Layers.Count - 1) x = AiDotNetEngine.Current.ReLU(x);
        }
        return x;
    }

    public void CopyFrom(DetrMlp<T> other)
    {
        for (int i = 0; i < Layers.Count; i++) Layers[i].CopyFrom(other.Layers[i]);
    }

    public void Write(BinaryWriter writer) { foreach (var layer in Layers) layer.Write(writer); }

    public void Read(BinaryReader reader) { foreach (var layer in Layers) layer.Read(reader); }

    protected override IEnumerable<IParameterSource<T>?> ParameterChildren() => Layers;
}

/// <summary>GroupNorm over NCHW with learnable affine parameters (32 groups in DINO's input projection).</summary>
internal sealed class DinoGroupNorm<T> : CvParameterModule<T>
{
    private readonly INumericOperations<T> _numOps = MathHelper.GetNumericOperations<T>();
    private readonly int _groups;

    public DinoGroupNorm(int groups, int channels)
    {
        if (channels % groups != 0) throw new ArgumentException($"{channels} channels do not split into {groups} groups.", nameof(groups));
        _groups = groups;
        Gamma = new Tensor<T>(new[] { channels });
        Beta = new Tensor<T>(new[] { channels });
        Gamma.Fill(_numOps.One);
    }

    public Tensor<T> Gamma { get; }
    public Tensor<T> Beta { get; }

    public Tensor<T> Forward(Tensor<T> input) => AiDotNetEngine.Current.GroupNorm(input, _groups, Gamma, Beta, 1e-5, out _, out _);

    public void Write(BinaryWriter writer)
    {
        foreach (var tensor in OwnParameterTensors())
            CvTensorOps<T>.WriteTensorDoubles(writer, tensor);
    }

    public void Read(BinaryReader reader)
    {
        foreach (var tensor in OwnParameterTensors())
            CvTensorOps<T>.ReadTensorDoubles(reader, tensor);
    }

    protected override IEnumerable<IParameterSource<T>?> ParameterChildren() => Array.Empty<IParameterSource<T>?>();

    protected override IEnumerable<Tensor<T>> OwnParameterTensors()
    {
        yield return Gamma;
        yield return Beta;
    }
}

/// <summary>
/// The reference <c>DeformableTransformerEncoderLayer</c> (post-norm): deformable self-attention over the
/// multi-scale tokens, then a ReLU feed-forward block, each with a residual and LayerNorm.
/// </summary>
internal sealed class DeformableEncoderLayer<T> : CvParameterModule<T>
{
    private readonly MultiScaleDeformableAttention<T> _selfAttention;
    private readonly LayerNorm<T> _norm1;
    private readonly DetrLinear<T> _linear1;
    private readonly DetrLinear<T> _linear2;
    private readonly LayerNorm<T> _norm2;

    // After the attention, inside the feed-forward block and after it.
    private readonly List<AiDotNet.NeuralNetworks.Layers.LayerBase<T>> _dropouts = new();

    public DeformableEncoderLayer(int dModel, int feedForward, int numLevels, int numHeads, int numPoints, double dropout = 0.0)
    {
        if (dropout > 0)
            for (int i = 0; i < 3; i++) _dropouts.Add(new AiDotNet.NeuralNetworks.Layers.DropoutLayer<T>(dropout));
        _selfAttention = new MultiScaleDeformableAttention<T>(dModel, numLevels, numHeads, numPoints);
        _norm1 = new LayerNorm<T>(dModel, 1e-5);
        _linear1 = new DetrLinear<T>(dModel, feedForward);
        _linear2 = new DetrLinear<T>(feedForward, dModel);
        _linear1.XavierUniformWeight();
        _linear2.XavierUniformWeight();
        _norm2 = new LayerNorm<T>(dModel, 1e-5);
    }

    /// <summary>The layer's LayerNorms, in forward order.</summary>
    internal IEnumerable<LayerNorm<T>> Norms() { yield return _norm1; yield return _norm2; }

    internal IEnumerable<AiDotNet.NeuralNetworks.Layers.LayerBase<T>> Dropouts() => _dropouts;

    private Tensor<T> Drop(int index, Tensor<T> x) => _dropouts.Count == 0 ? x : _dropouts[index].Forward(x);

    public Tensor<T> Forward(Tensor<T> source, Tensor<T> position, Tensor<T> referencePoints, int[][] spatialShapes, int[] levelStarts)
    {
        var engine = AiDotNetEngine.Current;
        var attended = _selfAttention.Forward(engine.TensorAdd(source, position), referencePoints, source, spatialShapes, levelStarts);
        var x = _norm1.Forward(engine.TensorAdd(source, Drop(0, attended)));
        var ffn = _linear2.Forward(Drop(1, engine.ReLU(_linear1.Forward(x))));
        return _norm2.Forward(engine.TensorAdd(x, Drop(2, ffn)));
    }

    public void Write(BinaryWriter writer)
    {
        _selfAttention.WriteParameters(writer);
        _norm1.WriteParameters(writer);
        _linear1.Write(writer);
        _linear2.Write(writer);
        _norm2.WriteParameters(writer);
    }

    public void Read(BinaryReader reader)
    {
        _selfAttention.ReadParameters(reader);
        _norm1.ReadParameters(reader);
        _linear1.Read(reader);
        _linear2.Read(reader);
        _norm2.ReadParameters(reader);
    }

    protected override IEnumerable<IParameterSource<T>?> ParameterChildren()
    {
        yield return _selfAttention;
        yield return _norm1;
        yield return _linear1;
        yield return _linear2;
        yield return _norm2;
    }
}

/// <summary>
/// The reference DINO <c>DeformableTransformerDecoderLayer</c> in its default order: self-attention among the
/// queries (with the denoising group mask), deformable cross-attention into the encoder memory at the query's
/// reference box, then the feed-forward block. Each has a residual and LayerNorm.
/// </summary>
internal sealed class DeformableDecoderLayer<T> : CvParameterModule<T>
{
    private readonly int _dModel;
    private readonly int _numHeads;
    private readonly DetrLinear<T> _query;
    private readonly DetrLinear<T> _key;
    private readonly DetrLinear<T> _value;
    private readonly DetrLinear<T> _selfOutput;
    private readonly LayerNorm<T> _norm2;
    private readonly MultiScaleDeformableAttention<T> _crossAttention;
    private readonly LayerNorm<T> _norm1;
    private readonly DetrLinear<T> _linear1;
    private readonly DetrLinear<T> _linear2;
    private readonly LayerNorm<T> _norm3;

    // After each of the three blocks, inside the feed-forward block, and on the attention weights.
    private readonly List<AiDotNet.NeuralNetworks.Layers.LayerBase<T>> _dropouts = new();

    /// <summary>Creates a deformable decoder layer: self-attention, multi-scale deformable cross-attention and a FFN.</summary>
    /// <param name="dModel">The model width.</param>
    /// <param name="feedForward">The FFN hidden width.</param>
    /// <param name="numLevels">The number of feature levels the cross-attention samples.</param>
    /// <param name="numHeads">The number of attention heads.</param>
    /// <param name="numPoints">The sampling points per head and level.</param>
    /// <param name="transformerWideXavier">
    /// True for DINO, whose DeformableTransformer._reset_parameters Xavier-initializes every weight matrix,
    /// including the FFN and the attention output. False for RT-DETR, which keeps the torch defaults:
    /// nn.Linear init for the FFN, and nn.MultiheadAttention's out_proj with zero bias.
    /// </param>
    /// <param name="dropout">The dropout rate of every place the reference layer has one.</param>
    public DeformableDecoderLayer(int dModel, int feedForward, int numLevels, int numHeads, int numPoints, bool transformerWideXavier = true,
        double dropout = 0.0)
    {
        _dModel = dModel;
        _numHeads = numHeads;
        // nn.MultiheadAttention: Xavier-uniform in-projections with zero bias, zero out-projection bias.
        _query = new DetrLinear<T>(dModel, dModel);
        _key = new DetrLinear<T>(dModel, dModel);
        _value = new DetrLinear<T>(dModel, dModel);
        _query.XavierUniformZeroBias();
        _key.XavierUniformZeroBias();
        _value.XavierUniformZeroBias();
        _selfOutput = new DetrLinear<T>(dModel, dModel);
        if (transformerWideXavier) _selfOutput.XavierUniformZeroBias();
        else _selfOutput.Bias.Fill(MathHelper.GetNumericOperations<T>().Zero);
        _norm2 = new LayerNorm<T>(dModel, 1e-5);
        _crossAttention = new MultiScaleDeformableAttention<T>(dModel, numLevels, numHeads, numPoints);
        _norm1 = new LayerNorm<T>(dModel, 1e-5);
        _linear1 = new DetrLinear<T>(dModel, feedForward);
        _linear2 = new DetrLinear<T>(feedForward, dModel);
        if (transformerWideXavier)
        {
            _linear1.XavierUniformWeight();
            _linear2.XavierUniformWeight();
        }
        _norm3 = new LayerNorm<T>(dModel, 1e-5);
        if (dropout > 0)
            for (int i = 0; i < 5; i++) _dropouts.Add(new AiDotNet.NeuralNetworks.Layers.DropoutLayer<T>(dropout));
    }

    internal IEnumerable<AiDotNet.NeuralNetworks.Layers.LayerBase<T>> Dropouts() => _dropouts;

    private Tensor<T> Drop(int index, Tensor<T> x) => _dropouts.Count == 0 ? x : _dropouts[index].Forward(x);

    /// <summary>The deformable cross-attention (test access for controlled-weight fixtures).</summary>
    internal MultiScaleDeformableAttention<T> CrossAttention => _crossAttention;

    /// <summary>The layer's LayerNorms, in forward order (self-attention, cross-attention, feed-forward).</summary>
    internal IEnumerable<LayerNorm<T>> Norms() { yield return _norm2; yield return _norm1; yield return _norm3; }

    /// <summary>Runs the layer: self-attention over the queries, deformable cross-attention into the memory, then the FFN.</summary>
    /// <param name="target">Queries <c>[batch, queries, d]</c>.</param>
    /// <param name="queryPosition">Positional queries from the reference boxes, <c>[batch, queries, d]</c>.</param>
    /// <param name="referenceBoxes">Reference boxes per level, <c>[batch, queries, levels, 4]</c>.</param>
    /// <param name="memory">Encoder memory <c>[batch, tokens, d]</c>.</param>
    /// <param name="attendMask"><c>[batch, heads, queries, queries]</c>, true where a query may attend; null for none.</param>
    public Tensor<T> Forward(Tensor<T> target, Tensor<T> queryPosition, Tensor<T> referenceBoxes, Tensor<T> memory,
        int[][] spatialShapes, int[] levelStarts, Tensor<bool>? attendMask)
    {
        var engine = AiDotNetEngine.Current;
        int batch = target.Shape[0], queries = target.Shape[1], headDim = _dModel / _numHeads;

        var withPosition = engine.TensorAdd(target, queryPosition);
        Tensor<T> merged;
        if (_dropouts.Count == 0)
        {
            Tensor<T> Heads(Tensor<T> x) => engine.TensorPermute(engine.Reshape(x, new[] { batch, queries, _numHeads, headDim }), new[] { 0, 2, 1, 3 });
            var context = engine.ScaledDotProductAttention(
                Heads(_query.Forward(withPosition)), Heads(_key.Forward(withPosition)), Heads(_value.Forward(target)),
                attendMask, 1.0 / Math.Sqrt(headDim), out _);
            merged = engine.Reshape(engine.TensorPermute(context, new[] { 0, 2, 1, 3 }), new[] { batch, queries, _dModel });
        }
        else
        {
            merged = CvTensorOps<T>.MultiHeadAttention(_query.Forward(withPosition), _key.Forward(withPosition), _value.Forward(target),
                _numHeads, 1.0 / Math.Sqrt(headDim), scoreBias: attendMask is null ? null : ScoreBias(attendMask), weightTransform: weights => Drop(4, weights));
        }
        var x = _norm2.Forward(engine.TensorAdd(target, Drop(0, _selfOutput.Forward(merged))));

        var crossed = _crossAttention.Forward(engine.TensorAdd(x, queryPosition), referenceBoxes, memory, spatialShapes, levelStarts);
        x = _norm1.Forward(engine.TensorAdd(x, Drop(1, crossed)));

        var ffn = _linear2.Forward(Drop(3, engine.ReLU(_linear1.Forward(x))));
        return _norm3.Forward(engine.TensorAdd(x, Drop(2, ffn)));
    }

    // Scores this low have no weight after the softmax.
    private static Tensor<T> ScoreBias(Tensor<bool> attendMask)
        => new Tensor<double>(Array.ConvertAll(attendMask.ToArray(), attend => attend ? 0.0 : -1e30), attendMask.Shape.ToArray()).Cast<T>();

    public void Write(BinaryWriter writer)
    {
        _query.Write(writer); _key.Write(writer); _value.Write(writer); _selfOutput.Write(writer);
        _norm2.WriteParameters(writer);
        _crossAttention.WriteParameters(writer);
        _norm1.WriteParameters(writer);
        _linear1.Write(writer); _linear2.Write(writer);
        _norm3.WriteParameters(writer);
    }

    public void Read(BinaryReader reader)
    {
        _query.Read(reader); _key.Read(reader); _value.Read(reader); _selfOutput.Read(reader);
        _norm2.ReadParameters(reader);
        _crossAttention.ReadParameters(reader);
        _norm1.ReadParameters(reader);
        _linear1.Read(reader); _linear2.Read(reader);
        _norm3.ReadParameters(reader);
    }

    protected override IEnumerable<IParameterSource<T>?> ParameterChildren()
    {
        yield return _query; yield return _key; yield return _value; yield return _selfOutput;
        yield return _norm2;
        yield return _crossAttention;
        yield return _norm1;
        yield return _linear1; yield return _linear2;
        yield return _norm3;
    }
}

/// <summary>Sine embeddings used by DINO, computed on the host for inputs the reference detaches.</summary>
internal static class DetrEmbeddings
{
    /// <summary>
    /// <c>PositionEmbeddingSineHW</c> with normalize = true, scale 2 pi and the given temperature, for an
    /// unpadded <c>height x width</c> map: <c>[height * width, 2 * numPosFeats]</c>, y features then x.
    /// </summary>
    public static double[] SinePositionalEncoding(int height, int width, int numPosFeats, double temperature)
    {
        var result = new double[height * width * numPosFeats * 2];
        const double eps = 1e-6, scale = 2 * Math.PI;
        for (int y = 0; y < height; y++)
        {
            double yEmbed = (y + 1) / (height + eps) * scale;
            for (int x = 0; x < width; x++)
            {
                double xEmbed = (x + 1) / (width + eps) * scale;
                int row = ((y * width) + x) * numPosFeats * 2;
                for (int i = 0; i < numPosFeats; i++)
                {
                    int pair = i / 2; // dim_t // 2 in the reference: sin and cos share each frequency
                    double dim = Math.Pow(temperature, 2.0 * pair / numPosFeats);
                    result[row + i] = (i % 2 == 0) ? Math.Sin(yEmbed / dim) : Math.Cos(yEmbed / dim);
                    result[row + numPosFeats + i] = (i % 2 == 0) ? Math.Sin(xEmbed / dim) : Math.Cos(xEmbed / dim);
                }
            }
        }
        return result;
    }

    /// <summary>
    /// <c>gen_sineembed_for_position</c> for boxes (cx, cy, w, h) in [0, 1]: <paramref name="featsPerCoordinate"/>
    /// features per coordinate with temperature 10000, concatenated as (y, x, w, h).
    /// </summary>
    /// <remarks>
    /// The reference hard-codes 128 because it assumes d_model = 256, so the 4 x 128 = 512 features feed a
    /// query-position MLP of input width 2 x d_model. Passing d_model / 2 keeps that contract at any width; the
    /// default of 128 is the paper's configuration and gives identical values.
    /// </remarks>
    public static double[] BoxSineEmbedding(double[] boxes, int count, int featsPerCoordinate = 128)
    {
        if (featsPerCoordinate <= 0 || featsPerCoordinate % 2 != 0)
            throw new ArgumentOutOfRangeException(nameof(featsPerCoordinate), "Sine features come in sin/cos pairs; pass a positive even count.");
        int feats = featsPerCoordinate;
        var result = new double[count * feats * 4];
        for (int b = 0; b < count; b++)
        {
            double cx = boxes[b * 4], cy = boxes[(b * 4) + 1], w = boxes[(b * 4) + 2], h = boxes[(b * 4) + 3];
            double[] order = { cy, cx, w, h };
            for (int part = 0; part < 4; part++)
            {
                double embed = order[part] * 2 * Math.PI;
                int offset = (b * feats * 4) + (part * feats);
                for (int i = 0; i < feats; i++)
                {
                    int pair = i / 2; // dim_t // 2 in the reference: sin and cos share each frequency
                    double dim = Math.Pow(10000, 2.0 * pair / feats);
                    result[offset + i] = (i % 2 == 0) ? Math.Sin(embed / dim) : Math.Cos(embed / dim);
                }
            }
        }
        return result;
    }

    /// <summary>The reference <c>inverse_sigmoid</c> with eps 1e-5, on the host.</summary>
    public static double InverseSigmoid(double x)
    {
        const double eps = 1e-5;
        x = Math.Min(Math.Max(x, 0), 1);
        return Math.Log(Math.Max(x, eps) / Math.Max(1 - x, eps));
    }
}

/// <summary>Box and head math shared by the DETR family (DINO, RT-DETR).</summary>
internal static class DetrHeads<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>The reference <c>inverse_sigmoid</c> (eps 1e-5) on the tape.</summary>
    public static Tensor<T> InverseSigmoid(Tensor<T> x)
    {
        var engine = AiDotNetEngine.Current;
        var eps = NumOps.FromDouble(1e-5);
        var numerator = engine.TensorAddScalar(engine.ReLU(engine.TensorSubtractScalar(x, eps)), eps);
        var oneMinusX = engine.TensorAddScalar(engine.TensorNegate(x), NumOps.One);
        var denominator = engine.TensorAddScalar(engine.ReLU(engine.TensorSubtractScalar(oneMinusX, eps)), eps);
        return engine.TensorSubtract(engine.TensorLog(numerator), engine.TensorLog(denominator));
    }

    /// <summary><c>inverse_sigmoid</c> of detached host values, as a constant <c>[batch, count, 4]</c> tensor.</summary>
    public static Tensor<T> InverseSigmoidConstant(double[] sigmoid, int batch, int count)
    {
        var inv = new double[sigmoid.Length];
        for (int i = 0; i < sigmoid.Length; i++) inv[i] = DetrEmbeddings.InverseSigmoid(sigmoid[i]);
        return CvTensorOps<T>.FromDoubles(inv, new[] { batch, count, 4 });
    }

    /// <summary>
    /// The reference NMS-free post-processing: every (query, class) pair is scored by its own sigmoid (a query
    /// may yield several classes), then ranked, thresholded and decoded from pre-sigmoid (cx, cy, w, h) to
    /// clipped pixel corners. Only the first image is decoded, as for every detector's Detect.
    /// </summary>
    public static List<Detection<T>> TopKSigmoid(Tensor<T> classLogits, Tensor<T> boxLogits, int imageWidth, int imageHeight,
        double confidenceThreshold, IReadOnlyList<string> classNames)
    {
        static double Sigmoid(double x) => 1.0 / (1.0 + Math.Exp(-x));
        int queries = classLogits.Shape[1], classes = classLogits.Shape[2];
        var classDoubles = CvTensorOps<T>.ToDoubles(classLogits);
        var boxDoubles = CvTensorOps<T>.ToDoubles(boxLogits);
        var candidates = new List<(double Score, int Query, int Class)>();
        for (int q = 0; q < queries; q++)
            for (int c = 0; c < classes; c++)
            {
                double p = Sigmoid(classDoubles[(q * classes) + c]);
                if (p >= confidenceThreshold) candidates.Add((p, q, c));
            }

        var ordered = candidates.OrderByDescending(x => x.Score).ThenBy(x => x.Query).ThenBy(x => x.Class).ToList();
        var detections = new List<Detection<T>>(ordered.Count);
        if (ordered.Count == 0) return detections;

        var packed = new double[ordered.Count * 5];
        for (int i = 0; i < ordered.Count; i++)
        {
            var (score, q, _) = ordered[i];
            int bo = q * 4;
            double cx = Sigmoid(boxDoubles[bo]) * imageWidth;
            double cy = Sigmoid(boxDoubles[bo + 1]) * imageHeight;
            double w = Sigmoid(boxDoubles[bo + 2]) * imageWidth;
            double h = Sigmoid(boxDoubles[bo + 3]) * imageHeight;
            int po = i * 5;
            packed[po] = (float)Math.Max(0, cx - (w / 2));
            packed[po + 1] = (float)Math.Max(0, cy - (h / 2));
            packed[po + 2] = (float)Math.Min(imageWidth, cx + (w / 2));
            packed[po + 3] = (float)Math.Min(imageHeight, cy + (h / 2));
            packed[po + 4] = (float)score;
        }

        var converted = CvTensorOps<T>.FromDoubles(packed, new[] { ordered.Count, 5 }).AsSpan();
        for (int i = 0; i < ordered.Count; i++)
        {
            int po = i * 5;
            int c = ordered[i].Class;
            var box = new BoundingBox<T>(converted[po], converted[po + 1], converted[po + 2], converted[po + 3]);
            detections.Add(new Detection<T>(box, c, converted[po + 4], c < classNames.Count ? classNames[c] : null));
        }
        return detections;
    }
}

/// <summary>
/// Layer normalization with learnable affine parameters (gamma and beta).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
internal class LayerNorm<T> : CvParameterModule<T>
{
    private readonly INumericOperations<T> _numOps;
    private readonly int _hiddenDim;
    private readonly Tensor<T> _gamma; // Scale parameter
    private readonly Tensor<T> _beta;  // Shift parameter
    private readonly double _eps;

    /// <summary>
    /// Gets the gamma (scale) parameter for weight loading.
    /// </summary>
    public Tensor<T> Gamma => _gamma;

    /// <summary>
    /// Gets the beta (shift) parameter for weight loading.
    /// </summary>
    public Tensor<T> Beta => _beta;

    public LayerNorm(int hiddenDim, double eps = 1e-6)
    {
        _numOps = Tensors.Helpers.MathHelper.GetNumericOperations<T>();
        _hiddenDim = hiddenDim;
        _eps = eps;

        // Initialize gamma to 1 and beta to 0 (standard initialization)
        _gamma = CvTensorOps<T>.Fill(new[] { hiddenDim }, 1.0);
        _beta = CvTensorOps<T>.Fill(new[] { hiddenDim }, 0.0);
    }

    /// <summary>Loads a PyTorch <c>nn.LayerNorm</c>.</summary>
    public void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source, string prefix)
    {
        source.CopyTo(prefix + ".weight", new[] { _hiddenDim }, _gamma);
        source.CopyTo(prefix + ".bias", new[] { _hiddenDim }, _beta);
    }

    public Tensor<T> Forward(Tensor<T> x) => CvTensorOps<T>.LayerNormLastAxis(x, _gamma, _beta, _eps);

    public long GetParameterCount()
    {
        return 2 * _hiddenDim; // gamma + beta
    }

    /// <summary>
    /// Writes all parameters to a binary writer for serialization.
    /// </summary>
    public void WriteParameters(BinaryWriter writer)
    {
        writer.Write(_hiddenDim);
        writer.Write(_eps);

        CvTensorOps<T>.WriteTensorDoubles(writer, _gamma);
        CvTensorOps<T>.WriteTensorDoubles(writer, _beta);
    }

    /// <summary>
    /// Reads parameters from a binary reader for deserialization.
    /// </summary>
    public void ReadParameters(BinaryReader reader)
    {
        int hiddenDim = reader.ReadInt32();
        double eps = reader.ReadDouble();

        if (hiddenDim != _hiddenDim)
        {
            throw new InvalidOperationException(
                $"LayerNorm configuration mismatch: expected hiddenDim={_hiddenDim}, got {hiddenDim}.");
        }

        // Validate eps matches within a small tolerance for floating point comparison
        const double tolerance = 1e-12;
        if (Math.Abs(eps - _eps) > tolerance)
        {
            throw new InvalidOperationException(
                $"LayerNorm configuration mismatch: expected eps={_eps}, got {eps}.");
        }

        CvTensorOps<T>.ReadTensorDoubles(reader, _gamma);
        CvTensorOps<T>.ReadTensorDoubles(reader, _beta);
    }

    /// <inheritdoc />
    protected override IEnumerable<IParameterSource<T>?> ParameterChildren() => Array.Empty<IParameterSource<T>?>();

    /// <inheritdoc />
    protected override IEnumerable<Tensor<T>> OwnParameterTensors()
    {
        yield return _gamma;
        yield return _beta;
    }
}
