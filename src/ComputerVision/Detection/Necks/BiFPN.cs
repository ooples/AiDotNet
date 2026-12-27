using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Tensors;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

using AiDotNet.Models.Parameters;
using AiDotNet.ComputerVision.Detection.Backbones;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.ComputerVision.Detection.Necks;

/// <summary>
/// Bidirectional Feature Pyramid Network (BiFPN) with weighted feature fusion.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> BiFPN improves upon FPN and PANet by using learnable
/// weights for feature fusion. Instead of simply adding features, it learns how
/// much each input feature should contribute to the fused output.</para>
///
/// <para>Key features:
/// - Bidirectional (top-down + bottom-up) feature flow
/// - Learnable weights for weighted feature fusion
/// - Fast normalized fusion with softmax
/// - Used in EfficientDet for state-of-the-art detection
/// </para>
///
/// <para>Reference: Tan et al., "EfficientDet: Scalable and Efficient Object Detection", CVPR 2020</para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("EfficientDet: Scalable and Efficient Object Detection",
    "https://arxiv.org/abs/1911.09070",
    Year = 2020,
    Authors = "Mingxing Tan, Ruoming Pang, Quoc V. Le")]
public partial class BiFPN<T> : NeckBase<T>, INonParameterBufferSource<T>
{

    /// <inheritdoc />
    /// <remarks>
    /// Every trainable tensor this neck holds, in the order the forward pass uses them: the lateral projections, then
    /// each repeat's node convolutions and fast-normalized-fusion weights, then the node batch norms (scale and
    /// shift; their running statistics are saved beside the parameters).
    /// </remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(new TensorListParameterSource<T>(
            () => _lateralWeights,
            () => _lateralBiases,
            () => _topDownDepthwise,
            () => _topDownPointwise,
            () => _topDownPointwiseBiases,
            () => _bottomUpDepthwise,
            () => _bottomUpPointwise,
            () => _bottomUpPointwiseBiases,
            // The learnable fast-normalized-fusion weights, flattened from their per-node lists.
            () => _topDownFusionWeights.SelectMany(level => level).ToList(),
            () => _bottomUpFusionWeights.SelectMany(level => level).ToList(),
            // Each node batch norm's scale and shift only. Registering the layers themselves exposed their whole
            // flat surface, which also carries the running mean and variance, so the vector disagreed with
            // GetParameterCount and handed the statistics to the optimizer. NonParameterBuffers hands those to the model to save.
            () => _topDownNorms.Concat(_bottomUpNorms)
                .SelectMany(norm => new[] { norm.GetGamma(), norm.GetBeta() }).ToList()));
    }

    /// <summary>The node batch norms' running statistics.</summary>
    IEnumerable<Tensor<T>> INonParameterBufferSource<T>.NonParameterBuffers()
        => _topDownNorms.Concat(_bottomUpNorms).SelectMany(norm => new[] { norm.GetRunningMean(), norm.GetRunningVariance() });

    private protected override IEnumerable<Tensor<T>> BuffersOutsideParameters()
        => ((INonParameterBufferSource<T>)this).NonParameterBuffers();

    private readonly int _outputChannels;
    private readonly int[] _inputChannels;
    private readonly int _numLevels;
    private readonly int _numRepeats;
    private readonly double _epsilon;

    // Lateral connections
    private readonly List<Tensor<T>> _lateralWeights;
    private readonly List<Tensor<T>> _lateralBiases;

    // Top-down nodes, (_numLevels - 1) per repeat, indexed repeat * (_numLevels - 1) + node. Each node is a 3x3
    // depthwise conv, a 1x1 pointwise conv and a batch norm (Tan et al. 2020, Sec. 3.3), with its own fusion weights.
    private readonly List<List<Tensor<T>>> _topDownFusionWeights;
    private readonly List<Tensor<T>> _topDownDepthwise;
    private readonly List<Tensor<T>> _topDownPointwise;
    private readonly List<Tensor<T>> _topDownPointwiseBiases;
    private readonly List<BatchNormalizationLayer<T>> _topDownNorms;

    // Bottom-up nodes, (_numLevels - 1) per repeat, indexed the same way.
    private readonly List<List<Tensor<T>>> _bottomUpFusionWeights;
    private readonly List<Tensor<T>> _bottomUpDepthwise;
    private readonly List<Tensor<T>> _bottomUpPointwise;
    private readonly List<Tensor<T>> _bottomUpPointwiseBiases;
    private readonly List<BatchNormalizationLayer<T>> _bottomUpNorms;

    /// <inheritdoc/>
    public override string Name => $"BiFPN-{_numRepeats}x";

    /// <inheritdoc/>
    public override int OutputChannels => _outputChannels;

    /// <inheritdoc/>
    public override int NumLevels => _numLevels;

    /// <summary>
    /// Creates a new Bidirectional Feature Pyramid Network.
    /// </summary>
    /// <param name="inputChannels">Channel counts from backbone at each level.</param>
    /// <param name="outputChannels">Output channel count for all levels (default 256).</param>
    /// <param name="numRepeats">Number of stacked BiFPN layers (D_bifpn, default 3); each has its own weights.</param>
    public BiFPN(int[] inputChannels, int outputChannels = 256, int numRepeats = 3)
    {
        if (inputChannels is null) throw new ArgumentNullException(nameof(inputChannels));
        if (inputChannels.Length < 2)
            throw new ArgumentException("BiFPN fuses at least two pyramid levels.", nameof(inputChannels));
        if (outputChannels <= 0) throw new ArgumentOutOfRangeException(nameof(outputChannels));
        if (numRepeats <= 0) throw new ArgumentOutOfRangeException(nameof(numRepeats));
        _inputChannels = inputChannels;
        _outputChannels = outputChannels;
        _numLevels = inputChannels.Length;
        _numRepeats = numRepeats;
        _epsilon = 1e-4;

        _lateralWeights = new List<Tensor<T>>();
        _lateralBiases = new List<Tensor<T>>();
        _topDownFusionWeights = new List<List<Tensor<T>>>();
        _topDownDepthwise = new List<Tensor<T>>();
        _topDownPointwise = new List<Tensor<T>>();
        _topDownPointwiseBiases = new List<Tensor<T>>();
        _topDownNorms = new List<BatchNormalizationLayer<T>>();
        _bottomUpFusionWeights = new List<List<Tensor<T>>>();
        _bottomUpDepthwise = new List<Tensor<T>>();
        _bottomUpPointwise = new List<Tensor<T>>();
        _bottomUpPointwiseBiases = new List<Tensor<T>>();
        _bottomUpNorms = new List<BatchNormalizationLayer<T>>();

        // Arm the per-layer initialization seed scope before building any BatchNormalizationLayer or drawing
        // initial weights: BiFPN is a standalone public neck (not built inside another armed model, unlike
        // YOLO's necks on NeckBase) and takes no explicit seed, so it resets to the ambient seed or unseeded.
        LayerInitializationSeedScope.ResetForModelConstruction(null);

        InitializeWeightsForNetwork();
    }

    /// <summary>
    /// Creates BiFPN from a configuration object.
    /// </summary>
    /// <param name="config">Neck configuration.</param>
    public BiFPN(NeckConfig config)
        : this(config.InputChannels, config.OutputChannels)
    {
    }

    private void InitializeWeightsForNetwork()
    {
        // Drawn from the model's initialization scope (#2201). A fixed seed of 42 here ignored the configured seed and gave every same-shape tensor identical values.
        var random = AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.NextRandom();

        // Lateral connections (only before the first repeat)
        for (int i = 0; i < _numLevels; i++)
        {
            var lateralWeight = new Tensor<T>(new[] { _outputChannels, _inputChannels[i] });
            var lateralBias = new Tensor<T>(new[] { _outputChannels });
            InitializeHeUniform(lateralWeight, random);
            _lateralWeights.Add(lateralWeight);
            _lateralBiases.Add(lateralBias);
        }

        // EfficientDet stacks D_bifpn INDEPENDENT BiFPN layers (Tan et al. 2020, Sec. 3.3 and 4.2): every repeat owns
        // its nodes and fusion weights. They used to be created once and shared by every repeat.
        for (int repeat = 0; repeat < _numRepeats; repeat++)
        {
            // Top-down nodes (every level except the deepest): current lateral + upsampled deeper level.
            for (int i = 0; i < _numLevels - 1; i++)
            {
                _topDownFusionWeights.Add(CreateFusionWeights(2));
                AddNode(_topDownDepthwise, _topDownPointwise, _topDownPointwiseBiases, _topDownNorms, random);
            }

            // Bottom-up nodes (every level except the finest). Every intermediate node fuses THREE inputs (the
            // downsampled output below, this level's top-down intermediate, and this level's input) and only the top
            // node fuses two, having no top-down node above it - the EfficientDet BiFPN topology.
            for (int i = 1; i < _numLevels; i++)
            {
                int numInputs = (i == _numLevels - 1) ? 2 : 3;
                _bottomUpFusionWeights.Add(CreateFusionWeights(numInputs));
                AddNode(_bottomUpDepthwise, _bottomUpPointwise, _bottomUpPointwiseBiases, _bottomUpNorms, random);
            }
        }
    }

    private static List<Tensor<T>> CreateFusionWeights(int count)
    {
        var weights = new List<Tensor<T>>(count);
        for (int j = 0; j < count; j++)
        {
            weights.Add(CvTensorOps<T>.Fill(new[] { 1 }, 1.0)); // Initialize to equal contribution
        }

        return weights;
    }

    private void AddNode(List<Tensor<T>> depthwise, List<Tensor<T>> pointwise, List<Tensor<T>> pointwiseBiases,
        List<BatchNormalizationLayer<T>> norms, Random random)
    {
        var dw = new Tensor<T>(new[] { _outputChannels, 1, 3, 3 });
        InitializeHeUniform(dw, random);
        depthwise.Add(dw);
        var pw = new Tensor<T>(new[] { _outputChannels, _outputChannels });
        InitializeHeUniform(pw, random);
        pointwise.Add(pw);
        pointwiseBiases.Add(new Tensor<T>(new[] { _outputChannels }));
        // EfficientDet's batch norm: momentum 0.99 on the running value (PyTorch momentum 0.01), epsilon 1e-3.
        var norm = new BatchNormalizationLayer<T>(_outputChannels, epsilon: 1e-3, momentum: 0.99);
        norm.SetTrainingMode(IsTrainingMode);
        norms.Add(norm);
    }

    /// <summary>
    /// One BiFPN node after fusion, as in the EfficientDet reference (google/automl <c>efficientdet</c>
    /// <c>FNode</c> with the default act-conv-bn pattern): Swish on the fused input, then the 3x3 depthwise conv,
    /// the 1x1 pointwise conv and batch norm.
    /// </summary>
    private Tensor<T> ApplyNode(Tensor<T> fused, Tensor<T> depthwise, Tensor<T> pointwise, Tensor<T> pointwiseBias,
        BatchNormalizationLayer<T> norm)
    {
        var dw = Engine.DepthwiseConv2D(ApplySwish(fused), depthwise, new[] { 1, 1 }, new[] { 1, 1 });
        var pw = Conv1x1(dw, pointwise, pointwiseBias);
        return norm.Forward(pw);
    }

    /// <inheritdoc/>
    public override void SetTrainingMode(bool training)
    {
        base.SetTrainingMode(training);
        // Null only if a base constructor calls this before the fields are assigned.
        if (_topDownNorms is null || _bottomUpNorms is null) return;
        foreach (var norm in _topDownNorms) norm.SetTrainingMode(training);
        foreach (var norm in _bottomUpNorms) norm.SetTrainingMode(training);
    }

    /// <inheritdoc/>
    public override List<Tensor<T>> Forward(List<Tensor<T>> features)
    {
        ValidateFeatures(features, _inputChannels);

        // Apply lateral connections to get initial pyramid features
        var pyramidFeatures = new List<Tensor<T>>();
        for (int i = 0; i < _numLevels; i++)
        {
            var lateral = Conv1x1(features[i], _lateralWeights[i], _lateralBiases[i]);
            pyramidFeatures.Add(lateral);
        }

        // Apply the stacked BiFPN layers, each with its own weights
        var current = pyramidFeatures;
        for (int repeat = 0; repeat < _numRepeats; repeat++)
        {
            current = ApplyBiFPNBlock(current, repeat);
        }

        return current;
    }

    private List<Tensor<T>> ApplyBiFPNBlock(List<Tensor<T>> inputs, int repeat)
    {
        int nodeBase = repeat * (_numLevels - 1);

        // Phase 1: Top-down pathway
        var topDownOutputs = new List<Tensor<T>>(_numLevels);

        // Deepest level passes through unchanged
        topDownOutputs.Add(inputs[_numLevels - 1]);

        // Process from second-deepest to highest resolution
        for (int i = _numLevels - 2; i >= 0; i--)
        {
            var current = inputs[i];
            var deeper = topDownOutputs[0]; // Most recent output (deeper level)

            // Upsample deeper level
            var upsampled = Upsample2x(deeper);
            if (upsampled.Shape[2] != current.Shape[2] || upsampled.Shape[3] != current.Shape[3])
            {
                upsampled = ResizeToMatch(upsampled, current);
            }

            int node = nodeBase + (_numLevels - 2 - i);
            var fused = FastNormalizedFusion(new List<Tensor<T>> { current, upsampled }, _topDownFusionWeights[node]);
            var output = ApplyNode(fused, _topDownDepthwise[node], _topDownPointwise[node],
                _topDownPointwiseBiases[node], _topDownNorms[node]);

            topDownOutputs.Insert(0, output);
        }

        // Phase 2: Bottom-up pathway
        var bottomUpOutputs = new List<Tensor<T>>(_numLevels);

        // Highest resolution passes through
        bottomUpOutputs.Add(topDownOutputs[0]);

        // Process from second-highest to lowest resolution
        for (int i = 1; i < _numLevels; i++)
        {
            var topDownOutput = topDownOutputs[i];
            var shallower = bottomUpOutputs[i - 1]; // Previous bottom-up output

            // Downsample shallower level
            var downsampled = Downsample2x(shallower);
            if (downsampled.Shape[2] != topDownOutput.Shape[2] || downsampled.Shape[3] != topDownOutput.Shape[3])
            {
                downsampled = ResizeToMatch(downsampled, topDownOutput);
            }

            // Build input list for fusion
            var fusionInputs = new List<Tensor<T>> { topDownOutput, downsampled };

            // For intermediate levels, also include original input
            if (i < _numLevels - 1)
            {
                fusionInputs.Add(inputs[i]);
            }

            int node = nodeBase + (i - 1);
            var fused = FastNormalizedFusion(fusionInputs, _bottomUpFusionWeights[node]);
            var output = ApplyNode(fused, _bottomUpDepthwise[node], _bottomUpPointwise[node],
                _bottomUpPointwiseBiases[node], _bottomUpNorms[node]);

            bottomUpOutputs.Add(output);
        }

        return bottomUpOutputs;
    }

    /// <summary>
    /// Fast normalized fusion with learned weights.
    /// </summary>
    /// <remarks>
    /// Implements: output = sum(w_i * x_i) / (sum(w_i) + epsilon)
    /// where w_i = ReLU(w_i) to ensure non-negative weights.
    /// </remarks>
    private Tensor<T> FastNormalizedFusion(List<Tensor<T>> inputs, List<Tensor<T>> weights)
    {
        if (inputs.Count != weights.Count)
        {
            throw new ArgumentException("Number of inputs must match number of weights");
        }

        // Fast normalized fusion (EfficientDet): out = sum_i relu(w_i) / (eps + sum_j relu(w_j)) * x_i.
        // The fusion weights are LEARNABLE; this used to read them out as doubles, so they received
        // no gradient and never moved from their initial values. Every step is an engine op now.
        var relu = new Tensor<T>[weights.Count];
        relu[0] = Engine.ReLU(weights[0]);
        var denominator = Engine.TensorAddScalar(relu[0], NumOps.FromDouble(_epsilon));
        for (int i = 1; i < weights.Count; i++)
        {
            relu[i] = Engine.ReLU(weights[i]);
            denominator = Engine.TensorAdd(denominator, relu[i]);
        }

        var dims = new int[inputs[0].Shape.Length];
        for (int d = 0; d < dims.Length; d++)
        {
            dims[d] = inputs[0].Shape[d];
        }

        Tensor<T>? result = null;
        for (int i = 0; i < inputs.Count; i++)
        {
            var coefficient = Engine.TensorDivide(relu[i], denominator);
            var scaled = Engine.TensorMultiply(
                inputs[i],
                Engine.TensorBroadcastTo(Engine.Reshape(coefficient, OnesShape(dims.Length)), dims));
            result = result is null ? scaled : Engine.TensorAdd(result, scaled);
        }

        return result ?? throw new ArgumentException("At least one input is required.", nameof(inputs));
    }

    private static int[] OnesShape(int rank)
    {
        var shape = new int[rank];
        for (int d = 0; d < rank; d++)
        {
            shape[d] = 1;
        }

        return shape;
    }

    /// <inheritdoc/>
    public override long GetParameterCount()
    {
        long count = 0;

        // Lateral connections
        for (int i = 0; i < _numLevels; i++)
        {
            count += (long)_inputChannels[i] * _outputChannels + _outputChannels;
        }

        // Every node: 3x3 depthwise (9C), pointwise with bias (C*C + C), batch norm scale and shift (2C).
        long node = 9L * _outputChannels + (long)_outputChannels * _outputChannels + 3L * _outputChannels;
        long perRepeat = 0;
        for (int i = 0; i < _numLevels - 1; i++)
        {
            perRepeat += 2 + node; // top-down: two fusion weights
        }

        for (int i = 1; i < _numLevels; i++)
        {
            perRepeat += ((i == _numLevels - 1) ? 2 : 3) + node; // bottom-up
        }

        // Each repeat owns its weights.
        return count + perRepeat * _numRepeats;
    }

    /// <inheritdoc/>
    public override void WriteParameters(BinaryWriter writer)
    {
        // Write configuration
        writer.Write(_numLevels);
        writer.Write(_outputChannels);
        writer.Write(_numRepeats);
        foreach (int ic in _inputChannels)
        {
            writer.Write(ic);
        }

        // Write lateral connections
        for (int i = 0; i < _numLevels; i++)
        {
            WriteTensor(writer, _lateralWeights[i]);
            WriteTensor(writer, _lateralBiases[i]);
        }

        for (int node = 0; node < _topDownNorms.Count; node++)
        {
            WriteNode(writer, _topDownFusionWeights[node], _topDownDepthwise[node], _topDownPointwise[node],
                _topDownPointwiseBiases[node], _topDownNorms[node]);
        }

        for (int node = 0; node < _bottomUpNorms.Count; node++)
        {
            WriteNode(writer, _bottomUpFusionWeights[node], _bottomUpDepthwise[node], _bottomUpPointwise[node],
                _bottomUpPointwiseBiases[node], _bottomUpNorms[node]);
        }
    }

    private void WriteNode(BinaryWriter writer, List<Tensor<T>> fusionWeights, Tensor<T> depthwise,
        Tensor<T> pointwise, Tensor<T> pointwiseBias, BatchNormalizationLayer<T> norm)
    {
        writer.Write(fusionWeights.Count);
        foreach (var fusionWeight in fusionWeights)
        {
            WriteTensor(writer, fusionWeight);
        }

        WriteTensor(writer, depthwise);
        WriteTensor(writer, pointwise);
        WriteTensor(writer, pointwiseBias);
        BackboneSerialization.WriteLayerParameters(writer, norm);
    }

    /// <inheritdoc/>
    public override void ReadParameters(BinaryReader reader)
    {
        // Read and verify configuration
        int numLevels = reader.ReadInt32();
        int outputChannels = reader.ReadInt32();
        int numRepeats = reader.ReadInt32();
        var inputChannels = new int[numLevels];
        for (int i = 0; i < numLevels; i++)
        {
            inputChannels[i] = reader.ReadInt32();
        }

        if (numLevels != _numLevels || outputChannels != _outputChannels || numRepeats != _numRepeats)
        {
            throw new InvalidOperationException($"BiFPN configuration mismatch: expected {_numLevels} levels, {_outputChannels} channels, {_numRepeats} repeats; got {numLevels} levels, {outputChannels} channels, {numRepeats} repeats.");
        }

        for (int i = 0; i < numLevels; i++)
        {
            if (inputChannels[i] != _inputChannels[i])
            {
                throw new InvalidOperationException($"BiFPN input channel mismatch at level {i}: expected {_inputChannels[i]}, got {inputChannels[i]}.");
            }
        }

        // Read lateral connections
        for (int i = 0; i < _numLevels; i++)
        {
            ReadTensor(reader, _lateralWeights[i]);
            ReadTensor(reader, _lateralBiases[i]);
        }

        for (int node = 0; node < _topDownNorms.Count; node++)
        {
            ReadNode(reader, _topDownFusionWeights[node], _topDownDepthwise[node], _topDownPointwise[node],
                _topDownPointwiseBiases[node], _topDownNorms[node], "top-down", node);
        }

        for (int node = 0; node < _bottomUpNorms.Count; node++)
        {
            ReadNode(reader, _bottomUpFusionWeights[node], _bottomUpDepthwise[node], _bottomUpPointwise[node],
                _bottomUpPointwiseBiases[node], _bottomUpNorms[node], "bottom-up", node);
        }
    }

    private void ReadNode(BinaryReader reader, List<Tensor<T>> fusionWeights, Tensor<T> depthwise,
        Tensor<T> pointwise, Tensor<T> pointwiseBias, BatchNormalizationLayer<T> norm, string pathway, int node)
    {
        int fusionCount = reader.ReadInt32();
        if (fusionCount != fusionWeights.Count)
        {
            throw new InvalidOperationException($"BiFPN {pathway} fusion weight count mismatch at node {node}.");
        }

        foreach (var fusionWeight in fusionWeights)
        {
            ReadTensor(reader, fusionWeight);
        }

        ReadTensor(reader, depthwise);
        ReadTensor(reader, pointwise);
        ReadTensor(reader, pointwiseBias);
        BackboneSerialization.ReadLayerParameters(reader, norm);
    }

    private void WriteTensor(BinaryWriter writer, Tensor<T> tensor)
    {
        writer.Write(tensor.Rank);
        foreach (int dim in tensor._shape)
        {
            writer.Write(dim);
        }
        for (int i = 0; i < tensor.Length; i++)
        {
            writer.Write(NumOps.ToDouble(tensor[i]));
        }
    }

    private void ReadTensor(BinaryReader reader, Tensor<T> tensor)
    {
        int rank = reader.ReadInt32();
        if (rank != tensor.Rank)
        {
            throw new InvalidOperationException($"Tensor rank mismatch: expected {tensor.Rank}, got {rank}.");
        }
        for (int i = 0; i < rank; i++)
        {
            int dim = reader.ReadInt32();
            if (dim != tensor.Shape[i])
            {
                throw new InvalidOperationException($"Tensor shape mismatch at dimension {i}: expected {tensor.Shape[i]}, got {dim}.");
            }
        }
        for (int i = 0; i < tensor.Length; i++)
        {
            tensor[i] = NumOps.FromDouble(reader.ReadDouble());
        }
    }

    private Tensor<T> ResizeToMatch(Tensor<T> source, Tensor<T> target)
        // Nearest neighbour, src = min(dst * in / out, in - 1), through tape-visible index gathers.
        => CvTensorOps<T>.ResizeNearest(source, target.Shape[2], target.Shape[3]);

    /// <summary>
    /// Elementwise Swish, delegated to the engine.
    /// </summary>
    /// <remarks>
    /// This was a scalar loop that read each element out to <c>double</c> and wrote a fresh
    /// tensor. Arithmetically identical, but it severed the autodiff tape: the gradient chain
    /// stopped here, so every trainable layer UPSTREAM of this call received no gradient and
    /// silently never trained. The engine op records itself on the tape.
    /// </remarks>
    private Tensor<T> ApplySwish(Tensor<T> x) => Engine.Swish(x);

    /// <summary>
    /// Copies every element from <paramref name="src"/> into <paramref name="dst"/> in
    /// native <typeparamref name="T"/> arithmetic. Both tensors must share the same shape.
    /// </summary>
    private static void CopyTensorInto(Tensor<T> src, Tensor<T> dst)
    {
        if (src.Rank != dst.Rank || src.Length != dst.Length)
        {
            throw new InvalidOperationException(
                $"DeepCopy tensor shape mismatch: src=[{string.Join(",", src._shape)}], " +
                $"dst=[{string.Join(",", dst._shape)}].");
        }
        for (int i = 0; i < src.Rank; i++)
        {
            if (src._shape[i] != dst._shape[i])
            {
                throw new InvalidOperationException(
                    $"DeepCopy tensor shape mismatch at axis {i}: src=[{string.Join(",", src._shape)}], " +
                    $"dst=[{string.Join(",", dst._shape)}].");
            }
        }
        src.AsSpan().CopyTo(dst.AsWritableSpan());
    }
}
