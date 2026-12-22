using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Tensors;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

using AiDotNet.Models.Parameters;

namespace AiDotNet.ComputerVision.Detection.Necks;

/// <summary>
/// Feature Pyramid Network (FPN) for multi-scale feature fusion.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> FPN creates a feature pyramid by combining features from
/// different backbone levels using a top-down pathway. High-resolution features from
/// earlier layers are enriched with semantic information from deeper layers.</para>
///
/// <para>Key features:
/// - Top-down pathway with lateral connections
/// - 1x1 lateral convolutions to match channel dimensions
/// - Simple element-wise addition for fusion
/// - A 3x3 convolution on each merged map, with no nonlinearity (Lin et al. 2017, Sec. 3)
/// - Fast and memory efficient
/// </para>
///
/// <para>Reference: Lin et al., "Feature Pyramid Networks for Object Detection", CVPR 2017</para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Feature Pyramid Networks for Object Detection",
    "https://arxiv.org/abs/1612.03144",
    Year = 2017,
    Authors = "Tsung-Yi Lin, Piotr Dollar, Ross Girshick, Kaiming He, Bharath Hariharan, Serge Belongie")]
public class FPN<T> : NeckBase<T>
{

    /// <inheritdoc />
    /// <remarks>
    /// Every weight and bias this neck holds, in the order the forward pass uses them. They live
    /// in bare tensor lists rather than layers, which is why NeckBase used to refuse a flat
    /// vector -- nothing could see them. Registering them means count, vector and restore all
    /// fold this one declaration, and WriteParameters/ReadParameters remain as the binary path.
    /// </remarks>
    protected override void RegisterComponents()
        => RegisterParameterComponent(new TensorListParameterSource<T>(
            () => _lateralWeights,
            () => _lateralBiases,
            () => _outputWeights,
            () => _outputBiases));
    private readonly int _outputChannels;
    private readonly int[] _inputChannels;
    private readonly int _numLevels;
    private readonly List<Tensor<T>> _lateralWeights;
    private readonly List<Tensor<T>> _lateralBiases;
    private readonly List<Tensor<T>> _outputWeights;
    private readonly List<Tensor<T>> _outputBiases;

    /// <inheritdoc/>
    public override string Name => "FPN";

    /// <inheritdoc/>
    public override int OutputChannels => _outputChannels;

    /// <inheritdoc/>
    public override int NumLevels => _numLevels;

    /// <summary>
    /// Creates a new Feature Pyramid Network.
    /// </summary>
    /// <param name="inputChannels">Channel counts from backbone at each level.</param>
    /// <param name="outputChannels">Output channel count for all levels (default 256).</param>
    public FPN(int[] inputChannels, int outputChannels = 256)
        : this(inputChannels, outputChannels, weightGain: 2.0)
    {
    }

    /// <summary>Creates a pyramid whose weights start uniform within sqrt(<paramref name="weightGain"/> / fan-in); torchvision's
    /// <c>kaiming_uniform_(a=1)</c> is a gain of 3.</summary>
    internal FPN(int[] inputChannels, int outputChannels, double weightGain)
    {
        _inputChannels = inputChannels;
        _outputChannels = outputChannels;
        _numLevels = inputChannels.Length;

        _lateralWeights = new List<Tensor<T>>();
        _lateralBiases = new List<Tensor<T>>();
        _outputWeights = new List<Tensor<T>>();
        _outputBiases = new List<Tensor<T>>();

        // Initialize lateral connections (1x1 conv to match channels)
        for (int i = 0; i < _numLevels; i++)
        {
            var lateralWeight = new Tensor<T>(new[] { outputChannels, inputChannels[i] });
            var lateralBias = new Tensor<T>(new[] { outputChannels });
            InitializeWeights(lateralWeight, weightGain);
            _lateralWeights.Add(lateralWeight);
            _lateralBiases.Add(lateralBias);

            // Output convolutions: 3x3 on each merged map "to reduce the aliasing effect of upsampling" (Sec. 3).
            // They were 1x1, a quarter of a 3x3's context and 2.1M parameters short on a ResNet-50 pyramid.
            var outputWeight = new Tensor<T>(new[] { outputChannels, outputChannels, 3, 3 });
            var outputBias = new Tensor<T>(new[] { outputChannels });
            InitializeWeights(outputWeight, weightGain);
            _outputWeights.Add(outputWeight);
            _outputBiases.Add(outputBias);
        }
    }

    /// <summary>
    /// Creates FPN from a configuration object.
    /// </summary>
    /// <param name="config">Neck configuration.</param>
    public FPN(NeckConfig config)
        : this(config.InputChannels, config.OutputChannels)
    {
    }

    private void InitializeWeights(Tensor<T> weights, double weightGain)
    {
        // Over the fan-in: input channels times the kernel area.
        int fanIn = weights.Length / weights.Shape[0];
        double scale = Math.Sqrt(weightGain / fanIn);
        // Drawn from the model's initialization scope (#2201). A fixed seed of 42 here ignored the configured seed and gave every same-shape tensor identical values.
        var random = AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.NextRandom();

        for (int i = 0; i < weights.Length; i++)
        {
            double val = random.NextDouble() * 2 * scale - scale;
            weights[i] = NumOps.FromDouble(val);
        }
    }

    /// <inheritdoc/>
    public override List<Tensor<T>> Forward(List<Tensor<T>> features)
    {
        ValidateFeatures(features, _inputChannels);

        // Build top-down pathway
        var lateralFeatures = new List<Tensor<T>>(_numLevels);
        var outputFeatures = new List<Tensor<T>>(_numLevels);

        // Apply lateral connections (1x1 conv)
        for (int i = 0; i < _numLevels; i++)
        {
            var lateral = Conv1x1(features[i], _lateralWeights[i], _lateralBiases[i]);
            lateralFeatures.Add(lateral);
        }

        // Top-down pathway with lateral connections
        // Start from the deepest level (smallest spatial resolution)
        Tensor<T>? deeperMerged = null;
        for (int i = _numLevels - 1; i >= 0; i--)
        {
            Tensor<T> current = lateralFeatures[i];

            // Top-down input is the MERGED map of the next deeper level (M_{i+1} in Lin et al. 2017),
            // before its smoothing conv. This used to read outputFeatures[^1] - but the list is built with
            // Insert(0, ...), so [^1] is the DEEPEST level, not the next one: every level took its
            // top-down signal from the coarsest map, the second-deepest level fed nothing, and a
            // detector reading one pyramid level (Faster/Cascade R-CNN use P3) left the other levels'
            // convs without any gradient.
            if (deeperMerged is not null)
            {
                var upsampled = Upsample2x(deeperMerged);

                // Resize if dimensions don't match exactly (due to odd sizes)
                if (upsampled.Shape[2] != current.Shape[2] || upsampled.Shape[3] != current.Shape[3])
                {
                    upsampled = ResizeToMatch(upsampled, current);
                }

                current = Add(current, upsampled);
            }

            deeperMerged = current;

            // Output convolution, linear: "there are no non-linearities in these extra layers" (Sec. 3).
            var output = Conv3x3(current, _outputWeights[i], _outputBiases[i]);
            outputFeatures.Insert(0, output);
        }

        return outputFeatures;
    }

    /// <summary>A 3x3 convolution with padding 1, through the engine so the tape records it.</summary>
    /// <summary>
    /// Loads torchvision's <c>FeaturePyramidNetwork</c>: <c>inner_blocks.i</c> and <c>layer_blocks.i</c>, finest first, whose
    /// convolutions checkpoints written before torchvision 0.13 hold directly instead of as submodule 0.
    /// </summary>
    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source)
    {
        for (int i = 0; i < _numLevels; i++)
            foreach (var (block, weight, bias, inputs, kernel) in new[]
                     {
                         ("inner_blocks", _lateralWeights[i], _lateralBiases[i], _inputChannels[i], 1),
                         ("layer_blocks", _outputWeights[i], _outputBiases[i], _outputChannels, 3),
                     })
            {
                string name = source.Contains($"{block}.{i}.0.weight") ? $"{block}.{i}.0" : $"{block}.{i}";
                source.CopyTo(name + ".weight", new[] { _outputChannels, inputs, kernel, kernel }, weight);
                source.CopyTo(name + ".bias", new[] { _outputChannels }, bias);
                Engine.InvalidatePersistentTensor(weight);
                Engine.InvalidatePersistentTensor(bias);
            }
    }

    private Tensor<T> Conv3x3(Tensor<T> input, Tensor<T> weights, Tensor<T> bias)
    {
        var output = Engine.Conv2D(input, weights, new[] { 1, 1 }, new[] { 1, 1 }, new[] { 1, 1 });
        return Engine.TensorChannelBiasAdd(output, bias);
    }

    /// <inheritdoc/>
    public override long GetParameterCount()
    {
        long count = 0;

        for (int i = 0; i < _numLevels; i++)
        {
            // Lateral weights and biases
            count += _inputChannels[i] * _outputChannels + _outputChannels;
            // Output weights (3x3) and biases
            count += _outputChannels * _outputChannels * 9 + _outputChannels;
        }

        return count;
    }

    /// <inheritdoc/>
    public override void WriteParameters(BinaryWriter writer)
    {
        // Write configuration
        writer.Write(_numLevels);
        writer.Write(_outputChannels);
        foreach (int ic in _inputChannels)
        {
            writer.Write(ic);
        }

        // Write weights
        for (int i = 0; i < _numLevels; i++)
        {
            WriteTensor(writer, _lateralWeights[i]);
            WriteTensor(writer, _lateralBiases[i]);
            WriteTensor(writer, _outputWeights[i]);
            WriteTensor(writer, _outputBiases[i]);
        }
    }

    /// <inheritdoc/>
    public override void ReadParameters(BinaryReader reader)
    {
        // Read and verify configuration
        int numLevels = reader.ReadInt32();
        int outputChannels = reader.ReadInt32();
        var inputChannels = new int[numLevels];
        for (int i = 0; i < numLevels; i++)
        {
            inputChannels[i] = reader.ReadInt32();
        }

        if (numLevels != _numLevels || outputChannels != _outputChannels)
        {
            throw new InvalidOperationException($"FPN configuration mismatch: expected {_numLevels} levels with {_outputChannels} channels, got {numLevels} levels with {outputChannels} channels.");
        }

        for (int i = 0; i < numLevels; i++)
        {
            if (inputChannels[i] != _inputChannels[i])
            {
                throw new InvalidOperationException($"FPN input channel mismatch at level {i}: expected {_inputChannels[i]}, got {inputChannels[i]}.");
            }
        }

        // Read weights
        for (int i = 0; i < _numLevels; i++)
        {
            ReadTensor(reader, _lateralWeights[i]);
            ReadTensor(reader, _lateralBiases[i]);
            ReadTensor(reader, _outputWeights[i]);
            ReadTensor(reader, _outputBiases[i]);
        }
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
