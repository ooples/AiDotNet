using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.SelfSupervisedLearning.Losses;
using AiDotNet.Tensors.Engines;

namespace AiDotNet.SelfSupervisedLearning;

/// <summary>
/// A projector head without batch normalization: MoCo v2's two-layer head, and the DINO head that iBOT shares.
/// </summary>
/// <typeparam name="T">The numeric type used for computations.</typeparam>
/// <remarks>
/// <para>
/// MoCo v2 (arXiv:2003.04297, Sec. 3): linear, ReLU, linear. DINO (arXiv:2104.14294, Sec. 3.1 and Appendix C;
/// <c>DINOHead</c> in the authors' vision_transformer.py): three linear layers with GELU between them, down to a
/// bottleneck that is L2-normalized, then a weight-normalized linear layer without bias to the output scores. The
/// magnitudes of that last layer stay 1 (<c>norm_last_layer</c>), so only its directions are learned.
/// </para>
/// <para><b>For Beginners:</b> A small network between the encoder and the loss. It is used only while training.</para>
/// </remarks>
internal sealed class UnnormalizedProjector<T> : IProjectorHead<T>, AiDotNet.Models.Parameters.IParameterChunkSource<T>, AiDotNet.Models.Parameters.IParameterLayoutSource
{
    private static IEngine Engine => AiDotNetEngine.Current;

    // Weights are [in, out], biases [out].
    private readonly Tensor<T>[] _weights;
    private readonly Tensor<T>[] _biases;

    // [out, bottleneck]: one row per output score, normalized to length 1 in the forward.
    private readonly Tensor<T>? _directions;
    private readonly bool _gelu;
    private readonly int _hiddenDim;

    private UnnormalizedProjector(int[] widths, int? directions, bool gelu, Func<int, double> weightDeviation, int? seed)
    {
        foreach (int width in widths)
            if (width <= 0) throw new ArgumentOutOfRangeException(nameof(widths), width, "Every layer needs a positive width.");
        if (directions is <= 0) throw new ArgumentOutOfRangeException(nameof(directions), directions, "The head needs a positive output width.");

        var random = seed.HasValue ? RandomHelper.CreateSeededRandom(seed.Value) : RandomHelper.Shared;
        InputDimension = widths[0];
        OutputDimension = directions ?? widths[widths.Length - 1];
        _hiddenDim = widths[1];
        _gelu = gelu;
        _weights = new Tensor<T>[widths.Length - 1];
        _biases = new Tensor<T>[widths.Length - 1];
        for (int i = 0; i < _weights.Length; i++)
        {
            _weights[i] = Gaussian(widths[i], widths[i + 1], weightDeviation(widths[i]), random);
            _biases[i] = new Tensor<T>(new[] { widths[i + 1] });
        }

        if (directions is { } outputs)
            _directions = Gaussian(outputs, widths[widths.Length - 1], 1.0, random);
    }

    /// <summary>MoCo v2's head: linear, ReLU, linear.</summary>
    internal static UnnormalizedProjector<T> MoCoV2(int inputDim, int hiddenDim, int outputDim, int? seed) =>
        new(new[] { inputDim, hiddenDim, outputDim }, null, gelu: false, fanIn => Math.Sqrt(2.0 / fanIn), seed);

    /// <summary>
    /// The DINO head. Its weights start from a normal distribution of deviation 0.02, as in the authors' code.
    /// </summary>
    internal static UnnormalizedProjector<T> Dino(int inputDim, int hiddenDim, int bottleneckDim, int outputDim, int? seed) =>
        new(new[] { inputDim, hiddenDim, hiddenDim, bottleneckDim }, outputDim, gelu: true, _ => 0.02, seed);

    /// <inheritdoc />
    public int InputDimension { get; }

    /// <inheritdoc />
    public int OutputDimension { get; }

    /// <inheritdoc />
    public int? HiddenDimension => _hiddenDim;

    /// <inheritdoc />
    public long ParameterCount => GetTrainableTensors().Sum(tensor => (long)tensor.Length);

    IEnumerable<AiDotNet.Models.Parameters.ParameterChunk<T>> AiDotNet.Models.Parameters.IParameterChunkSource<T>.GetParameterStateChunks()
        => ProjectorParameterTransfer<T>.StateChunks(this);

    IReadOnlyList<AiDotNet.Models.Parameters.ParameterSlotDescriptor> AiDotNet.Models.Parameters.IParameterLayoutSource.GetParameterLayout()
        => ProjectorParameterTransfer<T>.Layout(this);

    /// <inheritdoc />
    public Tensor<T> Project(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));

        var x = input;
        for (int i = 0; i < _weights.Length; i++)
        {
            if (i > 0) x = _gelu ? Engine.GELU(x) : Engine.ReLU(x);
            x = Engine.TensorAdd(Engine.TensorMatMul(x, _weights[i]), Engine.Reshape(_biases[i], new[] { 1, _biases[i].Length }));
        }

        return _directions is null
            ? x
            : Engine.TensorMatMul(
                ObjectiveOps.L2NormalizeRows(x), Engine.TensorTranspose(ObjectiveOps.L2NormalizeRows(_directions)));
    }

    /// <inheritdoc />
    public IReadOnlyList<Tensor<T>> GetTrainableTensors()
    {
        var tensors = new List<Tensor<T>>();
        for (int i = 0; i < _weights.Length; i++)
        {
            tensors.Add(_weights[i]);
            tensors.Add(_biases[i]);
        }

        if (_directions is not null) tensors.Add(_directions);
        return tensors;
    }

    /// <inheritdoc />
    public Vector<T> GetParameters()
    {
        var blocks = GetTrainableTensors();
        var all = new Vector<T>(ParameterCountHelper.ToFlatVectorSize(ParameterCount));
        int offset = 0;
        foreach (var block in blocks)
        {
            block.Contiguous().AsSpan().CopyTo(all.AsWritableSpan().Slice(offset, block.Length));
            offset += block.Length;
        }

        return all;
    }

    /// <inheritdoc />
    /// <remarks>Written into the live tensors, so an optimizer keyed by tensor reference keeps its state.</remarks>
    public void SetParameters(Vector<T> parameters)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        if (parameters.Length != ParameterCount)
            throw new ArgumentException($"Expected {ParameterCount} parameters; got {parameters.Length}.", nameof(parameters));

        int offset = 0;
        foreach (var block in GetTrainableTensors())
        {
            parameters.AsSpan().Slice(offset, block.Length).CopyTo(block.AsWritableSpan());
            offset += block.Length;
        }
    }

    /// <inheritdoc />
    public Vector<T> GetParameterGradients() => throw new NotSupportedException(
        "This projector keeps no gradients: record Project on a GradientTape and differentiate GetTrainableTensors().");

    /// <inheritdoc />
    public void ClearGradients()
    {
    }

    /// <inheritdoc />
    /// <remarks>The head computes the same in both modes.</remarks>
    public void SetTrainingMode(bool isTraining)
    {
    }

    /// <inheritdoc />
    public void Reset()
    {
    }

    private static Tensor<T> Gaussian(int rows, int columns, double deviation, Random random)
    {
        var values = new double[checked(rows * columns)];
        for (int i = 0; i < values.Length; i++) values[i] = random.NextGaussian() * deviation;
        return new Tensor<double>(values, new[] { rows, columns }).Cast<T>();
    }
}
