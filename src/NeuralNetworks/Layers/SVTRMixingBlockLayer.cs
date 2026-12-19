using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>SVTR local/global component-mixing block with the released model's pre-normalization and MLP.</summary>
/// <typeparam name="T">The numeric type used for tensor values and trainable parameters.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Local mixing lets each visual token attend to nearby text strokes,
/// while global mixing lets later blocks connect the full word. The residual MLP then refines each
/// token without changing the image-token grid.</para>
/// <para><b>Reference:</b> Du et al., "SVTR: Scene Text Recognition with a Single Visual Model",
/// IJCAI 2022.</para>
/// </remarks>
[LayerCategory(LayerCategory.Transformer)]
[LayerTask(LayerTask.SequenceModeling)]
[LayerProperty(IsTrainable = true, Cost = ComputeCost.High, TestInputShape = "1, 8, 8", TestConstructorArgs = "8, 2, 2, 4, 4, 2")]
[ElementWiseShape(Note = "Attention and MLP residuals preserve the token grid and hidden width.")]
public partial class SVTRMixingBlockLayer<T> : LayerBase<T>
{
    private readonly int _hiddenSize;
    private readonly int _numHeads;
    private readonly int _height;
    private readonly int _width;
    private readonly int _windowHeight;
    private readonly int _windowWidth;
    private readonly bool _local;
    private readonly double _dropPathRate;
    private long _dropPathForwardCounter;

    /// <inheritdoc />
    internal override long? StochasticDrawCounter
    {
        get => System.Threading.Interlocked.Read(ref _dropPathForwardCounter);
        set => System.Threading.Interlocked.Exchange(ref _dropPathForwardCounter, value ?? 0L);
    }
    private readonly LayerNormalizationLayer<T> _norm1;
    private readonly DenseLayer<T> _query;
    private readonly DenseLayer<T> _key;
    private readonly DenseLayer<T> _value;
    private readonly DenseLayer<T> _output;
    private readonly LayerNormalizationLayer<T> _norm2;
    private readonly DenseLayer<T> _mlpUp;
    private readonly DenseLayer<T> _mlpDown;
    private bool[]? _localMaskPlane;
    private readonly object _localMaskLock = new();

    private ILayer<T>[] ParameterLayers =>
        [_norm1, _query, _key, _value, _output, _norm2, _mlpUp, _mlpDown];

    public bool UsesLocalMixing => _local;
    public bool UsesPreNormalization => true;
    public int HiddenSize => _hiddenSize;
    public int NumHeads => _numHeads;
    public int GridHeight => _height;
    public int GridWidth => _width;
    public int WindowHeight => _windowHeight;
    public int WindowWidth => _windowWidth;
    public double DropPathRate => _dropPathRate;
    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <summary>
    /// The mixer's softmax attention map from the last inference forward, first batch item:
    /// <c>[heads, tokens, tokens]</c>. Null before one has run. Not serialized.
    /// </summary>
    internal Tensor<T>? LastAttentionWeights { get; private set; }

    public SVTRMixingBlockLayer(
        int hiddenSize, int numHeads, int height, int width,
        int windowHeight = 7, int windowWidth = 11, bool local = true,
        double dropPathRate = 0.0)
        : base([height * width, hiddenSize], [height * width, hiddenSize])
    {
        if (hiddenSize <= 0 || numHeads <= 0 || hiddenSize % numHeads != 0)
            throw new ArgumentException("hiddenSize must be positive and divisible by numHeads.");
        if (height <= 0 || width <= 0) throw new ArgumentOutOfRangeException(nameof(height));
        _hiddenSize = hiddenSize;
        _numHeads = numHeads;
        _height = height;
        _width = width;
        _windowHeight = windowHeight;
        _windowWidth = windowWidth;
        _local = local;
        if (dropPathRate < 0 || dropPathRate >= 1)
            throw new ArgumentOutOfRangeException(nameof(dropPathRate));
        _dropPathRate = dropPathRate;

        _norm1 = new LayerNormalizationLayer<T>(hiddenSize);
        _query = new DenseLayer<T>(hiddenSize, new IdentityActivation<T>() as IActivationFunction<T>);
        _key = new DenseLayer<T>(hiddenSize, new IdentityActivation<T>() as IActivationFunction<T>);
        _value = new DenseLayer<T>(hiddenSize, new IdentityActivation<T>() as IActivationFunction<T>);
        _output = new DenseLayer<T>(hiddenSize, new IdentityActivation<T>() as IActivationFunction<T>);
        _norm2 = new LayerNormalizationLayer<T>(hiddenSize);
        _mlpUp = new DenseLayer<T>(hiddenSize * 4, new GELUActivation<T>() as IActivationFunction<T>);
        _mlpDown = new DenseLayer<T>(hiddenSize, new IdentityActivation<T>() as IActivationFunction<T>);
        foreach (var layer in ParameterLayers) RegisterSubLayer(layer);
    }

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        bool unbatched = input.Rank == 2;
        var x = unbatched ? Engine.Reshape(input, [1, input.Shape[0], input.Shape[1]]) : input;
        if (x.Rank != 3 || x.Shape[1] != _height * _width || x.Shape[2] != _hiddenSize)
            throw new ArgumentException(
                $"Expected [B,{_height * _width},{_hiddenSize}], got [{string.Join(",", input.Shape)}].",
                nameof(input));

        int batch = x.Shape[0];
        int sequence = x.Shape[1];
        int headDim = _hiddenSize / _numHeads;
        // PaddleOCR's released SVTR-Tiny configuration sets `prenorm: false`, but the
        // corresponding implementation branch is x + mixer(norm1(x)) followed by
        // x + mlp(norm2(x)). Preserve that observable computation rather than the
        // misleading option name.
        var normalized = _norm1.Forward(x);
        var flat = Engine.Reshape(normalized, [batch * sequence, _hiddenSize]);
        var q = ProjectHeads(_query.Forward(flat), batch, sequence, headDim);
        var k = ProjectHeads(_key.Forward(flat), batch, sequence, headDim);
        var v = ProjectHeads(_value.Forward(flat), batch, sequence, headDim);
        Tensor<bool>? mask = _local ? GetLocalMask(batch) : null;
        var attended = Engine.ScaledDotProductAttention(
            q, k, v, mask, 1.0 / Math.Sqrt(headDim), out var attentionWeights);
        if (!IsTrainingMode && attentionWeights is not null && attentionWeights.Length == batch * _numHeads * sequence * sequence)
        {
            using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            {
                LastAttentionWeights = Engine.Reshape(
                    Engine.TensorSlice(Engine.Reshape(attentionWeights, [batch, _numHeads, sequence, sequence]),
                        [0, 0, 0, 0], [1, _numHeads, sequence, sequence]),
                    [_numHeads, sequence, sequence]).Clone();
            }
        }
        attended = Engine.TensorPermute(attended, [0, 2, 1, 3]).Contiguous();
        attended = Engine.Reshape(attended, [batch * sequence, _hiddenSize]);
        attended = _output.Forward(attended);
        attended = Engine.Reshape(attended, [batch, sequence, _hiddenSize]);
        var residual = Engine.TensorAdd(x, DropPath(attended, batch));

        var mlpInput = _norm2.Forward(residual);
        var mlpFlat = Engine.Reshape(mlpInput, [batch * sequence, _hiddenSize]);
        var mlp = _mlpDown.Forward(_mlpUp.Forward(mlpFlat));
        mlp = Engine.Reshape(mlp, [batch, sequence, _hiddenSize]);
        var result = Engine.TensorAdd(residual, DropPath(mlp, batch));
        return unbatched ? Engine.Reshape(result, [sequence, _hiddenSize]) : result;
    }

    private Tensor<T> ProjectHeads(Tensor<T> projected, int batch, int sequence, int headDim)
    {
        var shaped = Engine.Reshape(projected, [batch, sequence, _numHeads, headDim]);
        return Engine.TensorPermute(shaped, [0, 2, 1, 3]);
    }

    private Tensor<bool> GetLocalMask(int batch)
    {
        int sequence = _height * _width;
        var plane = System.Threading.Volatile.Read(ref _localMaskPlane);
        if (plane is null)
        {
            lock (_localMaskLock)
            {
                plane = _localMaskPlane;
                if (plane is null)
                {
                    // Boolean geometry mask (not numeric data), row-major [query, key].
                    plane = new bool[sequence * sequence];
                    int radiusY = _windowHeight / 2;
                    int radiusX = _windowWidth / 2;
                    for (int query = 0; query < sequence; query++)
                    {
                        int qy = query / _width;
                        int qx = query % _width;
                        for (int key = 0; key < sequence; key++)
                        {
                            int ky = key / _width;
                            int kx = key % _width;
                            plane[query * sequence + key] = Math.Abs(qy - ky) <= radiusY &&
                                Math.Abs(qx - kx) <= radiusX;
                        }
                    }
                    System.Threading.Volatile.Write(ref _localMaskPlane, plane);
                }
            }
        }

        // The engine currently requires concrete batch/head mask axes. Replicate the cached
        // geometry plane without recomputing the spatial-neighborhood predicate.
        int planeLength = sequence * sequence;
        var data = new bool[batch * _numHeads * planeLength];
        for (int slice = 0; slice < batch * _numHeads; slice++)
            Array.Copy(plane, 0, data, slice * planeLength, planeLength);
        return new Tensor<bool>(data, [batch, _numHeads, sequence, sequence]);
    }

    private Tensor<T> DropPath(Tensor<T> branch, int batch)
    {
        if (_dropPathRate <= 0.0 || !IsTrainingMode) return branch;
        double keepProbability = 1.0 - _dropPathRate;
        T scale = NumOps.FromDouble(1.0 / keepProbability);
        int sampleSize = branch.Length / batch;
        // The mask is a per-step draw, so a compiled training plan refills it before every replay. The seed comes
        // from RandomSeed and a counter that advances per fill: once per eager forward and once per replay alike.
        var mask = AiDotNet.Training.CompiledStepRandom<T>.Draw(branch.Shape.ToArray(), m =>
        {
            long counter = System.Threading.Interlocked.Increment(ref _dropPathForwardCounter);
            var random = StochasticDrawSeed(unchecked((ulong)counter)) is int drawSeed
                ? RandomHelper.CreateSeededRandom(drawSeed)
                : RandomHelper.CreateSecureRandom();
            var span = m.AsWritableSpan();
            for (int b = 0; b < batch; b++)
                span.Slice(b * sampleSize, sampleSize).Fill(random.NextDouble() < _dropPathRate ? NumOps.Zero : scale);
        });
        return Engine.TensorMultiply(branch, mask);
    }

    private Vector<T> Concatenate(Func<ILayer<T>, Vector<T>> selector)
    {
        var parts = ParameterLayers.Select(selector).ToArray();
        var result = new T[parts.Sum(part => part.Length)];
        int offset = 0;
        foreach (var part in parts)
        {
            part.AsSpan().CopyTo(result.AsSpan(offset, part.Length));
            offset += part.Length;
        }
        return new Vector<T>(result);
    }

    /// <inheritdoc />
    public override void UpdateParameters(T learningRate)
    {
        foreach (var layer in ParameterLayers) layer.UpdateParameters(learningRate);
    }

    /// <inheritdoc />
    public override void ClearGradients()
    {
        base.ClearGradients();
        foreach (var layer in ParameterLayers) layer.ClearGradients();
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        foreach (var layer in ParameterLayers) layer.ResetState();
    }

    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        metadata["HiddenSize"] = _hiddenSize.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["NumHeads"] = _numHeads.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["Height"] = _height.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["Width"] = _width.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["WindowHeight"] = _windowHeight.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["WindowWidth"] = _windowWidth.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["Local"] = _local.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["DropPathRate"] = _dropPathRate.ToString(System.Globalization.CultureInfo.InvariantCulture);
        return metadata;
    }
}
