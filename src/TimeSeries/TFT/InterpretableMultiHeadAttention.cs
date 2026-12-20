using AiDotNet.Tensors;
using AiDotNet.Tensors.Engines;

namespace AiDotNet.TimeSeries.TFT;

/// <summary>
/// Interpretable multi-head attention of the Temporal Fusion Transformer (Lim et al. 2021, Eq. 14-16), as
/// pytorch-forecasting's <c>InterpretableMultiHeadAttention</c> computes it.
/// </summary>
/// <remarks>
/// <para>
/// Each head h has its own query and key projections, but every head shares ONE value projection W_V, and the head
/// outputs are averaged (not concatenated) before the output projection W_H:
/// <c>InterpretableMultiHead(Q, K, V) = W_H · mean_h(Attention(Q W_Q^h, K W_K^h, V W_V))</c>. Because the value
/// projection is shared, the head-averaged attention weights describe the whole layer, which is what makes them
/// interpretable.
/// </para>
/// <para>
/// Parameters, in <see cref="GetTrainableParameters"/> order, stored [out, in] as <c>nn.Linear</c> stores them:
/// W_Q [d, d] (the per-head <c>q_layers</c> weights stacked head-major) and its bias [d], W_K and its bias likewise,
/// W_V [d/heads, d] and its bias, and W_H [d, d/heads] without bias. Dropout (when the caller supplies it) is applied
/// to every head's output and to the projected output, as in the reference.
/// </para>
/// </remarks>
internal partial class InterpretableMultiHeadAttention<T> : AiDotNet.Interfaces.IParameterSource<T>
{
    private static IEngine Engine => AiDotNetEngine.Current;

    private readonly int _modelDim;
    private readonly int _numHeads;
    private readonly int _headDim;

    [AiDotNet.Attributes.TrainableParameter]
    private readonly Tensor<T> _queryWeight; // [d, d]
    [AiDotNet.Attributes.TrainableParameter]
    private readonly Tensor<T> _queryBias;   // [d]
    [AiDotNet.Attributes.TrainableParameter]
    private readonly Tensor<T> _keyWeight;   // [d, d]
    [AiDotNet.Attributes.TrainableParameter]
    private readonly Tensor<T> _keyBias;     // [d]
    [AiDotNet.Attributes.TrainableParameter]
    private readonly Tensor<T> _valueWeight; // [d / heads, d], shared by every head
    [AiDotNet.Attributes.TrainableParameter]
    private readonly Tensor<T> _valueBias;   // [d / heads]
    [AiDotNet.Attributes.TrainableParameter]
    private readonly Tensor<T> _outputWeight; // [d, d / heads]

    public InterpretableMultiHeadAttention(int modelDim, int numHeads, int? seed = null)
    {
        if (modelDim <= 0) throw new ArgumentOutOfRangeException(nameof(modelDim), "The model dimension must be positive.");
        if (numHeads <= 0 || modelDim % numHeads != 0)
            throw new ArgumentException($"The model dimension ({modelDim}) must be a positive multiple of the heads ({numHeads}).", nameof(numHeads));

        _modelDim = modelDim;
        _numHeads = numHeads;
        _headDim = modelDim / numHeads;
        var random = RandomHelper.CreateSeededRandom(seed ?? 42);

        // Xavier-uniform weights and zero biases (the reference's init_weights).
        _queryWeight = XavierUniform(_modelDim, _modelDim, _headDim, random);
        _queryBias = new Tensor<T>([_modelDim]);
        _keyWeight = XavierUniform(_modelDim, _modelDim, _headDim, random);
        _keyBias = new Tensor<T>([_modelDim]);
        _valueWeight = XavierUniform(_headDim, _modelDim, _headDim, random);
        _valueBias = new Tensor<T>([_headDim]);
        _outputWeight = XavierUniform(_modelDim, _headDim, _modelDim, random);
    }

    /// <summary>
    /// Self-attention over a flattened <c>[batch * seq, d]</c> input, returning <c>[batch * seq, d]</c>. Fully
    /// tape-differentiable.
    /// </summary>
    /// <param name="input">The rows, sequence-major within each batch element.</param>
    /// <param name="batch">The batch size.</param>
    /// <param name="seq">The sequence length.</param>
    /// <param name="dropout">Dropout applied to each head's output and to the result; null for none.</param>
    /// <param name="causal">
    /// True (the TFT's decoder masking, Lim et al. 2021, Sec. 4.5) lets position i attend only to positions j &lt;= i;
    /// false attends to every position, as pytorch-forecasting's module does when its caller passes no mask.
    /// </param>
    public Tensor<T> Forward(Tensor<T> input, int batch, int seq, Func<Tensor<T>, Tensor<T>>? dropout = null, bool causal = true)
    {
        int nh = _numHeads, hd = _headDim;

        // [B*S, d] -> [B, heads, S, hd]; the shared values [B*S, hd] -> [B, 1, S, hd], broadcast over the heads.
        var q = Engine.TensorPermute(Engine.Reshape(Linear(input, _queryWeight, _queryBias), [batch, seq, nh, hd]), [0, 2, 1, 3]);
        var k = Engine.TensorPermute(Engine.Reshape(Linear(input, _keyWeight, _keyBias), [batch, seq, nh, hd]), [0, 2, 1, 3]);
        var v = Engine.TensorBroadcastTo(
            Engine.Reshape(Linear(input, _valueWeight, _valueBias), [batch, 1, seq, hd]), [batch, nh, seq, hd]);

        // Decoder masking (Lim et al. 2021, Sec. 4.5): position i attends only to positions j <= i. The additive causal
        // mask gives every later key a weight of exactly zero after the softmax; the attention was unmasked (#3089).
        // The mask belongs to the caller (pytorch-forecasting passes it into the module), so the unmasked module still
        // matches the reference's mask=None output.
        Tensor<T> heads;
        if (causal)
        {
            var scores = Engine.TensorMultiplyScalar(
                Engine.TensorMatMul(q, Engine.TensorPermute(k, [0, 1, 3, 2])), MathHelper.GetNumericOperations<T>().FromDouble(1.0 / Math.Sqrt(hd)));
            scores = Engine.TensorAdd(scores,
                Engine.TensorBroadcastTo(AiDotNet.ComputerVision.CvTensorOps<T>.CausalMask(seq, seq), [batch, nh, seq, seq]));
            heads = Engine.TensorMatMul(Engine.Softmax(scores, -1), v);
        }
        else
        {
            heads = Engine.ScaledDotProductAttention<T>(q, k, v, mask: null, scale: 1.0 / Math.Sqrt(hd), out _);
        }

        if (dropout is not null) heads = dropout(heads);

        // Average the heads ([B, heads, S, hd] -> [B, S, hd]) and project back to d.
        var averaged = Engine.Reshape(Engine.ReduceMean(heads, [1], keepDims: false), [batch * seq, hd]);
        var output = Linear(averaged, _outputWeight, null);
        return dropout is null ? output : dropout(output);
    }

    /// <summary>Total number of trainable values (every tensor of <see cref="GetTrainableParameters"/>).</summary>
    public long ParameterCount
    {
        get
        {
            long n = 0;
            foreach (var p in GetTrainableParameters()) n += p.Length;
            return n;
        }
    }

    /// <summary>The trainable values flattened in <see cref="GetTrainableParameters"/> order.</summary>
    public Vector<T> GetParameters()
    {
        var data = new T[ParameterCount];
        int offset = 0;
        foreach (var p in GetTrainableParameters())
        {
            var src = p.IsContiguous ? p : p.Contiguous();
            src.AsSpan().CopyTo(data.AsSpan(offset, p.Length));
            offset += p.Length;
        }
        return new Vector<T>(data);
    }

    /// <summary>Writes <paramref name="parameters"/> back in <see cref="GetParameters"/> order.</summary>
    public void SetParameters(Vector<T> parameters)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        if (parameters.Length != ParameterCount)
            throw new ArgumentException(
                $"Expected {ParameterCount} parameters, got {parameters.Length}.", nameof(parameters));
        int offset = 0;
        foreach (var p in GetTrainableParameters())
        {
            parameters.AsSpan().Slice(offset, p.Length).CopyTo(p.AsWritableSpan());
            p.IncrementVersion();
            offset += p.Length;
        }
    }

    public IEnumerable<Tensor<T>> GetTrainableParameters()
    {
        yield return _queryWeight;
        yield return _queryBias;
        yield return _keyWeight;
        yield return _keyBias;
        yield return _valueWeight;
        yield return _valueBias;
        yield return _outputWeight;
    }

    // Row-wise affine map: x[N, in] · W[out, in]^T + b[out] -> [N, out].
    private static Tensor<T> Linear(Tensor<T> x, Tensor<T> weight, Tensor<T>? bias)
    {
        int outSize = weight.Shape[0];
        var result = Engine.TensorMatMul(x, Engine.TensorTranspose(weight));
        if (bias != null)
            result = Engine.TensorAdd(result, Engine.Reshape(bias, [1, outSize]));
        return result;
    }

    // U(-a, a) with a = sqrt(6 / (fanIn + fanOut)), torch.nn.init.xavier_uniform_ on one nn.Linear of fanOut outputs
    // (the stacked per-head query / key weights each have head-dim fan-out).
    private static Tensor<T> XavierUniform(int rows, int cols, int fanOut, Random random)
    {
        double bound = Math.Sqrt(6.0 / (cols + fanOut));
        var draws = Tensor<double>.CreateRandom(random, rows, cols);
        return Engine.TensorSubtractScalar(Engine.TensorMultiplyScalar(draws, 2.0 * bound), bound).Cast<T>();
    }
}
