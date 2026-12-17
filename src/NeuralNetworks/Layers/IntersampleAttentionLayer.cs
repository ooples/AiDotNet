using System;
using System.Collections.Generic;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Intersample (Row) Attention for SAINT architecture.
/// </summary>
/// <remarks>
/// <para>
/// Intersample attention allows samples in a batch to attend to each other,
/// enabling the model to learn relationships between different data points.
/// This is a key innovation in SAINT that helps with semi-supervised learning.
/// </para>
/// <para>
/// <b>For Beginners:</b> While column attention looks at relationships between features
/// within a single sample, intersample attention looks at relationships between different
/// samples in the batch:
/// - Column attention: "How does age relate to income for this person?"
/// - Intersample attention: "How does this person compare to others in the batch?"
///
/// This allows the model to learn from the distribution of data, not just individual samples.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
// SAINT row attention over EMBEDDED TABULAR FIELDS: ForwardTraced reads
// [batchSize, numFeatures, embDim] off input.Shape. The middle axis is the set of table columns, named
// Other rather than Time because it has no ordering - the same choice GraphAttentionLayer makes for its
// node axis - and the trailing axis is the per-field embedding width.
// Shape-preserving on all three, and the batch axis is worth calling out: this layer attends ACROSS
// samples, so a reader could reasonably expect it to reduce or reorder them. It does not. The samples
// are the attention SEQUENCE, and attention returns one context vector per query position, so the count
// survives - the permute back (`[2, 0, 1, 3]`) restores the original arrangement, the residual
// `Engine.TensorAdd(residual, output)` forces the shape to match the input exactly, and Engine.LayerNorm
// only rescales.
// Rank 3 only: the forward pass indexes Shape[0..2] unconditionally.
// Same rank and same roles both directions, so OutputAxesFor is generated as Same on every axis.
[LayerCategory(LayerCategory.Attention)]
[LayerTask(LayerTask.AttentionComputation)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerProperty(IsTrainable = true, Cost = ComputeCost.High, TestInputShape = "2, 4, 8", TestConstructorArgs = "8, 2, 0.0")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Other, TensorAxis.Features,
    Direction = TensorLayoutDirection.Input,
    Note = "Field embeddings; attention runs across the BATCH axis over each row's concatenated fields.")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Other, TensorAxis.Features,
    Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class IntersampleAttentionLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _embeddingDim;
    private readonly int _numHeads;
    private readonly int _headDim;
    private readonly double _dropoutRate;

    // Attention projections
    private readonly FullyConnectedLayer<T> _queryProjection;
    private readonly FullyConnectedLayer<T> _keyProjection;
    private readonly FullyConnectedLayer<T> _valueProjection;
    private readonly FullyConnectedLayer<T> _outputProjection;

    // Layer normalization parameters
    [TrainableParameter(Role = PersistentTensorRole.NormalizationParams)]

    private Tensor<T> _layerNormGamma;
    [TrainableParameter(Role = PersistentTensorRole.NormalizationParams)]

    private Tensor<T> _layerNormBeta;

    // Cached values for backward pass

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

 // LayerNorm gamma and beta

    /// <summary>
    /// Initializes intersample attention.
    /// </summary>
    /// <param name="embeddingDim">Embedding dimension.</param>
    /// <param name="numHeads">Number of attention heads.</param>
    /// <param name="dropoutRate">Dropout rate for attention.</param>
    public IntersampleAttentionLayer(
        [LayerState] int embeddingDim,
        [LayerState] int numHeads = 8,
        [LayerState] double dropoutRate = 0.1)
        : base([embeddingDim], [embeddingDim])
    {
        _embeddingDim = embeddingDim;
        _numHeads = numHeads;
        _headDim = embeddingDim / numHeads;
        _dropoutRate = dropoutRate;

        // Initialize attention projections
        _queryProjection = new FullyConnectedLayer<T>(embeddingDim, (Interfaces.IActivationFunction<T>?)null);
        _keyProjection = new FullyConnectedLayer<T>(embeddingDim, (Interfaces.IActivationFunction<T>?)null);
        _valueProjection = new FullyConnectedLayer<T>(embeddingDim, (Interfaces.IActivationFunction<T>?)null);
        _outputProjection = new FullyConnectedLayer<T>(embeddingDim, (Interfaces.IActivationFunction<T>?)null);

        // Initialize layer normalization parameters
        _layerNormGamma = Tensor<T>.CreateDefault([embeddingDim], NumOps.One);
        _layerNormBeta = new Tensor<T>([embeddingDim]);

        // Register trainable parameters for tape-based autodiff
        RegisterTrainableParameter(_layerNormGamma, PersistentTensorRole.NormalizationParams);
        RegisterTrainableParameter(_layerNormBeta, PersistentTensorRole.NormalizationParams);

        // Eagerly resolve the four FullyConnectedLayer projections (embed -> embed) with a probe
        // forward. They resolve their input dim lazily on first Forward, but ParameterCount /
        // GetParameters / SetParameters and the Clone serialize→deserialize round-trip need their
        // weights materialized up front (a deserialized layer is asked for parameters before any
        // real forward pass). The probe input is discarded.
        var probe = new Tensor<T>([1, 1, embeddingDim]);
        Forward(probe);
    }

    /// <summary>
    /// Forward pass through intersample attention.
    /// </summary>
    /// <param name="input">Input tensor [batchSize, numFeatures, embeddingDim].</param>
    /// <returns>Output with intersample attention applied [batchSize, numFeatures, embeddingDim].</returns>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 3 || input.Shape[2] != _embeddingDim)
            throw new ArgumentException(
                $"Intersample attention expects [batch, features, {_embeddingDim}]; received shape [{string.Join(", ", input.Shape.ToArray())}].",
                nameof(input));

        // Registers the four projections with GetSubLayers() via the generated
        // EnsureSubLayersRegistered(); they otherwise stay invisible to every structural walker.
        EnsureInitializedFromInput(input);

        int batchSize = input.Shape[0];
        int numFeatures = input.Shape[1];
        int embDim = input.Shape[2];

        // Project Q, K, V on every (sample, feature) token. The FC projections map
        // embed -> embed over the last axis, so flatten the (sample, feature) axes to
        // apply them per token, then restore the [batch, feature, embed] shape. All
        // Engine ops, so the tape carries gradients back to the projection weights
        // (the previous per-feature manual slice copy was a tape dead-end — gradients
        // never reached _queryProjection / _keyProjection / _valueProjection).
        var flat = Engine.Reshape(input, new[] { batchSize * numFeatures, embDim });
        var q = Engine.Reshape(_queryProjection.Forward(flat), new[] { batchSize, numFeatures, embDim });
        var k = Engine.Reshape(_keyProjection.Forward(flat), new[] { batchSize, numFeatures, embDim });
        var v = Engine.Reshape(_valueProjection.Forward(flat), new[] { batchSize, numFeatures, embDim });

        // Intersample attention (SAINT, Somepalli et al. 2021, sec. 3): each row's feature embeddings are
        // concatenated into one n*d vector and attention runs across the rows over those vectors (the reference
        // code's rearrange 'b n d -> 1 b (n d)'), with the per-token projections acting block-diagonally on the
        // concatenation. This used to run n independent attentions, one per feature.
        var context = RowAttention(Engine, q, k, v, _numHeads);
        var merged = Engine.Reshape(context, new[] { batchSize * numFeatures, embDim });
        var projected = Engine.Reshape(_outputProjection.Forward(merged), new[] { batchSize, numFeatures, embDim });

        // Residual connection and layer normalization over the embedding axis.
        var output = AddResidualAndNormalize(input, projected, batchSize, numFeatures, embDim);

        return output;
    }

    /// <summary>
    /// SAINT's intersample attention on projected queries, keys and values <c>[rows, features, d]</c>: every row's
    /// <c>features * d</c> values are one token, the rows are the sequence, and the <paramref name="numHeads"/> heads
    /// split that concatenated vector into contiguous chunks of <c>features * d / numHeads</c>
    /// (einops <c>'b n (h d) -> b h n d'</c> on the concatenated row), each scaled by <c>1/sqrt(chunk)</c>.
    /// Returns the context in the same <c>[rows, features, d]</c> layout.
    /// </summary>
    internal static Tensor<T> RowAttention(IEngine engine, Tensor<T> q, Tensor<T> k, Tensor<T> v, int numHeads)
    {
        int rows = q.Shape[0];
        int width = q.Length / Math.Max(1, rows);
        if (numHeads <= 0 || width % numHeads != 0)
        {
            throw new ArgumentException(
                $"The concatenated row width ({width}) must be a positive multiple of the head count ({numHeads}).",
                nameof(numHeads));
        }

        int chunk = width / numHeads;
        Tensor<T> Heads(Tensor<T> x) => engine.Reshape(
            engine.TensorPermute(engine.Reshape(x, new[] { rows, numHeads, chunk }), new[] { 1, 0, 2 }),
            new[] { 1, numHeads, rows, chunk });

        var context = engine.ScaledDotProductAttention(
            Heads(q), Heads(k), Heads(v), mask: null, scale: 1.0 / Math.Sqrt(chunk), out _);

        // [1, heads, rows, chunk] -> [rows, heads * chunk] (the heads concatenated back) -> the input's layout
        var merged = engine.Reshape(
            engine.TensorPermute(engine.Reshape(context, new[] { numHeads, rows, chunk }), new[] { 1, 0, 2 }),
            new[] { rows, width });
        return engine.Reshape(merged, q._shape);
    }

    private Tensor<T> AddResidualAndNormalize(Tensor<T> residual, Tensor<T> output,
        int batchSize, int numFeatures, int embDim)
    {
        // Residual connection
        var result = Engine.TensorAdd(residual, output);

        // Layer normalization across the embedding dimension (last axis), one
        // normalization per (batch, feature) position. The previous manual loop
        // dispatched 3 × batchSize × numFeatures × embDim virtual NumOps calls
        // which JIT can't vectorize through IInterface<T>; Engine.LayerNorm runs
        // it as one fused op with the same semantics.
        const double epsilon = 1e-5;
        return Engine.LayerNorm(result, _layerNormGamma, _layerNormBeta, epsilon, out _, out _);
    }

    /// <summary>
    /// Updates parameters.
    /// </summary>
    public override void UpdateParameters(T learningRate)
    {
        _queryProjection.UpdateParameters(learningRate);
        _keyProjection.UpdateParameters(learningRate);
        _valueProjection.UpdateParameters(learningRate);
        _outputProjection.UpdateParameters(learningRate);
    }

    /// <summary>
    /// Persists the head count and dropout rate so the Clone serialize→deserialize round-trip
    /// can reconstruct the layer (embedding dim is recoverable from the saved shape).
    /// </summary>
    internal override Dictionary<string, string> GetMetadata()
    {
        var m = base.GetMetadata();
        var inv = System.Globalization.CultureInfo.InvariantCulture;
        m["NumHeads"] = _numHeads.ToString(inv);
        m["DropoutRate"] = _dropoutRate.ToString(inv);
        return m;
    }

    /// <summary>
    /// Resets internal state.
    /// </summary>
    public override void ResetState()
    {

        _queryProjection.ResetState();
        _keyProjection.ResetState();
        _valueProjection.ResetState();
        _outputProjection.ResetState();
    }
}
