using System.Collections.Generic;
using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// One sequential Multi-Token Prediction (MTP) module from DeepSeek-V3: it combines the previous depth's hidden states
/// with the embeddings of the tokens one step further ahead and refines them with its own causal Transformer block,
/// producing the representation from which the shared output head predicts one additional future token.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically <see cref="float"/> or <see cref="double"/>).</typeparam>
/// <remarks>
/// <para>
/// DeepSeek-V3 (Section 2.2) chains <c>D</c> MTP modules after the main model. Module <c>k</c> takes, for each position
/// <c>i</c>, the depth <c>k - 1</c> representation <c>h_i^{k-1}</c> (the main model's final hidden state for
/// <c>k = 1</c>) and the embedding of token <c>t_{i+k}</c>, and computes
/// <c>h'_i^k = M_k [RMSNorm(h_i^{k-1}); RMSNorm(Emb(t_{i+k}))]</c> with a projection <c>M_k</c> of shape
/// <c>[2d, d]</c>, then <c>h^k = TRM_k(h'^k)</c> with a causal Transformer block. The shared output head maps
/// <c>h_i^k</c> to the distribution over token <c>t_{i+k+1}</c>. The embedding layer and output head are shared with the
/// main model; this layer holds only the module's own parameters (the two RMSNorm scales, <c>M_k</c> and <c>TRM_k</c>).
/// </para>
/// <para>
/// <c>TRM_k</c> here is a pre-normalization causal block: <c>x = x + Attention(RMSNorm(x))</c> (multi-head, causal mask)
/// followed by <c>x = x + W_down(SiLU(W_gate RMSNorm(x)) * W_up RMSNorm(x))</c>.
/// </para>
/// <para>
/// Inputs: either the two streams as separate tensors (<c>Forward(hidden, embedding)</c>, each
/// <c>[sequence, d]</c> or <c>[batch, sequence, d]</c>), or one tensor whose last axis is the concatenation
/// <c>[hidden; embedding]</c> of width <c>2d</c>. The output is <c>[.., sequence, d]</c>. In knowledge distillation the
/// modules are created and attached automatically from
/// <c>KnowledgeDistillationOptions.MultiTokenLookaheadSteps</c>; they are training-only and are removed from the
/// exported model unless <c>DiscardAuxiliaryHeadsOnExport</c> is false.
/// </para>
/// <para><b>Reference:</b> DeepSeek-AI, "DeepSeek-V3 Technical Report", Section 2.2 (Multi-Token Prediction),
/// arXiv:2412.19437 (2024).</para>
/// <example>
/// <code>
/// var module = new MultiTokenPredictionHeadLayer&lt;float&gt;(modelDimension: 64, numHeads: 4);
/// var hidden = new Tensor&lt;float&gt;(new[] { 2, 8, 64 });      // h^{k-1} for 8 positions
/// var nextEmbedding = new Tensor&lt;float&gt;(new[] { 2, 8, 64 }); // Emb(t_{i+k}) for the same positions
/// var refined = module.Forward(hidden, nextEmbedding);            // [2, 8, 64], fed to the shared output head
/// </code>
/// </example>
/// </remarks>
[LayerCategory(LayerCategory.Attention)]
[LayerTask(LayerTask.SequenceModeling)]
[LayerProperty(IsTrainable = true, ChangesShape = true, TestInputShape = "4, 16", TestConstructorArgs = "8, 2")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    BatchOptional = true, Direction = TensorLayoutDirection.Input,
    Note = "The concatenation [h^{k-1}; Emb(t_{i+k})] of width 2d, or two separate inputs of width d.")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    BatchOptional = true, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class MultiTokenPredictionHeadLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _modelDimension;
    private readonly int _fusedDimension;
    private readonly int _numHeads;
    private readonly int _feedForwardDimension;
    private readonly double _epsilon;

    [SubLayerInput("_modelDimension")]
    private readonly RMSNormalizationLayer<T> _hiddenNorm;
    [SubLayerInput("_modelDimension")]
    private readonly RMSNormalizationLayer<T> _embeddingNorm;
    [SubLayerInput("_fusedDimension")]
    private readonly BiasFreeLinearLayer<T> _projection;
    [SubLayerInput("_modelDimension")]
    private readonly RMSNormalizationLayer<T> _attentionNorm;
    [SubLayerInput("1, _modelDimension")]
    private readonly MultiHeadAttentionLayer<T> _attention;
    [SubLayerInput("_modelDimension")]
    private readonly RMSNormalizationLayer<T> _feedForwardNorm;
    [SubLayerInput("_modelDimension")]
    private readonly BiasFreeLinearLayer<T> _gate;
    [SubLayerInput("_modelDimension")]
    private readonly BiasFreeLinearLayer<T> _up;
    [SubLayerInput("_feedForwardDimension")]
    private readonly BiasFreeLinearLayer<T> _down;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <summary>
    /// Initializes a new instance of the <see cref="MultiTokenPredictionHeadLayer{T}"/> class.
    /// </summary>
    /// <param name="modelDimension">The model width <c>d</c> shared with the main model's hidden states and embeddings.</param>
    /// <param name="numHeads">Attention heads of the module's causal Transformer block; must divide <paramref name="modelDimension"/>.</param>
    /// <param name="feedForwardDimension">Hidden width of the block's SwiGLU feed-forward; 0 (default) uses <c>4 * d</c>.</param>
    /// <param name="epsilon">RMSNorm epsilon (default <c>1e-6</c>).</param>
    public MultiTokenPredictionHeadLayer(
        [LayerState] int modelDimension,
        [LayerState] int numHeads = 1,
        [LayerState] int feedForwardDimension = 0,
        [LayerState] double epsilon = 1e-6)
        : base(new[] { -1, 2 * modelDimension }, new[] { -1, modelDimension })
    {
        if (modelDimension <= 0)
            throw new ArgumentOutOfRangeException(nameof(modelDimension), modelDimension, "Model dimension must be positive.");
        if (numHeads <= 0 || modelDimension % numHeads != 0)
            throw new ArgumentOutOfRangeException(nameof(numHeads), numHeads, "numHeads must be positive and divide modelDimension.");
        if (feedForwardDimension < 0)
            throw new ArgumentOutOfRangeException(nameof(feedForwardDimension), feedForwardDimension, "Feed-forward dimension cannot be negative.");
        if (!(epsilon > 0.0) || double.IsInfinity(epsilon))
            throw new ArgumentOutOfRangeException(nameof(epsilon), epsilon, "Epsilon must be finite and positive.");

        _modelDimension = modelDimension;
        _fusedDimension = 2 * modelDimension;
        _numHeads = numHeads;
        _feedForwardDimension = feedForwardDimension > 0 ? feedForwardDimension : 4 * modelDimension;
        _epsilon = epsilon;

        _hiddenNorm = new RMSNormalizationLayer<T>(modelDimension, epsilon);
        _embeddingNorm = new RMSNormalizationLayer<T>(modelDimension, epsilon);
        _projection = new BiasFreeLinearLayer<T>(_fusedDimension, modelDimension);
        _attentionNorm = new RMSNormalizationLayer<T>(modelDimension, epsilon);
        _attention = new MultiHeadAttentionLayer<T>(
            numHeads, modelDimension / numHeads, activationFunction: new IdentityActivation<T>())
        {
            UseCausalMask = true,
        };
        _feedForwardNorm = new RMSNormalizationLayer<T>(modelDimension, epsilon);
        _gate = new BiasFreeLinearLayer<T>(modelDimension, _feedForwardDimension);
        _up = new BiasFreeLinearLayer<T>(modelDimension, _feedForwardDimension);
        _down = new BiasFreeLinearLayer<T>(_feedForwardDimension, modelDimension);

        foreach (var layer in SubLayers()) RegisterSubLayer(layer);
    }

    /// <summary>The model width <c>d</c>.</summary>
    internal int ModelDimension => _modelDimension;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        var features = new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_modelDimension));
        return inputRank switch
        {
            2 => [new OutputAxisContract(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)), features],
            3 =>
            [
                new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
                new OutputAxisContract(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
                features,
            ],
            _ => null,
        };
    }

    /// <inheritdoc />
    /// <remarks>The single input is the concatenation <c>[h^{k-1}; Emb(t_{i+k})]</c> along its last axis (width <c>2d</c>).</remarks>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (input.Rank < 2 || input.Shape[input.Rank - 1] != _fusedDimension)
        {
            throw new ArgumentException(
                $"Expected [sequence, {_fusedDimension}] or [batch, sequence, {_fusedDimension}] (hidden state and next-token "
                + $"embedding concatenated), got [{string.Join(", ", input.Shape.ToArray())}].",
                nameof(input));
        }

        var hidden = Engine.TensorNarrow(input, input.Rank - 1, 0, _modelDimension);
        var embedding = Engine.TensorNarrow(input, input.Rank - 1, _modelDimension, _modelDimension);
        return ForwardCore(hidden, embedding);
    }

    /// <inheritdoc />
    /// <remarks>Expects the hidden states <c>h^{k-1}</c> and the next-token embeddings <c>Emb(t_{i+k})</c>, both of width <c>d</c>.</remarks>
    protected override Tensor<T> ForwardTracedMany(params Tensor<T>[] inputs)
    {
        if (inputs is null) throw new ArgumentNullException(nameof(inputs));
        if (inputs.Length == 1) return ForwardTraced(inputs[0]);
        if (inputs.Length != 2)
            throw new ArgumentException($"Expected the hidden states and the next-token embeddings, got {inputs.Length} inputs.", nameof(inputs));
        return ForwardCore(inputs[0], inputs[1]);
    }

    private Tensor<T> ForwardCore(Tensor<T> hidden, Tensor<T> embedding)
    {
        if (hidden is null) throw new ArgumentNullException(nameof(hidden));
        if (embedding is null) throw new ArgumentNullException(nameof(embedding));
        int rank = hidden.Rank;
        if (rank < 2 || rank > 3 || hidden.Shape[rank - 1] != _modelDimension)
        {
            throw new ArgumentException(
                $"Expected hidden states [sequence, {_modelDimension}] or [batch, sequence, {_modelDimension}], got "
                + $"[{string.Join(", ", hidden.Shape.ToArray())}].",
                nameof(hidden));
        }

        if (embedding.Rank != rank || embedding.Length != hidden.Length || embedding.Shape[rank - 1] != _modelDimension
            || embedding.Shape[rank - 2] != hidden.Shape[rank - 2])
        {
            throw new ArgumentException(
                $"Next-token embeddings [{string.Join(", ", embedding.Shape.ToArray())}] must match the hidden states "
                + $"[{string.Join(", ", hidden.Shape.ToArray())}].",
                nameof(embedding));
        }

        int batch = rank == 3 ? hidden.Shape[0] : 1;
        int sequence = hidden.Shape[rank - 2];
        var shape3D = new[] { batch, sequence, _modelDimension };
        var h = rank == 3 ? hidden : Engine.Reshape(hidden, shape3D);
        var e = rank == 3 ? embedding : Engine.Reshape(embedding, shape3D);

        // h' = M_k [RMSNorm(h); RMSNorm(Emb)]
        var fused = Engine.TensorConcatenate(new[] { _hiddenNorm.Forward(h), _embeddingNorm.Forward(e) }, 2);
        var x = _projection.Forward(fused);

        // TRM_k: pre-norm causal self-attention, then a SwiGLU feed-forward, each with a residual.
        x = Engine.TensorAdd(x, _attention.Forward(_attentionNorm.Forward(x)));
        var normed = _feedForwardNorm.Forward(x);
        var gated = Engine.TensorMultiply(Engine.Swish(_gate.Forward(normed)), _up.Forward(normed));
        x = Engine.TensorAdd(x, _down.Forward(gated));

        return rank == 3 ? x : Engine.Reshape(x, new[] { sequence, _modelDimension });
    }

    private IEnumerable<LayerBase<T>> SubLayers()
    {
        yield return _hiddenNorm;
        yield return _embeddingNorm;
        yield return _projection;
        yield return _attentionNorm;
        yield return _attention;
        yield return _feedForwardNorm;
        yield return _gate;
        yield return _up;
        yield return _down;
    }

    /// <inheritdoc />
    public override void ClearGradients()
    {
        base.ClearGradients();
        foreach (var layer in SubLayers()) layer.ClearGradients();
    }

    /// <inheritdoc />
    public override void UpdateParameters(T learningRate)
    {
        foreach (var layer in SubLayers()) layer.UpdateParameters(learningRate);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        foreach (var layer in SubLayers()) layer.ResetState();
    }

    /// <summary>Persists the constructor arguments so deserialization can rebuild the sub-layers before loading weights.</summary>
    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        var invariant = System.Globalization.CultureInfo.InvariantCulture;
        metadata["ModelDimension"] = _modelDimension.ToString(invariant);
        metadata["NumHeads"] = _numHeads.ToString(invariant);
        metadata["FeedForwardDimension"] = _feedForwardDimension.ToString(invariant);
        metadata["Epsilon"] = _epsilon.ToString("R", invariant);
        return metadata;
    }
}
