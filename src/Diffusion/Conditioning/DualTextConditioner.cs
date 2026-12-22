using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Tensors.Engines;

namespace AiDotNet.Diffusion.Conditioning;

/// <summary>
/// The text conditioning of FLUX.1: a CLIP and a T5 encoder read the same prompt.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The transformer attends to T5's states. CLIP's final state at the end of the text, without CLIP's projection, is the pooled
/// text that steers every block. <see cref="EncodeText"/> keeps it with the states it returns, so a noise predictor finds it
/// there. Each row of token ids holds CLIP's ids, then T5's, as <see cref="Tokenize"/> returns them. The padding is encoded too.
/// </para>
/// <para>
/// <b>For Beginners:</b> CLIP knows what a prompt looks like as a picture, and T5 understands its wording in detail. FLUX uses
/// CLIP for the overall idea and T5 for the details.
/// </para>
/// </remarks>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
public class DualTextConditioner<T> : IConditioningModule<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>
    /// The CLIP text encoder providing pooled and sequence embeddings.
    /// </summary>
    private readonly CLIPTextConditioner<T> _clipEncoder;

    /// <summary>
    /// The T5 text encoder providing high-dimensional sequence embeddings.
    /// </summary>
    private readonly T5TextConditioner<T> _t5Encoder;

    // The T5 tokens of a prompt.
    private readonly int _t5Length;

    /// <summary>
    /// Gets the combined context dimension (T5 embedding dimension for cross-attention).
    /// </summary>
    public int EmbeddingDimension => _t5Encoder.EmbeddingDimension;

    /// <inheritdoc />
    public ConditioningType ConditioningType => ConditioningType.MultiModal;

    /// <summary>
    /// Gets whether this module produces pooled output (yes, from CLIP).
    /// </summary>
    public bool ProducesPooledOutput => true;

    /// <summary>
    /// Gets the number of T5 tokens, which is the length of the text states.
    /// </summary>
    public int MaxSequenceLength => _t5Length;

    /// <summary>
    /// Gets the CLIP encoder's embedding dimension (for pooled embeddings).
    /// </summary>
    public int CLIPEmbeddingDimension => _clipEncoder.EmbeddingDimension;

    /// <summary>
    /// Gets the T5 encoder's embedding dimension (for cross-attention).
    /// </summary>
    public int T5EmbeddingDimension => _t5Encoder.EmbeddingDimension;

    /// <summary>
    /// Initializes the conditioning module from its two encoders.
    /// </summary>
    /// <param name="clipEncoder">The CLIP encoder (ViT-L/14 in FLUX.1).</param>
    /// <param name="t5Encoder">The T5 encoder (T5-XXL).</param>
    /// <example>
    /// <code>
    /// var conditioner = new DualTextConditioner&lt;float&gt;(
    ///     new CLIPTextConditioner&lt;float&gt;(clipTokenizer, options: new CLIPTextConditionerOptions { Variant = CLIPVariant.ViTL14 }),
    ///     new T5TextConditioner&lt;float&gt;(t5Tokenizer, options: new T5TextConditionerOptions { Variant = T5Variant.XXL }));
    /// </code>
    /// </example>
    public DualTextConditioner(
        CLIPTextConditioner<T> clipEncoder,
        T5TextConditioner<T> t5Encoder)
    {
        _clipEncoder = clipEncoder ?? throw new ArgumentNullException(nameof(clipEncoder));
        _t5Encoder = t5Encoder ?? throw new ArgumentNullException(nameof(t5Encoder));
        _t5Length = t5Encoder.MaxSequenceLength;
    }

    internal DualTextConditioner(CLIPTextConditioner<T> clipEncoder, T5TextConditioner<T> t5Encoder, int t5Length)
        : this(clipEncoder, t5Encoder)
    {
        _t5Length = t5Length;
    }

    /// <summary>This conditioner with prompts of <paramref name="t5Length"/> T5 tokens. It shares the encoders.</summary>
    internal DualTextConditioner<T> With(int t5Length) =>
        t5Length == _t5Length ? this : new DualTextConditioner<T>(_clipEncoder, _t5Encoder, t5Length);

    private static IEngine Engine => AiDotNetEngine.Current;

    /// <inheritdoc />
    public Tensor<T> Encode(Tensor<T> input) => EncodeText(input);

    /// <inheritdoc />
    /// <param name="tokenIds">The ids <see cref="Tokenize"/> returns: CLIP's and T5's in each row.</param>
    /// <param name="attentionMask">Null, or a mask that hides nothing: FLUX.1 encodes the padding too.</param>
    /// <returns>T5's states <c>[batch, T5 length, T5 width]</c>, which <see cref="GetPooledEmbedding"/> knows the pooled text of.</returns>
    public Tensor<T> EncodeText(Tensor<T> tokenIds, Tensor<T>? attentionMask = null)
    {
        Guard.NotNull(tokenIds);
        if (attentionMask is not null && attentionMask.ToArray().Any(value => NumOps.Equals(value, NumOps.Zero)))
            throw new NotSupportedException("FLUX.1 has no text mask: its transformer reads the padding tokens too. Pass no mask.");
        int clipLength = _clipEncoder.MaxSequenceLength;
        var ids = tokenIds.Rank == 1 ? Engine.Reshape(tokenIds, new[] { 1, tokenIds.Length }) : tokenIds;
        if (ids.Rank != 2 || ids.Shape[1] <= clipLength)
            throw new ArgumentException(
                $"EncodeText needs the {clipLength} CLIP token ids and then the T5 ids of Tokenize in each row; got " +
                $"[{string.Join(", ", tokenIds.Shape.ToArray())}].", nameof(tokenIds));
        return Join(Engine.TensorNarrow(ids, 1, 0, clipLength), Engine.TensorNarrow(ids, 1, clipLength, ids.Shape[1] - clipLength)).Sequence;
    }

    private (Tensor<T> Sequence, Tensor<T> Pooled) Join(Tensor<T> clipIds, Tensor<T> t5Ids)
    {
        var pooled = _clipEncoder.GetUnprojectedPooledEmbedding(_clipEncoder.EncodeText(clipIds), clipIds);
        var sequence = _t5Encoder.EncodeText(t5Ids);
        PooledText<T>.Attach(sequence, pooled);
        return (sequence, pooled);
    }

    private (Tensor<T> Sequence, Tensor<T> Pooled) EncodeTexts(string[] texts) =>
        Join(_clipEncoder.TokenizeBatch(texts), _t5Encoder.TokenizeBatch(texts, _t5Length));

    /// <summary>
    /// Encodes text using both CLIP and T5 encoders.
    /// </summary>
    /// <param name="text">The text prompt to encode.</param>
    /// <returns>T5's states and CLIP's pooled text.</returns>
    public (Tensor<T> SequenceEmbeddings, Tensor<T> PooledEmbedding) EncodeDual(string text) => EncodeTexts(new[] { text });

    /// <summary>CLIP's pooled text for a sequence this conditioner returned.</summary>
    /// <param name="sequenceEmbeddings">The result of <see cref="EncodeText"/>, not a copy of it: T5's states hold no CLIP
    /// state to pool.</param>
    /// <returns>The pooled text <c>[batch, CLIP width]</c>.</returns>
    public Tensor<T> GetPooledEmbedding(Tensor<T> sequenceEmbeddings)
    {
        Guard.NotNull(sequenceEmbeddings);
        return PooledText<T>.For(sequenceEmbeddings)
            ?? throw new ArgumentException(
                "Only a sequence returned by this conditioner has a pooled text. Use EncodeDual to get both.", nameof(sequenceEmbeddings));
    }

    /// <inheritdoc />
    public Tensor<T> GetUnconditionalEmbedding(int batchSize) => GetUnconditionalDual(batchSize).SequenceEmbeddings;

    /// <summary>
    /// Encodes the empty prompt with both encoders.
    /// </summary>
    /// <param name="batchSize">The batch size.</param>
    /// <returns>The states and the pooled text, as <see cref="EncodeDual"/> returns them.</returns>
    public (Tensor<T> SequenceEmbeddings, Tensor<T> PooledEmbedding) GetUnconditionalDual(int batchSize)
    {
        var texts = new string[batchSize];
        for (int i = 0; i < batchSize; i++) texts[i] = string.Empty;
        return EncodeTexts(texts);
    }

    /// <inheritdoc />
    public Tensor<T> Tokenize(string text) => TokenizeBatch(new[] { text });

    /// <inheritdoc />
    public Tensor<T> TokenizeBatch(string[] texts) =>
        Engine.TensorConcatenate(new[] { _clipEncoder.TokenizeBatch(texts), _t5Encoder.TokenizeBatch(texts, _t5Length) }, axis: 1);
}
