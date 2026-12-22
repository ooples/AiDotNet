using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Diffusion.Conditioning;

/// <summary>
/// Stable Diffusion 3's text conditioning: two CLIP encoders and a T5 encoder, combined as diffusers'
/// <c>StableDiffusion3Pipeline.encode_prompt</c> combines them.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The transformer reads one sequence. Its first tokens are the two CLIP encoders' second-to-last hidden states side by
/// side, padded with zeros to T5's width; T5's states follow. The pooled text is the two CLIP embeddings side by side.
/// </para>
/// <para>
/// <see cref="Tokenize"/> returns the ids of all three encoders in one row (CLIP-L, CLIP-G, T5), which
/// <see cref="EncodeText"/> splits again, so the conditioner works wherever one text encoder does.
/// </para>
/// <para>
/// <b>For Beginners:</b> This uses three text encoders together:
/// - CLIP ViT-L/14 (768 values per token) and OpenCLIP ViT-bigG/14 (1280) know what images look like
/// - T5-XXL (4096) understands long, detailed prompts
///
/// diffusers gives T5 256 tokens for Stable Diffusion 3; set <c>MaxSequenceLength = 256</c> in the T5 options to match it.
/// </para>
/// <para>
/// <b>Reference:</b> Esser et al., "Scaling Rectified Flow Transformers for High-Resolution Image Synthesis", ICML 2024
/// </para>
/// </remarks>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
public class TripleTextConditioner<T> : CompositeConditioningBase<T>
{
    /// <summary>The width of Stable Diffusion 3's text states (<c>joint_attention_dim</c>) and its T5 length.</summary>
    private const int PublishedJointDimension = 4096, PublishedT5Length = 256;

    private readonly CLIPTextConditioner<T> _clipLEncoder;
    private readonly CLIPTextConditioner<T> _clipGEncoder;
    private readonly T5TextConditioner<T>? _t5Encoder;
    private readonly int _jointDimension;
    private readonly int _t5Length;

    // The pooled text that belongs to each sequence this conditioner returned.
    private readonly System.Runtime.CompilerServices.ConditionalWeakTable<Tensor<T>, Tensor<T>> _pooled = new();

    /// <summary>
    /// Gets the width of the text states: T5's (4096 for T5-XXL).
    /// </summary>
    public override int EmbeddingDimension => _jointDimension;

    /// <inheritdoc />
    public override ConditioningType ConditioningType => ConditioningType.MultiModal;

    /// <summary>
    /// Gets whether this module produces pooled output (yes, from both CLIP encoders).
    /// </summary>
    public override bool ProducesPooledOutput => true;

    /// <summary>
    /// Gets the maximum sequence length (uses T5's longer sequence length).
    /// </summary>
    public override int MaxSequenceLength => _t5Length;

    /// <summary>
    /// Gets the first CLIP encoder's embedding dimension (768 for ViT-L/14).
    /// </summary>
    public int CLIPLEmbeddingDimension => _clipLEncoder.EmbeddingDimension;

    /// <summary>
    /// Gets the second CLIP/OpenCLIP encoder's embedding dimension (1280 for ViT-bigG/14).
    /// </summary>
    public int CLIPGEmbeddingDimension => _clipGEncoder.EmbeddingDimension;

    /// <summary>
    /// Gets the T5 encoder's embedding dimension (4096 for T5-XXL).
    /// </summary>
    public int T5EmbeddingDimension => _jointDimension;

    /// <summary>
    /// Gets the combined pooled embedding dimension (CLIP-L + CLIP-G = 768 + 1280 = 2048).
    /// </summary>
    public int CombinedPooledDimension => _clipLEncoder.PooledEmbeddingDimension + _clipGEncoder.PooledEmbeddingDimension;

    /// <summary>
    /// Initializes the conditioning module from its three encoders.
    /// </summary>
    /// <param name="clipLEncoder">The first CLIP encoder (ViT-L/14 in Stable Diffusion 3).</param>
    /// <param name="clipGEncoder">The second CLIP encoder (OpenCLIP ViT-bigG/14).</param>
    /// <param name="t5Encoder">The T5 encoder (T5-XXL).</param>
    /// <example>
    /// <code>
    /// var conditioner = new TripleTextConditioner&lt;float&gt;(
    ///     new CLIPTextConditioner&lt;float&gt;(clipTokenizer, options: new CLIPTextConditionerOptions { Variant = CLIPVariant.ViTL14 }),
    ///     new CLIPTextConditioner&lt;float&gt;(clipTokenizer, options: new CLIPTextConditionerOptions { Variant = CLIPVariant.ViTBigG14 }),
    ///     new T5TextConditioner&lt;float&gt;(t5Tokenizer, options: new T5TextConditionerOptions { Variant = T5Variant.XXL, MaxSequenceLength = 256 }));
    /// </code>
    /// </example>
    public TripleTextConditioner(
        CLIPTextConditioner<T> clipLEncoder,
        CLIPTextConditioner<T> clipGEncoder,
        T5TextConditioner<T> t5Encoder)
        : this(clipLEncoder, clipGEncoder, t5Encoder ?? throw new ArgumentNullException(nameof(t5Encoder)),
            t5Encoder.EmbeddingDimension, t5Encoder.MaxSequenceLength)
    {
    }

    /// <summary>
    /// The conditioning without T5, which diffusers allows to save memory: zeros take the place of T5's states.
    /// </summary>
    internal TripleTextConditioner(
        CLIPTextConditioner<T> clipLEncoder,
        CLIPTextConditioner<T> clipGEncoder,
        int jointDimension = PublishedJointDimension,
        int t5Length = PublishedT5Length)
        : this(clipLEncoder, clipGEncoder, null, jointDimension, t5Length)
    {
    }

    private TripleTextConditioner(CLIPTextConditioner<T> clipLEncoder, CLIPTextConditioner<T> clipGEncoder,
        T5TextConditioner<T>? t5Encoder, int jointDimension, int t5Length)
    {
        _clipLEncoder = clipLEncoder ?? throw new ArgumentNullException(nameof(clipLEncoder));
        _clipGEncoder = clipGEncoder ?? throw new ArgumentNullException(nameof(clipGEncoder));
        _t5Encoder = t5Encoder;
        _jointDimension = jointDimension;
        _t5Length = t5Length;
    }

    /// <inheritdoc />
    public override Tensor<T> Encode(Tensor<T> input) => EncodeText(input);

    /// <inheritdoc />
    /// <param name="tokenIds">The ids <see cref="Tokenize"/> returns: CLIP-L's, CLIP-G's and T5's in each row.</param>
    /// <param name="attentionMask">Null, or a mask that hides nothing: Stable Diffusion 3 encodes the padding too.</param>
    /// <returns>The joint sequence <c>[batch, CLIP length + T5 length, T5 width]</c>.</returns>
    public override Tensor<T> EncodeText(Tensor<T> tokenIds, Tensor<T>? attentionMask = null)
    {
        Guard.NotNull(tokenIds);
        if (attentionMask is not null && attentionMask.ToArray().Any(value => NumOps.Equals(value, NumOps.Zero)))
            throw new NotSupportedException("Stable Diffusion 3 has no text mask: its transformer reads the padding tokens too. Pass no mask.");
        int first = _clipLEncoder.MaxSequenceLength, second = _clipGEncoder.MaxSequenceLength;
        int third = _t5Encoder is null ? 0 : _t5Length;
        var ids = tokenIds.Rank == 1 ? Engine.Reshape(tokenIds, new[] { 1, tokenIds.Length }) : tokenIds;
        if (ids.Rank != 2 || ids.Shape[1] != first + second + third)
            throw new ArgumentException(
                $"EncodeText needs the {first} CLIP-L, {second} CLIP-G and {third} T5 token ids of Tokenize in each row; got " +
                $"[{string.Join(", ", tokenIds.Shape.ToArray())}].", nameof(tokenIds));
        return Join(
            Engine.TensorNarrow(ids, 1, 0, first),
            Engine.TensorNarrow(ids, 1, first, second),
            third == 0 ? null : Engine.TensorNarrow(ids, 1, first + second, third)).Sequence;
    }

    private (Tensor<T> Sequence, Tensor<T> Pooled) Join(Tensor<T> clipLIds, Tensor<T> clipGIds, Tensor<T>? t5Ids)
    {
        int batch = clipLIds.Shape[0];
        int clipWidth = CLIPLEmbeddingDimension + CLIPGEmbeddingDimension;
        if (clipWidth > _jointDimension)
            throw new InvalidOperationException(
                $"The two CLIP encoders are {clipWidth} wide together, more than the {_jointDimension} of the T5 encoder they are padded to.");

        // The second-to-last hidden states go to the transformer; the final ones are pooled.
        var clipL = SdxlTextEncoding<T>.Encode(_clipLEncoder, clipLIds);
        var clipG = SdxlTextEncoding<T>.Encode(_clipGEncoder, clipGIds);
        int clipLength = clipL.Sequence.Shape[1];
        if (clipG.Sequence.Shape[1] != clipLength)
            throw new InvalidOperationException(
                $"The CLIP encoders read {clipLength} and {clipG.Sequence.Shape[1]} tokens; their states can only be joined at one length.");

        var parts = new List<Tensor<T>> { clipL.Sequence, clipG.Sequence };
        if (clipWidth < _jointDimension) parts.Add(new Tensor<T>(new[] { batch, clipLength, _jointDimension - clipWidth }));
        var clip = Engine.TensorConcatenate(parts.ToArray(), axis: 2);
        var t5 = _t5Encoder is not null && t5Ids is not null
            ? _t5Encoder.EncodeText(t5Ids)
            : new Tensor<T>(new[] { batch, _t5Length, _jointDimension });
        var sequence = Engine.TensorConcatenate(new[] { clip, t5 }, axis: 1);
        var pooled = Engine.TensorConcatenate(new[]
        {
            _clipLEncoder.GetPooledEmbedding(clipL.Encoded, clipLIds),
            _clipGEncoder.GetPooledEmbedding(clipG.Encoded, clipGIds),
        }, axis: 1);
        _pooled.Add(sequence, pooled);
        return (sequence, pooled);
    }

    /// <summary>
    /// Encodes a prompt with all three encoders.
    /// </summary>
    /// <param name="text">The text prompt to encode.</param>
    /// <returns>
    /// The joint sequence <c>[1, CLIP length + T5 length, T5 width]</c> the transformer attends to, and the pooled text
    /// <c>[1, 2048]</c> of the two CLIP encoders.
    /// </returns>
    public (Tensor<T> SequenceEmbeddings, Tensor<T> CombinedPooledEmbedding) EncodeTriple(string text) =>
        Join(_clipLEncoder.Tokenize(text), _clipGEncoder.Tokenize(text), _t5Encoder?.Tokenize(text));

    /// <summary>The two CLIP encoders' pooled text for a sequence this conditioner returned.</summary>
    /// <param name="sequenceEmbeddings">The result of <see cref="EncodeText"/>, not a copy of it: the joint sequence holds
    /// no final CLIP states to pool.</param>
    /// <returns>The pooled text <c>[batch, 2048]</c>.</returns>
    public override Tensor<T> GetPooledEmbedding(Tensor<T> sequenceEmbeddings)
    {
        Guard.NotNull(sequenceEmbeddings);
        return _pooled.TryGetValue(sequenceEmbeddings, out var pooled)
            ? pooled
            : throw new ArgumentException(
                "Only a sequence returned by this conditioner has a pooled text. Use EncodeTriple or GetCombinedPooledEmbedding.",
                nameof(sequenceEmbeddings));
    }

    /// <summary>
    /// Gets the combined pooled embedding from both CLIP encoders for the given text.
    /// </summary>
    /// <param name="text">The text prompt.</param>
    /// <returns>Combined pooled embedding [batchSize, 2048].</returns>
    public Tensor<T> GetCombinedPooledEmbedding(string text)
    {
        Tensor<T> Pool(CLIPTextConditioner<T> encoder)
        {
            var ids = encoder.Tokenize(text);
            return encoder.GetPooledEmbedding(encoder.EncodeText(ids), ids);
        }
        return Engine.TensorConcatenate(new[] { Pool(_clipLEncoder), Pool(_clipGEncoder) }, axis: 1);
    }

    /// <inheritdoc />
    public override Tensor<T> GetUnconditionalEmbedding(int batchSize) => GetUnconditionalTriple(batchSize).SequenceEmbeddings;

    /// <summary>
    /// Encodes the empty prompt with all three encoders, as diffusers does without a negative prompt.
    /// </summary>
    /// <param name="batchSize">The batch size.</param>
    /// <returns>The joint sequence and the pooled text, as <see cref="EncodeTriple"/> returns them.</returns>
    public (Tensor<T> SequenceEmbeddings, Tensor<T> CombinedPooledEmbedding) GetUnconditionalTriple(int batchSize)
    {
        var texts = new string[batchSize];
        for (int i = 0; i < batchSize; i++) texts[i] = string.Empty;
        return Join(_clipLEncoder.TokenizeBatch(texts), _clipGEncoder.TokenizeBatch(texts), _t5Encoder?.TokenizeBatch(texts));
    }

    /// <inheritdoc />
    public override Tensor<T> Tokenize(string text) => TokenizeBatch(new[] { text });

    /// <inheritdoc />
    public override Tensor<T> TokenizeBatch(string[] texts)
    {
        var rows = new List<Tensor<T>> { _clipLEncoder.TokenizeBatch(texts), _clipGEncoder.TokenizeBatch(texts) };
        if (_t5Encoder is not null) rows.Add(_t5Encoder.TokenizeBatch(texts));
        return Engine.TensorConcatenate(rows.ToArray(), axis: 1);
    }
}
