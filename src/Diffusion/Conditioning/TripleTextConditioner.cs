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
/// T5 gets 256 tokens, as published for Stable Diffusion 3, whatever its own maximum is.
/// </para>
/// <para>
/// Any two encoders may be left out: pass null. Zeros take the place of a missing encoder's states and pooled text, as when
/// the model was trained (Esser et al. 2024, B.3).
/// </para>
/// <para>
/// <b>Reference:</b> Esser et al., "Scaling Rectified Flow Transformers for High-Resolution Image Synthesis", ICML 2024
/// </para>
/// </remarks>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
public class TripleTextConditioner<T> : CompositeConditioningBase<T>
{
    /// <summary>Stable Diffusion 3's widths, used in place of a missing encoder's.</summary>
    internal sealed class Widths
    {
        public static readonly Widths Published = new(768, 768, 1280, 1280, 4096);

        public Widths(int clipL, int clipLPooled, int clipG, int clipGPooled, int t5)
        {
            ClipL = clipL;
            ClipLPooled = clipLPooled;
            ClipG = clipG;
            ClipGPooled = clipGPooled;
            T5 = t5;
        }

        public int ClipL { get; }
        public int ClipLPooled { get; }
        public int ClipG { get; }
        public int ClipGPooled { get; }
        public int T5 { get; }
    }

    private const int PublishedT5Length = 256, PublishedClipLength = 77;

    private readonly IConditioningModule<T>? _clipLEncoder;
    private readonly IConditioningModule<T>? _clipGEncoder;
    private readonly IConditioningModule<T>? _t5Encoder;
    private readonly Widths _widths;
    private readonly int _t5Length;

    /// <summary>
    /// Gets the width of the text states: T5's (4096 for T5-XXL).
    /// </summary>
    public override int EmbeddingDimension => _widths.T5;

    /// <inheritdoc />
    public override ConditioningType ConditioningType => ConditioningType.MultiModal;

    /// <summary>
    /// Gets whether this module produces pooled output (yes, from both CLIP encoders).
    /// </summary>
    public override bool ProducesPooledOutput => true;

    /// <summary>
    /// Gets the number of token IDs in one padded row across all active encoders.
    /// </summary>
    public override int MaxSequenceLength => (_clipLEncoder?.MaxSequenceLength ?? 0)
        + (_clipGEncoder?.MaxSequenceLength ?? 0) + (_t5Encoder is null ? 0 : _t5Length);

    /// <summary>
    /// Gets the first CLIP encoder's embedding dimension (768 for ViT-L/14).
    /// </summary>
    public int CLIPLEmbeddingDimension => _widths.ClipL;

    /// <summary>
    /// Gets the second CLIP/OpenCLIP encoder's embedding dimension (1280 for ViT-bigG/14).
    /// </summary>
    public int CLIPGEmbeddingDimension => _widths.ClipG;

    /// <summary>
    /// Gets the T5 encoder's embedding dimension (4096 for T5-XXL).
    /// </summary>
    public int T5EmbeddingDimension => _widths.T5;

    /// <summary>
    /// Gets the combined pooled embedding dimension (CLIP-L + CLIP-G = 768 + 1280 = 2048).
    /// </summary>
    public int CombinedPooledDimension => _widths.ClipLPooled + _widths.ClipGPooled;

    /// <summary>
    /// Initializes the conditioning module from its encoders. Null leaves an encoder out; at least one is needed.
    /// </summary>
    /// <remarks>
    /// Any text encoder can take a built-in one's place. The first two must return a pooled text and read the same number of
    /// tokens, and their widths together may not exceed the third's. An own third encoder keeps its own token length.
    /// </remarks>
    /// <param name="clipLEncoder">The first encoder (<see cref="CLIPTextConditioner{T}"/> ViT-L/14 in Stable Diffusion 3).</param>
    /// <param name="clipGEncoder">The second encoder (OpenCLIP ViT-bigG/14).</param>
    /// <param name="t5Encoder">The third encoder (<see cref="T5TextConditioner{T}"/> XXL).</param>
    /// <example>
    /// <code>
    /// var conditioner = new TripleTextConditioner&lt;float&gt;(
    ///     new CLIPTextConditioner&lt;float&gt;(clipTokenizer, options: new CLIPTextConditionerOptions { Variant = CLIPVariant.ViTL14 }),
    ///     new CLIPTextConditioner&lt;float&gt;(clipTokenizer, options: new CLIPTextConditionerOptions { Variant = CLIPVariant.ViTBigG14 }),
    ///     new T5TextConditioner&lt;float&gt;(t5Tokenizer, options: new T5TextConditionerOptions { Variant = T5Variant.XXL }));
    /// </code>
    /// </example>
    /// <exception cref="ArgumentException">All three encoders are null, or one of the first two has no pooled text.</exception>
    public TripleTextConditioner(
        IConditioningModule<T>? clipLEncoder,
        IConditioningModule<T>? clipGEncoder,
        IConditioningModule<T>? t5Encoder)
        : this(clipLEncoder, clipGEncoder, t5Encoder, Widths.Published, PublishedT5Length)
    {
    }

    /// <summary>
    /// The conditioning from any text encoders. <paramref name="missing"/> gives the widths of those left out.
    /// </summary>
    internal TripleTextConditioner(IConditioningModule<T>? clipLEncoder, IConditioningModule<T>? clipGEncoder,
        IConditioningModule<T>? t5Encoder, Widths missing, int t5Length)
    {
        if (clipLEncoder is null && clipGEncoder is null && t5Encoder is null)
            throw new ArgumentException("Stable Diffusion 3 needs at least one of its three text encoders.", nameof(t5Encoder));
        RequirePooled(clipLEncoder, nameof(clipLEncoder));
        RequirePooled(clipGEncoder, nameof(clipGEncoder));
        _clipLEncoder = clipLEncoder;
        _clipGEncoder = clipGEncoder;
        _t5Encoder = t5Encoder;
        _widths = new Widths(
            clipLEncoder?.EmbeddingDimension ?? missing.ClipL, PooledWidth(clipLEncoder) ?? missing.ClipLPooled,
            clipGEncoder?.EmbeddingDimension ?? missing.ClipG, PooledWidth(clipGEncoder) ?? missing.ClipGPooled,
            t5Encoder?.EmbeddingDimension ?? missing.T5);
        // Only T5's length can be chosen here: its positions are relative, so any length works.
        _t5Length = t5Encoder is null or T5TextConditioner<T> ? t5Length : t5Encoder.MaxSequenceLength;
    }

    private static void RequirePooled(IConditioningModule<T>? encoder, string name)
    {
        if (encoder is { ProducesPooledOutput: false })
            throw new ArgumentException("This encoder has no pooled text, which Stable Diffusion 3 needs from its first two.", name);
    }

    private static int? PooledWidth(IConditioningModule<T>? encoder) =>
        encoder is TextConditioningBase<T> text ? text.PooledEmbeddingDimension : encoder?.EmbeddingDimension;

    /// <summary>The same encoders without those switched off, at another T5 length.</summary>
    internal TripleTextConditioner<T> With(bool useClipL, bool useClipG, bool useT5, int t5Length) =>
        new(useClipL ? _clipLEncoder : null, useClipG ? _clipGEncoder : null, useT5 ? _t5Encoder : null, _widths, t5Length);

    /// <inheritdoc />
    public override Tensor<T> Encode(Tensor<T> input) => EncodeText(input);

    /// <inheritdoc />
    /// <param name="tokenIds">The ids <see cref="Tokenize"/> returns: CLIP-L's, CLIP-G's and T5's in each row.</param>
    /// <param name="attentionMask">Null, or a mask that hides nothing: Stable Diffusion 3 encodes the padding too.</param>
    /// <returns>The joint sequence <c>[batch, CLIP length + T5 length, T5 width]</c>.</returns>
    public override Tensor<T> EncodeText(Tensor<T> tokenIds, Tensor<T>? attentionMask = null)
    {
        Guard.NotNull(tokenIds);
        if (attentionMask is not null && TextEncoderMath<T>.HidesAny(attentionMask))
            throw new NotSupportedException("Stable Diffusion 3 has no text mask: its transformer reads the padding tokens too. Pass no mask.");
        int first = _clipLEncoder?.MaxSequenceLength ?? 0, second = _clipGEncoder?.MaxSequenceLength ?? 0;
        int third = _t5Encoder is null ? 0 : _t5Length;
        var ids = tokenIds.Rank == 1 ? Engine.Reshape(tokenIds, new[] { 1, tokenIds.Length }) : tokenIds;
        if (ids.Rank != 2 || ids.Shape[1] != MaxSequenceLength)
            throw new ArgumentException(
                $"EncodeText needs the {first} CLIP-L, {second} CLIP-G and {third} T5 token ids of Tokenize in each row; got " +
                $"[{string.Join(", ", tokenIds.Shape.ToArray())}].", nameof(tokenIds));
        return Join(ids.Shape[0], Part(ids, 0, first), Part(ids, first, second), Part(ids, first + second, third)).Sequence;
    }

    private Tensor<T>? Part(Tensor<T> ids, int start, int length) => length == 0 ? null : Engine.TensorNarrow(ids, 1, start, length);

    // Each argument holds the token ids of one encoder, null when it is left out.
    private (Tensor<T> Sequence, Tensor<T> Pooled) Join(int batch, Tensor<T>? clipLIds, Tensor<T>? clipGIds, Tensor<T>? t5Ids)
    {
        int clipWidth = _widths.ClipL + _widths.ClipG;
        if (clipWidth > _widths.T5)
            throw new InvalidOperationException(
                $"The first two encoders are {clipWidth} wide together, more than the {_widths.T5} of the T5 encoder they are padded to.");

        var clipL = EncodeClip(_clipLEncoder, clipLIds);
        var clipG = EncodeClip(_clipGEncoder, clipGIds);
        int clipLength = clipL?.Sequence.Shape[1] ?? clipG?.Sequence.Shape[1] ?? PublishedClipLength;
        if (clipG is { } other && other.Sequence.Shape[1] != clipLength)
            throw new InvalidOperationException(
                $"The first two encoders read {clipLength} and {other.Sequence.Shape[1]} tokens; their states can only be joined at one length.");

        var parts = new List<Tensor<T>>
        {
            clipL?.Sequence ?? new Tensor<T>(new[] { batch, clipLength, _widths.ClipL }),
            clipG?.Sequence ?? new Tensor<T>(new[] { batch, clipLength, _widths.ClipG }),
        };
        if (clipWidth < _widths.T5) parts.Add(new Tensor<T>(new[] { batch, clipLength, _widths.T5 - clipWidth }));
        var clip = Engine.TensorConcatenate(parts.ToArray(), axis: 2);
        var t5 = _t5Encoder is not null && t5Ids is not null
            ? _t5Encoder.EncodeText(t5Ids)
            : new Tensor<T>(new[] { batch, _t5Length, _widths.T5 });
        var sequence = Engine.TensorConcatenate(new[] { clip, t5 }, axis: 1);
        var pooled = Engine.TensorConcatenate(new[]
        {
            clipL?.Pooled ?? new Tensor<T>(new[] { batch, _widths.ClipLPooled }),
            clipG?.Pooled ?? new Tensor<T>(new[] { batch, _widths.ClipGPooled }),
        }, axis: 1);
        PooledText<T>.Attach(sequence, pooled);
        return (sequence, pooled);
    }

    // CLIP's second-to-last hidden states go to the transformer and its final ones are pooled. Another encoder's own states
    // serve as both.
    private static (Tensor<T> Sequence, Tensor<T> Pooled)? EncodeClip(IConditioningModule<T>? encoder, Tensor<T>? ids)
    {
        if (encoder is null || ids is null) return null;
        var (sequence, encoded) = SdxlTextEncoding<T>.Encode(encoder, ids);
        return (sequence, Pool(encoder, encoded, ids));
    }

    private static Tensor<T> Pool(IConditioningModule<T> encoder, Tensor<T> encoded, Tensor<T> ids) =>
        encoder is CLIPTextConditioner<T> clip ? clip.GetPooledEmbedding(encoded, ids) : encoder.GetPooledEmbedding(encoded);

    private Tensor<T>? TokenizeT5(string[] texts) =>
        _t5Encoder is T5TextConditioner<T> t5 ? t5.TokenizeBatch(texts, _t5Length) : _t5Encoder?.TokenizeBatch(texts);

    private (Tensor<T> Sequence, Tensor<T> Pooled) EncodeTexts(string[] texts) =>
        Join(texts.Length, _clipLEncoder?.TokenizeBatch(texts), _clipGEncoder?.TokenizeBatch(texts), TokenizeT5(texts));

    /// <summary>
    /// Encodes a prompt with all three encoders.
    /// </summary>
    /// <param name="text">The text prompt to encode.</param>
    /// <returns>
    /// The joint sequence <c>[1, CLIP length + T5 length, T5 width]</c> the transformer attends to, and the pooled text
    /// <c>[1, 2048]</c> of the two CLIP encoders.
    /// </returns>
    public (Tensor<T> SequenceEmbeddings, Tensor<T> CombinedPooledEmbedding) EncodeTriple(string text) =>
        EncodeTexts(new[] { text });

    /// <summary>The two CLIP encoders' pooled text for a sequence this conditioner returned.</summary>
    /// <param name="sequenceEmbeddings">The result of <see cref="EncodeText"/>, not a copy of it: the joint sequence holds
    /// no final CLIP states to pool.</param>
    /// <returns>The pooled text <c>[batch, 2048]</c>.</returns>
    public override Tensor<T> GetPooledEmbedding(Tensor<T> sequenceEmbeddings)
    {
        Guard.NotNull(sequenceEmbeddings);
        return PooledText<T>.For(sequenceEmbeddings)
            ?? throw new ArgumentException(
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
        Tensor<T> PoolText(IConditioningModule<T>? encoder, int width)
        {
            if (encoder is null) return new Tensor<T>(new[] { 1, width });
            var ids = encoder.Tokenize(text);
            return Pool(encoder, encoder.EncodeText(ids), ids);
        }
        return Engine.TensorConcatenate(
            new[] { PoolText(_clipLEncoder, _widths.ClipLPooled), PoolText(_clipGEncoder, _widths.ClipGPooled) }, axis: 1);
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
        return EncodeTexts(texts);
    }

    /// <inheritdoc />
    public override Tensor<T> Tokenize(string text) => TokenizeBatch(new[] { text });

    /// <inheritdoc />
    public override Tensor<T> TokenizeBatch(string[] texts)
    {
        var rows = new List<Tensor<T>>();
        foreach (var ids in new[] { _clipLEncoder?.TokenizeBatch(texts), _clipGEncoder?.TokenizeBatch(texts), TokenizeT5(texts) })
            if (ids is not null) rows.Add(ids);
        return Engine.TensorConcatenate(rows.ToArray(), axis: 1);
    }
}
