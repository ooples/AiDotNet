using System.Linq;
using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Tokenization.Models;
using AiDotNet.Validation;

namespace AiDotNet.Diffusion.Conditioning;

/// <summary>
/// Base class for text conditioning modules used in diffusion models.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Inherits <see cref="NeuralNetworkBase{T}"/> so concrete subclasses use the
/// codebase's golden "Architecture.Layers ? : LayerHelper.CreateDefaultXxxTextLayers"
/// pattern — the same shape that the recent CLAP / AST / PANNs rewrites established.
/// The forward path walks the inherited <see cref="NeuralNetworkBase{T}.Layers"/>
/// list via <see cref="NeuralNetworkBase{T}.Predict"/>, so engine fast-paths,
/// gradient tape, and weight-streaming auto-detect (#1222, merged) all apply
/// automatically.
/// </para>
/// <para>
/// Tokenisation is delegated to an injected <see cref="ITokenizer"/> from
/// <c>src/Tokenization</c>. Each concrete subclass constructs its paper-
/// canonical tokenizer (CLIP byte-level BPE, T5 SentencePiece-Unigram,
/// Gemma SentencePiece, etc.) in its constructor; this base class never
/// fabricates token IDs from characters.
/// </para>
/// </remarks>
[TensorLayout(TensorAxis.Time, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    Direction = TensorLayoutDirection.Output)]
public abstract partial class TextConditioningBase<T> : NeuralNetworkBase<T>, IConditioningModule<T>, IShapeContract
{
    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank switch
        {
            1 =>
            [
                new OutputAxisContract(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
                new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(EmbeddingDimension)),
            ],
            2 =>
            [
                new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
                new OutputAxisContract(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
                new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(EmbeddingDimension)),
            ],
            _ => null,
        };

    /// <summary>The injected tokenizer for this conditioner's text input.</summary>
    protected ITokenizer Tokenizer { get; }

    /// <inheritdoc />
    public int EmbeddingDimension { get; }

    /// <inheritdoc />
    public ConditioningType ConditioningType => ConditioningType.Text;

    /// <inheritdoc />
    public abstract bool ProducesPooledOutput { get; }

    /// <inheritdoc />
    public int MaxSequenceLength { get; }

    /// <summary>Vocabulary size of the configured tokenizer.</summary>
    public int VocabSize => Tokenizer.VocabularySize;

    /// <summary>
    /// Initialises a new text conditioning module.
    /// </summary>
    /// <param name="architecture">The neural network architecture descriptor.</param>
    /// <param name="tokenizer">The paper-canonical tokenizer for this conditioner's variant.</param>
    /// <param name="maxSequenceLength">Maximum token sequence length.</param>
    /// <param name="embeddingDimension">Output embedding dimension.</param>
    /// <param name="lossFunction">Optional loss function; defaults to MSE for inference-only paths.</param>
    /// <param name="options">
    /// The conditioner's own options. Kept in the base <c>Options</c>, which is where the clone generator sources a
    /// subclass's <c>options</c> constructor argument: left at the default <see cref="NeuralNetworkOptions"/>, a clone
    /// found a value that is not the subclass's options type and could not rebuild the conditioner at all.
    /// </param>
    protected TextConditioningBase(
        NeuralNetworkArchitecture<T> architecture,
        ITokenizer tokenizer,
        int maxSequenceLength,
        int embeddingDimension,
        ILossFunction<T>? lossFunction = null,
        TextConditionerOptions? options = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>())
    {
        Guard.NotNull(tokenizer);
        if (options is not null)
        {
            Options = options;
            MaxGradNorm = NumOps.FromDouble(options.MaxGradNorm);
        }
        Tokenizer = tokenizer;
        MaxSequenceLength = maxSequenceLength;
        EmbeddingDimension = embeddingDimension;
    }

    /// <summary>
    /// Layer-stack hook for concrete subclasses. Override to return the paper-
    /// faithful layer stack from the appropriate <see cref="LayerHelper{T}"/>
    /// factory.
    /// </summary>
    protected abstract IEnumerable<ILayer<T>> CreateDefaultLayers();

    /// <summary>
    /// Wires the layer stack at construction time. Uses the codebase's golden
    /// pattern: user-supplied <see cref="NeuralNetworkArchitecture{T}.Layers"/>
    /// wins if non-empty; otherwise fall back to the subclass's paper-faithful
    /// <see cref="CreateDefaultLayers"/> default.
    /// </summary>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers is { Count: > 0 })
            Layers.AddRange(Architecture.Layers);
        else
            Layers.AddRange(CreateDefaultLayers());
    }

    // === IConditioningModule ===

    /// <inheritdoc />
    public virtual Tensor<T> Encode(Tensor<T> input) =>
        OnEncoded(EncodeCompiled(input, RunLayerStack), input);

    /// <inheritdoc />
    /// <remarks>
    /// <paramref name="attentionMask"/> holds one value per token; zero marks padding, which no token then attends to. An
    /// encoder that cannot hide padding throws for a mask with a zero in it.
    /// </remarks>
    public virtual Tensor<T> EncodeText(Tensor<T> tokenIds, Tensor<T>? attentionMask = null)
    {
        Guard.NotNull(tokenIds);
        return OnEncoded(attentionMask is not null && HidesTokens(attentionMask, tokenIds)
            ? EncodeMasked(tokenIds, attentionMask)
            : RunLayerStack(tokenIds), tokenIds);
    }

    /// <summary>Encodes <paramref name="tokenIds"/> with the zero positions of <paramref name="attentionMask"/> hidden.</summary>
    private protected virtual Tensor<T> EncodeMasked(Tensor<T> tokenIds, Tensor<T> attentionMask) =>
        throw new NotSupportedException(
            $"{GetType().Name} cannot hide padding from its attention. Encode each prompt without padding instead of passing a mask.");

    /// <summary>Called with every encoding before it is returned, and the ids it came from.</summary>
    private protected virtual Tensor<T> OnEncoded(Tensor<T> encoded, Tensor<T> tokenIds) => encoded;

    private bool HidesTokens(Tensor<T> attentionMask, Tensor<T> tokenIds)
    {
        if (attentionMask.Length != tokenIds.Length)
            throw new ArgumentException(
                $"The attention mask holds {attentionMask.Length} values for {tokenIds.Length} token ids.", nameof(attentionMask));
        return attentionMask.ToArray().Any(value => NumOps.ToDouble(value) == 0.0);
    }

    /// <summary>
    /// PyTorch-style direct forward pass: walk the inherited
    /// <see cref="NeuralNetworkBase{T}.Layers"/> list in order and let each
    /// layer's <c>Forward</c> handle its own shape contract. Deliberately
    /// bypasses <see cref="NeuralNetworkBase{T}.Predict"/>'s auto-batch-promote /
    /// auto-squeeze logic — that path infers an "unbatched rank" from the
    /// architecture's <c>InputSize</c> / <c>InputHeight</c> / <c>InputWidth</c>
    /// and squeezes the layer-stack output's leading unit dim when it thinks
    /// the caller passed an unbatched sample. Token-ID conditioner inputs
    /// are always <c>[batch, seqLen]</c> and the layer stack returns
    /// <c>[batch, seqLen, embeddingDim]</c>; we want that rank-3 shape
    /// preserved verbatim, not silently squeezed to rank-2.
    /// </summary>
    /// <summary>The embedding of each sequence's last position, the one a causal encoder has read everything into.</summary>
    private protected Tensor<T> LastPosition(Tensor<T> sequenceEmbeddings)
    {
        if (sequenceEmbeddings.Rank != 3)
            throw new ArgumentException($"Pooling expects rank-3 [B, S, D]; got rank {sequenceEmbeddings.Rank}.", nameof(sequenceEmbeddings));
        return Engine.Reshape(Engine.TensorNarrow(sequenceEmbeddings, 1, sequenceEmbeddings.Shape[1] - 1, 1),
            new[] { sequenceEmbeddings.Shape[0], sequenceEmbeddings.Shape[2] });
    }

    private Tensor<T> RunLayerStack(Tensor<T> input)
    {
        // Safety net only. Every concrete conditioner now calls InitializeLayers() from its own
        // constructor, where its fields are set — the base cannot, because CreateDefaultLayers is
        // abstract and reads subclass state.
        //
        // This used to be the ONLY place the stack was built, which meant ParameterCount,
        // GetParameters, named activations, serialization and clone all saw a model with no layers
        // until someone ran a forward (#2151). The comment here claimed it matched "the PyTorch
        // convention where nn.Module subclasses build their submodules eagerly but weights are
        // lazy" while doing the opposite — PyTorch defers WEIGHTS, not submodules. AiDotNet's
        // layers are weight-lazy already, so building the objects costs no weights and the
        // large-variant saving the deferral protected is untouched.
        if (Layers.Count == 0) InitializeLayers();
        var x = input;
        foreach (var layer in Layers) x = layer.Forward(x);
        return x;
    }

    /// <summary>
    /// Default pooling: mean over the sequence axis. Concrete subclasses
    /// whose paper specifies a different pool (e.g. CLIP's EOS-position
    /// pooling, BERT-style [CLS] pooling) override this method.
    /// </summary>
    public virtual Tensor<T> GetPooledEmbedding(Tensor<T> sequenceEmbeddings) =>
        MeanPool(sequenceEmbeddings);

    /// <summary>
    /// Width of <see cref="GetPooledEmbedding"/>'s output. Mean pooling keeps <see cref="EmbeddingDimension"/>;
    /// a subclass whose pooling projects to another width (CLIP's text projection) overrides this.
    /// </summary>
    internal virtual int PooledEmbeddingDimension => EmbeddingDimension;

    /// <inheritdoc />
    public virtual Tensor<T> GetUnconditionalEmbedding(int batchSize)
    {
        var emptyTexts = new string[batchSize];
        for (int i = 0; i < batchSize; i++) emptyTexts[i] = string.Empty;
        var tokenIds = TokenizeBatch(emptyTexts);
        return EncodeText(tokenIds);
    }

    /// <inheritdoc />
    public virtual Tensor<T> Tokenize(string text)
    {
        var result = Tokenizer.Encode(PrepareText(text), BuildEncodingOptions());
        return BuildTokenTensor(new List<TokenizationResult> { result });
    }

    /// <inheritdoc />
    public virtual Tensor<T> TokenizeBatch(string[] texts)
    {
        Guard.NotNull(texts);
        var resultList = Tokenizer.EncodeBatch(texts.Select(PrepareText).ToList(), BuildEncodingOptions());
        return BuildTokenTensor(resultList);
    }

    /// <summary>
    /// Tokenizes <paramref name="text"/> into a <c>[1, n]</c> tensor of its real tokens only: the conditioner's own
    /// encoding options (special tokens, truncation to <see cref="MaxSequenceLength"/>) without the padding.
    /// Encoding this tensor is what an attention mask over the padded <see cref="Tokenize"/> output would compute, and
    /// the last position is the last real token, which last-token (decoder, CLIP end-of-text) pooling reads.
    /// Returns null for text that produces no tokens.
    /// </summary>
    internal Tensor<T>? TokenizeContent(string text)
    {
        var options = BuildEncodingOptions();
        options.Padding = false;
        var ids = Tokenizer.Encode(PrepareText(text), options).TokenIds;
        int count = Math.Min(ids.Count, MaxSequenceLength);
        if (count == 0) return null;
        var packed = new int[count];
        ids.CopyTo(0, packed, 0, count);
        return new Tensor<int>(new[] { 1, count }, new Vector<int>(packed)).Cast<T>();
    }

    /// <summary>What the published model does to a prompt before its tokenizer reads it. Nothing, unless overridden.</summary>
    private protected virtual string PrepareText(string text) => text;

    /// <summary>
    /// Per-conditioner encoding options. Subclasses can override to alter
    /// padding / truncation / special-token policy; the default produces
    /// max-length padding to <see cref="MaxSequenceLength"/>.
    /// </summary>
    protected virtual EncodingOptions BuildEncodingOptions() => new EncodingOptions
    {
        MaxLength = MaxSequenceLength,
        Padding = true,
        Truncation = true,
        AddSpecialTokens = true,
    };

    /// <summary>
    /// Packs <see cref="TokenizationResult"/>s into a <c>[batch, seqLen]</c>
    /// token-ID tensor for <see cref="EmbeddingLayer{T}"/>.
    /// </summary>
    private Tensor<T> BuildTokenTensor(List<TokenizationResult> results) => BuildTokenTensor(results, MaxSequenceLength);

    /// <summary><see cref="TokenizeBatch"/> padded or cut to <paramref name="length"/> tokens, special tokens included.</summary>
    internal Tensor<T> TokenizeBatch(string[] texts, int length)
    {
        var options = BuildEncodingOptions();
        options.MaxLength = length;
        return BuildTokenTensor(Tokenizer.EncodeBatch(texts.Select(PrepareText).ToList(), options), length);
    }

    private static Tensor<T> BuildTokenTensor(List<TokenizationResult> results, int seqLen)
    {
        int batchSize = results.Count;
        // Token ids are integral: pack them (zero-padded / truncated to seqLen) and convert to T in one bulk cast.
        var tokenIds = new int[batchSize * seqLen];
        for (int b = 0; b < batchSize; b++)
        {
            var ids = results[b].TokenIds;
            ids.CopyTo(0, tokenIds, b * seqLen, Math.Min(ids.Count, seqLen));
        }
        return new Tensor<int>(new[] { batchSize, seqLen }, new Vector<int>(tokenIds)).Cast<T>();
    }

    // === Compile host (#1272 W2) ===

    private CompiledModelHost<T>? _compileHost;
    private int _compileStructureVersion;

    private CompiledModelHost<T> EnsureCompileHost() =>
        _compileHost ??= new CompiledModelHost<T>(modelIdentity: GetType().Name);

    /// <summary>
    /// Routes <paramref name="eagerEncode"/> through the conditioner's compile
    /// host so the second + Nth call at the same input shape replays a cached
    /// compiled plan.
    /// </summary>
    /// <param name="input">The caller's input; it is never written to.</param>
    /// <param name="eagerEncode">The eager encoder. It must read its input only from its argument: the compiled trace
    /// runs it on a host-owned copy. Tracing a closure over the caller's tensor made every later replay at the same
    /// shape copy its input into the first caller's tensor (issue #3011).</param>
    /// <returns>The encoding, a tensor the caller owns (the plan's resident output is copied).</returns>
    protected Tensor<T> EncodeCompiled(Tensor<T> input, System.Func<Tensor<T>, Tensor<T>> eagerEncode) =>
        EnsureCompileHost().Predict(input, _compileStructureVersion, eagerEncode).Clone();

    /// <summary>Async overload of <see cref="EncodeCompiled"/>.</summary>
    protected async System.Threading.Tasks.ValueTask<Tensor<T>> EncodeCompiledAsync(
        Tensor<T> input,
        System.Func<Tensor<T>, Tensor<T>> eagerEncode,
        System.Threading.CancellationToken cancellationToken = default)
    {
        var output = await EnsureCompileHost().PredictAsync(input, _compileStructureVersion, eagerEncode, cancellationToken).ConfigureAwait(false);
        return output.Clone();
    }

    /// <summary>Invalidates any cached compiled plan after layer-graph mutations.</summary>
    protected void InvalidateConditionerCompiledPlans()
    {
        _compileStructureVersion++;
        _compileHost?.Invalidate();
    }

    /// <summary>Mean-pools <c>[B, S, D]</c> to <c>[B, D]</c> via the engine's reduce kernel.</summary>
    protected Tensor<T> MeanPool(Tensor<T> sequenceEmbeddings)
    {
        int rank = sequenceEmbeddings.Shape.Length;
        if (rank != 3)
            throw new ArgumentException(
                $"MeanPool expects rank-3 [B, S, D]; got rank {rank}.",
                nameof(sequenceEmbeddings));
        int seqLen = sequenceEmbeddings.Shape[1];
        var summed = Engine.ReduceSum(sequenceEmbeddings, new[] { 1 }, keepDims: false);
        return Engine.TensorDivideScalar(summed, NumOps.FromDouble(seqLen));
    }

    // === NeuralNetworkBase abstract surface ===

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata() => new ModelMetadata<T>
    {
        Name = GetType().Name,
        Description = $"{GetType().Name} — text conditioning module for diffusion models.",
        AdditionalInfo = new Dictionary<string, object>
        {
            ["VocabSize"] = VocabSize,
            ["EmbeddingDimension"] = EmbeddingDimension,
            ["MaxSequenceLength"] = MaxSequenceLength,
            ["TokenizerType"] = Tokenizer.GetType().Name,
            ["NumLayers"] = Layers.Count,
        }
    };

    /// <inheritdoc/>


    /// <inheritdoc/>


    private static void VerifyEqual<TValue>(TValue persisted, TValue current, string name)
        where TValue : IEquatable<TValue>
    {
        if (!persisted.Equals(current))
            throw new InvalidOperationException(
                $"Persisted {name} = {persisted} does not match constructor option {current}.");
    }
}
