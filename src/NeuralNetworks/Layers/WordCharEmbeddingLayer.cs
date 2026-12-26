using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Paper-faithful word + character embedding front-end for sequence-labeling NER models
/// (Lample et al., NAACL 2016, "Neural Architectures for Named Entity Recognition", §3).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
/// <remarks>
/// <para>
/// This composite layer turns a sentence of integer token/character indices into the dense
/// per-token representation that the downstream word-level BiLSTM-CRF consumes. It implements
/// the two complementary embedding streams from Lample et al. (2016):
/// <list type="number">
/// <item><b>Word embeddings:</b> a learnable lookup table (initializable from pretrained GloVe
/// vectors) maps each word index to a dense vector — word identity and, when pretrained, semantic
/// similarity.</item>
/// <item><b>Character embeddings:</b> a small bidirectional LSTM reads each word's character
/// sequence and produces a fixed-size vector per word — morphology (capitalization, prefixes/suffixes,
/// the shape of out-of-vocabulary words) that the word lookup alone cannot represent.</item>
/// </list>
/// The two streams are concatenated per token, exactly as in the paper, giving a representation
/// of size <c>wordEmbeddingDim + charHiddenDim</c>.
/// </para>
/// <para>
/// <b>Implementation note — embeddings as linear layers.</b> An embedding lookup is mathematically a
/// linear projection of a one-hot index vector, so each lookup table is implemented as a no-frills
/// <see cref="DenseLayer{T}"/> applied to a one-hot encoding. This is deliberate: it routes the table
/// through the same gradient-tape-tracked matmul that trains every other dense layer, so the word and
/// character tables actually learn end-to-end. (A raw integer gather is faster for large vocabularies
/// but, in this engine's eager training path, does not propagate gradients back to the table — which
/// would leave the embeddings frozen at their random initialization.) For very large vocabularies the
/// one-hot matmul costs more memory than a gather; for typical NER vocabularies it is fine.
/// </para>
/// <para>
/// <b>Why this matters:</b> feeding a BiLSTM-CRF pre-computed, identity-only embeddings (or hash-derived
/// vectors) yields a model that can only memorize the training vocabulary, hallucinates on unseen words,
/// and — with a process-randomized hash — produces non-deterministic output. Owning real learnable word
/// and character tables is the standard fix.
/// </para>
/// <para>
/// <b>Input contract.</b> A single packed integer tensor of shape <c>[sequenceLength, 1 + maxWordLength]</c>
/// per sentence: column 0 holds the word index, columns 1..maxWordLength hold that word's character
/// indices (zero-padded). Index 0 is reserved for padding. Output shape is
/// <c>[sequenceLength, wordEmbeddingDim + charHiddenDim]</c>.
/// </para>
/// <para>
/// <b>For Beginners:</b> a network can't read text directly — words must become numbers. This layer is
/// the "reading" front-end: it looks up a learned vector for each word AND spells each word out
/// letter-by-letter through a tiny LSTM, so the model can also guess at words it never saw. It glues the
/// two together for every word and hands the result to the rest of the network.
/// </para>
/// </remarks>
[LayerCategory(LayerCategory.Other)]
[LayerTask(LayerTask.SequenceModeling)]
[LayerProperty(IsTrainable = true, ChangesShape = true, TestConstructorArgs = "10, 4, 8, 3, 5, 4, 6", TestInputShape = "4, 7")]
// The input carries TOKEN IDS, not measurements. Without this the layer had no port
// declaration at all, so a generated test fed it continuous random values -- negatives
// included -- and it failed on "Packed indices must be non-negative". EmbeddingLayer
// declares the same thing; this one simply never did.
[TensorPort("input", TensorPortDirection.Input, LayerInputDomainKind.IntegerIndices,
    Role = TensorPortRole.TokenIds, MaxExclusiveMember = "PackedIndexUpperBound")]
[TensorPort("output", TensorPortDirection.Output, LayerInputDomainKind.Continuous,
    Role = TensorPortRole.Features)]
// Rank 2 and ONLY rank 2 - ForwardTraced opens with an explicit guard that throws for anything else:
// "expects rank-2 packed input [sequenceLength, 1 + maxWordLength]". No batch axis is declared because
// the layer does not have one; a sentence IS the unit, and the character BiLSTM already spends the
// batch slot on words (the comment in ForwardTraced: "words as batch, characters as time").
//
// Axis 0 is Time - it is the sentence's token position, the same axis the downstream BiLSTM-CRF treats
// as its sequence dimension. Axis 1 is Features on both sides, but it means different things: on the
// way in it is the PACKED column [word index, char indices...], on the way out the fused embedding.
// That is exactly why the output is Fixed and not Same - see OutputAxesFor.
[TensorLayout(TensorAxis.Time, TensorAxis.Features,
    Direction = TensorLayoutDirection.Input,
    Note = "Packed integer indices: column 0 is the word id, columns 1.. are its character ids.")]
[TensorLayout(TensorAxis.Time, TensorAxis.Features,
    Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class WordCharEmbeddingLayer<T> : LayerBase<T>, IShapeContract
{
    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// Hand-written because the two axes behave oppositely and the generator's default would make both
    /// <c>Same</c>. The sentence length is carried through untouched - <c>ForwardTraced</c> reads
    /// <c>seq = input.Shape[0]</c> and every intermediate keeps it - while the width is replaced
    /// outright: the packed <c>1 + maxWordLength</c> INDEX columns are consumed and what leaves is the
    /// concatenation of the two embedding streams.
    /// </para>
    /// <para>
    /// <c>Fixed(OutputEmbeddingDim)</c> is read off the layer's own property, which is
    /// <c>_wordEmbeddingDim + _charHiddenDim</c> - the same expression the base constructor uses for its
    /// declared output shape (<c>[sequenceLength, wordEmbeddingDim + charHiddenDim]</c>) and the size
    /// <c>Engine.TensorConcatenate([wordFeat, charFeat], axis: 1)</c> actually produces. It is NOT
    /// derivable from the input width, so no relation to the input axis exists.
    /// </para>
    /// </remarks>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        if (OutputEmbeddingDim <= 0) return null;

        if (inputRank == 2)
        {
            return new[]
            {
                new OutputAxisContract(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
                new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(OutputEmbeddingDim)),
            };
        }

        if (inputRank == 3)
        {
            return new[]
            {
                new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
                new OutputAxisContract(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
                new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(OutputEmbeddingDim)),
            };
        }

        return null;
    }

    // These read ONE-HOT vocabularies, not the packed id tensor this layer receives. Chained
    // sizing seeded them from the layer's own [seq, 1 + maxWordLength] input, so the word
    // embedding came up 7 wide against a checkpoint holding the 10-wide vocabulary.
    [SubLayerInput("_wordVocabSize")]
    private readonly DenseLayer<T> _wordEmbedding;
    [SubLayerInput("_charVocabSize")]
    private readonly DenseLayer<T> _charEmbedding;
    private readonly BidirectionalLayer<T> _charBiLstm;

    private readonly int _wordVocabSize;
    private readonly int _charVocabSize;
    private readonly int _maxWordLength;
    private readonly int _wordEmbeddingDim;
    private readonly int _charHiddenDim;

    /// <summary>
    /// Gets the dimensionality of the per-token output vector
    /// (<c>wordEmbeddingDim + charHiddenDim</c>) that feeds the downstream word-level BiLSTM.
    /// </summary>
    public int OutputEmbeddingDim => _wordEmbeddingDim + _charHiddenDim;

    /// <summary>
    /// Upper bound for the packed tensor's mixed word/character index domain.
    /// </summary>
    /// <remarks>
    /// Column zero uses the word vocabulary while the remaining columns use the character
    /// vocabulary. The port contract validates the tensor as a whole, so its safe global bound is
    /// the larger cardinality; <see cref="NormalizeIndex"/> applies the column-specific bound and
    /// maps a legal packed value outside that column's vocabulary to UNK.
    /// </remarks>
    private int PackedIndexUpperBound => Math.Max(_wordVocabSize, _charVocabSize);

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <summary>Construction state: the 'charEmbeddingDim' the layer was built with.</summary>
    private readonly int _charEmbeddingDim;

    /// <summary>Construction state: the 'sequenceLength' the layer was built with.</summary>
    private readonly int _sequenceLength;

    /// <summary>
    /// Initializes a new <see cref="WordCharEmbeddingLayer{T}"/>.
    /// </summary>
    /// <param name="wordVocabSize">Number of word types in the word vocabulary (index 0 = padding).</param>
    /// <param name="wordEmbeddingDim">Word embedding dimension (Lample et al. use 100, matching GloVe-100d).</param>
    /// <param name="charVocabSize">Number of distinct characters in the character vocabulary (index 0 = padding).</param>
    /// <param name="charEmbeddingDim">Character embedding dimension (Lample et al. use 25).</param>
    /// <param name="charHiddenDim">Hidden units per direction of the character BiLSTM (Lample et al. use 25).</param>
    /// <param name="sequenceLength">Fixed sentence length in tokens (matches the CRF's sequence dimension).</param>
    /// <param name="maxWordLength">Maximum number of characters per word; longer words are truncated.</param>
    public WordCharEmbeddingLayer(
        int wordVocabSize,
        int wordEmbeddingDim,
        int charVocabSize,
        int charEmbeddingDim,
        int charHiddenDim,
        int sequenceLength,
        int maxWordLength)
        : base(
            [sequenceLength, 1 + maxWordLength],
            [sequenceLength, wordEmbeddingDim + charHiddenDim],
            (IActivationFunction<T>)new IdentityActivation<T>())
    {
        _sequenceLength = sequenceLength;
        _charEmbeddingDim = charEmbeddingDim;
        if (wordVocabSize <= 0) throw new ArgumentOutOfRangeException(nameof(wordVocabSize));
        if (wordEmbeddingDim <= 0) throw new ArgumentOutOfRangeException(nameof(wordEmbeddingDim));
        if (charVocabSize <= 0) throw new ArgumentOutOfRangeException(nameof(charVocabSize));
        if (charEmbeddingDim <= 0) throw new ArgumentOutOfRangeException(nameof(charEmbeddingDim));
        if (charHiddenDim <= 0) throw new ArgumentOutOfRangeException(nameof(charHiddenDim));
        if (sequenceLength <= 0) throw new ArgumentOutOfRangeException(nameof(sequenceLength));
        if (maxWordLength <= 0) throw new ArgumentOutOfRangeException(nameof(maxWordLength));

        _wordVocabSize = wordVocabSize;
        _charVocabSize = charVocabSize;
        _maxWordLength = maxWordLength;
        _wordEmbeddingDim = wordEmbeddingDim;
        _charHiddenDim = charHiddenDim;

        // Embedding tables implemented as linear layers over one-hot indices (see class remarks):
        // this keeps the tables on the gradient tape so they train end-to-end.
        _wordEmbedding = new DenseLayer<T>(wordEmbeddingDim, (IActivationFunction<T>?)new IdentityActivation<T>());
        _charEmbedding = new DenseLayer<T>(charEmbeddingDim, (IActivationFunction<T>?)new IdentityActivation<T>());

        // Character-level bidirectional LSTM. mergeMode=true (element-wise add of the two
        // directions) keeps the per-word character representation at charHiddenDim.
        var charLstm = new LSTMLayer<T>(charHiddenDim);
        _charBiLstm = new BidirectionalLayer<T>(charLstm, mergeMode: true,
            (IActivationFunction<T>?)new IdentityActivation<T>());

        // Register children so TapeTrainingStep.CollectParameters discovers and trains the
        // word/char embedding tables and the character BiLSTM end-to-end.
        RegisterSubLayer(_wordEmbedding);
        RegisterSubLayer(_charEmbedding);
        RegisterSubLayer(_charBiLstm);
    }

    /// <summary>
    /// Gets the underlying word-embedding linear layer, exposed so a model can initialize it from
    /// pretrained vectors. The weight matrix has shape <c>[wordVocabSize, wordEmbeddingDim]</c>;
    /// row <c>i</c> is the embedding of word index <c>i</c>.
    /// </summary>
    public DenseLayer<T> WordEmbedding => _wordEmbedding;

    /// <summary>
    /// Runs the word + character embedding front-end.
    /// </summary>
    /// <param name="input">Packed integer tensor of shape <c>[sequenceLength, 1 + maxWordLength]</c>:
    /// column 0 is the word index, columns 1.. are the word's character indices (zero-padded).</param>
    /// <returns>Per-token representation of shape <c>[sequenceLength, wordEmbeddingDim + charHiddenDim]</c>.</returns>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank is not (2 or 3))
            throw new ArgumentException(
                $"WordCharEmbeddingLayer expects rank-2 [sequenceLength, 1 + maxWordLength] or rank-3 [batch, sequenceLength, 1 + maxWordLength] packed input; got rank {input.Rank}.",
                nameof(input));

        bool isBatched = input.Rank == 3;
        int batch = isBatched ? input.Shape[0] : 1;
        int seqPerSample = isBatched ? input.Shape[1] : input.Shape[0];
        int packedWidth = isBatched ? input.Shape[2] : input.Shape[1];
        if (packedWidth != 1 + _maxWordLength)
            throw new ArgumentException(
                $"WordCharEmbeddingLayer expects packed width {1 + _maxWordLength} (1 word index + {_maxWordLength} char indices); got {packedWidth}.",
                nameof(input));

        Tensor<T> flatInput = isBatched
            ? Engine.Reshape(input, [checked(batch * seqPerSample), packedWidth])
            : input;
        int seq = flatInput.Shape[0];

        // Build one-hot encodings (constants; no gradient w.r.t. indices). The linear layers then
        // project them, which is an embedding lookup that the gradient tape can train. PAD (index 0)
        // is masked: padded sequence rows and padded character slots must NOT contribute trainable
        // features, and they must NOT be averaged into the character pooling, or short words and
        // padding rows would learn a spurious PAD embedding.
        // Packed ids are rounded half to even (Math.Round's default), then normalized per stream.
        var packedIds = Engine.TensorRound(flatInput).Cast<int>().ToArray();
        var wordIds = new int[seq];
        var charIds = new int[seq * _maxWordLength];
        for (int s = 0; s < seq; s++)
        {
            wordIds[s] = NormalizeIndex(packedIds[s * packedWidth], _wordVocabSize);
            for (int c = 0; c < _maxWordLength; c++)
                charIds[s * _maxWordLength + c] = NormalizeIndex(packedIds[s * packedWidth + 1 + c], _charVocabSize);
        }

        Tensor<T> wordOneHot, charOneHot, tokenMask, charMask, charScale;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            // 0 == PAD: a PAD word leaves its one-hot row empty and its token mask zero; a PAD char is skipped.
            var wordIdTensor = new Tensor<int>(wordIds, [seq]);
            var charIdTensor = new Tensor<int>(charIds, [seq, _maxWordLength]);
            var realWord = Engine.Reshape(Engine.TensorGreaterThan(wordIdTensor, 0).Cast<T>(), [seq, 1]);
            var realChar = Engine.Reshape(
                Engine.TensorGreaterThan(charIdTensor, 0).Cast<T>(), [seq, _maxWordLength, 1]);
            wordOneHot = Engine.TensorMultiply(
                Engine.TensorOneHot<T>(wordIdTensor, _wordVocabSize),
                Engine.TensorBroadcastTo(realWord, [seq, _wordVocabSize]));
            charOneHot = Engine.TensorMultiply(
                // OneHot flattens the index positions into rows. Restore the word/character
                // axes before masking and treating words as the character BiLSTM's batch.
                Engine.Reshape(Engine.TensorOneHot<T>(charIdTensor, _charVocabSize),
                    [seq, _maxWordLength, _charVocabSize]),
                Engine.TensorBroadcastTo(realChar, [seq, _maxWordLength, _charVocabSize]));
            tokenMask = Engine.TensorBroadcastTo(realWord, [seq, OutputEmbeddingDim]); // 1 on real tokens, 0 on PAD rows

            // Real (non-PAD) chars per word; the first count positions of the char BiLSTM output are pooled.
            var charCounts = Engine.ReduceSum(Engine.Reshape(realChar, [seq, _maxWordLength]), [1], keepDims: true);
            var positions = Engine.TensorBroadcastTo(
                Engine.Reshape(Engine.TensorArange<T>(0, _maxWordLength, 1), [1, _maxWordLength]), [seq, _maxWordLength]);
            var pooled = Engine.TensorLessThan(positions, Engine.TensorBroadcastTo(charCounts, [seq, _maxWordLength]));
            charMask = Engine.TensorBroadcastTo(
                Engine.Reshape(pooled, [seq, _maxWordLength, 1]), [seq, _maxWordLength, _charHiddenDim]);
            charScale = Engine.TensorBroadcastTo(
                Engine.TensorReciprocal(Engine.TensorClampMin(charCounts, NumOps.One)), [seq, _charHiddenDim]);
        }

        // Word stream: [seq, wordVocab] -> [seq, wordEmbeddingDim].
        var wordFeat = _wordEmbedding.Forward(wordOneHot);

        // Character stream: [seq, maxWordLength, charVocab] -> [seq, maxWordLength, charEmbeddingDim]
        // -> char BiLSTM (words as batch, characters as time) -> [seq, maxWordLength, charHiddenDim]
        // -> mean-pool over the REAL characters only -> [seq, charHiddenDim].
        // Pool, mask and concat go through the tape-tracked op family (TensorMultiply / ReduceSum /
        // TensorConcatenate) so the gradient flows back into the character BiLSTM and both embedding
        // tables. (Engine.ReduceMax / Engine.Concat are NOT autodiff nodes — using them here would
        // silently sever the gradient and freeze the embeddings.)
        var charEmb = _charEmbedding.Forward(charOneHot);
        var charBi = _charBiLstm.Forward(charEmb);

        // Zero the padded character positions before pooling, and divide by the real char count so a
        // 3-letter word isn't diluted by maxWordLength-3 zero rows.
        // charBi has shape [seq, maxWordLength, charHiddenDim] (BiLSTM output, merged directions).
        var charSum = Engine.ReduceSum(Engine.TensorMultiply(charBi, charMask), [1], keepDims: false);
        var charFeat = Engine.TensorMultiply(charSum, charScale);

        // Concatenate the two streams per token, then mask PAD rows to zero: [seq, wordEmbeddingDim + charHiddenDim].
        var fused = Engine.TensorConcatenate([wordFeat, charFeat], axis: 1);
        var masked = Engine.TensorMultiply(fused, tokenMask);
        return isBatched
            ? Engine.Reshape(masked, [batch, seqPerSample, OutputEmbeddingDim])
            : masked;
    }

    private static int NormalizeIndex(int idx, int vocabSize)
    {
        if (idx < 0)
            throw new ArgumentOutOfRangeException(nameof(idx), "Packed indices must be non-negative.");
        // Out-of-range positive ids map to UNK (index 1), NOT PAD (index 0) — an unseen token is
        // "unknown", not "absent". Falls back to PAD only for a degenerate size-1 vocabulary.
        if (idx >= vocabSize) return vocabSize > 1 ? 1 : 0;
        return idx;
    }

    /// <inheritdoc/>
    public override void UpdateParameters(T learningRate)
    {
        _wordEmbedding.UpdateParameters(learningRate);
        _charEmbedding.UpdateParameters(learningRate);
        _charBiLstm.UpdateParameters(learningRate);
    }

    /// <inheritdoc/>
    public override void ResetState()
    {
        _wordEmbedding.ResetState();
        _charEmbedding.ResetState();
        _charBiLstm.ResetState();
    }
}
