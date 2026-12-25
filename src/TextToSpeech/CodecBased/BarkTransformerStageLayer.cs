using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Inference;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.TextToSpeech.CodecBased;

/// <summary>
/// Shared GPT transformer used by Bark's semantic, coarse, and fine stages.
/// </summary>
/// <remarks>
/// The layer owns every trainable sublayer and registers those children once. Parameter counting,
/// save/load, cloning, gradients, and device movement therefore flow through the normal
/// <see cref="LayerBase{T}"/> lifecycle instead of Bark maintaining parallel hand-written lists.
/// </remarks>
[AutoParameters]
[LayerCategory(LayerCategory.Transformer)]
[LayerTask(LayerTask.SequenceModeling)]
[LayerProperty(IsTrainable = true, ChangesShape = true, HasTrainingMode = true, Cost = ComputeCost.High)]
[TensorPort("input", TensorPortDirection.Input, LayerInputDomainKind.IntegerIndices,
    Role = TensorPortRole.TokenIds, MaxExclusiveMember = "InputVocabularySize")]
[TensorPort("output", TensorPortDirection.Output, LayerInputDomainKind.Continuous,
    Role = TensorPortRole.Output)]
[TensorLayout(TensorAxis.Time, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    Direction = TensorLayoutDirection.Output)]
internal partial class BarkTransformerStageLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly BarkStageOptions _options;
    private readonly int _inputStreams;
    private readonly int _outputHeads;
    private readonly EmbeddingLayer<T> _tokenEmbedding;
    // Fine codebooks 1 and up. Each predicted codebook shares its embedding with its own output head.
    private readonly TiedEmbeddingLayer<T>[] _codebookEmbeddings;
    private readonly EmbeddingLayer<T> _positionEmbeddings;
    private readonly TransformerEncoderBlock<T>[] _blocks;
    private readonly LayerNormalizationLayer<T> _finalNormalization;
    // The head of a single-stream stage; the fine stage's heads are _codebookEmbeddings.
    private readonly DenseLayer<T>? _languageModelHead;
    private KVCache<T>? _cache;
    private bool _cachedAttentionInstalled;

    internal BarkTransformerStageLayer(
        BarkStageOptions options,
        int inputStreams = 1,
        int outputHeads = 1)
        : this(
            options?.InputVocabularySize ?? 0,
            options?.OutputVocabularySize ?? 0,
            options?.HiddenSize ?? 0,
            options?.NumberOfLayers ?? 0,
            options?.NumberOfHeads ?? 0,
            options?.BlockSize ?? 0,
            options?.FeedForwardSize ?? 0,
            options?.Dropout ?? 0.0,
            options?.IsCausal ?? false,
            inputStreams,
            outputHeads)
    {
        if (options is null) throw new ArgumentNullException(nameof(options));
    }

    /// <summary>
    /// Reconstructs a Bark transformer stage from its complete saved architecture state.
    /// </summary>
    /// <remarks>
    /// Every architecture-bearing argument is marked for the generated layer-state factory. This
    /// keeps clone/checkpoint restore generic: adding this composite required no switch branch in
    /// the deserializer and cannot drift from the constructor used for a forward pass.
    /// </remarks>
    public BarkTransformerStageLayer(
        [LayerState] int inputVocabularySize,
        [LayerState] int outputVocabularySize,
        [LayerState] int hiddenSize,
        [LayerState] int numberOfLayers,
        [LayerState] int numberOfHeads,
        [LayerState] int blockSize,
        [LayerState] int feedForwardSize,
        [LayerState] double dropout,
        [LayerState] bool isCausal,
        [LayerState] int inputStreams = 1,
        [LayerState] int outputHeads = 1)
        : base([LayerShape.Dynamic], [LayerShape.Dynamic, outputVocabularySize])
    {
        var options = new BarkStageOptions
        {
            InputVocabularySize = inputVocabularySize,
            OutputVocabularySize = outputVocabularySize,
            HiddenSize = hiddenSize,
            NumberOfLayers = numberOfLayers,
            NumberOfHeads = numberOfHeads,
            BlockSize = blockSize,
            FeedForwardSize = feedForwardSize,
            Dropout = dropout,
            IsCausal = isCausal,
        };
        options.Validate(nameof(options));
        if (inputStreams <= 0) throw new ArgumentOutOfRangeException(nameof(inputStreams));
        if (outputHeads <= 0) throw new ArgumentOutOfRangeException(nameof(outputHeads));

        _options = options.Copy();
        _inputStreams = inputStreams;
        _outputHeads = outputHeads;
        if (inputStreams == 1 ? outputHeads != 1 : outputHeads >= inputStreams)
            throw new ArgumentOutOfRangeException(nameof(outputHeads),
                "A stage of one stream has one head; a stage of several has fewer heads than streams.");
        _tokenEmbedding = TorchStart<T>.Embedding(_options.InputVocabularySize, _options.HiddenSize);
        RegisterSubLayer(_tokenEmbedding);
        _codebookEmbeddings = new TiedEmbeddingLayer<T>[inputStreams - 1];
        for (int stream = 0; stream < _codebookEmbeddings.Length; stream++)
        {
            _codebookEmbeddings[stream] = new TiedEmbeddingLayer<T>(TiedVocabularySize, _options.HiddenSize);
            // The shared weight is the head's, so it starts as a linear layer does: uniform in ±1/√width.
            if (stream >= TiedTableIndex(0))
                TorchStart<T>.Seeded(new AiDotNet.Initialization.TorchDefaultInitializationStrategy<T>(), _codebookEmbeddings[stream])
                    .InitializeWeights(_codebookEmbeddings[stream].Table, _options.HiddenSize, TiedVocabularySize);
            RegisterSubLayer(_codebookEmbeddings[stream]);
        }

        _positionEmbeddings = TorchStart<T>.Embedding(_options.BlockSize, _options.HiddenSize);
        RegisterSubLayer(_positionEmbeddings);

        _blocks = new TransformerEncoderBlock<T>[_options.NumberOfLayers];
        for (int layer = 0; layer < _blocks.Length; layer++)
        {
            var block = new TransformerEncoderBlock<T>(
                _options.HiddenSize,
                _options.NumberOfHeads,
                _options.FeedForwardSize > 0 ? _options.FeedForwardSize : checked(_options.HiddenSize * 4),
                _options.Dropout,
                new ExactGELUActivation<T>());
            if (block.AttentionLayer is MultiHeadAttentionLayer<T> attention)
                attention.UseCausalMask = _options.IsCausal;
            _blocks[layer] = block;
            RegisterSubLayer(block);
        }

        _finalNormalization = new LayerNormalizationLayer<T>(_options.HiddenSize);
        RegisterSubLayer(_finalNormalization);

        if (inputStreams == 1)
        {
            _languageModelHead = new DenseLayer<T>(
                _options.OutputVocabularySize,
                (IActivationFunction<T>)new IdentityActivation<T>(),
                TorchStart<T>.Default,
                BiasMode.Never);
            RegisterSubLayer(_languageModelHead);
        }
    }

    /// <summary>Names a stage saved since its prompts are merged and its fine heads are its embeddings.</summary>
    internal const string OfficialFormKey = "OfficialForm";

    /// <inheritdoc />
    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        metadata[OfficialFormKey] = "1";
        return metadata;
    }

    private int InputVocabularySize => _options.InputVocabularySize;
    private int OutputVocabularySize => _options.OutputVocabularySize;
    private int HiddenSize => _options.HiddenSize;
    private int NumberOfLayers => _options.NumberOfLayers;
    private int NumberOfHeads => _options.NumberOfHeads;
    private int BlockSize => _options.BlockSize;
    private int FeedForwardSize => _options.FeedForwardSize;
    private double Dropout => _options.Dropout;
    private int InputStreams => _inputStreams;
    private int OutputHeads => _outputHeads;

    private int TiedVocabularySize => Math.Max(_options.InputVocabularySize, _options.OutputVocabularySize);

    // The first predicted codebook follows all supplied streams. Codebook zero
    // has a separate token embedding and is absent from _codebookEmbeddings.
    private int TiedTableIndex(int outputHead) => outputHead + (_inputStreams - _outputHeads) - 1;

    internal BarkStageOptions Options => _options.Copy();

    internal bool IsCausal => _options.IsCausal;

    internal bool IsCacheActive => _cache is not null && _blocks.All(
        block => block.AttentionLayer is CachedMultiHeadAttention<T> { InferenceMode: true });

    internal int CachedTokenCount => _cache?.CurrentLength ?? 0;

    public override bool SupportsTraining => true;

    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => inputRank switch
    {
        1 =>
        [
            new OutputAxisContract(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
            new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_options.OutputVocabularySize)),
        ],
        2 =>
        [
            new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new OutputAxisContract(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
            new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_options.OutputVocabularySize)),
        ],
        _ => null,
    };

    internal long EstimatedParameterCount
    {
        get
        {
            long hidden = _options.HiddenSize;
            long perBlock = 4L * hidden * hidden + 2L * hidden
                + 2L * hidden * (_options.FeedForwardSize > 0
                    ? _options.FeedForwardSize
                    : checked(_options.HiddenSize * 4))
                + (_options.FeedForwardSize > 0
                    ? _options.FeedForwardSize
                    : checked(_options.HiddenSize * 4))
                + hidden;
            return checked(
                (long)_options.InputVocabularySize * hidden
                + (long)(_inputStreams - 1) * TiedVocabularySize * hidden
                + (long)_options.BlockSize * hidden
                + (long)_options.NumberOfLayers * perBlock
                + 2L * hidden
                + (_inputStreams == 1 ? hidden * _options.OutputVocabularySize : 0L));
        }
    }

    protected override Tensor<T> ForwardTraced(Tensor<T> input)
        => ForwardSingleStream(input, useCache: false, positionOffset: 0, outputHead: 0);

    internal Tensor<T> ForwardUncached(Tensor<T> tokenIds, int outputHead = 0)
        => ForwardSingleStream(tokenIds, useCache: false, positionOffset: 0, outputHead);

    internal Tensor<T> BeginCachedSequence(Tensor<T> promptTokenIds, int outputHead = 0)
    {
        ClearCache();
        return ForwardSingleStream(promptTokenIds, useCache: true, positionOffset: 0, outputHead);
    }

    /// <summary>Runs the semantic prompt: the embeddings of the text and of the voice's history, two token rows of one length,
    /// are added position by position, and the tokens after them follow (official <c>merge_context</c>).</summary>
    internal Tensor<T> ForwardMergedPrompt(Tensor<T> text, Tensor<T> history, Tensor<T> following, bool useCache)
    {
        if (_inputStreams != 1)
            throw new InvalidOperationException("Only a stage of one stream merges two token rows.");
        if (text.Rank != 2 || history.Rank != 2 || following.Rank != 2 || text.Shape[1] != history.Shape[1])
            throw new ArgumentException("The text and the history must be [1, time] of one length, and the tokens after them [1, time].", nameof(history));
        int sequence = text.Shape[1] + following.Shape[1];
        ValidateSequenceLength(sequence);
        if (useCache) ClearCache();
        else if (_cachedAttentionInstalled) SetCachedInferenceMode(false);

        var merged = Engine.TensorAdd(_tokenEmbedding.Forward(text), _tokenEmbedding.Forward(history));
        var hidden = Engine.TensorConcatenate(new[] { merged, _tokenEmbedding.Forward(following) }, 1);
        return ProjectHidden(RunBlocks(AddPositions(hidden, sequence, 0)), 1, sequence, outputHead: 0);
    }

    private void ClearCache()
    {
        if (!_options.IsCausal)
            throw new InvalidOperationException("KV caching is only valid for Bark's causal semantic and coarse stages.");

        EnsureCachedAttentionInstalled();
        (_cache ?? throw new InvalidOperationException("_cache is null where it is required.")).Clear();
        SetCachedInferenceMode(true);
    }

    internal Tensor<T> AppendCachedToken(int tokenId, int outputHead = 0)
    {
        if (_cache is null || !_cachedAttentionInstalled)
            throw new InvalidOperationException("BeginCachedSequence must be called before appending a token.");
        if (_cache.CurrentLength >= _options.BlockSize)
            throw new InvalidOperationException(
                $"The Bark {_options.BlockSize}-token KV cache is full. Start a new sliding-window prefill before appending.");

        var token = new Tensor<T>([1, 1]);
        token[0, 0] = NumOps.FromDouble(tokenId);
        SetCachedInferenceMode(true);
        return ForwardSingleStream(token, useCache: true, positionOffset: _cache.CurrentLength, outputHead);
    }

    internal Tensor<T> ForwardCodebooks(int[,] codebooks, int outputHead)
    {
        if (codebooks is null) throw new ArgumentNullException(nameof(codebooks));
        if (codebooks.GetLength(0) != _inputStreams)
            throw new ArgumentException(
                $"This Bark stage expects {_inputStreams} codebook streams, but received {codebooks.GetLength(0)}.",
                nameof(codebooks));
        ValidateHead(outputHead);

        int frames = codebooks.GetLength(1);
        ValidateSequenceLength(frames);
        var hidden = new Tensor<T>([1, frames, _options.HiddenSize]);
        // Bark fine head h predicts codebook h + n_codes_given and may only observe embeddings
        // through that target codebook. Later codebooks are padding, not model inputs.
        int targetCodebook = outputHead + (_inputStreams - _outputHeads);
        int participatingStreams = Math.Min(_inputStreams, targetCodebook + 1);
        for (int stream = 0; stream < participatingStreams; stream++)
        {
            var row = new int[frames];
            Buffer.BlockCopy(codebooks, stream * frames * sizeof(int), row, 0, frames * sizeof(int));
            var tokens = new Tensor<int>(row, [1, frames]).Cast<T>();
            hidden = Engine.TensorAdd(hidden, stream == 0
                ? _tokenEmbedding.Forward(tokens)
                : _codebookEmbeddings[stream - 1].Forward(tokens));
        }

        hidden = AddPositions(hidden, frames, 0);
        return ProjectHidden(RunBlocks(hidden), 1, frames, outputHead);
    }

    internal Vector<T> LastTokenLogits(Tensor<T> logits)
    {
        bool rankThree = logits.Shape.Length == 3;
        bool rankTwo = logits.Shape.Length == 2;
        if ((!rankThree && !rankTwo)
            || rankThree && (logits.Shape[0] != 1 || logits.Shape[2] != _options.OutputVocabularySize)
            || rankTwo && logits.Shape[1] != _options.OutputVocabularySize)
        {
            throw new ArgumentException(
                $"Expected Bark logits [time, {_options.OutputVocabularySize}] or [1, time, {_options.OutputVocabularySize}], got [{string.Join(", ", logits.Shape)}].",
                nameof(logits));
        }

        int last = rankThree ? logits.Shape[1] - 1 : logits.Shape[0] - 1;
        int vocabulary = _options.OutputVocabularySize;
        var row = rankThree
            ? Engine.TensorSlice(logits, [0, last, 0], [1, 1, vocabulary])
            : Engine.TensorSlice(logits, [last, 0], [1, vocabulary]);
        return new Vector<T>(row.ToArray());
    }

    internal void ResetCache()
    {
        _cache?.Clear();
        SetCachedInferenceMode(false);
    }

    public override void ResetState()
    {
        _tokenEmbedding.ResetState();
        for (int stream = 0; stream < _codebookEmbeddings.Length; stream++)
            _codebookEmbeddings[stream].ResetState();
        _positionEmbeddings.ResetState();
        for (int layer = 0; layer < _blocks.Length; layer++)
            _blocks[layer].ResetState();
        _finalNormalization.ResetState();
        _languageModelHead?.ResetState();
        ResetCache();
    }

    private Tensor<T> ForwardSingleStream(
        Tensor<T> tokenIds,
        bool useCache,
        int positionOffset,
        int outputHead)
    {
        if (_inputStreams != 1)
            throw new InvalidOperationException("Use ForwardCodebooks for a multi-codebook Bark stage.");
        ValidateHead(outputHead);

        bool wasRankOne = tokenIds.Shape.Length == 1;
        Tensor<T> normalized;
        if (wasRankOne)
            normalized = Engine.Reshape(tokenIds, [1, tokenIds.Shape[0]]);
        else if (tokenIds.Shape.Length == 2)
            normalized = tokenIds;
        else
            throw new ArgumentException("Bark token input must have shape [time] or [batch, time].", nameof(tokenIds));

        int batch = normalized.Shape[0];
        int sequence = normalized.Shape[1];
        if (batch != 1 && useCache)
            throw new ArgumentException("The contiguous Bark KV cache currently supports one sequence per generation session.", nameof(tokenIds));
        ValidateSequenceLength(sequence, positionOffset);

        if (_cachedAttentionInstalled)
            SetCachedInferenceMode(useCache);

        var hidden = _tokenEmbedding.Forward(normalized);
        hidden = AddPositions(hidden, sequence, positionOffset);
        hidden = RunBlocks(hidden);
        var logits = ProjectHidden(hidden, batch, sequence, outputHead);
        return wasRankOne
            ? Engine.Reshape(logits, [sequence, _options.OutputVocabularySize])
            : logits;
    }

    private Tensor<T> AddPositions(Tensor<T> hidden, int sequence, int positionOffset)
    {
        int batches = hidden.Shape[0];
        var ids = new int[batches * sequence];
        for (int index = 0; index < ids.Length; index++) ids[index] = positionOffset + index % sequence;
        var positions = new Tensor<int>(ids, [batches, sequence]).Cast<T>();
        return Engine.TensorAdd(hidden, _positionEmbeddings.Forward(positions));
    }

    private Tensor<T> RunBlocks(Tensor<T> hidden)
    {
        for (int layer = 0; layer < _blocks.Length; layer++)
            hidden = _blocks[layer].Forward(hidden);
        return _finalNormalization.Forward(hidden);
    }

    private Tensor<T> ProjectHidden(Tensor<T> hidden, int batch, int sequence, int outputHead)
    {
        var flat = Engine.Reshape(hidden, [checked(batch * sequence), _options.HiddenSize]);
        var logits = _languageModelHead is { } head ? head.Forward(flat) : _codebookEmbeddings[TiedTableIndex(outputHead)].Logits(flat);
        if (logits.Shape[1] > _options.OutputVocabularySize)
            logits = Engine.TensorSlice(logits, [0, 0], [flat.Shape[0], _options.OutputVocabularySize]);
        return Engine.Reshape(logits, [batch, sequence, _options.OutputVocabularySize]);
    }

    /// <summary>Loads a released stage's weights, named as in the official <c>GPT</c> and <c>FineGPT</c>. The released linear layers
    /// have no biases; a norm without one gets 0.</summary>
    internal void LoadTorchWeights(TorchTensorSource source)
    {
        int width = _options.HiddenSize, vocabulary = _options.OutputVocabularySize;
        int inner = _options.FeedForwardSize > 0 ? _options.FeedForwardSize : checked(width * 4);
        if (source.Contains("transformer.h.0.attn.c_attn.bias"))
            throw new NotSupportedException("This stage has biases in its attention projections; the released Bark checkpoints have none.");
        double[] Bias(string name, int size) => source.Contains(name) ? source.Read(name, new[] { size }) : new double[size];
        void Norm(LayerBase<T> layer, string name) => TorchParameters.LayerNorm(Engine, (LayerNormalizationLayer<T>)layer,
            source.Read(name + ".weight", new[] { width }), Bias(name + ".bias", width));
        void Fill(Tensor<T> target, double[] values)
        {
            using var sourceValues = new Tensor<double>(values, target.Shape.ToArray());
            using var converted = Engine.TensorCast<double, T>(sourceValues);
            Engine.TensorCopy(converted, target);
            Engine.InvalidatePersistentTensor(target);
        }
        // The library's matrices are [in, out], PyTorch's [out, in].
        void Projection(Tensor<T> target, double[] weight, int firstRow)
        {
            var values = new double[width * width];
            for (int output = 0; output < width; output++)
                for (int input = 0; input < width; input++)
                    values[input * width + output] = weight[(firstRow + output) * width + input];
            Fill(target, values);
        }

        bool fine = _inputStreams > 1;
        TorchParameters.Parameters(_tokenEmbedding, source, fine ? "transformer.wtes.0.weight" : "transformer.wte.weight",
            new[] { _options.InputVocabularySize, width });
        for (int stream = 0; stream < _codebookEmbeddings.Length; stream++)
            _codebookEmbeddings[stream].LoadTable(source, $"transformer.wtes.{stream + 1}.weight");
        TorchParameters.Parameters(_positionEmbeddings, source, "transformer.wpe.weight", new[] { _options.BlockSize, width });
        for (int layer = 0; layer < _blocks.Length; layer++)
        {
            string name = $"transformer.h.{layer}.";
            if (_blocks[layer].AttentionLayer is not MultiHeadAttentionLayer<T> attention)
                throw new InvalidOperationException("Load the weights before the first cached generation.");
            var weight = source.Read(name + "attn.c_attn.weight", new[] { 3 * width, width });
            Projection(attention.GetQueryWeights(), weight, 0);
            Projection(attention.GetKeyWeights(), weight, width);
            Projection(attention.GetValueWeights(), weight, 2 * width);
            Projection(attention.GetOutputWeights(), source.Read(name + "attn.c_proj.weight", new[] { width, width }), 0);
            Fill(attention.GetOutputBias(), new double[width]);
            Norm(_blocks[layer].Norm1Layer, name + "ln_1");
            Norm(_blocks[layer].Norm2Layer, name + "ln_2");
            TorchParameters.Linear(Engine, (DenseLayer<T>)_blocks[layer].FfnUpLayer, width, inner,
                source.Read(name + "mlp.c_fc.weight", new[] { inner, width }), new double[inner]);
            TorchParameters.Linear(Engine, (DenseLayer<T>)_blocks[layer].FfnDownLayer, inner, width,
                source.Read(name + "mlp.c_proj.weight", new[] { width, inner }), new double[width]);
        }
        Norm(_finalNormalization, "transformer.ln_f");
        if (_languageModelHead is { } head)
            TorchParameters.Linear(Engine, head, width, vocabulary, source.Read("lm_head.weight", new[] { vocabulary, width }), null);
    }

    private void EnsureCachedAttentionInstalled()
    {
        if (_cachedAttentionInstalled) return;

        for (int layer = 0; layer < _blocks.Length; layer++)
        {
            if (_blocks[layer].AttentionLayer is not MultiHeadAttentionLayer<T> source)
                throw new InvalidOperationException("Bark can only install its KV cache over standard multi-head attention.");

            var replacement = new CachedMultiHeadAttention<T>(
                _options.BlockSize,
                _options.HiddenSize,
                _options.NumberOfHeads,
                // The fused kernel computes in single precision, also for double.
                useFlashAttention: typeof(T) != typeof(double),
                layerIndex: layer,
                useCausalMask: true,
                activationFunction: new IdentityActivation<T>());
            AiDotNet.Models.Parameters.ParameterTransfer.CopyLayer(source, replacement);
            _blocks[layer].ReplaceAttention(replacement);
        }

        _cache = new KVCache<T>(new KVCacheConfig
        {
            NumLayers = _blocks.Length,
            NumHeads = _options.NumberOfHeads,
            HeadDimension = _options.HiddenSize / _options.NumberOfHeads,
            MaxSequenceLength = _options.BlockSize,
            MaxBatchSize = 1,
            PreAllocate = false,
        });
        for (int layer = 0; layer < _blocks.Length; layer++)
        {
            var attention = (CachedMultiHeadAttention<T>)_blocks[layer].AttentionLayer;
            attention.Cache = _cache;
            attention.LayerIndex = layer;
        }
        _cachedAttentionInstalled = true;
    }

    private void SetCachedInferenceMode(bool enabled)
    {
        if (!_cachedAttentionInstalled) return;
        for (int layer = 0; layer < _blocks.Length; layer++)
            ((CachedMultiHeadAttention<T>)_blocks[layer].AttentionLayer).InferenceMode = enabled;
    }

    private void ValidateSequenceLength(int sequence, int positionOffset = 0)
    {
        if (sequence <= 0)
            throw new ArgumentException("Bark transformer sequences cannot be empty.");
        if (positionOffset < 0 || sequence + positionOffset > _options.BlockSize)
            throw new ArgumentException(
                $"Bark sequence positions [{positionOffset}, {positionOffset + sequence}) exceed this stage's block size {_options.BlockSize}.");
    }

    private void ValidateHead(int outputHead)
    {
        if (outputHead < 0 || outputHead >= _outputHeads)
            throw new ArgumentOutOfRangeException(nameof(outputHead));
    }
}
