using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Initialization;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;

namespace AiDotNet.ModelLoading.Pretrained;

/// <summary>The sizes and conventions of a decoder of the Llama family, under transformers' configuration meanings.</summary>
internal sealed record DecoderConfiguration(
    int VocabularySize, int HiddenSize, int IntermediateSize, int NumLayers, int NumHeads, int NumKvHeads, int HeadSize,
    int MaxPositions, double RopeTheta, double NormEpsilon)
{
    /// <summary>The feed-forward gate's activation, by its transformers name.</summary>
    public string Activation { get; init; } = "silu";

    /// <summary>Whether the query, key and value projections have biases (Qwen2, ChatGLM3).</summary>
    public bool QueryKeyValueBias { get; init; }

    /// <summary>Whether the attention's output projection has a bias.</summary>
    public bool OutputBias { get; init; }

    /// <summary>Whether the feed-forward projections have biases.</summary>
    public bool FeedForwardBias { get; init; }

    /// <summary>Whether embeddings are multiplied by the square root of the hidden width (Gemma).</summary>
    public bool ScaleEmbedding { get; init; }

    /// <summary>Whether an RMSNorm multiplies by one plus its stored weight (Gemma).</summary>
    public bool NormAddsOne { get; init; }

    /// <summary>The rotary encoding's scaling rule, or null.</summary>
    public RotaryScaling? RotaryScaling { get; init; }

    /// <summary>Each layer's local attention window, 0 for none; null when no layer has one.</summary>
    public IReadOnlyList<int>? SlidingWindows { get; init; }

    /// <summary>The dropout rate on attention weights while training.</summary>
    public double AttentionDropout { get; init; }

    /// <summary>ChatGLM: half of each head is rotated, padding has no position, and the checkpoint fuses its projections.</summary>
    public bool ChatGlm { get; init; }

    /// <summary>The decoder <paramref name="config"/> describes, with the conventions its family does not write down.</summary>
    /// <param name="config">The parsed <c>config.json</c>.</param>
    /// <param name="queryKeyValueBias">Whether the family has q, k and v biases that config.json does not mention (Qwen2).</param>
    /// <param name="scaleEmbedding">See <see cref="ScaleEmbedding"/>.</param>
    /// <param name="normAddsOne">See <see cref="NormAddsOne"/>.</param>
    public static DecoderConfiguration From(HuggingFaceConfig config, bool queryKeyValueBias, bool scaleEmbedding, bool normAddsOne) =>
        new(config.VocabSize, config.HiddenSize, config.IntermediateSize, config.NumHiddenLayers, config.NumAttentionHeads,
            config.NumKeyValueHeads, config.HeadDim, config.MaxPositionEmbeddings, config.RopeTheta, config.RmsNormEps)
        {
            Activation = config.HiddenActivation,
            QueryKeyValueBias = queryKeyValueBias || config.AttentionBias,
            OutputBias = config.AttentionBias,
            FeedForwardBias = config.MlpBias,
            ScaleEmbedding = scaleEmbedding,
            NormAddsOne = normAddsOne,
            RotaryScaling = config.RopeScaling,
            SlidingWindows = config.SlidingWindows,
            AttentionDropout = config.AttentionDropout,
        };
}

/// <summary>
/// The layers every decoder of the Llama family shares: a token table, pre-norm blocks of causal rotary grouped-query
/// attention and a gated feed-forward network, and a final RMSNorm. A language model adds its head; a text encoder ends here.
/// </summary>
internal sealed class DecoderStack<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>The standard deviation of the initial weights (<c>initializer_range</c>).</summary>
    private const double InitializerRange = 0.02;

    private readonly DecoderConfiguration _configuration;

    public DecoderStack(DecoderConfiguration configuration, IActivationFunction<T>? activation = null)
    {
        _configuration = configuration;
        int hidden = configuration.HiddenSize;
        Embedding = new EmbeddingLayer<T>(configuration.VocabularySize, hidden, configuration.ScaleEmbedding ? Math.Sqrt(hidden) : 1.0)
        {
            InitializationStrategy = Initialization(),
        };
        activation ??= HuggingFaceActivations.Create<T>(configuration.Activation);
        for (int i = 0; i < configuration.NumLayers; i++)
        {
            // An untouched layer allocates nothing: weights appear when first used or loaded.
            var attention = new GroupedQueryAttentionLayer<T>(
                sequenceLength: configuration.MaxPositions, embeddingDimension: hidden, numHeads: configuration.NumHeads,
                numKVHeads: configuration.NumKvHeads, initializationStrategy: Initialization(), deferAllocation: true,
                headDimension: configuration.HeadSize, useProjectionBias: configuration.QueryKeyValueBias, useCausalMask: true,
                slidingWindowSize: configuration.SlidingWindows?[i] ?? 0)
            {
                UseOutputBias = configuration.OutputBias,
                UseChatGlmPadding = configuration.ChatGlm,
            };
            // The rotary tables grow with the sequence; starting them at a 128K context would cost gigabytes over a deep stack.
            attention.ConfigurePositionalEncoding(PositionalEncodingType.Rotary, configuration.RopeTheta, Math.Min(configuration.MaxPositions, 4096));
            var scaling = configuration.ChatGlm ? RotaryScaling.Partial(0.5, configuration.MaxPositions) : configuration.RotaryScaling;
            if (scaling is not null) attention.ConfigureRotaryScaling(scaling);
            attention.ConfigureAttentionDropout(configuration.AttentionDropout);

            var block = new PreLNTransformerBlock<T>(hidden, configuration.IntermediateSize, attention, activation, gated: true,
                configuration.NormEpsilon, configuration.FeedForwardBias);
            foreach (var dense in new[] { Gate(block), block.FfnUp, block.FfnDown }) dense.InitializationStrategy = Initialization();
            Blocks.Add(block);
        }
        FinalNorm = new RMSNormalizationLayer<T>(hidden, configuration.NormEpsilon);
    }

    public EmbeddingLayer<T> Embedding { get; }

    public List<PreLNTransformerBlock<T>> Blocks { get; } = new();

    public RMSNormalizationLayer<T> FinalNorm { get; }

    public IEnumerable<ILayer<T>> Layers => new ILayer<T>[] { Embedding }.Concat(Blocks).Concat(new ILayer<T>[] { FinalNorm });

    /// <summary>The stack inside <paramref name="layers"/>, which <see cref="Layers"/> gave, or null when they are others.</summary>
    private static (EmbeddingLayer<T> Embedding, List<PreLNTransformerBlock<T>> Blocks, RMSNormalizationLayer<T> Norm)? Find(
        IReadOnlyList<ILayer<T>> layers)
    {
        if (layers.Count < 3 || layers[0] is not EmbeddingLayer<T> embedding || layers[layers.Count - 1] is not RMSNormalizationLayer<T> norm)
            return null;
        var blocks = layers.OfType<PreLNTransformerBlock<T>>().ToList();
        return blocks.Count == layers.Count - 2 ? (embedding, blocks, norm) : null;
    }

    /// <summary>
    /// The final hidden states of <paramref name="tokens"/> with padding (0 in <paramref name="mask"/>) hidden from real tokens.
    /// </summary>
    public static Tensor<T> ForwardMasked(IReadOnlyList<ILayer<T>> layers, Tensor<T> tokens, Tensor<T> mask)
    {
        var (embedding, blocks, norm) = Find(layers)
            ?? throw new NotSupportedException("An attention mask needs the default encoder; this conditioner runs a custom layer list.");
        var x = embedding.Forward(tokens);
        foreach (var block in blocks) x = block.Forward(x, mask);
        return norm.Forward(x);
    }

    /// <summary>Whether a stored tensor belongs to the stack: everything but a language model's head and rotary tables.</summary>
    public static bool IsStackTensor(string name) =>
        !name.StartsWith("lm_head.", StringComparison.Ordinal)
        && name.IndexOf("output_layer.", StringComparison.Ordinal) < 0
        && !name.EndsWith("inv_freq", StringComparison.Ordinal);

    /// <summary>
    /// Loads a Hugging Face state dict of <paramref name="configuration"/>'s family into <paramref name="layers"/>, which
    /// <see cref="Layers"/> gave, tensor by tensor.
    /// </summary>
    public static void Load(IReadOnlyList<ILayer<T>> layers, DecoderConfiguration configuration, TorchTensorSource source)
    {
        var (embedding, blocks, norm) = Find(layers)
            ?? throw new NotSupportedException("A published checkpoint needs the default encoder; this conditioner runs a custom layer list.");
        var engine = AiDotNetEngine.Current;
        int hidden = configuration.HiddenSize, intermediate = configuration.IntermediateSize;
        bool glm = configuration.ChatGlm;

        // A whole language model prefixes its decoder's names; the decoder saved alone does not.
        string prefix = glm ? "transformer." : "model.";
        string table = glm ? "embedding.word_embeddings.weight" : "embed_tokens.weight";
        if (!source.Contains(prefix + table)) prefix = string.Empty;

        void Values(string name, int[] shape, Tensor<T> target)
        {
            source.CopyTo(prefix + name, shape, target);
            engine.InvalidatePersistentTensor(target);
        }
        void Norm(string name, RMSNormalizationLayer<T> layer)
        {
            var gain = layer.GetGammaTensor();
            Values(name, new[] { hidden }, gain);
            if (!configuration.NormAddsOne) return;
            engine.TensorAddInPlace(gain, engine.TensorFullLike(gain, NumOps.One));
            engine.InvalidatePersistentTensor(gain);
        }
        void Linear(string name, int outputs, int inputs, params (Tensor<T> Target, int[] Rows)[] parts) =>
            Scatter(source, prefix + name, new[] { outputs, inputs }, inputs, parts);
        void Dense(string name, DenseLayer<T> layer, int outputs, int inputs)
        {
            Linear(name + ".weight", outputs, inputs, (layer.GetWeights(), InOrder(outputs)));
            if (layer.UseBias) Values(name + ".bias", new[] { outputs }, layer.GetBiases());
        }

        Values(table, new[] { configuration.VocabularySize, hidden }, embedding.GetMaterializedEmbeddingTable());
        int queryWidth = configuration.NumHeads * configuration.HeadSize, keyWidth = configuration.NumKvHeads * configuration.HeadSize;
        for (int i = 0; i < blocks.Count; i++)
        {
            var block = blocks[i];
            var attention = (GroupedQueryAttentionLayer<T>)block.AttentionLayer;
            string p = glm ? $"encoder.layers.{i}." : $"layers.{i}.";
            Norm(p + "input_layernorm.weight", block.Norm1);
            Norm(p + "post_attention_layernorm.weight", block.Norm2);
            if (glm)
            {
                // Its rotary pairs are already adjacent, as this layer's are.
                int all = queryWidth + (2 * keyWidth);
                string fused = p + "self_attention.query_key_value.";
                Linear(fused + "weight", all, hidden, (attention.GetQueryWeights(), InOrder(queryWidth)),
                    (attention.GetKeyWeights(), InOrder(keyWidth)), (attention.GetValueWeights(), InOrder(keyWidth)));
                if (configuration.QueryKeyValueBias)
                {
                    var (query, key, value) = attention.GetProjectionBiases();
                    Scatter(source, prefix + fused + "bias", new[] { all }, 1,
                        (query, InOrder(queryWidth)), (key, InOrder(keyWidth)), (value, InOrder(keyWidth)));
                }
                Linear(p + "self_attention.dense.weight", hidden, queryWidth, (attention.GetOutputWeights(), InOrder(hidden)));
                Linear(p + "mlp.dense_h_to_4h.weight", 2 * intermediate, hidden,
                    (Gate(block).GetWeights(), InOrder(intermediate)), (block.FfnUp.GetWeights(), InOrder(intermediate)));
                Dense(p + "mlp.dense_4h_to_h", block.FfnDown, hidden, intermediate);
                continue;
            }

            // transformers pairs lane j with lane j + half; this layer pairs neighbours.
            var queryRows = Interleaved(configuration.NumHeads, configuration.HeadSize);
            var keyRows = Interleaved(configuration.NumKvHeads, configuration.HeadSize);
            string a = p + "self_attn.";
            Linear(a + "q_proj.weight", queryWidth, hidden, (attention.GetQueryWeights(), queryRows));
            Linear(a + "k_proj.weight", keyWidth, hidden, (attention.GetKeyWeights(), keyRows));
            Linear(a + "v_proj.weight", keyWidth, hidden, (attention.GetValueWeights(), InOrder(keyWidth)));
            Linear(a + "o_proj.weight", hidden, queryWidth, (attention.GetOutputWeights(), InOrder(hidden)));
            if (configuration.QueryKeyValueBias)
            {
                var (query, key, value) = attention.GetProjectionBiases();
                Scatter(source, prefix + a + "q_proj.bias", new[] { queryWidth }, 1, (query, queryRows));
                Scatter(source, prefix + a + "k_proj.bias", new[] { keyWidth }, 1, (key, keyRows));
                Values(a + "v_proj.bias", new[] { keyWidth }, value);
            }
            if (configuration.OutputBias) Values(a + "o_proj.bias", new[] { hidden }, attention.GetOutputBias());
            Dense(p + "mlp.gate_proj", Gate(block), intermediate, hidden);
            Dense(p + "mlp.up_proj", block.FfnUp, intermediate, hidden);
            Dense(p + "mlp.down_proj", block.FfnDown, hidden, intermediate);
        }
        Norm(glm ? "encoder.final_layernorm.weight" : "norm.weight", norm);
    }

    private static DenseLayer<T> Gate(PreLNTransformerBlock<T> block) =>
        block.FfnGate ?? throw new InvalidOperationException("The decoder block has no gate projection.");

    private static NormalInitializationStrategy<T> Initialization() => new(0.0, InitializerRange);

    private static int[] InOrder(int rows) => Enumerable.Range(0, rows).ToArray();

    /// <summary>Where each stored row of a rotary projection goes: lanes j and j + half of a head become 2j and 2j + 1.</summary>
    private static int[] Interleaved(int heads, int headSize)
    {
        int half = headSize / 2;
        return Enumerable.Range(0, heads * headSize).Select(row =>
        {
            int lane = row % headSize;
            return row - lane + (lane < half ? 2 * lane : (2 * (lane - half)) + 1);
        }).ToArray();
    }

    // Reads a stored [rows, inputs] matrix whose consecutive rows belong to the given projections, and writes each row as
    // a column of its [inputs, outputs] weight. Rows maps a projection's stored rows to its columns.
    [AiDotNet.Attributes.ScalarKernel("Scatters decoded checkpoint values into transposed, reordered weights once, at load.")]
    private static void Scatter(TorchTensorSource source, string name, int[] shape, int inputs, params (Tensor<T> Target, int[] Rows)[] parts)
    {
        source.ReadChunks(name, shape, (start, values) =>
        {
            int row = start / inputs, column = start % inputs, part = 0;
            while (part < parts.Length && row >= parts[part].Rows.Length) row -= parts[part++].Rows.Length;
            for (int k = 0; k < values.Length;)
            {
                if (part == parts.Length)
                    throw new InvalidDataException($"'{name}' has more values than [{string.Join(", ", shape)}]; build the model with the checkpoint's configuration.");
                var (target, rows) = parts[part];
                var weights = target.AsWritableSpan();
                for (; k < values.Length && row < rows.Length; k++)
                {
                    weights[(column * rows.Length) + rows[row]] = NumOps.FromDouble(values[k]);
                    if (++column < inputs) continue;
                    column = 0;
                    row++;
                }
                if (row < rows.Length) continue;
                row = 0;
                part++;
            }
        });
        foreach (var (target, _) in parts)
        {
            target.IncrementVersion();
            AiDotNetEngine.Current.InvalidatePersistentTensor(target);
        }
    }
}
