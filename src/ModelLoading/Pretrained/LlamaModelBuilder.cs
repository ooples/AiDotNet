using AiDotNet.ActivationFunctions;
using AiDotNet.Agentic.Models.Local;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.ModelLoading.Pretrained;

/// <summary>
/// Reconstructs a LLaMA-family decoder (LLaMA / Mistral / Qwen2) from a Hugging Face
/// <see cref="HuggingFaceConfig"/> and loads its pretrained weights from a safetensors/GGUF
/// tensor source. The result is a plain <see cref="NeuralNetwork{T}"/> whose layer stack is the
/// canonical servable decoder — <c>[EmbeddingLayer, PreLNTransformerBlock×N, RMSNorm, DenseLayer]</c> —
/// so it runs through the existing paged / continuous-batching / tensor-parallel serving path unchanged.
/// </summary>
/// <typeparam name="T">The numeric type used for computation.</typeparam>
/// <remarks>
/// <para>
/// Faithfulness: RMSNorm + RoPE grouped-query attention + gated SwiGLU FFN, all bias-free, matching
/// the reference architecture (Touvron 2023; Shazeer 2020). Weight layouts follow the AiDotNet layer
/// conventions: attention and dense projections store <c>[in, out]</c>, so Hugging Face's <c>[out, in]</c>
/// matrices are transposed on load; the embedding table is <c>[vocab, hidden]</c> in both.
/// </para>
/// </remarks>
public static class LlamaModelBuilder<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>The architecture family names this builder recognizes (matched against config.json's
    /// <c>architectures[0]</c> / <c>model_type</c>, case-insensitively).</summary>
    public static IReadOnlyList<string> SupportedArchitectures { get; } = new[]
    {
        "LlamaForCausalLM", "MistralForCausalLM",
        "llama", "mistral",
    };

    /// <summary>
    /// Builds and weight-loads a decoder for <paramref name="config"/> from <paramref name="weights"/>.
    /// </summary>
    /// <param name="config">The parsed <c>config.json</c>.</param>
    /// <param name="weights">The tensor source (a loaded safetensors file or GGUF), keyed by Hugging Face
    /// parameter names (e.g. <c>model.layers.0.self_attn.q_proj.weight</c>).</param>
    /// <param name="warmupSequenceLength">Sequence length of the one-shot warmup forward used to
    /// materialize lazily-shaped weights before loading. Must be ≥ 1.</param>
    /// <returns>A ready-to-serve <see cref="NeuralNetwork{T}"/>.</returns>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="config"/> or
    /// <paramref name="weights"/> is null.</exception>
    /// <exception cref="InvalidDataException">Thrown when a required tensor is absent, has an
    /// unsupported shape, or the config's head geometry cannot be represented.</exception>
    public static NeuralNetwork<T> Build(HuggingFaceConfig config, INamedTensorSource weights,
        DecoderOptions<T>? options = null, int warmupSequenceLength = 8)
    {
        Guard.NotNull(config);
        Guard.NotNull(weights);
        if (warmupSequenceLength < 1)
            throw new ArgumentOutOfRangeException(nameof(warmupSequenceLength));
        var opt = options ?? DecoderOptions<T>.Llama;

        int hidden = config.HiddenSize;
        int numHeads = config.NumAttentionHeads;
        int numKVHeads = config.NumKeyValueHeads;
        // Honor an explicit head_dim (e.g. Gemma-style, where numHeads*headDim != hidden); the attention
        // layer is built with this head dimension and the projection widths follow from it.
        int headDim = config.HeadDim;
        bool explicitHeadDim = headDim != hidden / numHeads;
        int kvDim = numKVHeads * headDim;
        int intermediate = config.IntermediateSize;
        int vocab = config.VocabSize;
        int maxPos = config.MaxPositionEmbeddings;

        // ---- assemble the canonical servable decoder stack ----
        // Gemma multiplies token embeddings by sqrt(hidden). Hugging Face does it at runtime, so it is the embedding's
        // output scale here, not baked into the table: a tied LM head must read the raw weights.
        var embedding = new EmbeddingLayer<T>(vocab, hidden,
            outputScale: opt.ScaleEmbeddingBySqrtHidden ? Math.Sqrt(hidden) : 1.0);
        var layers = new List<ILayer<T>> { embedding };

        // RoPE convention reconciliation. AiDotNet applies interleaved (GPT-J) RoPE through its numerically
        // stable fused kernel. Raw HuggingFace safetensors store q/k for the half-split (rotate_half) convention,
        // so we permute their q/k projection rows into the interleaved layout at load (the same reconciliation
        // llama.cpp performs). Permuting q and k identically leaves the q-dot-k score invariant and aligns each rotation
        // pair with its frequency, so interleaved RoPE on the permuted weights reproduces HF outputs exactly.
        // GGUF checkpoints are already stored pre-permuted, so they load unchanged (ShouldPermuteRope also sees
        // through the Phi-3/DBRX fused-projection adapters to detect a GGUF source behind them).
        bool permuteRopeQK = ShouldPermuteRope(weights);

        var blocks = new PreLNTransformerBlock<T>[config.NumHiddenLayers];
        for (int i = 0; i < config.NumHiddenLayers; i++)
        {
            var attention = new GroupedQueryAttentionLayer<T>(
                sequenceLength: maxPos, embeddingDimension: hidden, numHeads: numHeads, numKVHeads: numKVHeads,
                headDimension: explicitHeadDim ? headDim : null, useProjectionBias: opt.UseAttentionQkvBias,
                useCausalMask: true);
            LlamaModelBuilder<T>.ConfigureRotary(attention, config, maxPos);

            // Gated FFN (bias-free): SiLU gate for LLaMA/Mistral/Qwen2/Phi-3, GELU (GeGLU) for Gemma.
            var block = new PreLNTransformerBlock<T>(
                hiddenSize: hidden, ffnDim: intermediate, attention: attention,
                ffnActivation: opt.FfnActivation, gated: true, normEpsilon: config.RmsNormEps);
            blocks[i] = block;
            layers.Add(block);
        }

        var finalNorm = new RMSNormalizationLayer<T>(hidden, config.RmsNormEps);
        layers.Add(finalNorm);

        var lmHead = CreateLmHead(embedding, config.TieWordEmbeddings, vocab);
        layers.Add(lmHead);

        var architecture = new NeuralNetworkArchitecture<T>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.TextGeneration,
            complexity: NetworkComplexity.Simple,
            inputSize: 1, outputSize: vocab, layers: layers);
        var network = LlamaModelBuilder<T>.CreateImportNetwork(architecture);

        // Materialize every lazily-shaped weight (GQA projections, FFN dense matrices, LM head) with a
        // single warmup forward, so the per-layer SetParameters/gamma writes below have real tensors to fill.
        var warmup = new Tensor<T>(new[] { 1, warmupSequenceLength });
        for (int p = 0; p < warmupSequenceLength; p++)
            warmup[0, p] = NumOps.Zero;
        network.Predict(warmup);

        // ---- load pretrained weights ----
        // Embedding: HF model.embed_tokens.weight is [vocab, hidden] row-major - the same layout AiDotNet uses. Loaded raw:
        // Gemma's sqrt(hidden) is the embedding's output scale, so a tied LM head reads the same raw table Hugging Face does.
        embedding.SetParameters(new Vector<T>(ReadTensor(weights, EmbedName, vocab * hidden)));

        for (int i = 0; i < config.NumHiddenLayers; i++)
        {
            var block = blocks[i];
            string p = $"model.layers.{i}.";

            // RMSNorm gammas ([hidden]) load directly into the live gamma tensors (Gemma: gamma = weight + 1).
            LoadGamma(block.Norm1, weights, p + "input_layernorm.weight", hidden, opt.RmsNormAddsOne);
            LoadGamma(block.Norm2, weights, p + "post_attention_layernorm.weight", hidden, opt.RmsNormAddsOne);

            if (opt.UseAttentionQkvBias)
                LoadAttentionBiased((GroupedQueryAttentionLayer<T>)block.AttentionLayer, weights, p, numHeads, numKVHeads, headDim, hidden, permuteRopeQK);
            else
                LoadAttention((GroupedQueryAttentionLayer<T>)block.AttentionLayer, weights, p, numHeads, numKVHeads, headDim, hidden, permuteRopeQK);

            // Gated SwiGLU FFN: gate/up are [intermediate, hidden] → [hidden, intermediate]; down is
            // [hidden, intermediate] → [intermediate, hidden]. Each DenseLayer stores [in, out] + zero bias.
            LoadDense(block.FfnGate ?? throw new InvalidOperationException("gated block missing FfnGate"),
                weights, p + "mlp.gate_proj.weight", outDim: intermediate, inDim: hidden);
            LoadDense(block.FfnUp, weights, p + "mlp.up_proj.weight", outDim: intermediate, inDim: hidden);
            LoadDense(block.FfnDown, weights, p + "mlp.down_proj.weight", outDim: hidden, inDim: intermediate);
        }

        LoadGamma(finalNorm, weights, "model.norm.weight", hidden, opt.RmsNormAddsOne);

        // LM head: HF lm_head.weight is [vocab, hidden]; when tie_word_embeddings, reuse the embedding.
        LoadLmHead(lmHead, weights, vocab, hidden);

        return network;
    }

    internal const string EmbedName = "model.embed_tokens.weight";
    internal const string LmHeadName = "lm_head.weight";

    // Loads a GQA layer's Q/K/V/O projections (HF [out,in] -> layer [in,out]) + zero output bias, in the
    // layer's SetParameters order (Q, K, V, O, bias). Shared by the dense and MoE decoder builders.
    internal static void LoadAttention(GroupedQueryAttentionLayer<T> attn, INamedTensorSource weights,
        string layerPrefix, int numHeads, int numKVHeads, int headDim, int hidden, bool permuteRope = false)
    {
        int kvDim = numKVHeads * headDim;
        // q/k rows are permuted from HF half-split to interleaved layout when permuteRope is set (see Build);
        // v and o carry no RoPE and are never permuted.
        var qT = LoadRopeProjection(weights, layerPrefix + "self_attn.q_proj.weight", outDim: numHeads * headDim, inDim: hidden, ropeHeads: numHeads, headDim: headDim, permuteRope: permuteRope);
        var kT = LoadRopeProjection(weights, layerPrefix + "self_attn.k_proj.weight", outDim: kvDim, inDim: hidden, ropeHeads: numKVHeads, headDim: headDim, permuteRope: permuteRope);
        var vT = TransposeOutInToInOut(weights, layerPrefix + "self_attn.v_proj.weight", outDim: kvDim, inDim: hidden);
        var oT = TransposeOutInToInOut(weights, layerPrefix + "self_attn.o_proj.weight", outDim: hidden, inDim: numHeads * headDim);
        var attnParams = Concat(qT, kT, vT, oT, new T[hidden]); // trailing zeros = output bias
        attn.SetParameters(new Vector<T>(attnParams));
    }

    /// <summary>
    /// Creates the network a builder loads checkpoint weights into, with automatic weight streaming off. A builder runs a
    /// warmup forward to materialize lazy weights and then writes the checkpoint into them; above the auto-streaming
    /// threshold (500M parameters) that warmup, in inference mode, moved every weight into a read-only bf16 streaming
    /// store, and the load's first SetParameters threw (a read-only streaming store cannot be written). Imported weights
    /// stay resident at full precision; a caller that wants streaming configures it explicitly after the load.
    /// <para>
    /// The LM head emits raw logits (no softmax), so the training loss is softmax cross-entropy on logits, Hugging Face's
    /// <c>labels=</c> loss (<c>torch.nn.functional.cross_entropy</c>). The TextGeneration task default,
    /// CategoricalCrossEntropyLoss, expects probabilities and takes log(clamp(p, 1e-7)) of the logits, which leaves every
    /// non-positive logit without gradient.
    /// </para>
    /// </summary>
    internal static NeuralNetwork<T> CreateImportNetwork(NeuralNetworkArchitecture<T> architecture)
    {
        var network = new NeuralNetwork<T>(architecture, lossFunction: new CrossEntropyWithLogitsLoss<T>());
        network.DisableAutoStreaming();
        return network;
    }

    // Reads an HF [outDim, inDim] q/k projection, optionally reorders each head's headDim output rows from the
    // HF half-split (rotate_half) layout into the interleaved (GPT-J) layout so that AiDotNet's interleaved RoPE
    // reproduces HF results, then transposes to the layer's [inDim, outDim]. Reused by the biased loader.
    internal static T[] LoadRopeProjection(INamedTensorSource weights, string name, int outDim, int inDim,
        int ropeHeads, int headDim, bool permuteRope)
    {
        var src = ReadTensor(weights, name, outDim * inDim); // HF [outDim, inDim] row-major
        if (permuteRope)
            src = PermuteRopeRowsHalfToInterleaved(src, ropeHeads, headDim, inDim);
        var dst = new T[inDim * outDim];
        for (int o = 0; o < outDim; o++)
            for (int i = 0; i < inDim; i++)
                dst[i * outDim + o] = src[o * inDim + i];
        return dst;
    }

    // Reorders the output rows of an HF [heads*headDim, inDim] q or k projection from the half-split
    // convention (lane i pairs with lane i+headDim/2) into the interleaved convention (lane 2i pairs with 2i+1):
    // newRow[2i] = oldRow[i], newRow[2i+1] = oldRow[i+headDim/2], applied within each head's headDim block.
    internal static T[] PermuteRopeRowsHalfToInterleaved(T[] hf, int heads, int headDim, int inDim)
    {
        if (hf is null) throw new ArgumentNullException(nameof(hf));
        if (heads <= 0 || headDim <= 0 || inDim <= 0)
            throw new ArgumentOutOfRangeException(nameof(headDim), $"heads/headDim/inDim must all be positive (heads={heads}, headDim={headDim}, inDim={inDim}).");
        if ((headDim & 1) != 0)
            throw new ArgumentException($"headDim must be even for half-split RoPE (got {headDim}).", nameof(headDim));
        if (hf.Length != (long)heads * headDim * inDim)
            throw new ArgumentException($"input length {hf.Length} does not match heads*headDim*inDim ({(long)heads * headDim * inDim}).", nameof(hf));
        int half = headDim / 2;
        var outp = new T[hf.Length];
        for (int h = 0; h < heads; h++)
        {
            long baseRow = (long)h * headDim;
            for (int p = 0; p < headDim; p++)
            {
                int srcLane = (p % 2 == 0) ? (p / 2) : (half + p / 2);
                Array.Copy(hf, (baseRow + srcLane) * inDim, outp, (baseRow + p) * inDim, inDim);
            }
        }
        return outp;
    }

    /// <summary>
    /// Whether a decoder builder must permute its q/k projection rows from the HuggingFace half-split
    /// (rotate_half) layout into the interleaved (GPT-J) layout that AiDotNet's RoPE kernel applies. Raw HF
    /// safetensors need the permute; GGUF checkpoints are pre-permuted by llama.cpp and must NOT be permuted.
    /// The Phi-3 / DBRX fused-projection and renaming adapters are unwrapped so a GGUF source behind them is
    /// still detected. NOTE: Cohere/Command-R stores q/k in the interleaved layout natively (its HF
    /// <c>rotate_half</c> is even/odd interleaved), so its builder must NOT call this — it never permutes.
    /// </summary>
    internal static bool ShouldPermuteRope(INamedTensorSource weights) => !IsGgufBacked(weights);

    private static bool IsGgufBacked(INamedTensorSource weights) => weights switch
    {
        GgufModelSource => true,
        FusedProjectionSource fused => IsGgufBacked(fused.Inner),
        DbrxTensorSource dbrx => IsGgufBacked(dbrx.Inner),
        FusedExpertSource experts => IsGgufBacked(experts.Inner),
        _ => false,
    };

    /// <summary>
    /// Configures the checkpoint's rotary position encoding on a decoder attention layer: <c>rope_theta</c> and, when the
    /// config declares one, its <c>rope_scaling</c> rule (llama3, longrope, yarn, linear, dynamic) with the attention
    /// factor transformers multiplies cos and sin by. Every pretrained decoder builder configures RoPE through here.
    /// </summary>
    internal static void ConfigureRotary(GroupedQueryAttentionLayer<T> attention, HuggingFaceConfig config, int maxPositions)
    {
        attention.ConfigurePositionalEncoding(PositionalEncodingType.Rotary, config.RopeTheta, maxPositions);
        if (config.RopeScaling is { } scaling)
            attention.ConfigureRotaryScaling(scaling);
    }

    // Loads a DenseLayer's weights ([in, out] after transposing HF's [out, in]) and a zero bias.
    /// <summary>
    /// Creates the LM head. A tied checkpoint (<c>tie_word_embeddings</c>) gets a head that shares the embedding's table,
    /// as Hugging Face ties them by reference: a dense copy would break the tie on the first training step and hold a
    /// second vocabulary × hidden matrix. An untied checkpoint keeps its own dense head.
    /// </summary>
    internal static ILayer<T> CreateLmHead(EmbeddingLayer<T> embedding, bool tieWordEmbeddings, int vocab, double logitScale = 1.0)
        => tieWordEmbeddings
            ? new TiedEmbeddingHeadLayer<T>(embedding, logitScale)
            : new DenseLayer<T>(vocab, activationFunction: new IdentityActivation<T>());

    /// <summary>
    /// Loads the LM head. A tied head has no weights of its own (it reads the embedding, loaded separately) and only
    /// takes the inference int8 copy when the source provides one; an untied head loads <c>lm_head.weight</c>.
    /// </summary>
    internal static void LoadLmHead(ILayer<T> head, INamedTensorSource weights, int vocab, int hidden, double logitScale = 1.0)
    {
        if (head is TiedEmbeddingHeadLayer<T> tied)
        {
            InstallTiedQ8IfAvailable(tied, weights, vocab, hidden);
            return;
        }

        if (!HasTensor(weights, LmHeadName))
            throw new InvalidDataException(
                "config does not tie word embeddings but lm_head.weight is absent from the checkpoint.");
        var dense = (DenseLayer<T>)head;
        LoadDense(dense, weights, LmHeadName, outDim: vocab, inDim: hidden);
        if (logitScale != 1.0)
        {
            // An untied head owns its weights, so a constant logit scale can be folded into them (weights and bias).
            var parameters = dense.GetParameters();
            var scale = NumOps.FromDouble(logitScale);
            var scaled = new T[parameters.Length];
            for (int k = 0; k < scaled.Length; k++) scaled[k] = NumOps.Multiply(parameters[k], scale);
            dense.SetParameters(new Vector<T>(scaled));
        }
    }

    // GGUF stores the token embedding as Q8_0 [vocab, hidden], which is exactly the block-Q8 kernel's [N, K]: the tied
    // head can run its inference GEMM on it directly, as an untied head does on its own Q8 weight.
    private static void InstallTiedQ8IfAvailable(TiedEmbeddingHeadLayer<T> head, INamedTensorSource weights, int vocab, int hidden)
    {
        if (typeof(T) != typeof(float)) return;
        if ((hidden % 32) != 0) return;
        if (weights is not GgufModelSource gguf) return;
        if (!gguf.TryReadQ8_0(EmbedName, out var qs, out var scales)) return;
        if (qs.Length != (long)vocab * hidden || scales.Length != (long)vocab * (hidden / 32)) return;
        head.SetQuantizedTableQ8_0(qs, scales);
    }
    internal static void LoadDense(DenseLayer<T> dense, INamedTensorSource weights, string name, int outDim, int inDim)
        => LoadDense(dense, weights, name, outDim, inDim, scratch: null);

    // The weight, transposed to [in, out], followed by a zero bias. With a scratch buffer the values are decoded
    // straight into it and copied into the layer, so a load of thousands of weights (an MoE's experts) allocates
    // nothing per weight; without one, a single exact-size array.
    internal static void LoadDense(DenseLayer<T> dense, INamedTensorSource weights, string name, int outDim, int inDim,
        WeightLoadScratch<T>? scratch)
    {
        int weightCount = checked(outDim * inDim);
        int total = checked(weightCount + outDim);
        T[] buffer = scratch is null ? new T[total] : scratch.Rent(total);
        DecodeTransposed(weights, name, outDim, inDim, buffer);
        Array.Clear(buffer, weightCount, outDim); // bias
        dense.SetParameters(scratch is null ? new Vector<T>(buffer) : Vector<T>.Wrap(buffer, 0, total));
        InstallQ8IfAvailable(dense, weights, name, outDim, inDim);
    }

    // If the source is a GGUF file whose weight is stored Q8_0 and this is a float model, install the native
    // Q8_0 blocks on the layer so inference runs the block-Q8_0 GEMM directly on int8 (no fp32 expansion).
    // GGUF's native Q8_0 linear layout is [out, in] with 32-value blocks contiguous along `in` — exactly the
    // block-Q8_0 kernel's expected [N, K] layout, so no transpose is applied. The fp32 weights loaded above
    // stay as the training/serialization source of truth.
    private static void InstallQ8IfAvailable(DenseLayer<T> dense, INamedTensorSource weights, string name, int outDim, int inDim)
    {
        if (typeof(T) != typeof(float)) return;
        if ((inDim % 32) != 0) return;
        if (weights is not GgufModelSource gguf) return;
        if (!gguf.TryReadQ8_0(name, out var qs, out var scales)) return;
        if (qs.Length != (long)outDim * inDim || scales.Length != (long)outDim * (inDim / 32)) return;
        dense.SetQuantizedWeightsQ8_0(qs, scales, inDim, outDim);
    }

    // Reads a bias tensor if present, otherwise returns a zero vector of the given length.
    internal static T[] OptionalBias(INamedTensorSource weights, string name, int length)
        => HasTensor(weights, name) ? ReadTensor(weights, name, length) : new T[length];

    // Loads a DenseLayer's weights ([in, out]) and its real bias ([out]) — for biased models (StarCoder2).
    internal static void LoadDenseBiased(DenseLayer<T> dense, INamedTensorSource weights, string weightName, string biasName, int outDim, int inDim)
    {
        var wInOut = TransposeOutInToInOut(weights, weightName, outDim, inDim);
        var bias = ReadTensor(weights, biasName, outDim);
        dense.SetParameters(new Vector<T>(Concat(wInOut, bias)));
    }

    // Loads a GQA layer's Q/K/V/O weights AND their real q/k/v/o biases (StarCoder2), in the layer's
    // biased SetParameters order (Q, K, V, O weights, then q, k, v biases, then the output bias).
    internal static void LoadAttentionBiased(GroupedQueryAttentionLayer<T> attn, INamedTensorSource weights,
        string layerPrefix, int numHeads, int numKVHeads, int headDim, int hidden, bool permuteRope = false)
    {
        int kvDim = numKVHeads * headDim, qDim = numHeads * headDim;
        var qT = LoadRopeProjection(weights, layerPrefix + "self_attn.q_proj.weight", outDim: qDim, inDim: hidden, ropeHeads: numHeads, headDim: headDim, permuteRope: permuteRope);
        var kT = LoadRopeProjection(weights, layerPrefix + "self_attn.k_proj.weight", outDim: kvDim, inDim: hidden, ropeHeads: numKVHeads, headDim: headDim, permuteRope: permuteRope);
        var vT = TransposeOutInToInOut(weights, layerPrefix + "self_attn.v_proj.weight", outDim: kvDim, inDim: hidden);
        var oT = TransposeOutInToInOut(weights, layerPrefix + "self_attn.o_proj.weight", outDim: hidden, inDim: qDim);
        // All projection biases are loaded when present and left zero otherwise (Qwen2 biases q/k/v but not o;
        // StarCoder2 biases all four). A q/k bias is one value per output row, so it takes the SAME half-split->
        // interleaved row permutation as its weight when permuteRope is set.
        var qB = OptionalBias(weights, layerPrefix + "self_attn.q_proj.bias", qDim);
        var kB = OptionalBias(weights, layerPrefix + "self_attn.k_proj.bias", kvDim);
        if (permuteRope)
        {
            qB = PermuteRopeRowsHalfToInterleaved(qB, numHeads, headDim, inDim: 1);
            kB = PermuteRopeRowsHalfToInterleaved(kB, numKVHeads, headDim, inDim: 1);
        }
        var vB = OptionalBias(weights, layerPrefix + "self_attn.v_proj.bias", kvDim);
        var oB = OptionalBias(weights, layerPrefix + "self_attn.o_proj.bias", hidden);
        // The layer's parameter layout is its trainable-field order: Q, K, V, O weights, then the OUTPUT bias, then the
        // q/k/v projection biases.
        attn.SetParameters(new Vector<T>(Concat(qT, kT, vT, oT, oB, qB, kB, vB)));
    }

    // Reads an RMSNorm weight and writes it into the layer's gamma, optionally as (weight + 1) for the
    // Gemma convention where the norm scales by (1 + weight).
    internal static void LoadGamma(RMSNormalizationLayer<T> norm, INamedTensorSource weights, string name, int hidden, bool addOne)
    {
        var gamma = ReadTensor(weights, name, hidden);
        if (addOne)
        {
            for (int i = 0; i < gamma.Length; i++)
                gamma[i] = NumOps.Add(gamma[i], NumOps.One);
        }
        WriteGamma(norm, gamma);
    }

    // Writes a [featureSize] gamma vector into an RMSNorm layer's gamma parameter. Routes through the
    // layer's SetParameters (an in-place copy that ALSO calls Engine.InvalidatePersistentTensor) instead of
    // writing the raw AsWritableSpan directly: the raw span is a documented escape hatch that does NOT bump
    // the tensor Version, so a gamma loaded under a live GPU engine would leave the persistent GPU buffer at
    // its construction-time value (gamma = 1) and every RMSNorm forward would run against the wrong scale.
    private static void WriteGamma(RMSNormalizationLayer<T> norm, T[] gamma)
    {
        long expected = norm.ParameterCount;
        if (expected != gamma.Length)
            throw new InvalidDataException(
                $"RMSNorm gamma length {expected} does not match loaded weight length {gamma.Length}.");
        norm.SetParameters(new Vector<T>(gamma));
    }

    // Reads a named tensor's values (row-major) as T, verifying the element count.
    [AiDotNet.Attributes.ScalarKernel("Converts decoded checkpoint values (double) to T once each at load; there is no bulk double-to-T conversion.")]
    internal static T[] ReadTensor(INamedTensorSource weights, string name, int expectedCount)
    {
        if (!HasTensor(weights, name))
            throw new InvalidDataException($"checkpoint is missing required tensor '{name}'.");
        var result = new T[expectedCount];
        if (result is float[] floats && TryDecodeFloat(weights, name, floats)) return result;
        if (TryDecode(weights, name, expectedCount, (offset, values) =>
            {
                for (int i = 0; i < values.Length; i++) result[offset + i] = NumOps.FromDouble(values[i]);
            }))
            return result;
        double[] raw = weights.ReadAsDouble(name);
        if (raw.Length != expectedCount)
            throw new InvalidDataException(
                $"tensor '{name}' has {raw.Length} elements, expected {expectedCount}.");
        for (int i = 0; i < raw.Length; i++)
            result[i] = NumOps.FromDouble(raw[i]);
        return result;
    }

    // Streams a safetensors-backed tensor through the reader's small reused buffer instead of materializing it as a
    // double[] (twice the fp32 size, and a large-object-heap allocation per tensor). False when the source cannot
    // stream (GGUF, wrapped sources), in which case the caller reads the whole tensor.
    private static bool TryDecode(INamedTensorSource weights, string name, int expectedCount, SafetensorsFile.DecodedChunk sink)
    {
        SafetensorsFile? file = weights switch
        {
            SafetensorsFile single => single,
            ShardedSafetensorsSource sharded => sharded.FileOf(name),
            _ => null,
        };
        var descriptor = file?.Get(name);
        if (file is null || descriptor is null) return false;
        if (descriptor.ElementCount != expectedCount)
            throw new InvalidDataException(
                $"tensor '{name}' has {descriptor.ElementCount} elements, expected {expectedCount}.");
        file.Decode(name, sink);
        return true;
    }

    // The safetensors file holding name when T is float and the source streams safetensors; float decode then skips the
    // per-element double conversion. Null otherwise (the caller takes the generic double path).
    private static SafetensorsFile? FloatDecodeFile(INamedTensorSource weights, string name, int expectedCount)
    {
        if (typeof(T) != typeof(float)) return null;
        SafetensorsFile? file = weights switch
        {
            SafetensorsFile single => single,
            ShardedSafetensorsSource sharded => sharded.FileOf(name),
            _ => null,
        };
        var descriptor = file?.Get(name);
        if (file is null || descriptor is null) return null;
        if (descriptor.ElementCount != expectedCount)
            throw new InvalidDataException(
                $"tensor '{name}' has {descriptor.ElementCount} elements, expected {expectedCount}.");
        return file;
    }

    // T = float: decodes an HF [outDim, inDim] row-major matrix into destination as [inDim, outDim] row-major. Whole rows
    // of a decoded run are transposed as a block, column by column, so each column's writes are contiguous in the
    // destination and its reads stay within the run (a cache-resident 256 KiB). False when the float path does not apply.
    [AiDotNet.Attributes.ScalarKernel("Blocked transpose of decoded checkpoint values at load.")]
    internal static bool TryDecodeTransposedFloat(INamedTensorSource weights, string name, int outDim, int inDim, float[] destination)
    {
        int count = checked(outDim * inDim);
        if (FloatDecodeFile(weights, name, count) is not { } file) return false;
        file.DecodeFloat(name, (offset, values) =>
        {
            int o = offset / inDim, i = offset - o * inDim, k = 0;
            // A partial first row.
            for (; i != 0 && k < values.Length; k++)
            {
                destination[i * outDim + o] = values[k];
                if (++i == inDim) { i = 0; o++; }
            }
            int rows = (values.Length - k) / inDim;
            if (rows > 0)
            {
                var block = values.Slice(k, rows * inDim);
                for (int col = 0; col < inDim; col++)
                {
                    int d = col * outDim + o;
                    for (int r = 0; r < rows; r++) destination[d + r] = block[r * inDim + col];
                }
                k += rows * inDim;
                o += rows;
            }
            // A partial last row.
            for (; k < values.Length; k++)
            {
                destination[i * outDim + o] = values[k];
                if (++i == inDim) { i = 0; o++; }
            }
        });
        return true;
    }

    // T = float: decodes a tensor in stored order into destination. False when the float path does not apply.
    internal static bool TryDecodeFloat(INamedTensorSource weights, string name, float[] destination)
    {
        if (FloatDecodeFile(weights, name, destination.Length) is not { } file) return false;
        file.DecodeFloat(name, (offset, values) => values.CopyTo(destination.AsSpan(offset)));
        return true;
    }

    // Reads an HF [outDim, inDim] row-major matrix into destination[0 .. outDim*inDim) as [inDim, outDim] row-major.
    [AiDotNet.Attributes.ScalarKernel("Converts decoded checkpoint values (double) to T once each at load; there is no bulk double-to-T conversion.")]
    internal static void DecodeTransposed(INamedTensorSource weights, string name, int outDim, int inDim, T[] destination)
    {
        if (!HasTensor(weights, name))
            throw new InvalidDataException($"checkpoint is missing required tensor '{name}'.");
        int count = checked(outDim * inDim);
        if (destination is float[] floats && TryDecodeTransposedFloat(weights, name, outDim, inDim, floats)) return;
        if (TryDecode(weights, name, count, (offset, values) =>
            {
                int o = offset / inDim, i = offset - o * inDim;
                for (int k = 0; k < values.Length; k++)
                {
                    destination[i * outDim + o] = NumOps.FromDouble(values[k]);
                    if (++i == inDim) { i = 0; o++; }
                }
            }))
            return;
        var src = ReadTensor(weights, name, count);
        for (int o = 0; o < outDim; o++)
            for (int i = 0; i < inDim; i++)
                destination[i * outDim + o] = src[o * inDim + i];
    }

    // Reads an HF [outDim, inDim] row-major matrix and returns it transposed to [inDim, outDim] row-major.
    internal static T[] TransposeOutInToInOut(INamedTensorSource weights, string name, int outDim, int inDim)
    {
        var dst = new T[checked(inDim * outDim)];
        DecodeTransposed(weights, name, outDim, inDim, dst);
        return dst;
    }

    internal static bool HasTensor(INamedTensorSource weights, string name)
    {
        foreach (var n in weights.TensorNames)
            if (string.Equals(n, name, StringComparison.Ordinal))
                return true;
        return false;
    }

    internal static T[] Concat(params T[][] parts)
    {
        int total = 0;
        foreach (var part in parts) total += part.Length;
        var result = new T[total];
        int offset = 0;
        foreach (var part in parts)
        {
            Array.Copy(part, 0, result, offset, part.Length);
            offset += part.Length;
        }
        return result;
    }
}

/// <summary>
/// One reusable staging buffer for a model load: each weight is decoded into it and copied into its layer, so the
/// load allocates a buffer the size of its largest weight once instead of several per weight. Scoped to one load and
/// dropped with it (a pooled buffer would keep the largest weight's size alive for the life of the process).
/// </summary>
internal sealed class WeightLoadScratch<T>
{
    private T[] _buffer = Array.Empty<T>();

    /// <summary>A buffer of at least <paramref name="length"/> elements; its contents are overwritten by the next call.</summary>
    public T[] Rent(int length)
    {
        if (_buffer.Length < length) _buffer = new T[length];
        return _buffer;
    }
}

