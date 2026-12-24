using AiDotNet.ActivationFunctions;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.VisionLanguage.Document;

/// <summary>
/// Numerical core of DocOwl 1.5 (Hu et al., 2024, arXiv:2403.12895). A CLIP tile is
/// reduced horizontally, then consumed by the modality-adaptive LLaMA. The official
/// checkpoint uses a 32 by 32 patch grid and produces 256 rows plus an image end row.
/// See X-PLUG/mPLUG-DocOwl f91a7685, DocOwl1.5/mplug_docowl/model.
/// </summary>
internal sealed class DocOwl15Network<T> : ILayerAliasOwner<T>
{
    private const int Group = 4;
    private readonly IEngine _engine;
    private readonly ClipVisionNetwork<T> _vision;
    private readonly DenseLayer<T> _interaction;
    private readonly DenseLayer<T> _reduction;
    private readonly DenseLayer<T> _projection;
    private readonly BiasFreeLinearLayer<T> _end;
    private readonly List<LlamaVisualBranch<T>> _visual = new();

    internal LlamaNetwork<T> Decoder { get; }

    internal DocOwl15Network(IEngine engine, List<LayerBase<T>> layers,
        ClipVisionConfiguration vision, LlamaConfiguration decoder)
    {
        if (vision.ImageSize <= 0 || vision.PatchSize <= 0 || vision.ImageSize % vision.PatchSize != 0 ||
            (vision.ImageSize / vision.PatchSize) % Group != 0)
            throw new ArgumentException("DocOwl 1.5 requires a multiple of four patches per horizontal strip.", nameof(vision));
        if (decoder.LayerNorm || decoder.AttentionBias || decoder.LoraRank > 0 || !decoder.IncludeHead)
            throw new ArgumentException("Expected a causal LLaMA head with bias-free projections and RMSNorm.", nameof(decoder));

        _engine = engine;
        _vision = new ClipVisionNetwork<T>(engine, layers, vision);
        L Add<L>(L layer) where L : LayerBase<T>
        {
            layers.Add(layer);
            return layer;
        }
        DenseLayer<T> Linear(int outputs) => Add(new DenseLayer<T>(outputs, (IActivationFunction<T>)new IdentityActivation<T>()));
        _interaction = Linear(checked(vision.Hidden * Group));
        _reduction = Linear(vision.Hidden);
        _projection = Linear(decoder.Hidden);
        _end = Add(new BiasFreeLinearLayer<T>(1, decoder.Hidden));
        Decoder = new LlamaNetwork<T>(engine, layers, decoder);
        int h = decoder.Hidden, kv = decoder.KeyValueHeads * decoder.ResolvedHeadDim;
        for (int i = 0; i < decoder.Layers; i++)
            _visual.Add(new LlamaVisualBranch<T>(
                Add(new BiasFreeLinearLayer<T>(1, h)), Add(new BiasFreeLinearLayer<T>(h, kv)),
                Add(new BiasFreeLinearLayer<T>(h, kv)), Add(new BiasFreeLinearLayer<T>(1, h))));
    }

    public void RebindLayerAliases(IReadOnlyList<ILayer<T>> previousLayers, IReadOnlyList<ILayer<T>> replacementLayers) =>
        LayerAliasGraph.RebindFixedGraph(this, previousLayers, replacementLayers, "mPLUG-DocOwl 1.5");

    /// <summary>Normalized tiles [N, 3, side, side] to [N, patches / 4 + 1, language width].</summary>
    internal Tensor<T> Encode(Tensor<T> tiles)
    {
        if (tiles.Rank != 4 || tiles.Shape[0] == 0)
            throw new ArgumentException("Expected a nonempty batch of image tiles.", nameof(tiles));
        int count = tiles.Shape[0], channels = _vision.Configuration.Hidden, width = Decoder.Configuration.Hidden;
        int rows = checked(count * (_vision.Patches / Group));
        var states = _vision.Forward(tiles)[^1];
        var patches = _engine.TensorNarrow(states, 1, 1, _vision.Patches);
        var normalized = _vision.PostNorm.Forward(_engine.Reshape(patches, new[] { rows * Group, channels }));

        // Both 1x4 stride-4 convolutions are nonoverlapping dense maps. Each reads four
        // neighbours in [channel, column] order. The first emits [column, channel] groups,
        // so shuffle again after GELU to match the second convolution's input order.
        Tensor<T> Windows(Tensor<T> x) => _engine.Reshape(_engine.TensorPermute(
            _engine.Reshape(x, new[] { rows, Group, channels }), new[] { 0, 2, 1 }),
            new[] { rows, channels * Group });
        var interacted = ActivationHelper.ExactGelu(_interaction.Forward(Windows(normalized)), _engine);
        var reduced = _reduction.Forward(Windows(interacted));
        var visual = _engine.Reshape(_projection.Forward(reduced), new[] { count, _vision.Patches / Group, width });
        var end = _engine.Reshape(LlamaNetwork<T>.Paged(_end.Weights), new[] { 1, 1, width });
        return _engine.TensorConcatenate(new[] { visual, _engine.TensorBroadcastTo(end, new[] { count, 1, width }) }, 1);
    }

    /// <summary>Visual rows include the learned image end. Generated tokens use the ordinary text path.</summary>
    internal Tensor<T> Forward(Tensor<T> embeddings, bool[,] isImage, LlamaCache<T>? cache = null, bool lastLogitsOnly = false)
    {
        if (embeddings.Rank != 3 || embeddings.Shape[2] != Decoder.Configuration.Hidden ||
            embeddings.Shape[0] != isImage.GetLength(0) || embeddings.Shape[1] != isImage.GetLength(1) || embeddings.Length == 0)
            throw new ArgumentException("Each input row must have one modality flag.", nameof(isImage));
        return Decoder.ForwardWithModalities(embeddings, new LlamaModality<T>(_engine, _visual, isImage), cache, lastLogitsOnly)
            .Logits ?? throw new InvalidOperationException("DocOwl requires a language-model head.");
    }

    /// <summary>Uses split CLIP keys for vision, the published H-Reducer kernels, and both LLaMA branches.</summary>
    internal void LoadWeights(TorchTensorSource source)
    {
        _vision.LoadTorchWeights(source, "model.vision_model.");
        int channels = _vision.Configuration.Hidden, width = Decoder.Configuration.Hidden;
        const string bridge = "model.vision2text.";
        void Convolution(DenseLayer<T> layer, string name, int outputs) =>
            TorchParameters.Linear(_engine, layer, Group * channels, outputs, source,
                bridge + name + ".weight", bridge + name + ".bias", new[] { outputs, channels, 1, Group });
        // The upstream module registers ln_q but its forward never applies it.
        Convolution(_interaction, "reducer_before.0", Group * channels);
        Convolution(_reduction, "reducer", channels);
        TorchParameters.Linear(_engine, _projection, channels, width, source,
            bridge + "visual_fc.weight", bridge + "visual_fc.bias");
        TorchParameters.Linear(_end, 1, width, source, bridge + "vit_eos", new[] { 1, 1, width });
        Decoder.LoadTorchWeights(source.WithNames(name => name
            .Replace(".input_layernorm.weight", ".input_layernorm.multiway.0.weight")
            .Replace(".post_attention_layernorm.weight", ".post_attention_layernorm.multiway.0.weight")
            .Replace(".k_proj.weight", ".k_proj.multiway.0.weight")
            .Replace(".v_proj.weight", ".v_proj.multiway.0.weight")));
        int kv = Decoder.Configuration.KeyValueHeads * Decoder.Configuration.ResolvedHeadDim;
        for (int i = 0; i < _visual.Count; i++)
        {
            var branch = _visual[i];
            string prefix = $"model.layers.{i}.";
            void Norm(BiasFreeLinearLayer<T> layer, string name) =>
                TorchParameters.Linear(layer, 1, width, source, prefix + name + ".multiway.1.weight", new[] { width });
            Norm(branch.InputNorm, "input_layernorm");
            TorchParameters.Linear(branch.Key, width, kv, source, prefix + "self_attn.k_proj.multiway.1.weight");
            TorchParameters.Linear(branch.Value, width, kv, source, prefix + "self_attn.v_proj.multiway.1.weight");
            Norm(branch.PostNorm, "post_attention_layernorm");
        }
    }
}
