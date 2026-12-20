using AiDotNet.ActivationFunctions;
using AiDotNet.ComputerVision.Detection.ObjectDetection.DETR;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.ComputerVision.Segmentation.Common;

/// <summary>One prediction of the Mask DINO decoder: class logits <c>[B, N, K]</c> (sigmoid, no void), mask logits
/// <c>[B, N, h * w]</c> at the mask-feature resolution and boxes <c>[B, N, 4]</c> (normalized cx, cy, w, h).</summary>
internal sealed class MaskDinoPrediction<T>
{
    internal MaskDinoPrediction(Tensor<T> classLogits, Tensor<T> maskLogits, Tensor<T> boxes, int height, int width)
    {
        ClassLogits = classLogits;
        MaskLogits = maskLogits;
        Boxes = boxes;
        Height = height;
        Width = width;
    }

    internal Tensor<T> ClassLogits { get; }
    internal Tensor<T> MaskLogits { get; }
    internal Tensor<T> Boxes { get; }
    internal int Height { get; }
    internal int Width { get; }
}

/// <summary>
/// The Mask DINO meta-architecture (Li et al. 2023; IDEA-Research/MaskDINO) shared by Mask DINO, MQ-Former and UNINEXT:
/// a <see cref="MultiScaleBackbones"/> backbone, the <see cref="MSDeformAttnPixelDecoder{T}"/> with Mask DINO's extra
/// stride-64 level (<c>MaskDINOEncoder</c>) and the deformable query decoder (<c>MaskDINODecoder</c>).
/// </summary>
/// <param name="Pixel">Backbone and pixel decoder (Mask DINO: 6 encoder layers, 2048-wide FFNs, one extra level).</param>
/// <param name="DecoderLayers">Decoder layers (<c>DEC_LAYERS</c>: 9 for Mask DINO, 6 for UNINEXT).</param>
/// <param name="DecoderFeedForward">Decoder FFN width (2048).</param>
/// <param name="DecoderHeads">Decoder attention heads (8).</param>
/// <param name="DecoderPoints">Deformable cross-attention sampling points (<c>DEC_N_POINTS</c>, 4).</param>
/// <param name="SelectedQueries">Queries selected from the encoder's top proposals (two-stage; 300 in Mask DINO).</param>
/// <param name="LearnableQueries">Learnable content queries with learnable reference boxes (MQ-Former's 100).</param>
/// <param name="Classes">Class-head outputs (sigmoid, no void).</param>
/// <param name="PerLayerBoxHeads">Deformable DETR's box refinement with one box head per layer plus the encoder's
/// (UNINEXT) instead of one shared box head (Mask DINO's <c>dec_layer_share</c>-free <c>_bbox_embed</c>).</param>
internal sealed record MaskDinoNetworkConfiguration(
    Mask2FormerNetworkConfiguration Pixel, int DecoderLayers, int DecoderFeedForward, int DecoderHeads, int DecoderPoints,
    int SelectedQueries, int LearnableQueries, int Classes, bool PerLayerBoxHeads)
{
    /// <summary>Mask DINO's R50 / Swin-L configuration (maskdino_R50_bs16_50ep_3s_dowsample1_2048.yaml): 300 selected
    /// queries, 9 decoder layers, a 6-layer 2048-FFN deformable encoder over four levels.</summary>
    internal static MaskDinoNetworkConfiguration MaskDino(MultiScaleBackboneConfiguration backbone, int classes, int selectedQueries,
        int learnableQueries = 0, int decoderLayers = 9, bool perLayerBoxHeads = false)
        => new(new Mask2FormerNetworkConfiguration { Backbone = backbone, EncoderFeedForward = 2048, ExtraLevels = 1, Classes = classes },
            decoderLayers, 2048, 8, 4, selectedQueries, learnableQueries, classes, perLayerBoxHeads);

    internal int Dim => Pixel.Dim;

    /// <summary>
    /// The text space a text-space class head scores in (<see cref="TextSpaceClassifierHead{T}"/>: a bias-free
    /// <c>class_embed</c> into it and <c>exp(logit_scale)</c> cosine logits against class embeddings), or 0 for Mask DINO's
    /// linear class head over <see cref="Classes"/>.
    /// </summary>
    internal int TextDim { get; init; }

    /// <summary>The class head's parameter count: the linear head, or the text-space projection and logit scale.</summary>
    internal long ClassHeadParameterCount()
        => TextDim > 0 ? TextEmbeddingClassifier.TextSpaceHeadParameterCount(Dim, TextDim) : (long)Dim * Classes + Classes;

    internal int Levels => Pixel.EncoderLevels;

    internal int Queries => SelectedQueries + LearnableQueries;

    internal int BoxHeads => PerLayerBoxHeads ? DecoderLayers + 1 : 1;

    /// <summary>One <see cref="DeformableDecoderLayer{T}"/>: self-attention, MSDeformAttn cross-attention, FFN, three LayerNorms.</summary>
    internal long DecoderLayerParameterCount()
    {
        long d = Dim, f = DecoderFeedForward, samples = (long)DecoderHeads * Levels * DecoderPoints;
        return 4 * (d * d + d) + 2 * d + (d * 2 * samples + 2 * samples) + (d * samples + samples) + 2 * (d * d + d) + 2 * d
               + (d * f + f) + (f * d + d) + 2 * d;
    }

    /// <summary>The decoder's parameter count: enc_output + LN, class head, mask MLP, decoder LN, ref_point_head, the box
    /// heads, the learnable query tables and the decoder layers.</summary>
    internal long DecoderParameterCount()
    {
        long d = Dim;
        long total = (d * d + d) + 2 * d + ClassHeadParameterCount() + 3 * (d * d + d) + 2 * d + (2 * d * d + d) + (d * d + d);
        total += BoxHeads * (2 * (d * d + d) + 4 * d + 4);
        total += LearnableQueries * (d + 4L);
        return total + DecoderLayers * DecoderLayerParameterCount();
    }

    /// <summary>The whole network: backbone, pixel decoder and decoder.</summary>
    internal long ParameterCount() => Pixel.Backbone.ParameterCount() + Pixel.PixelDecoderParameterCount() + DecoderParameterCount();

    /// <summary>The backbone's BatchNorm running statistics, which <c>GetParameterCount()</c> also counts.</summary>
    internal long BatchNormStatistics() => Pixel.BatchNormStatistics();
}

/// <summary>
/// Mask DINO's network (backbone, MaskDINOEncoder, MaskDINODecoder). The decoder's heads are standard layers held in the
/// model's layer list; its <see cref="DeformableDecoderLayer{T}"/>s and the pixel decoder's encoder layers are parameter
/// modules the model registers as components (<see cref="ParameterModules"/>).
/// </summary>
/// <remarks>
/// <para>
/// Query selection (two-stage): the flattened encoder levels (finest first) get one proposal per token (its centre and a
/// <c>0.05 * 2^level</c> box; tokens whose proposal leaves (0.01, 0.99) are zeroed), are projected (<c>LN(W X)</c>) and
/// scored by the class head; the top-<c>K</c> tokens by their best class logit give the content queries (detached) and
/// their refined proposals (box head + proposal, detached) the reference boxes. Learnable queries (content and an
/// unsigmoided reference box), when present, are appended (MQ-Former's mixed queries).
/// </para>
/// <para>
/// Each decoder layer runs on the queries with <c>P = MLP(sine(box))</c>; the box head then refines the reference box,
/// <c>box = sigmoid(B(X) + logit(box))</c>, detached for the next layer. The prediction heads (on <c>LN(X)</c>: the
/// linear class head and a 3-layer mask MLP dotted with the mask features) run on the initial queries and after every
/// layer (on the layer's normalized intermediate output, as the reference).
/// </para>
/// </remarks>
internal sealed class MaskDinoNetwork<T>
{
    private const int FixedHeadLayers = 9;

    private readonly IEngine _engine;
    private readonly List<ILayer<T>> _heads;

    /// <param name="engine">The engine.</param>
    /// <param name="layers">Receives the network's layers.</param>
    /// <param name="configuration">The configuration.</param>
    /// <param name="random">The initialization source.</param>
    /// <param name="classEmbeddings">The unit class embeddings <c>[TextDim, Classes]</c> a text-space class head scores
    /// against; required when <see cref="MaskDinoNetworkConfiguration.TextDim"/> is positive, unused otherwise.</param>
    public MaskDinoNetwork(IEngine engine, List<LayerBase<T>> layers, MaskDinoNetworkConfiguration configuration, Random random,
        Tensor<T>? classEmbeddings = null)
    {
        _engine = engine;
        Configuration = configuration;
        int d = configuration.Dim;
        if (d % configuration.DecoderHeads != 0 || d % configuration.Pixel.EncoderHeads != 0)
            throw new ArgumentException("The attention heads must divide the hidden width.");
        if (d % 2 != 0) throw new ArgumentException("The hidden width must be even (the box sine embedding).");
        if (configuration.Queries < 1 || configuration.SelectedQueries < 0 || configuration.LearnableQueries < 0)
            throw new ArgumentException("The decoder needs at least one query.");
        int backboneStart = layers.Count;
        Backbone = MultiScaleBackbones.Create(engine, layers, configuration.Pixel.Backbone, random);
        BackboneLayers = layers.GetRange(backboneStart, layers.Count - backboneStart);
        PixelDecoder = new MSDeformAttnPixelDecoder<T>(engine, layers, Backbone.Channels, configuration.Pixel);
        if (configuration.TextDim > 0)
        {
            var table = classEmbeddings ?? throw new ArgumentNullException(nameof(classEmbeddings),
                "A text-space class head needs the class embeddings.");
            if (table.Rank != 2 || table.Shape[0] != configuration.TextDim || table.Shape[1] != configuration.Classes)
                throw new ArgumentException(
                    $"The class embeddings must be [{configuration.TextDim}, {configuration.Classes}].", nameof(classEmbeddings));
            TextClassifier = new TextSpaceClassifierHead<T>(engine, d, table);
        }
        _heads = CreateHeadLayers(configuration, TextClassifier?.Projection).ToList();
        layers.AddRange(_heads.Cast<LayerBase<T>>());
        if (TextClassifier is not null) layers.Add(TextClassifier.LogitScale);
        InitializeHeads(random);
        for (int i = 0; i < configuration.DecoderLayers; i++)
            DecoderLayers.Add(new DeformableDecoderLayer<T>(d, configuration.DecoderFeedForward, configuration.Levels,
                configuration.DecoderHeads, configuration.DecoderPoints));
    }

    public MaskDinoNetworkConfiguration Configuration { get; }

    /// <summary>The text-space class head (its projection is the decoder's <c>class_embed</c>), or null for the linear head.</summary>
    public TextSpaceClassifierHead<T>? TextClassifier { get; }

    public IMultiScaleBackbone<T> Backbone { get; }

    /// <summary>The backbone's layers in the model's layer list.</summary>
    public IReadOnlyList<LayerBase<T>> BackboneLayers { get; }

    /// <summary>The decoder's <c>nn.Embedding</c> tables: the learnable query features and reference boxes.</summary>
    public IEnumerable<ILayer<T>> EmbeddingLayers()
    {
        if (Configuration.LearnableQueries == 0) yield break;
        int learnStart = FixedHeadLayers + 3 * Configuration.BoxHeads;
        yield return _heads[learnStart];
        yield return _heads[learnStart + 1];
    }

    public MSDeformAttnPixelDecoder<T> PixelDecoder { get; }

    /// <summary>The decoder's deformable layers (parameter modules).</summary>
    public List<DeformableDecoderLayer<T>> DecoderLayers { get; } = new();

    /// <summary>The pixel decoder's encoder layers, then the decoder layers: the parameter modules outside the layer list.</summary>
    public IEnumerable<AiDotNet.Interfaces.IParameterSource<T>?> ParameterModules()
        => PixelDecoder.EncoderLayers.Cast<AiDotNet.Interfaces.IParameterSource<T>?>().Concat(DecoderLayers);

    /// <summary>
    /// The reference initialization of the decoder heads from <paramref name="random"/>: torch's <c>nn.Linear</c> default
    /// (weights and biases uniform in <c>+-1/sqrt(in)</c>), the box heads' last layer zeroed (<c>MaskDINODecoder</c>:
    /// <c>nn.init.constant_(bbox_embed.layers[-1], 0)</c>) and the learnable query tables standard normal
    /// (<c>nn.Embedding</c>).
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("One-time head initialization from host random draws.")]
    private void InitializeHeads(Random random)
    {
        var c = Configuration;
        int d = c.Dim;
        void Uniform(int index, int inputs, int outputs)
        {
            double bound = 1.0 / Math.Sqrt(inputs);
            double Draw() => (random.NextDouble() * 2 - 1) * bound;
            AiDotNet.TextToSpeech.CodecBased.TorchParameters.Linear(_engine, (DenseLayer<T>)_heads[index], inputs, outputs, Draw, Draw);
        }

        Uniform(0, d, d);
        if (TextClassifier is null) Uniform(2, d, c.Classes);
        else TextClassifier.Initialize(random);
        Uniform(3, d, d); Uniform(4, d, d); Uniform(5, d, d);
        Uniform(7, 2 * d, d); Uniform(8, d, d);
        for (int i = 0; i < c.BoxHeads; i++)
        {
            int start = FixedHeadLayers + 3 * i;
            Uniform(start, d, d); Uniform(start + 1, d, d);
            AiDotNet.TextToSpeech.CodecBased.TorchParameters.Linear(_engine, (DenseLayer<T>)_heads[start + 2], d, 4, () => 0.0, () => 0.0);
        }

        if (c.LearnableQueries > 0)
        {
            int learnStart = FixedHeadLayers + 3 * c.BoxHeads;
            foreach (var (index, width) in new[] { (learnStart, d), (learnStart + 1, 4) })
            {
                var table = (DenseLayer<T>)_heads[index];
                using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
                    table.Forward(new Tensor<T>(new[] { 1, c.LearnableQueries }));
                var weights = table.GetWeights();
                AiDotNet.Helpers.SeededNoiseTensors.WriteStandardNormalPairs(weights.AsWritableSpan(), random, 1.0);
                weights.IncrementVersion();
                _engine.InvalidatePersistentTensor(weights);
            }
        }
    }

    private static IEnumerable<ILayer<T>> CreateHeadLayers(MaskDinoNetworkConfiguration c, DenseLayer<T>? classProjection)
    {
        IActivationFunction<T> relu = new ReLUActivation<T>();
        int d = c.Dim;
        yield return new DenseLayer<T>(d);                                                    // enc_output
        yield return new LayerNormalizationLayer<T>(d);                                       // enc_output_norm
        yield return classProjection ?? new DenseLayer<T>(c.Classes);                         // class_embed
        yield return new DenseLayer<T>(d, relu);                                              // mask_embed MLP
        yield return new DenseLayer<T>(d, relu);
        yield return new DenseLayer<T>(d);
        yield return new LayerNormalizationLayer<T>(d);                                       // decoder_norm
        yield return new DenseLayer<T>(d, relu);                                              // ref_point_head MLP (2d -> d -> d)
        yield return new DenseLayer<T>(d);
        for (int i = 0; i < c.BoxHeads; i++)
        {
            yield return new DenseLayer<T>(d, relu);                                          // bbox_embed MLP
            yield return new DenseLayer<T>(d, relu);
            yield return new DenseLayer<T>(4);
        }

        if (c.LearnableQueries > 0)
        {
            yield return new DenseLayer<T>(d, biasMode: Enums.BiasMode.Never);               // query_feat
            yield return new DenseLayer<T>(4, biasMode: Enums.BiasMode.Never);               // query_embed (unsigmoided boxes)
        }
    }

    /// <summary>Backbone and pixel decoder: the mask features <c>[B, D, H/4, W/4]</c> and the encoder levels, coarsest first.</summary>
    public (Tensor<T> MaskFeatures, List<Mask2FormerMemoryLevel<T>> Levels) Encode(Tensor<T> image)
        => PixelDecoder.Forward(Backbone.Forward(image));

    public IReadOnlyList<MaskDinoPrediction<T>> Forward(Tensor<T> image, bool encoderOutput = false)
    {
        var (maskFeatures, levels) = Encode(image);
        return Decode(maskFeatures, levels, encoderOutput);
    }

    /// <summary>
    /// The decoder's predictions: the initial queries', then one per layer (the last is the output). With
    /// <paramref name="encoderOutput"/> and two-stage selection, the encoder's own prediction for the selected tokens
    /// (<c>interm_outputs</c>, with gradient to the encoder heads) comes first; only the training loss reads it.
    /// </summary>
    public IReadOnlyList<MaskDinoPrediction<T>> Decode(Tensor<T> maskFeatures, IReadOnlyList<Mask2FormerMemoryLevel<T>> levels,
        bool encoderOutput = false)
    {
        var engine = _engine;
        var c = Configuration;
        int b = maskFeatures.Shape[0], d = c.Dim, levelCount = levels.Count;
        int maskH = maskFeatures.Shape[2], maskW = maskFeatures.Shape[3];
        var pixel = engine.Reshape(maskFeatures, new[] { b, maskFeatures.Shape[1], maskH * maskW });

        // MaskDINODecoder flattens the levels finest first (it reads x[num_levels - 1 - i]).
        var shapes = new int[levelCount][];
        var starts = new int[levelCount];
        var flat = new Tensor<T>[levelCount];
        int tokens = 0;
        for (int i = 0; i < levelCount; i++)
        {
            var level = levels[levelCount - 1 - i];
            shapes[i] = new[] { level.Height, level.Width };
            starts[i] = tokens;
            tokens += level.Height * level.Width;
            flat[i] = engine.TensorPermute(level.Memory, new[] { 0, 2, 1 });
        }

        var memory = engine.TensorConcatenate(flat, 1);                                       // [B, S, D]
        int boxStart = FixedHeadLayers;
        var contents = new List<Tensor<T>>(2);
        var boxes = new List<Tensor<T>>(2);
        MaskDinoPrediction<T>? interm = null;
        if (c.SelectedQueries > 0)
        {
            var (proposals, valid) = Proposals(shapes, b);
            int k = Math.Min(c.SelectedQueries, tokens);
            var outputMemory = Rows(_heads[1], Rows(_heads[0], engine.TensorMultiply(memory, engine.TensorBroadcastTo(valid, new[] { b, tokens, d }))));
            var classUnselected = ClassLogits(outputMemory);                              // [B, S, K]
            int encoderBox = c.PerLayerBoxHeads ? c.BoxHeads - 1 : 0;
            var coordUnselected = engine.TensorAdd(Box(boxStart + 3 * encoderBox, outputMemory), proposals);
            var scores = engine.StopGradient(engine.ReduceMax(classUnselected, new[] { 2 }, false)); // [B, S]
            engine.TensorTopK(scores, k, 1, out var indices);
            var selectedContent = new Tensor<T>[b];
            var selectedBoxes = new Tensor<T>[b];
            var detachedMemory = engine.StopGradient(outputMemory);
            var detachedCoord = engine.StopGradient(coordUnselected);
            for (int i = 0; i < b; i++)
            {
                var rows = engine.Reshape(engine.TensorSlice(indices, new[] { i, 0 }, new[] { 1, k }), new[] { k });
                var memoryRow = engine.Reshape(engine.TensorSlice(detachedMemory, new[] { i, 0, 0 }, new[] { 1, tokens, d }), new[] { tokens, d });
                var coordRow = engine.Reshape(engine.TensorSlice(detachedCoord, new[] { i, 0, 0 }, new[] { 1, tokens, 4 }), new[] { tokens, 4 });
                selectedContent[i] = engine.Reshape(engine.TensorIndexSelect(memoryRow, rows, 0), new[] { 1, k, d });
                selectedBoxes[i] = engine.Reshape(engine.TensorIndexSelect(coordRow, rows, 0), new[] { 1, k, 4 });
            }

            contents.Add(engine.TensorConcatenate(selectedContent, 0));
            boxes.Add(engine.TensorConcatenate(selectedBoxes, 0));
            if (encoderOutput) interm = EncoderPrediction(outputMemory, coordUnselected, indices, k, pixel, maskH, maskW);
        }

        if (c.LearnableQueries > 0)
        {
            int learnStart = boxStart + 3 * c.BoxHeads, n = c.LearnableQueries;
            var identity = engine.TensorOneHot<T>(engine.TensorArange<int>(0, n, 1), n);
            contents.Add(engine.TensorBroadcastTo(engine.Reshape(_heads[learnStart].Forward(identity), new[] { 1, n, d }), new[] { b, n, d }));
            boxes.Add(engine.TensorBroadcastTo(engine.Reshape(_heads[learnStart + 1].Forward(identity), new[] { 1, n, 4 }), new[] { b, n, 4 }));
        }

        var target = contents.Count == 1 ? contents[0] : engine.TensorConcatenate(contents.ToArray(), 1);
        var reference = engine.TensorSigmoid(boxes.Count == 1 ? boxes[0] : engine.TensorConcatenate(boxes.ToArray(), 1));
        int queries = target.Shape[1];

        var predictions = new List<MaskDinoPrediction<T>>(c.DecoderLayers + 2);
        if (interm is not null) predictions.Add(interm);
        predictions.Add(Heads(Rows(_heads[6], target), reference, pixel, maskH, maskW));      // initial_pred, ref0 boxes
        for (int l = 0; l < c.DecoderLayers; l++)
        {
            var queryPosition = Rows(_heads[8], Rows(_heads[7], BoxSineEmbedding(reference, d / 2)));
            var levelReference = engine.TensorBroadcastTo(engine.Reshape(reference, new[] { b, queries, 1, 4 }), new[] { b, queries, levelCount, 4 });
            target = DecoderLayers[l].Forward(target, queryPosition, levelReference, memory, shapes, starts, null);

            int layerBox = c.PerLayerBoxHeads ? l : 0;
            var refined = engine.TensorSigmoid(engine.TensorAdd(Box(boxStart + 3 * layerBox, target), DetrHeads<T>.InverseSigmoid(reference)));
            reference = engine.StopGradient(refined);
            // hs are the decoder-normed intermediate outputs; forward_prediction_heads normalizes them again.
            predictions.Add(Heads(Rows(_heads[6], Rows(_heads[6], target)), refined, pixel, maskH, maskW));
        }

        return predictions;
    }

    private MaskDinoPrediction<T> Heads(Tensor<T> normalized, Tensor<T> boxes, Tensor<T> pixel, int height, int width)
    {
        var classLogits = ClassLogits(normalized);
        var maskEmbed = Rows(_heads[5], Rows(_heads[4], Rows(_heads[3], normalized)));
        return new MaskDinoPrediction<T>(classLogits, _engine.TensorMatMul(maskEmbed, pixel), boxes, height, width);
    }

    /// <summary>
    /// MaskDINODecoder's <c>interm_outputs</c>: the prediction heads on the undetached selected encoder tokens
    /// (<c>tgt_undetach</c>) with the undetached selected proposal boxes (<c>refpoint_embed_undetach.sigmoid()</c>).
    /// </summary>
    private MaskDinoPrediction<T> EncoderPrediction(Tensor<T> outputMemory, Tensor<T> coordUnselected, Tensor<int> indices, int k,
        Tensor<T> pixel, int height, int width)
    {
        var engine = _engine;
        int b = outputMemory.Shape[0], tokens = outputMemory.Shape[1], d = outputMemory.Shape[2];
        var content = new Tensor<T>[b];
        var coords = new Tensor<T>[b];
        for (int i = 0; i < b; i++)
        {
            var rows = engine.Reshape(engine.TensorSlice(indices, new[] { i, 0 }, new[] { 1, k }), new[] { k });
            var memoryRow = engine.Reshape(engine.TensorSlice(outputMemory, new[] { i, 0, 0 }, new[] { 1, tokens, d }), new[] { tokens, d });
            var coordRow = engine.Reshape(engine.TensorSlice(coordUnselected, new[] { i, 0, 0 }, new[] { 1, tokens, 4 }), new[] { tokens, 4 });
            content[i] = engine.Reshape(engine.TensorIndexSelectDiff(memoryRow, rows, 0), new[] { 1, k, d });
            coords[i] = engine.Reshape(engine.TensorIndexSelectDiff(coordRow, rows, 0), new[] { 1, k, 4 });
        }

        return Heads(Rows(_heads[6], engine.TensorConcatenate(content, 0)), engine.TensorSigmoid(engine.TensorConcatenate(coords, 0)),
            pixel, height, width);
    }

    private Tensor<T> Box(int start, Tensor<T> x) => Rows(_heads[start + 2], Rows(_heads[start + 1], Rows(_heads[start], x)));

    private static Tensor<T> Rows(ILayer<T> layer, Tensor<T> x) => KMaXTransformerDecoder.Rows(layer, x);

    /// <summary>The class head on query features <c>[B, N, D]</c>: the linear head, or the text-space head's cosine logits.</summary>
    private Tensor<T> ClassLogits(Tensor<T> queries) => TextClassifier?.Logits(queries) ?? Rows(_heads[2], queries);

    /// <summary>
    /// MaskFormer's semantic inference at the input size, as log scores <c>[B, K, H, W]</c>: the masks are bilinearly
    /// upsampled, then <c>sum_q sigmoid(c_q) sigmoid(m_q)</c> (Mask DINO's sigmoid class scores have no void).
    /// </summary>
    public static Tensor<T> SemanticInference(IEngine engine, MaskDinoPrediction<T> prediction, int height, int width)
    {
        var masks = Mask2FormerTransformerDecoder.ResizeMasks(prediction.MaskLogits, prediction.Height, prediction.Width, height, width);
        return MaskClassificationOps.SemanticLogScores(engine.TensorSigmoid(prediction.ClassLogits), engine.TensorSigmoid(masks), height, width);
    }

    /// <summary>
    /// DINO's <c>gen_sineembed_for_position</c> of boxes <c>[B, N, 4]</c> (cx, cy, w, h in [0, 1]): each coordinate scaled
    /// by 2 pi is divided by <c>10000^(2 floor(i / 2) / F)</c> for <c>i &lt; F</c>, giving sin on even and cos on odd
    /// channels; the result <c>[B, N, 4F]</c> concatenates y, x, w, h.
    /// </summary>
    internal static Tensor<T> BoxSineEmbedding(Tensor<T> boxes, int features)
    {
        var engine = AiDotNetEngine.Current;
        int b = boxes.Shape[0], n = boxes.Shape[1];
        var inverse = new double[features];
        var even = new double[features];
        var odd = new double[features];
        for (int i = 0; i < features; i++)
        {
            inverse[i] = 2 * Math.PI / Math.Pow(10000, 2.0 * (i / 2) / features);
            even[i] = i % 2 == 0 ? 1 : 0;
            odd[i] = 1 - even[i];
        }

        var shape = new[] { b, n, features };
        Tensor<T> Row(double[] values) => engine.TensorBroadcastTo(new Tensor<double>(new[] { 1, 1, features }, new Vector<double>(values)).Cast<T>(), shape);
        var inverseT = Row(inverse);
        var evenT = Row(even);
        var oddT = Row(odd);
        var parts = new Tensor<T>[4];
        int[] order = { 1, 0, 2, 3 };
        for (int p = 0; p < 4; p++)
        {
            var coordinate = engine.TensorBroadcastTo(engine.TensorSlice(boxes, new[] { 0, 0, order[p] }, new[] { b, n, 1 }), shape);
            var phase = engine.TensorMultiply(coordinate, inverseT);
            parts[p] = engine.TensorAdd(engine.TensorMultiply(engine.TensorSin(phase), evenT), engine.TensorMultiply(engine.TensorCos(phase), oddT));
        }

        return engine.TensorConcatenate(parts, 2);
    }

    /// <summary>
    /// <c>gen_encoder_output_proposals</c> with no padding: per token (finest level first) the unsigmoided box (centre,
    /// <c>0.05 * 2^level</c> size) <c>[B, S, 4]</c> and the validity <c>[1, S, 1]</c> (1 where every coordinate lies in
    /// (0.01, 0.99)). Invalid proposals are pushed far out, as the reference's infinity fill does.
    /// </summary>
    internal static (Tensor<T> Proposals, Tensor<T> Valid) Proposals(int[][] shapes, int batch)
    {
        int tokens = shapes.Sum(s => s[0] * s[1]);
        var proposals = new double[tokens * 4];
        var valid = new double[tokens];
        int t = 0;
        for (int l = 0; l < shapes.Length; l++)
        {
            int h = shapes[l][0], w = shapes[l][1];
            double size = 0.05 * Math.Pow(2, l);
            for (int y = 0; y < h; y++)
            {
                for (int x = 0; x < w; x++, t++)
                {
                    double[] box = { (x + 0.5) / w, (y + 0.5) / h, size, size };
                    bool ok = box.All(v => v > 0.01 && v < 0.99);
                    valid[t] = ok ? 1 : 0;
                    for (int c = 0; c < 4; c++) proposals[t * 4 + c] = ok ? Math.Log(box[c] / (1 - box[c])) : 1e4;
                }
            }
        }

        var engine = AiDotNetEngine.Current;
        return (engine.TensorBroadcastTo(new Tensor<double>(new[] { 1, tokens, 4 }, new Vector<double>(proposals)).Cast<T>(), new[] { batch, tokens, 4 }),
            new Tensor<double>(new[] { 1, tokens, 1 }, new Vector<double>(valid)).Cast<T>());
    }
}
