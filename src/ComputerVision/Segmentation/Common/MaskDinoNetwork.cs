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
    private readonly Tensor<T>? _maskLogits;

    internal MaskDinoPrediction(Tensor<T> classLogits, Tensor<T>? maskLogits, Tensor<T> boxes, int height, int width,
        MaskDinoPrediction<T>? denoising = null, bool classAgnostic = false, Tensor<T>? iouLogits = null)
    {
        ClassLogits = classLogits;
        IouLogits = iouLogits;
        _maskLogits = maskLogits;
        Boxes = boxes;
        Height = height;
        Width = width;
        Denoising = denoising;
        ClassAgnostic = classAgnostic;
    }

    /// <summary>Whether the prediction has masks (UNINEXT's encoder output and intermediate inference layers do not).</summary>
    internal bool HasMasks => _maskLogits is not null;

    /// <summary>Whether the class logits are one object score (<c>[B, N, 1]</c>, UNINEXT's <c>Still_Classifier</c> on the
    /// encoder output), trained against every segment as class 0.</summary>
    internal bool ClassAgnostic { get; }

    /// <summary>The denoising queries' prediction of the same decoder stage (<c>dn_post_process</c>'s known part), or
    /// null when no denoising group was built (inference, the encoder output, no target).</summary>
    internal MaskDinoPrediction<T>? Denoising { get; }

    internal Tensor<T> ClassLogits { get; }

    /// <summary>UNINEXT's IoU branch (<c>pred_boxious</c>, <c>[B, N, 1]</c> logits of each box's IoU with its object), or
    /// null.</summary>
    internal Tensor<T>? IouLogits { get; }

    internal Tensor<T> MaskLogits => _maskLogits ?? throw new InvalidOperationException("This prediction has no masks.");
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
/// <param name="DenoisingQueries">Mask DINO's mask denoising (<c>DN: "seg"</c>, <c>DN_NUM</c> 100): the budget of
/// denoising queries per training step, and the <c>label_enc</c> embedding it reads; 0 for none. With
/// <see cref="Uninext"/> it is <c>DN_NUMBER</c> (100): DINO's contrastive denoising with positive and negative copies of
/// every object and the dynamic label encoder (<see cref="MaskDinoDenoising.CreateContrastive"/>).</param>
/// <param name="LookForwardTwice">DINO's look-forward-twice box prediction (<c>MaskDINODecoder.pred_box</c>): each layer's
/// box refines the previous layer's undetached box from the normalized output, while the next layer's reference is the
/// detached refinement of the raw output. Without it the predicted box is that detached-input refinement (Deformable
/// DETR).</param>
/// <param name="MaskBoxInitialization">Mask DINO's mask-enhanced box initialization (<c>INITIALIZE_BOX_TYPE</c>
/// <c>'mask2box'</c>): the selected queries' reference boxes are the bounding boxes of their detached encoder masks
/// instead of the encoder's box proposals.</param>
/// <param name="Uninext">UNINEXT's prompt-retrieval heads (<see cref="UninextHeadConfiguration"/>), or null for Mask DINO's
/// linear class head and dot-product masks.</param>
internal sealed record MaskDinoNetworkConfiguration(
    Mask2FormerNetworkConfiguration Pixel, int DecoderLayers, int DecoderFeedForward, int DecoderHeads, int DecoderPoints,
    int SelectedQueries, int LearnableQueries, int Classes, bool PerLayerBoxHeads, int DenoisingQueries = 0,
    bool LookForwardTwice = false, bool MaskBoxInitialization = false, UninextHeadConfiguration? Uninext = null)
{
    /// <summary>Mask DINO's R50 / Swin-L configuration (maskdino_R50_bs16_50ep_3s_dowsample1_2048.yaml): 300 selected
    /// queries, 9 decoder layers, a 6-layer 2048-FFN deformable encoder over four levels.</summary>
    /// <remarks>Mask denoising (<c>DN: "seg"</c>, <c>DN_NUM</c> 100, <c>DN_NOISE_SCALE</c> 0.4) and look-forward-twice
    /// box prediction are on by default, as in maskdino/config.py, and the selected queries' boxes start from their
    /// encoder masks (INITIALIZE_BOX_TYPE 'mask2box', the dowsample1_2048 configs).</remarks>
    internal static MaskDinoNetworkConfiguration MaskDino(MultiScaleBackboneConfiguration backbone, int classes, int selectedQueries,
        int learnableQueries = 0, int decoderLayers = 9, bool perLayerBoxHeads = false, int denoisingQueries = 100,
        bool lookForwardTwice = true, bool maskBoxInitialization = true)
        => new(new Mask2FormerNetworkConfiguration { Backbone = backbone, EncoderFeedForward = 2048, ExtraLevels = 1, Classes = classes },
            decoderLayers, 2048, 8, 4, selectedQueries, learnableQueries, classes, perLayerBoxHeads, denoisingQueries, lookForwardTwice,
            maskBoxInitialization);

    internal int Dim => Pixel.Dim;

    /// <summary>
    /// The text space a text-space class head scores in (<see cref="TextSpaceClassifierHead{T}"/>: a bias-free
    /// <c>class_embed</c> into it and <c>exp(logit_scale)</c> cosine logits against class embeddings), or 0 for Mask DINO's
    /// linear class head over <see cref="Classes"/>.
    /// </summary>
    internal int TextDim { get; init; }

    /// <summary>
    /// The deformable transformer's dropout in training (the reference's <c>dropout</c> argument of every encoder and
    /// decoder layer: Mask DINO's <c>MODEL.MaskDINO.DROPOUT</c>, UNINEXT's <c>MODEL.DDETRS.DROPOUT</c>, 0.0 in their R50
    /// configs); 0 applies none.
    /// </summary>
    internal double Dropout { get; init; }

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
    /// heads, the learnable query tables, the denoising label embedding and the decoder layers.</summary>
    /// <remarks>With <see cref="Uninext"/>: enc_output + LN, the encoder's one-logit class head, the CondInst controller,
    /// ref_point_head, the box heads, the mixed-selection content table, one retrieval head per layer, the early-fusion
    /// block, the CondInst mask branch, the transformer's prompt resizer, the IoU branch (one <c>nn.Linear(D, 1)</c> per
    /// layer) and, with denoising, the dynamic label encoder (a second resizer) instead of <c>label_enc</c> (no decoder LN
    /// and no mask MLP).</remarks>
    internal long DecoderParameterCount()
    {
        long d = Dim;
        long total = (d * d + d) + 2 * d + (2 * d * d + d) + (d * d + d);
        if (Uninext is { } u)
        {
            long p = CondInstMaskHead<double>.DynamicParameterCount(Dim);
            total += (d + 1) + 2 * (d * d + d) + (d * p + p) + (long)SelectedQueries * d
                + DecoderLayers * PromptRetrievalHead<double>.ParameterCount(Dim, u.TextDim)
                + BiAttentionFusionBlock<double>.ParameterCount(Dim, u.TextDim, u.FusionDim) + CondInstMaskHead<double>.ParameterCount(Dim)
                + UninextHeadConfiguration.ResizerParameterCount(u.TextDim, Dim) * (DenoisingQueries > 0 ? 2 : 1)
                + (u.IouBranch ? DecoderLayers * (d + 1) : 0);
        }
        else
        {
            total += ClassHeadParameterCount() + 3 * (d * d + d) + 2 * d;
        }

        total += BoxHeads * (2 * (d * d + d) + 4 * d + 4);
        total += LearnableQueries * (d + 4L);
        if (DenoisingQueries > 0 && Uninext is null) total += (long)Classes * d;
        return total + DecoderLayers * DecoderLayerParameterCount();
    }

    /// <summary>The whole network: backbone, pixel decoder and decoder.</summary>
    internal long ParameterCount() => Pixel.Backbone.ParameterCount() + Pixel.PixelDecoderParameterCount() + DecoderParameterCount();

    /// <summary>The backbone's BatchNorm running statistics, which <c>GetParameterCount()</c> also counts.</summary>
    internal long BatchNormStatistics() => Pixel.BatchNormStatistics();
}

/// <summary>
/// UNINEXT's heads on the Mask DINO-style network (MasterBin-IIAU/UNINEXT <c>image_joint_r50.yaml</c>:
/// <c>DeformableTransformerVLDINO</c>, <c>DeformableDETRDINO</c> and <c>DDETRSegmUniDN</c>): one bi-directional
/// early-fusion block (<see cref="BiAttentionFusionBlock{T}"/>, <c>NUM_VL_LAYERS</c> 1) before the deformable encoder; a
/// one-logit encoder class head (<c>STILL_CLS_FOR_ENCODER</c>) whose top scores select the reference boxes, with learnable
/// content queries (<c>MIXED_SELECTION</c>); per decoder layer, a <see cref="PromptRetrievalHead{T}"/> (scores against the
/// prompt embeddings instead of a linear class head) and CondInst dynamic masks (<see cref="CondInstMaskHead{T}"/>) from
/// one shared controller; no decoder LayerNorm and no prediction before the first layer (Deformable DETR). The pixel
/// decoder must have no FPN level (<see cref="Mask2FormerNetworkConfiguration.MaskFeaturePyramid"/> false).
/// </summary>
/// <param name="TextDim">The prompt embedding width (<c>LANG_DIM</c>, BERT-base's 768).</param>
/// <param name="FusionDim">The fusion attention width (<c>VL_HIDDEN_DIM</c>, 2048).</param>
/// <param name="FusionHeads">The fusion attention heads (8).</param>
/// <param name="IouBranch">The IoU branch parallel to the retrieval head (<c>USE_IOU_BRANCH</c>, on in image_joint_r50):
/// per layer an <c>nn.Linear(D, 1)</c> predicting each box's IoU with its object, scoring <c>sqrt(p * sigmoid(iou))</c>.</param>
/// <param name="FusionDropout">The fusion block's attention dropout (<c>VLFuse</c>'s 0.1), applied in training.</param>
internal sealed record UninextHeadConfiguration(int TextDim, int FusionDim, int FusionHeads, bool IouBranch = true, double FusionDropout = 0.1)
{
    /// <summary>One <c>FeatureResizer</c> (<c>Dl -> D</c> linear and a LayerNorm).</summary>
    internal static long ResizerParameterCount(int textDim, int dim) => (long)textDim * dim + dim + 2L * dim;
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
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly List<ILayer<T>> _heads;
    private readonly List<LayerBase<T>> _builtBackboneLayers;
    private readonly PromptRetrievalHead<T>[] _retrieval = Array.Empty<PromptRetrievalHead<T>>();

    /// <param name="engine">The engine.</param>
    /// <param name="layers">Receives the network's layers.</param>
    /// <param name="configuration">The configuration.</param>
    /// <param name="random">The initialization source.</param>
    /// <param name="classEmbeddings">The unit class embeddings <c>[TextDim, Classes]</c> a text-space class head scores
    /// against; required when <see cref="MaskDinoNetworkConfiguration.TextDim"/> is positive, unused otherwise.</param>
    /// <param name="suppliedBackbone">The backbone whose layers the model already holds, or null to build the configuration's.</param>
    public MaskDinoNetwork(IEngine engine, List<LayerBase<T>> layers, MaskDinoNetworkConfiguration configuration, Random random,
        Tensor<T>? classEmbeddings = null, IMultiScaleBackbone<T>? suppliedBackbone = null)
    {
        _constructionEngine = engine;
        Configuration = configuration;
        int d = configuration.Dim;
        if (d % configuration.DecoderHeads != 0 || d % configuration.Pixel.EncoderHeads != 0)
            throw new ArgumentException("The attention heads must divide the hidden width.");
        if (d % 2 != 0) throw new ArgumentException("The hidden width must be even (the box sine embedding).");
        if (configuration.Queries < 1 || configuration.SelectedQueries < 0 || configuration.LearnableQueries < 0)
            throw new ArgumentException("The decoder needs at least one query.");
        int backboneStart = layers.Count;
        if (configuration.DenoisingQueries < 0) throw new ArgumentException("The denoising query budget cannot be negative.");
        TrainingRandom = random;
        Backbone = suppliedBackbone ?? MultiScaleBackbones.Create(engine, layers, configuration.Pixel.Backbone, random);
        _builtBackboneLayers = layers.GetRange(backboneStart, layers.Count - backboneStart);
        PixelDecoder = new MSDeformAttnPixelDecoder<T>(engine, layers, Backbone.Channels, configuration.Pixel, configuration.Dropout);
        if (configuration.Uninext is { } u)
        {
            if (configuration.Pixel.MaskFeaturePyramid)
                throw new ArgumentException("UNINEXT's mask branch reads the encoder levels; the pixel decoder must have no FPN level.");
            if (configuration.Levels < 3) throw new ArgumentException("UNINEXT's mask branch reads the stride-8, -16 and -32 levels.");
            Fusion = new BiAttentionFusionBlock<T>(engine, layers, d, u.TextDim, u.FusionDim, u.FusionHeads);
        }

        if (configuration.TextDim > 0)
        {
            if (configuration.Uninext is not null)
                throw new ArgumentException("UNINEXT retrieves classes by prompts; it has no text-space class head.");
            var table = classEmbeddings ?? throw new ArgumentNullException(nameof(classEmbeddings),
                "A text-space class head needs the class embeddings.");
            if (table.Rank != 2 || table.Shape[0] != configuration.TextDim || table.Shape[1] != configuration.Classes)
                throw new ArgumentException(
                    $"The class embeddings must be [{configuration.TextDim}, {configuration.Classes}].", nameof(classEmbeddings));
            TextClassifier = new TextSpaceClassifierHead<T>(engine, d, table);
        }

        _heads = CreateHeadLayers(configuration, TextClassifier?.Projection).ToList();
        if (configuration.Uninext is { } prompting)
        {
            var retrievalLayers = new List<ILayer<T>>();
            _retrieval = Enumerable.Range(0, configuration.DecoderLayers)
                .Select(_ => new PromptRetrievalHead<T>(engine, retrievalLayers, d, prompting.TextDim)).ToArray();
            _heads.AddRange(retrievalLayers);
        }

        layers.AddRange(_heads.Cast<LayerBase<T>>());
        if (TextClassifier is not null) layers.Add(TextClassifier.LogitScale);
        if (configuration.Uninext is not null) MaskHead = new CondInstMaskHead<T>(engine, layers, d);
        InitializeHeads(random);
        for (int i = 0; i < configuration.DecoderLayers; i++)
            DecoderLayers.Add(new DeformableDecoderLayer<T>(d, configuration.DecoderFeedForward, configuration.Levels,
                configuration.DecoderHeads, configuration.DecoderPoints, dropout: configuration.Dropout));
        SetDropoutTraining(false);
    }

    public MaskDinoNetworkConfiguration Configuration { get; }

    /// <summary>The model's seeded generator (it first initializes the heads), which draws the denoising noise and the
    /// loss's sampled mask points.</summary>
    internal Random TrainingRandom { get; }

    /// <summary>The decoder's head layers in construction order (enc_output, enc_output_norm, class_embed, mask MLP,
    /// decoder_norm, ref_point_head, box heads, query tables, label_enc).</summary>
    internal IReadOnlyList<ILayer<T>> HeadLayers => _heads;

    /// <summary>UNINEXT's early-fusion block, or null.</summary>
    internal BiAttentionFusionBlock<T>? Fusion { get; }

    /// <summary>UNINEXT's CondInst mask branch, or null.</summary>
    internal CondInstMaskHead<T>? MaskHead { get; }

    /// <summary>UNINEXT's per-layer retrieval heads (empty for Mask DINO).</summary>
    internal IReadOnlyList<PromptRetrievalHead<T>> RetrievalHeads => _retrieval;

    private bool IsUninext => Configuration.Uninext is not null;

    // Head layout: enc_output, enc_output_norm, class head, mask MLP / controller (3), decoder_norm (Mask DINO only),
    // ref_point_head (2), the box heads (3 each), the learnable query tables, label_enc, the mixed-selection table.
    private int RefPointStart => IsUninext ? 6 : 7;

    private int BoxStart => RefPointStart + 2;

    private int LearnStart => BoxStart + 3 * Configuration.BoxHeads;

    private int LabelEmbeddingIndex => LearnStart + (Configuration.LearnableQueries > 0 ? 2 : 0);

    // label_enc (Mask DINO) or UNINEXT's dynamic label encoder (a FeatureResizer: linear and LayerNorm).
    private int DenoisingLayerCount => Configuration.DenoisingQueries > 0 ? (IsUninext ? 2 : 1) : 0;

    private int MixedTargetIndex => LabelEmbeddingIndex + DenoisingLayerCount;

    // UNINEXT: the transformer's prompt resizer (linear and LayerNorm), then one IoU head per decoder layer.
    private int TargetResizerIndex => MixedTargetIndex + 1;

    private int IouStart => TargetResizerIndex + 2;

    /// <summary>The text-space class head (its projection is the decoder's <c>class_embed</c>), or null for the linear head.</summary>
    public TextSpaceClassifierHead<T>? TextClassifier { get; }

    public IMultiScaleBackbone<T> Backbone { get; }

    /// <summary>The backbone's layers in the model's layer list.</summary>
    public IReadOnlyList<ILayer<T>> BackboneLayers => (Backbone as SuppliedLayersBackbone<T>)?.Layers ?? _builtBackboneLayers;

    /// <summary>The decoder's <c>nn.Embedding</c> tables: the learnable query features and reference boxes and the
    /// denoising label embedding.</summary>
    public IEnumerable<ILayer<T>> EmbeddingLayers()
    {
        if (Configuration.LearnableQueries > 0)
        {
            yield return _heads[LearnStart];
            yield return _heads[LearnStart + 1];
        }

        if (Configuration.DenoisingQueries > 0 && !IsUninext) yield return _heads[LabelEmbeddingIndex];
        if (IsUninext) yield return _heads[MixedTargetIndex];
    }

    public MSDeformAttnPixelDecoder<T> PixelDecoder { get; }

    /// <summary>The decoder's deformable layers (parameter modules).</summary>
    public List<DeformableDecoderLayer<T>> DecoderLayers { get; } = new();

    /// <summary>The dropout layers (<see cref="MaskDinoNetworkConfiguration.Dropout"/>) of the pixel decoder's encoder
    /// layers and the decoder layers; none at a rate of 0. Each draws its masks from the seed it took at construction.</summary>
    internal IEnumerable<LayerBase<T>> Dropouts()
        => PixelDecoder.EncoderLayers.SelectMany(layer => layer.Dropouts()).Concat(DecoderLayers.SelectMany(layer => layer.Dropouts()));

    /// <summary>Turns the dropout on for a training forward, or off (the state outside training) for inference.</summary>
    internal void SetDropoutTraining(bool training)
    {
        foreach (var dropout in Dropouts()) dropout.SetTrainingMode(training);
    }

    /// <summary>The mask logits' grid for mask features <paramref name="maskFeatures"/>: theirs, or (UNINEXT, whose mask
    /// features are the stride-8 encoder level) twice theirs.</summary>
    internal (int Height, int Width) MaskLogitSize(Tensor<T> maskFeatures)
    {
        int factor = IsUninext ? CondInstMaskHead<T>.FeatureStride / CondInstMaskHead<T>.OutputStride : 1;
        return (maskFeatures.Shape[2] * factor, maskFeatures.Shape[3] * factor);
    }

    /// <summary>The pixel decoder's encoder layers, then the decoder layers: the parameter modules outside the layer list.</summary>
    public IEnumerable<AiDotNet.Interfaces.IParameterSource<T>?> ParameterModules()
        => PixelDecoder.EncoderLayers.Cast<AiDotNet.Interfaces.IParameterSource<T>?>().Concat(DecoderLayers);

    /// <summary>
    /// The reference initialization of the decoder heads from <paramref name="random"/>: torch's <c>nn.Linear</c> default
    /// (weights and biases uniform in <c>+-1/sqrt(in)</c>), the box heads' last layer zeroed (<c>MaskDINODecoder</c>:
    /// <c>nn.init.constant_(bbox_embed.layers[-1], 0)</c>) and the learnable query tables and the label embedding
    /// standard normal (<c>nn.Embedding</c>).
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

        void Xavier(int index, int inputs, int outputs)
        {
            double bound = Math.Sqrt(6.0 / (inputs + outputs));
            AiDotNet.TextToSpeech.CodecBased.TorchParameters.Linear(_engine, (DenseLayer<T>)_heads[index], inputs, outputs,
                () => (random.NextDouble() * 2 - 1) * bound, () => 0.0);
        }

        Uniform(0, d, d);
        if (c.Uninext is null)
        {
            if (TextClassifier is null) Uniform(2, d, c.Classes);
            else TextClassifier.Initialize(random);
            Uniform(3, d, d); Uniform(4, d, d); Uniform(5, d, d);
        }
        else
        {
            // Still_Classifier: nn.Linear with the focal prior bias; the controller: Xavier-uniform, zero biases.
            double bound = 1.0 / Math.Sqrt(d), prior = -Math.Log((1 - 0.01) / 0.01);
            AiDotNet.TextToSpeech.CodecBased.TorchParameters.Linear(_engine, (DenseLayer<T>)_heads[2], d, 1,
                () => (random.NextDouble() * 2 - 1) * bound, () => prior);
            Xavier(3, d, d); Xavier(4, d, d); Xavier(5, d, CondInstMaskHead<T>.DynamicParameterCount(d));
        }

        Uniform(RefPointStart, 2 * d, d); Uniform(RefPointStart + 1, d, d);
        for (int i = 0; i < c.BoxHeads; i++)
        {
            int start = BoxStart + 3 * i;
            Uniform(start, d, d); Uniform(start + 1, d, d);
            AiDotNet.TextToSpeech.CodecBased.TorchParameters.Linear(_engine, (DenseLayer<T>)_heads[start + 2], d, 4, () => 0.0, () => 0.0);
        }

        var tables = new List<(int Index, int Rows)>();
        if (c.LearnableQueries > 0)
        {
            tables.Add((LearnStart, c.LearnableQueries));
            tables.Add((LearnStart + 1, c.LearnableQueries));
        }

        if (c.DenoisingQueries > 0 && c.Uninext is null) tables.Add((LabelEmbeddingIndex, c.Classes));
        if (c.Uninext is not null)
        {
            // tgt_embed (an nn.Embedding [K, D]: no bias) falls under DeformableTransformer._reset_parameters'
            // Xavier-uniform, drawn in its row-major order. The bias-writing Linear helper overran the bias-free
            // layer's zero-length bias.
            var table = (DenseLayer<T>)_heads[MixedTargetIndex];
            using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
                table.Forward(new Tensor<T>(new[] { 1, c.SelectedQueries }));
            var targetWeights = table.GetWeights();                                             // [K, D]
            double bound = Math.Sqrt(6.0 / (c.SelectedQueries + d));
            var targetSpan = targetWeights.AsWritableSpan();
            var ops = MathHelper.GetNumericOperations<T>();
            for (int k = 0; k < targetSpan.Length; k++) targetSpan[k] = ops.FromDouble((random.NextDouble() * 2 - 1) * bound);
            targetWeights.IncrementVersion();
            _engine.InvalidatePersistentTensor(targetWeights);
            Fusion?.Initialize(random, 1.0 / c.Pixel.EncoderLayers);
            foreach (var head in _retrieval) head.Initialize(random);
            MaskHead?.Initialize(random);
        }

        foreach (var (index, rows) in tables)
        {
            var table = (DenseLayer<T>)_heads[index];
            using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
                table.Forward(new Tensor<T>(new[] { 1, rows }));
            var weights = table.GetWeights();
            AiDotNet.Helpers.SeededNoiseTensors.WriteStandardNormalPairs(weights.AsWritableSpan(), random, 1.0);
            weights.IncrementVersion();
            _engine.InvalidatePersistentTensor(weights);
        }

        if (c.Uninext is { } heads)
        {
            // FeatureResizer: nn.Linear's default and LayerNorm at 1 and 0 (the transformer's is built after its
            // _reset_parameters). The IoU heads are _get_clones of one nn.Linear(D, 1) with the focal prior bias.
            if (c.DenoisingQueries > 0) Uniform(LabelEmbeddingIndex, heads.TextDim, d);
            Uniform(TargetResizerIndex, heads.TextDim, d);
            if (heads.IouBranch)
            {
                double bound = 1.0 / Math.Sqrt(d), prior = -Math.Log((1 - 0.01) / 0.01);
                var shared = Enumerable.Range(0, d).Select(_ => (random.NextDouble() * 2 - 1) * bound).ToArray();
                for (int l = 0; l < c.DecoderLayers; l++)
                {
                    int next = 0;
                    AiDotNet.TextToSpeech.CodecBased.TorchParameters.Linear(_engine, (DenseLayer<T>)_heads[IouStart + l], d, 1,
                        () => shared[next++], () => prior);
                }
            }
        }
    }

    private static IEnumerable<ILayer<T>> CreateHeadLayers(MaskDinoNetworkConfiguration c, DenseLayer<T>? classProjection)
    {
        IActivationFunction<T> relu = new ReLUActivation<T>();
        int d = c.Dim;
        bool uninext = c.Uninext is not null;
        yield return new DenseLayer<T>(d);                                                    // enc_output
        yield return new LayerNormalizationLayer<T>(d);                                       // enc_output_norm
        yield return uninext ? new DenseLayer<T>(1) : classProjection ?? new DenseLayer<T>(c.Classes); // class_embed (UNINEXT: Still_Classifier)
        yield return new DenseLayer<T>(d, relu);                                              // mask_embed MLP (UNINEXT: controller)
        yield return new DenseLayer<T>(d, relu);
        yield return new DenseLayer<T>(uninext ? CondInstMaskHead<T>.DynamicParameterCount(d) : d);
        if (!uninext) yield return new LayerNormalizationLayer<T>(d);                         // decoder_norm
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

        if (c.DenoisingQueries > 0 && !uninext) yield return new DenseLayer<T>(d, biasMode: Enums.BiasMode.Never); // label_enc
        if (c.DenoisingQueries > 0 && uninext)
        {
            yield return new DenseLayer<T>(d);                                                // DDETRSegmUniDN.resizer (dynamic label_enc)
            yield return new LayerNormalizationLayer<T>(d, 1e-12);
        }

        if (c.Uninext is { } heads)
        {
            yield return new DenseLayer<T>(d, biasMode: Enums.BiasMode.Never);                // tgt_embed (mixed selection)
            yield return new DenseLayer<T>(d);                                                // transformer.resizer (ref_feat)
            yield return new LayerNormalizationLayer<T>(d, 1e-12);
            if (heads.IouBranch)
                for (int l = 0; l < c.DecoderLayers; l++) yield return new DenseLayer<T>(1);  // iou_head
        }
    }

    /// <summary><c>FeatureResizer</c> (eval-mode dropout) of the token-averaged prompts <c>[B, L, Dl]</c>
    /// (<c>agg_lang_feat</c> over the valid tokens of <paramref name="layout"/>, every token without it): <c>[B, 1, D]</c>.</summary>
    private Tensor<T> ResizePooledPrompts(int index, Tensor<T> prompts, PromptTokens<T>? layout)
        => Rows(_heads[index + 1], Rows(_heads[index], PromptTokens<T>.Pool(_engine, prompts, layout)));

    /// <summary>Decoder layer <paramref name="layer"/>'s retrieval scores of <paramref name="hs"/> against the prompts, per
    /// class through the prompts' class map (per token without one).</summary>
    private Tensor<T> Retrieve(int layer, Tensor<T> hs, Tensor<T>? prompts, PromptTokens<T>? layout)
        => PromptTokens<T>.ToClasses(_engine, _retrieval[layer].Forward(hs, prompts ?? throw new ArgumentNullException(nameof(prompts))), layout);

    /// <summary>Backbone and pixel decoder: the mask features <c>[B, D, H/4, W/4]</c> and the encoder levels, coarsest first.</summary>
    public (Tensor<T> MaskFeatures, List<Mask2FormerMemoryLevel<T>> Levels) Encode(Tensor<T> image)
        => PixelDecoder.Forward(Backbone.Forward(image));

    /// <summary>
    /// Backbone and pixel decoder with UNINEXT's early fusion: the prompt embeddings <paramref name="prompts"/>
    /// <c>[B, L, Dl]</c> and the projected levels update each other before the first encoder layer; returns the fused
    /// prompts with the features (the prompts unchanged when the network has no fusion block). With
    /// <paramref name="dropout"/> (training) the fusion's attention dropout draws its masks from it; the padding tokens of
    /// <paramref name="layout"/> are hidden from the visual update.
    /// </summary>
    public (Tensor<T> MaskFeatures, List<Mask2FormerMemoryLevel<T>> Levels, Tensor<T>? Prompts) Encode(Tensor<T> image, Tensor<T>? prompts,
        Random? dropout = null, PromptTokens<T>? layout = null)
    {
        var fusion = Fusion;
        if (fusion is null || prompts is null)
        {
            var (features, plainLevels) = Encode(image);
            return (features, plainLevels, prompts);
        }

        var fused = prompts;
        var (maskFeatures, levels) = PixelDecoder.Forward(Backbone.Forward(image), source =>
        {
            var (visual, text) = fusion.Forward(source, prompts, dropout, Configuration.Uninext?.FusionDropout ?? 0, layout?.Mask);
            fused = text;
            return visual;
        });
        return (maskFeatures, levels, fused);
    }

    /// <summary>The decoder's predictions for <paramref name="image"/> (UNINEXT: retrieved by <paramref name="prompts"/>
    /// <c>[B, L, Dl]</c>, laid out by <paramref name="layout"/>).</summary>
    public IReadOnlyList<MaskDinoPrediction<T>> Forward(Tensor<T> image, bool encoderOutput = false, Tensor<T>? prompts = null,
        PromptTokens<T>? layout = null, bool training = false)
    {
        SetDropoutTraining(training);
        try
        {
            var (maskFeatures, levels, fused) = Encode(image, prompts, training ? TrainingRandom : null, layout);
            return Decode(maskFeatures, levels, encoderOutput, null, fused, image.Shape[2], image.Shape[3], null, layout);
        }
        finally
        {
            SetDropoutTraining(false);
        }
    }

    /// <summary>
    /// The decoder's predictions: the initial queries', then one per layer (the last is the output). With
    /// <paramref name="encoderOutput"/> and two-stage selection, the encoder's own prediction for the selected tokens
    /// (<c>interm_outputs</c>, with gradient to the encoder heads) comes first; only the training loss reads it. With
    /// <paramref name="denoising"/> (training only), its noised label and box queries precede the matching queries under
    /// the denoising attention mask, and every decoder-stage prediction carries their part as
    /// <see cref="MaskDinoPrediction{T}.Denoising"/>.
    /// </summary>
    /// <remarks>
    /// With <see cref="MaskDinoNetworkConfiguration.Uninext"/>, <paramref name="prompts"/> (the fused prompt embeddings
    /// <c>[B, L, Dl]</c>) are required: the classes are the retrieval scores against them (<c>[B, N, L]</c>), the
    /// encoder output covers every token with one object score and no masks, and only the last layer has masks unless
    /// <paramref name="encoderOutput"/> (training) asks for all; the CondInst coordinates are in pixels of the
    /// <paramref name="imageHeight"/> x <paramref name="imageWidth"/> image (default: 8 times the stride-8 level). UNINEXT's
    /// denoising queries all carry the dynamic label encoding of the token-averaged prompts before fusion
    /// (<paramref name="denoisingPrompts"/>, default <paramref name="prompts"/>), and its denoising part has no masks. With
    /// <paramref name="layout"/>, the averages cover the valid tokens and the retrieval scores become class scores
    /// (<c>[B, N, K]</c>) through its class map.
    /// </remarks>
    public IReadOnlyList<MaskDinoPrediction<T>> Decode(Tensor<T> maskFeatures, IReadOnlyList<Mask2FormerMemoryLevel<T>> levels,
        bool encoderOutput = false, MaskDinoDenoising? denoising = null, Tensor<T>? prompts = null, int imageHeight = 0, int imageWidth = 0,
        Tensor<T>? denoisingPrompts = null, PromptTokens<T>? layout = null)
    {
        var engine = _engine;
        var c = Configuration;
        bool uninext = IsUninext;
        if (uninext && prompts is null)
            throw new ArgumentException("UNINEXT's decoder retrieves objects by prompt embeddings; none were given.", nameof(prompts));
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
        int boxStart = BoxStart;
        var contents = new List<Tensor<T>>(2);
        var boxes = new List<Tensor<T>>(2);
        MaskDinoPrediction<T>? interm = null;
        if (c.SelectedQueries > 0)
        {
            var (proposals, valid) = Proposals(shapes, b);
            int k = Math.Min(c.SelectedQueries, tokens);
            var outputMemory = Rows(_heads[1], Rows(_heads[0], engine.TensorMultiply(memory, engine.TensorBroadcastTo(valid, new[] { b, tokens, d }))));
            var classUnselected = ClassLogits(outputMemory);                                  // [B, S, K] (UNINEXT: [B, S, 1])
            int encoderBox = c.PerLayerBoxHeads ? c.BoxHeads - 1 : 0;
            var coordUnselected = engine.TensorAdd(Box(boxStart + 3 * encoderBox, outputMemory), proposals);
            var scores = engine.StopGradient(engine.ReduceMax(classUnselected, new[] { 2 }, false)); // [B, S]
            engine.TensorTopK(scores, k, 1, out var indices);
            var selectedContent = new Tensor<T>[b];
            var selectedBoxes = new Tensor<T>[b];
            var detachedMemory = engine.StopGradient(outputMemory);
            // UNINEXT's DeformableTransformerVLDINO gathers the reference boxes without detaching them.
            var selectionCoord = uninext ? coordUnselected : engine.StopGradient(coordUnselected);
            for (int i = 0; i < b; i++)
            {
                var rows = engine.Reshape(engine.TensorSlice(indices, new[] { i, 0 }, new[] { 1, k }), new[] { k });
                var memoryRow = engine.Reshape(engine.TensorSlice(detachedMemory, new[] { i, 0, 0 }, new[] { 1, tokens, d }), new[] { tokens, d });
                var coordRow = engine.Reshape(engine.TensorSlice(selectionCoord, new[] { i, 0, 0 }, new[] { 1, tokens, 4 }), new[] { tokens, 4 });
                selectedContent[i] = engine.Reshape(engine.TensorIndexSelect(memoryRow, rows, 0), new[] { 1, k, d });
                selectedBoxes[i] = engine.Reshape(uninext ? engine.TensorIndexSelectDiff(coordRow, rows, 0) : engine.TensorIndexSelect(coordRow, rows, 0),
                    new[] { 1, k, 4 });
            }

            if (uninext)
            {
                // Mixed selection: learnable content (tgt_embed) at the selected boxes. The encoder output is every token's
                // object score and box (Deformable DETR's enc_outputs), supervised class-agnostically without masks.
                var identity = engine.TensorOneHot<T>(engine.TensorArange<int>(0, k, 1), c.SelectedQueries);
                contents.Add(engine.TensorBroadcastTo(engine.Reshape(_heads[MixedTargetIndex].Forward(identity), new[] { 1, k, d }), new[] { b, k, d }));
                boxes.Add(engine.TensorConcatenate(selectedBoxes, 0));
                if (encoderOutput)
                    interm = new MaskDinoPrediction<T>(classUnselected, null, engine.TensorSigmoid(coordUnselected), maskH, maskW, classAgnostic: true);
            }
            else
            {
                contents.Add(engine.TensorConcatenate(selectedContent, 0));
                if (encoderOutput || c.MaskBoxInitialization)
                    interm = EncoderPrediction(outputMemory, coordUnselected, indices, k, pixel, maskH, maskW);
                boxes.Add(c.MaskBoxInitialization && interm is not null
                    ? new Tensor<double>(MaskBoxes(engine.StopGradient(interm.MaskLogits).Cast<double>().ToArray(), b * k, maskH, maskW),
                        new[] { b, k, 4 }).Cast<T>()
                    : engine.TensorConcatenate(selectedBoxes, 0));
                if (!encoderOutput) interm = null;
            }
        }

        if (c.LearnableQueries > 0)
        {
            int learnStart = boxStart + 3 * c.BoxHeads, n = c.LearnableQueries;
            var identity = engine.TensorOneHot<T>(engine.TensorArange<int>(0, n, 1), n);
            contents.Add(engine.TensorBroadcastTo(engine.Reshape(_heads[learnStart].Forward(identity), new[] { 1, n, d }), new[] { b, n, d }));
            boxes.Add(engine.TensorBroadcastTo(engine.Reshape(_heads[learnStart + 1].Forward(identity), new[] { 1, n, 4 }), new[] { b, n, 4 }));
        }

        int pad = 0;
        Tensor<bool>? attend = null;
        if (denoising is not null)
        {
            // prepare_for_dn: the denoising part comes first (tgt = cat([input_query_label, tgt])).
            if (c.DenoisingQueries == 0) throw new InvalidOperationException("This decoder has no denoising label embedding.");
            if (denoising.Batch != b) throw new ArgumentException("The denoising groups were built for another batch size.", nameof(denoising));
            pad = denoising.PadSize;
            if (uninext)
            {
                // DDETRSegmUniDN (DYNAMIC_LABEL_ENC): label_enc[known_bid], the image's resized pooled prompts; padding is zero.
                var source = denoisingPrompts ?? prompts ?? throw new ArgumentNullException(nameof(prompts));
                var label = engine.TensorBroadcastTo(ResizePooledPrompts(LabelEmbeddingIndex, source, layout), new[] { b, pad, d });
                var valid = new Tensor<double>(denoising.SlotValidity(), new[] { b, pad, 1 }).Cast<T>();
                contents.Insert(0, engine.TensorMultiply(label, engine.TensorBroadcastTo(valid, new[] { b, pad, d })));
            }
            else
            {
                var oneHot = new Tensor<double>(denoising.LabelOneHot(c.Classes), new[] { b, pad, c.Classes }).Cast<T>();
                contents.Insert(0, Rows(_heads[LabelEmbeddingIndex], oneHot));
            }

            boxes.Insert(0, new Tensor<double>(denoising.UnsigmoidBoxes, new[] { b, pad, 4 }).Cast<T>());
        }

        var target = contents.Count == 1 ? contents[0] : engine.TensorConcatenate(contents.ToArray(), 1);
        if (uninext && prompts is not null)
        {
            // STILL_TGT_FOR_BOTH: tgt + 0.0 * ref_feat, the resized pooled fused prompts (kept in the graph as the reference).
            var refFeat = ResizePooledPrompts(TargetResizerIndex, prompts, layout);
            target = engine.TensorAdd(target, engine.TensorMultiplyScalar(engine.TensorBroadcastTo(refFeat, target.Shape.ToArray()),
                MathHelper.GetNumericOperations<T>().Zero));
        }

        var reference = engine.TensorSigmoid(boxes.Count == 1 ? boxes[0] : engine.TensorConcatenate(boxes.ToArray(), 1));
        int queries = target.Shape[1];
        if (denoising is not null) attend = denoising.AttendMask(c.DecoderHeads, queries);

        var predictions = new List<MaskDinoPrediction<T>>(c.DecoderLayers + 2);
        if (interm is not null) predictions.Add(interm);
        // Mask DINO's initial_pred (ref0 boxes); Deformable DETR (UNINEXT) predicts after the layers only.
        if (!uninext) predictions.Add(Split(Heads(Rows(_heads[6], target), reference, pixel, maskH, maskW), pad));
        Tensor<T>? maskBranch = null;
        if (uninext && MaskHead is { } maskHead)
        {
            Tensor<T> Grid(Mask2FormerMemoryLevel<T> level) => engine.Reshape(level.Memory, new[] { b, d, level.Height, level.Width });
            var finest = levels[levelCount - 1];
            maskBranch = maskHead.Features(Grid(levels[levelCount - 3]), Grid(levels[levelCount - 2]), Grid(finest));
            if (imageHeight <= 0 || imageWidth <= 0)
            {
                imageHeight = finest.Height * CondInstMaskHead<T>.FeatureStride;
                imageWidth = finest.Width * CondInstMaskHead<T>.FeatureStride;
            }
        }

        var previous = reference;
        for (int l = 0; l < c.DecoderLayers; l++)
        {
            var queryPosition = Rows(_heads[RefPointStart + 1], Rows(_heads[RefPointStart], BoxSineEmbedding(reference, d / 2)));
            var levelReference = engine.TensorBroadcastTo(engine.Reshape(reference, new[] { b, queries, 1, 4 }), new[] { b, queries, levelCount, 4 });
            target = DecoderLayers[l].Forward(target, queryPosition, levelReference, memory, shapes, starts, attend);

            int layerBox = boxStart + 3 * (c.PerLayerBoxHeads ? l : 0);
            // The decoder's own refinement of the raw output gives the next layer's (detached) reference.
            var refined = engine.TensorSigmoid(engine.TensorAdd(Box(layerBox, target), DetrHeads<T>.InverseSigmoid(reference)));
            reference = engine.StopGradient(refined);
            // hs are the decoder-normed intermediate outputs (Mask DINO; forward_prediction_heads normalizes them again) or
            // the raw outputs (Deformable DETR).
            var hs = uninext ? target : Rows(_heads[6], target);
            var predicted = c.LookForwardTwice
                ? engine.TensorSigmoid(engine.TensorAdd(Box(layerBox, hs), DetrHeads<T>.InverseSigmoid(previous)))
                : refined;
            if (uninext)
            {
                // The layer's input reference (inter_references[l - 1], undetached) places its CondInst coordinates.
                bool masks = encoderOutput || l == c.DecoderLayers - 1;
                if (pad > 0)
                {
                    // dn_post_process: the denoising part (classes and boxes; no masks, no IoU) precedes the matching part.
                    int matching = queries - pad;
                    Tensor<T> Part(Tensor<T> x, int start, int count)
                        => engine.TensorSlice(x, new[] { 0, start, 0 }, new[] { b, count, x.Shape[2] });
                    var known = new MaskDinoPrediction<T>(Retrieve(l, Part(hs, 0, pad), prompts, layout), null, Part(predicted, 0, pad), 0, 0);
                    predictions.Add(UninextHeads(l, Part(hs, pad, matching), Part(predicted, pad, matching), Part(previous, pad, matching), prompts,
                        masks ? maskBranch : null, imageHeight, imageWidth, known, layout));
                }
                else
                {
                    predictions.Add(UninextHeads(l, hs, predicted, previous, prompts, masks ? maskBranch : null, imageHeight, imageWidth, null, layout));
                }
            }
            else
            {
                predictions.Add(Split(Heads(Rows(_heads[6], hs), predicted, pixel, maskH, maskW), pad));
            }

            previous = refined;
        }

        return predictions;
    }

    /// <summary><c>dn_post_process</c>: the first <paramref name="pad"/> queries are the denoising part.</summary>
    private MaskDinoPrediction<T> Split(MaskDinoPrediction<T> full, int pad)
    {
        if (pad == 0) return full;
        var engine = _engine;
        int b = full.ClassLogits.Shape[0], n = full.ClassLogits.Shape[1] - pad;
        Tensor<T> Part(Tensor<T> x, int start, int count)
            => engine.TensorSlice(x, new[] { 0, start, 0 }, new[] { b, count, x.Shape[2] });
        var known = new MaskDinoPrediction<T>(Part(full.ClassLogits, 0, pad), Part(full.MaskLogits, 0, pad), Part(full.Boxes, 0, pad),
            full.Height, full.Width);
        return new MaskDinoPrediction<T>(Part(full.ClassLogits, pad, n), Part(full.MaskLogits, pad, n), Part(full.Boxes, pad, n),
            full.Height, full.Width, known);
    }

    /// <summary>
    /// UNINEXT's prediction of decoder layer <paramref name="layer"/>: the retrieval scores of <paramref name="hs"/> against
    /// the fused prompts and, with <paramref name="maskBranch"/>, the CondInst masks of the controller's parameters at the
    /// layer's reference centres.
    /// </summary>
    private MaskDinoPrediction<T> UninextHeads(int layer, Tensor<T> hs, Tensor<T> boxes, Tensor<T> reference, Tensor<T>? prompts,
        Tensor<T>? maskBranch, int imageHeight, int imageWidth, MaskDinoPrediction<T>? denoising = null, PromptTokens<T>? layout = null)
    {
        var engine = _engine;
        var classLogits = Retrieve(layer, hs, prompts, layout);
        var iou = Configuration.Uninext is { IouBranch: true } ? Rows(_heads[IouStart + layer], hs) : null;     // [B, N, 1]
        var maskHead = MaskHead ?? throw new InvalidOperationException("The network has no CondInst mask branch.");
        int b = hs.Shape[0], n = hs.Shape[1];
        int factor = CondInstMaskHead<T>.FeatureStride / CondInstMaskHead<T>.OutputStride;
        if (maskBranch is null)
            return new MaskDinoPrediction<T>(classLogits, null, boxes, 0, 0, denoising, iouLogits: iou);
        int height = maskBranch.Shape[2] * factor, width = maskBranch.Shape[3] * factor;
        var parameters = Rows(_heads[5], Rows(_heads[4], Rows(_heads[3], hs)));                       // [B, N, P]
        var centers = engine.TensorSlice(reference, new[] { 0, 0, 0 }, new[] { b, n, 2 });
        var masks = maskHead.Masks(maskBranch, parameters, centers, imageHeight, imageWidth);           // [B, N, h, w]
        return new MaskDinoPrediction<T>(classLogits, engine.Reshape(masks, new[] { b, n, height * width }), boxes, height, width, denoising,
            iouLogits: iou);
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

    /// <summary>
    /// <c>INITIALIZE_BOX_TYPE 'mask2box'</c>: the unsigmoided normalized (cx, cy, w, h) of each mask's foreground
    /// (logit &gt; 0) as Mask DINO's <c>box_ops.masks_to_boxes</c> (x1, y1 = the first, x2, y2 = the last foreground
    /// index; an empty mask gives its 1e8 fill), <c>[rows * 4]</c>.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Host box initialization from the detached encoder masks.")]
    internal static double[] MaskBoxes(double[] maskLogits, int rows, int height, int width)
    {
        var result = new double[rows * 4];
        int plane = height * width;
        for (int r = 0; r < rows; r++)
        {
            double x1 = 1e8, y1 = 1e8, x2 = 0, y2 = 0;
            for (int y = 0; y < height; y++)
                for (int x = 0; x < width; x++)
                {
                    if (!(maskLogits[r * plane + y * width + x] > 0)) continue;
                    x1 = Math.Min(x1, x);
                    y1 = Math.Min(y1, y);
                    x2 = Math.Max(x2, x);
                    y2 = Math.Max(y2, y);
                }

            double[] box = { (x1 + x2) / 2 / width, (y1 + y2) / 2 / height, (x2 - x1) / width, (y2 - y1) / height };
            for (int j = 0; j < 4; j++) result[r * 4 + j] = DetrEmbeddings.InverseSigmoid(box[j]);
        }

        return result;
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
        return MaskClassificationOps.SemanticLogScores(ClassScores(engine, prediction), engine.TensorSigmoid(masks), height, width);
    }

    /// <summary>The class probabilities <c>[B, N, K]</c>: <c>sigmoid(c)</c>, or with UNINEXT's IoU branch
    /// <c>sqrt(sigmoid(c) sigmoid(iou))</c> (<c>UNINEXT_IMG.inference</c>'s "cls x iou").</summary>
    internal static Tensor<T> ClassScores(IEngine engine, MaskDinoPrediction<T> prediction)
    {
        var probabilities = engine.TensorSigmoid(prediction.ClassLogits);
        if (prediction.IouLogits is not { } iou) return probabilities;
        return engine.TensorSqrt(engine.TensorMultiply(probabilities,
            engine.TensorBroadcastTo(engine.TensorSigmoid(iou), probabilities.Shape.ToArray())));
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

/// <summary>
/// The denoising groups of one Mask DINO training step (<c>MaskDINODecoder.prepare_for_dn</c>, DN-DETR's scheme with
/// <c>DN: "seg"</c>): every ground-truth segment is copied into <see cref="Groups"/> groups of <see cref="SinglePad"/>
/// slots (the largest segment count in the batch), each copy's label flipped to a random class with probability
/// <c>noise_scale / 2</c> and its box (cx, cy, w, h) jittered by up to <c>noise_scale</c> times (w / 2, h / 2, w, h).
/// Each copy reconstructs its own segment (class, mask and box) without matching.
/// </summary>
internal sealed class MaskDinoDenoising
{
    /// <summary>Mask DINO's <c>DN_NOISE_SCALE</c>.</summary>
    internal const double DefaultNoiseScale = 0.4;

    private MaskDinoDenoising(int batch, int groups, int singlePad, int[] counts, int[] labels, double[] unsigmoidBoxes)
    {
        Batch = batch;
        Groups = groups;
        SinglePad = singlePad;
        Counts = counts;
        Labels = labels;
        UnsigmoidBoxes = unsigmoidBoxes;
    }

    internal int Batch { get; }

    /// <summary>The number of copies of every segment (<c>scalar = dn_num // max segments</c>).</summary>
    internal int Groups { get; }

    /// <summary>Slots per group: the largest segment count of an image in the batch.</summary>
    internal int SinglePad { get; }

    /// <summary>Denoising queries per image (<c>pad_size</c>).</summary>
    internal int PadSize => Groups * SinglePad;

    /// <summary>Each image's segment count.</summary>
    internal int[] Counts { get; }

    /// <summary>The noised label of every slot, <c>[batch * padSize]</c>; -1 for padding (a zero query).</summary>
    internal int[] Labels { get; }

    /// <summary>The inverse-sigmoid noised box of every slot, <c>[batch * padSize * 4]</c>; 0 for padding.</summary>
    internal double[] UnsigmoidBoxes { get; }

    /// <summary>
    /// <c>prepare_for_dn</c> with its random draws taken in the reference's order: one uniform per copy for the label
    /// flip (copy-major over the batch's concatenated segments), one class per flipped copy, then four uniforms per copy
    /// for the box. Null when no image has a segment or the budget is below the largest segment count (the reference
    /// then builds no denoising part).
    /// </summary>
    /// <param name="labels">Each image's segment classes.</param>
    /// <param name="boxes">Each image's normalized (cx, cy, w, h) segment boxes, <c>[M * 4]</c>.</param>
    /// <param name="classes">The class count (flipped labels are drawn from <c>[0, classes)</c>).</param>
    /// <param name="denoisingQueries"><c>DN_NUM</c>.</param>
    /// <param name="noiseScale"><c>DN_NOISE_SCALE</c>.</param>
    /// <param name="uniform">Uniform draws in [0, 1) (<c>torch.rand</c>).</param>
    /// <param name="integer">Integer draws in [0, n) (<c>torch.randint</c>).</param>
    [AiDotNet.Attributes.ScalarKernel("Host construction of the denoising queries from the ground truth.")]
    internal static MaskDinoDenoising? Create(IReadOnlyList<int[]> labels, IReadOnlyList<double[]> boxes, int classes, int denoisingQueries,
        double noiseScale, Func<double> uniform, Func<int, int> integer)
        => Create(labels, boxes, classes, denoisingQueries, noiseScale, _ => uniform, _ => integer, null);

    /// <summary>
    /// <see cref="Create(IReadOnlyList{int[]}, IReadOnlyList{double[]}, int, int, double, Func{double}, Func{int, int})"/>
    /// with each copy's draws taken from its image's generators (<paramref name="uniform"/> and <paramref name="integer"/> by
    /// image), so an image's noise does not depend on the other images of the batch, and with the slots per group sized
    /// by <paramref name="largestImage"/> (the largest segment count of an image of the whole batch this one is part of;
    /// null for this batch's own).
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Host construction of the denoising queries from the ground truth.")]
    internal static MaskDinoDenoising? Create(IReadOnlyList<int[]> labels, IReadOnlyList<double[]> boxes, int classes, int denoisingQueries,
        double noiseScale, Func<int, Func<double>> uniform, Func<int, Func<int, int>> integer, int? largestImage)
    {
        int batch = labels.Count;
        int singlePad = largestImage ?? (batch == 0 ? 0 : labels.Max(l => l.Length));
        if (singlePad == 0 || denoisingQueries <= 0) return null;
        int groups = denoisingQueries / singlePad;
        if (groups == 0) return null;

        // known_labels / known_bboxs: the concatenated segments repeated once per group, copy-major.
        int total = labels.Sum(l => l.Length), known = groups * total;
        var image = new int[known];
        var index = new int[known];
        var knownLabels = new int[known];
        var knownBoxes = new double[known * 4];
        for (int g = 0, e = 0; g < groups; g++)
            for (int b = 0; b < batch; b++)
                for (int t = 0; t < labels[b].Length; t++, e++)
                {
                    image[e] = b;
                    index[e] = t;
                    knownLabels[e] = labels[b][t];
                    Array.Copy(boxes[b], t * 4, knownBoxes, e * 4, 4);
                }

        if (noiseScale > 0)
        {
            var flip = new bool[known];
            for (int e = 0; e < known; e++) flip[e] = uniform(image[e])() < noiseScale * 0.5;
            for (int e = 0; e < known; e++)
                if (flip[e]) knownLabels[e] = integer(image[e])(classes);

            var noised = new double[known * 4];
            for (int e = 0; e < known; e++)
            {
                double w = knownBoxes[e * 4 + 2], h = knownBoxes[e * 4 + 3];
                double[] diff = { w / 2, h / 2, w, h };
                for (int j = 0; j < 4; j++)
                    noised[e * 4 + j] = Math.Min(1.0, Math.Max(0.0, knownBoxes[e * 4 + j] + (uniform(image[e])() * 2 - 1) * diff[j] * noiseScale));
            }

            knownBoxes = noised;
        }

        int pad = groups * singlePad;
        var slotLabels = Enumerable.Repeat(-1, batch * pad).ToArray();
        var slotBoxes = new double[batch * pad * 4];
        for (int e = 0; e < known; e++)
        {
            int slot = image[e] * pad + (e / total) * singlePad + index[e];
            slotLabels[slot] = knownLabels[e];
            for (int j = 0; j < 4; j++) slotBoxes[slot * 4 + j] = DetrEmbeddings.InverseSigmoid(knownBoxes[e * 4 + j]);
        }

        return new MaskDinoDenoising(batch, groups, singlePad, labels.Select(l => l.Length).ToArray(), slotLabels, slotBoxes);
    }

    /// <summary>
    /// DINO's contrastive denoising as UNINEXT builds it (<c>DDETRSegmUniDN.prepare_for_cdn</c>, <c>DN_NUMBER</c> 100,
    /// <c>BOX_NOISE_SCALE</c> 1.0, <c>DYNAMIC_LABEL_ENC</c>): <c>2 * dn_number // (2 * max objects)</c> groups (at least
    /// one), each holding a positive and a negative copy of every object (<see cref="SinglePad"/> is twice the largest
    /// object count). The labels are not flipped (the dynamic label encoding carries no class). Every copy's corners
    /// (x1, y1, x2, y2) move by <c>sign * r * (w / 2, h / 2, w / 2, h / 2) * scale</c> with <c>r</c> in [0, 1) for
    /// positives and [1, 2) for negatives, are clamped to [0, 1] and turned back to (cx, cy, w, h). Only the positive
    /// copies are supervised (<see cref="Pairs"/>).
    /// </summary>
    /// <param name="labels">Each image's object classes.</param>
    /// <param name="boxes">Each image's normalized (cx, cy, w, h) boxes, <c>[M * 4]</c>.</param>
    /// <param name="denoisingNumber"><c>DN_NUMBER</c>.</param>
    /// <param name="boxNoiseScale"><c>BOX_NOISE_SCALE</c>.</param>
    /// <param name="uniform">Uniform draws in [0, 1) (<c>torch.rand_like</c>), four per copy after all the signs.</param>
    /// <param name="integer">Integer draws in [0, n) (<c>torch.randint_like</c>), four signs per copy, drawn first.</param>
    [AiDotNet.Attributes.ScalarKernel("Host construction of the contrastive denoising queries from the ground truth.")]
    internal static MaskDinoDenoising? CreateContrastive(IReadOnlyList<int[]> labels, IReadOnlyList<double[]> boxes, int denoisingNumber,
        double boxNoiseScale, Func<double> uniform, Func<int, int> integer)
        => CreateContrastive(labels, boxes, denoisingNumber, boxNoiseScale, _ => uniform, _ => integer, null);

    /// <summary>
    /// <see cref="CreateContrastive(IReadOnlyList{int[]}, IReadOnlyList{double[]}, int, double, Func{double}, Func{int, int})"/>
    /// with each copy's draws taken from its image's generators, and the slots sized by <paramref name="largestImage"/>
    /// (the whole batch's largest image, or null for this batch's own).
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Host construction of the contrastive denoising queries from the ground truth.")]
    internal static MaskDinoDenoising? CreateContrastive(IReadOnlyList<int[]> labels, IReadOnlyList<double[]> boxes, int denoisingNumber,
        double boxNoiseScale, Func<int, Func<double>> uniform, Func<int, Func<int, int>> integer, int? largestImage)
    {
        int batch = labels.Count;
        int single = largestImage ?? (batch == 0 ? 0 : labels.Max(l => l.Length));
        if (single == 0 || denoisingNumber <= 0) return null;
        int groups = Math.Max(1, 2 * denoisingNumber / (2 * single));

        // known_bboxs = boxes.repeat(2 * dn_number, 1): copy c (even positive, odd negative) of the concatenated objects.
        int total = labels.Sum(l => l.Length), copies = 2 * groups, known = copies * total;
        var image = new int[known];
        var index = new int[known];
        var knownLabels = new int[known];
        var knownBoxes = new double[known * 4];
        for (int c = 0, e = 0; c < copies; c++)
            for (int b = 0; b < batch; b++)
                for (int t = 0; t < labels[b].Length; t++, e++)
                {
                    image[e] = b;
                    index[e] = t;
                    knownLabels[e] = labels[b][t];
                    Array.Copy(boxes[b], t * 4, knownBoxes, e * 4, 4);
                }

        if (boxNoiseScale > 0)
        {
            var sign = new double[known * 4];
            for (int j = 0; j < sign.Length; j++) sign[j] = integer(image[j / 4])(2) * 2.0 - 1.0;
            var part = new double[known * 4];
            for (int j = 0; j < part.Length; j++) part[j] = uniform(image[j / 4])();
            var noised = new double[known * 4];
            for (int e = 0; e < known; e++)
            {
                bool negative = (e / total) % 2 == 1;
                double cx = knownBoxes[e * 4], cy = knownBoxes[e * 4 + 1], w = knownBoxes[e * 4 + 2], h = knownBoxes[e * 4 + 3];
                double[] corner = { cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2 };
                double[] diff = { w / 2, h / 2, w / 2, h / 2 };
                for (int j = 0; j < 4; j++)
                {
                    double r = (part[e * 4 + j] + (negative ? 1.0 : 0.0)) * sign[e * 4 + j];
                    corner[j] = Math.Min(1.0, Math.Max(0.0, corner[j] + r * diff[j] * boxNoiseScale));
                }

                noised[e * 4] = (corner[0] + corner[2]) / 2;
                noised[e * 4 + 1] = (corner[1] + corner[3]) / 2;
                noised[e * 4 + 2] = corner[2] - corner[0];
                noised[e * 4 + 3] = corner[3] - corner[1];
            }

            knownBoxes = noised;
        }

        int pad = copies * single;
        var slotLabels = Enumerable.Repeat(-1, batch * pad).ToArray();
        var slotBoxes = new double[batch * pad * 4];
        for (int e = 0; e < known; e++)
        {
            int slot = image[e] * pad + (e / total) * single + index[e];
            slotLabels[slot] = knownLabels[e];
            for (int j = 0; j < 4; j++) slotBoxes[slot * 4 + j] = DetrEmbeddings.InverseSigmoid(knownBoxes[e * 4 + j]);
        }

        return new MaskDinoDenoising(batch, groups, 2 * single, labels.Select(l => l.Length).ToArray(), slotLabels, slotBoxes);
    }

    /// <summary>1 for every slot holding a copy, 0 for padding, <c>[batch * padSize]</c>.</summary>
    internal double[] SlotValidity() => Labels.Select(l => l >= 0 ? 1.0 : 0.0).ToArray();

    /// <summary>The one-hot label of every slot, <c>[batch * padSize * classes]</c> (padding rows are zero, so the
    /// embedding gives the reference's zero padding query).</summary>
    internal double[] LabelOneHot(int classes)
    {
        var result = new double[Labels.Length * classes];
        for (int s = 0; s < Labels.Length; s++)
            if (Labels[s] >= 0) result[s * classes + Labels[s]] = 1;
        return result;
    }

    /// <summary>
    /// The reference self-attention mask as the engine's "may attend" mask <c>[batch, heads, total, total]</c>: matching
    /// queries cannot see the denoising part, and each denoising group sees only itself and the matching queries.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Host construction of the denoising attention mask.")]
    internal Tensor<bool> AttendMask(int heads, int total)
    {
        int pad = PadSize;
        var plane = new bool[total * total];
        for (int q = 0; q < total; q++)
            for (int key = 0; key < total; key++)
                plane[q * total + key] = q >= pad ? key >= pad : key >= pad || key / SinglePad == q / SinglePad;

        var data = new bool[Batch * heads * plane.Length];
        for (int i = 0; i < Batch * heads; i++) Array.Copy(plane, 0, data, i * plane.Length, plane.Length);
        return new Tensor<bool>(data, new[] { Batch, heads, total, total });
    }

    /// <summary>The criterion's fixed pairs for one image (<c>exc_idx</c>): copy g of segment t is query
    /// <c>g * singlePad + t</c>.</summary>
    internal (int[] Segment, int[] Prediction) Pairs(int image)
    {
        int m = Counts[image];
        var segment = new int[Groups * m];
        var prediction = new int[Groups * m];
        for (int g = 0, p = 0; g < Groups; g++)
            for (int t = 0; t < m; t++, p++)
            {
                segment[p] = t;
                prediction[p] = g * SinglePad + t;
            }

        return (segment, prediction);
    }
}
