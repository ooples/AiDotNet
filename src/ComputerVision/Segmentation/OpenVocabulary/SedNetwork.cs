using AiDotNet.Helpers;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.ComputerVision.Segmentation.OpenVocabulary;

/// <summary>SED's configuration (xb534/SED <c>configs/convnextB_768.yaml</c>: open_clip ConvNeXt-B at 768 x 768).</summary>
internal sealed record SedConfiguration
{
    /// <summary>The hierarchical CLIP image tower (ConvNeXt-B).</summary>
    public ClipConvNeXtConfiguration Clip { get; init; } = new();

    /// <summary>The side every image is resized to for CLIP (<c>clip_resolution</c>, 768).</summary>
    public int ClipResolution { get; init; } = 768;

    /// <summary>The prompt templates per class (<c>prompt_channel</c>; 80 for the "imagenet" ensemble).</summary>
    public int Prompts { get; init; } = 80;

    /// <summary><c>HIDDEN_DIMS</c> (128).</summary>
    public int Hidden { get; init; } = 128;

    /// <summary><c>DECODER_DIMS</c> (64, 32, 16).</summary>
    public int[] DecoderDims { get; init; } = { 64, 32, 16 };

    /// <summary><c>DECODER_GUIDANCE_PROJ_DIMS</c> (32, 16, 8): the projected widths of the image guidance and of the
    /// upsampled cost-volume guidance.</summary>
    public int[] DecoderGuidanceProjDims { get; init; } = { 32, 16, 8 };

    /// <summary><c>NUM_HEADS</c> (4).</summary>
    public int Heads { get; init; } = 4;

    /// <summary><c>POOLING_SIZES</c> (2 x 2).</summary>
    public int Pooling { get; init; } = 2;

    /// <summary><c>KERNEL_SIZE</c> of the decoder's ConvNeXt blocks (9, 9, 9).</summary>
    public int[] KernelSizes { get; init; } = { 9, 9, 9 };

    /// <summary>Category early rejection's top-K (<c>TEST.TOPK</c>), or null to decode every class (<c>FAST_INFERENCE:
    /// False</c>, the paper's reported setting).</summary>
    public int? EarlyRejectionTopK { get; init; }
}

/// <summary>
/// SED (Xie et al., CVPR 2024) as xb534/SED builds it: a hierarchical encoder-based cost map from a ConvNeXt CLIP and a
/// gradual fusion decoder, with optional category early rejection.
/// </summary>
/// <remarks>
/// <para><b>Encoder.</b> The image is resized to 768 x 768 and run through open_clip's ConvNeXt-B; the last stage's pixels
/// go through the CLIP head (LayerNorm and projection) to give dense embeddings at stride 32. Their cosine with every
/// class's text embedding in each of the 80 prompt templates is the cost map <c>[B, T, 80, 24, 24]</c>. The stage outputs
/// at strides 16, 8 and 4 (detached, as the reference does) guide the decoder.</para>
/// <para><b>Gradual fusion decoder.</b> A 7 x 7 convolution embeds each class's cost map to 128 channels. Three stages
/// each run a ConvNeXt block (kernel 9, layer scale 1) on every class's map, the class aggregation of CAT-Seg
/// (<see cref="ClassAggregationLayer{T}"/>, 2 x 2 pooling, no text guidance), a 2 x 2 transposed convolution, and
/// concatenate the projected image guidance and the cost map upsampled by a chain of transposed convolutions before a
/// DoubleConv; a 3 x 3 head gives one logit map per class at stride 4. Auxiliary 3 x 3 heads on the (detached) features
/// before each stage give the coarser maps trained alongside it.</para>
/// <para><b>Category early rejection.</b> With a top-K set, each auxiliary map keeps only the classes in some pixel's
/// top K, and only those are decoded further; rejected classes score -100.</para>
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
internal sealed class SedNetwork<T> : ILayerAliasOwner<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <inheritdoc />
    public void RebindLayerAliases(IReadOnlyList<AiDotNet.Interfaces.ILayer<T>> previousLayers, IReadOnlyList<AiDotNet.Interfaces.ILayer<T>> replacementLayers)
        => LayerAliasGraph.RebindFixedGraph(this, previousLayers, replacementLayers, "SED");

    /// <summary>A decoder stage (SED's <c>Up</c> with <c>cnext_type = "V1"</c>).</summary>
    internal sealed class UpStage
    {
        internal UpStage(ConvNeXtBlock<T> block, ClassAggregationLayer<T> classes, SpatialConvolutionLayer<T> up, GuidedDoubleConv<T> conv)
        {
            Block = block; Classes = classes; Up = up; Conv = conv;
        }

        internal ConvNeXtBlock<T> Block { get; }
        internal ClassAggregationLayer<T> Classes { get; }
        internal SpatialConvolutionLayer<T> Up { get; private set; }
        internal GuidedDoubleConv<T> Conv { get; }
    }

    internal SedNetwork(OpenVocabLayerFactory<T> factory, SedConfiguration configuration, int textDim)
    {
        if (factory is null) throw new ArgumentNullException(nameof(factory));
        var c = configuration ?? throw new ArgumentNullException(nameof(configuration));
        if (c.ClipResolution % 32 != 0) throw new ArgumentException("The CLIP resolution must be a multiple of 32.", nameof(configuration));
        if (c.DecoderDims.Length != 3 || c.DecoderGuidanceProjDims.Length != 3 || c.KernelSizes.Length != 3)
            throw new ArgumentException("SED's decoder has three stages.", nameof(configuration));
        if (textDim != c.Clip.OutputDim) throw new ArgumentException("The CLIP projection must map to the text embedding width.", nameof(textDim));
        if (c.EarlyRejectionTopK is int k && k < 1) throw new ArgumentException("The early-rejection top-K must be positive.", nameof(configuration));
        Configuration = c;
        Clip = new ClipConvNeXt<T>(factory, c.Clip);
        CostEmbedding = factory.Conv(c.Prompts, c.Hidden, 7, 1, 3);
        // The image guidance: stages res4, res3, res2 (widths dims[2], dims[1], dims[0]).
        for (int i = 0; i < 3; i++)
            GuidanceProjections.Add(factory.Conv(c.Clip.Dims[2 - i], c.DecoderGuidanceProjDims[i], 3, 1, 1));
        int previous = c.Prompts;
        for (int i = 0; i < 3; i++)
        {
            CostGuidanceProjections.Add(factory.ConvTranspose(previous, c.DecoderGuidanceProjDims[i], 2, 2));
            previous = c.DecoderGuidanceProjDims[i];
        }
        int inputs = c.Hidden;
        for (int i = 0; i < 3; i++)
        {
            int g = c.DecoderGuidanceProjDims[i];
            Decoders.Add(new UpStage(new ConvNeXtBlock<T>(factory, inputs, c.KernelSizes[i], 1.0),
                new ClassAggregationLayer<T>(factory, inputs, 0, c.Heads, c.Pooling, 0),
                factory.ConvTranspose(inputs, inputs - g, 2, 2), new GuidedDoubleConv<T>(factory, inputs + g, c.DecoderDims[i])));
            inputs = c.DecoderDims[i];
        }
        AuxiliaryHeads.Add(factory.Conv(c.Hidden, 1, 3, 1, 1));
        AuxiliaryHeads.Add(factory.Conv(c.DecoderDims[0], 1, 3, 1, 1));
        AuxiliaryHeads.Add(factory.Conv(c.DecoderDims[1], 1, 3, 1, 1));
        Head = factory.Conv(c.DecoderDims[2], 1, 3, 1, 1);
    }

    internal SedConfiguration Configuration { get; }

    internal ClipConvNeXt<T> Clip { get; }

    internal ConvolutionalLayer<T> CostEmbedding { get; private set; }

    internal List<ConvolutionalLayer<T>> GuidanceProjections { get; } = new();

    internal List<SpatialConvolutionLayer<T>> CostGuidanceProjections { get; } = new();

    internal List<UpStage> Decoders { get; } = new();

    internal List<ConvolutionalLayer<T>> AuxiliaryHeads { get; } = new();

    internal ConvolutionalLayer<T> Head { get; private set; }

    /// <summary>The decoder's parameters (1,376,396 at the paper's configuration); the model adds the CLIP tower's.</summary>
    internal static long DecoderParameterCount(SedConfiguration c)
    {
        long h = c.Hidden;
        long total = c.Prompts * h * 49 + h;
        for (int i = 0; i < 3; i++) total += 9L * c.Clip.Dims[2 - i] * c.DecoderGuidanceProjDims[i] + c.DecoderGuidanceProjDims[i];
        long previous = c.Prompts;
        for (int i = 0; i < 3; i++)
        {
            total += previous * c.DecoderGuidanceProjDims[i] * 4 + c.DecoderGuidanceProjDims[i];
            previous = c.DecoderGuidanceProjDims[i];
        }
        long inputs = h;
        for (int i = 0; i < 3; i++)
        {
            long g = c.DecoderGuidanceProjDims[i];
            total += ConvNeXtBlock<T>.ParameterCount((int)inputs, c.KernelSizes[i]) + ClassAggregationLayer<T>.ParameterCount((int)inputs, 0, 0)
                + inputs * (inputs - g) * 4 + (inputs - g) + GuidedDoubleConv<T>.ParameterCount((int)(inputs + g), c.DecoderDims[i]);
            inputs = c.DecoderDims[i];
        }
        total += (h * 9 + 1) + (c.DecoderDims[0] * 9L + 1) + (c.DecoderDims[1] * 9L + 1) + (c.DecoderDims[2] * 9L + 1);
        return total;
    }

    /// <summary>
    /// Loads the network from a SED checkpoint's state dict (xb534/SED): open_clip's ConvNeXt tower under
    /// <c>sem_seg_head.predictor.clip_model.visual.</c> and the decoder (<c>Aggregator</c>) under
    /// <c>sem_seg_head.predictor.transformer.</c>.
    /// </summary>
    internal void LoadTorchWeights(TorchTensorSource source)
    {
        if (source is null) throw new ArgumentNullException(nameof(source));
        var c = Configuration;
        const string visual = "sem_seg_head.predictor.clip_model.visual.";
        Clip.LoadTorchWeights(source, visual + "trunk.", visual + "head.");
        const string t = "sem_seg_head.predictor.transformer.";
        TorchParameters.Conv2d(CostEmbedding, source, t + "conv1.weight", new[] { c.Hidden, c.Prompts, 7, 7 }, t + "conv1.bias");
        for (int i = 0; i < 3; i++)
        {
            int g = c.DecoderGuidanceProjDims[i];
            TorchParameters.Conv2d(GuidanceProjections[i], source, $"{t}decoder_guidance_projection.{i}.0.weight",
                new[] { g, c.Clip.Dims[2 - i], 3, 3 }, $"{t}decoder_guidance_projection.{i}.0.bias");
            CostGuidanceProjections[i].Load(source, $"{t}decoder_corr_guidance_projection.{i}.0.weight", $"{t}decoder_corr_guidance_projection.{i}.0.bias");
        }
        for (int i = 0; i < 3; i++)
        {
            string p = $"{t}decoder{i + 1}.";
            Decoders[i].Block.LoadTorchWeights(source, p + "cnext.", timmNames: false);
            Decoders[i].Classes.LoadTorchWeights(source, p + "attention.");
            Decoders[i].Up.Load(source, p + "up.weight", p + "up.bias");
            Decoders[i].Conv.LoadTorchWeights(source, p + "conv.double_conv.");
        }
        int[] auxiliaryInputs = { c.Hidden, c.DecoderDims[0], c.DecoderDims[1] };
        for (int i = 0; i < AuxiliaryHeads.Count; i++)
            TorchParameters.Conv2d(AuxiliaryHeads[i], source, $"{t}head{i}.weight", new[] { 1, auxiliaryInputs[i], 3, 3 }, $"{t}head{i}.bias");
        TorchParameters.Conv2d(Head, source, t + "head.weight", new[] { 1, c.DecoderDims[2], 3, 3 }, t + "head.bias");
    }

    /// <summary>
    /// The logit maps of images resized to the CLIP resolution against normalized text embeddings <c>[T, P, D]</c>: the
    /// prediction <c>[B, T, R / 4, R / 4]</c> and, when <paramref name="withAuxiliary"/>, the auxiliary maps at strides 32,
    /// 16 and 8.
    /// </summary>
    internal List<Tensor<T>> Forward(Tensor<T> images, Tensor<T> text, bool withAuxiliary, bool rejectEarly)
    {
        var engine = AiDotNetEngine.Current;
        var c = Configuration;
        int b = images.Shape[0], t = text.Shape[0];
        var features = Clip.Features(OpenVocabOps.Resize(images, c.ClipResolution, c.ClipResolution));
        var dense = Clip.ProjectDense(features[3]);                                                          // [B, E, h, w]
        int gh = dense.Shape[2], gw = dense.Shape[3];
        var cost = CostVolume.Correlation(dense, text);                                                      // [B, T, P, h, w]
        var costMaps = engine.Reshape(cost, new[] { b * t, c.Prompts, gh, gw });
        var x = CostEmbedding.Forward(costMaps);                                                             // [(B T), C, h, w]

        var guidance = new Tensor<T>[3];
        for (int i = 0; i < 3; i++)
            guidance[i] = engine.ReLU(GuidanceProjections[i].Forward(engine.StopGradient(features[2 - i])));
        var costGuidance = new Tensor<T>[3];
        var chain = costMaps;
        for (int i = 0; i < 3; i++)
        {
            chain = engine.ReLU(CostGuidanceProjections[i].Forward(chain));
            costGuidance[i] = chain;
        }

        var auxiliary = new List<Tensor<T>>();
        int[] active = Enumerable.Range(0, t).ToArray();
        bool reject = rejectEarly && c.EarlyRejectionTopK.HasValue;
        for (int stage = 0; stage < 3; stage++)
        {
            var aux = Classes(AuxiliaryHeads[stage].Forward(engine.StopGradient(x)), b);
            if (withAuxiliary) auxiliary.Add(aux);
            if (reject)
            {
                int[] keep = Surviving(aux, c.EarlyRejectionTopK ?? 0);
                if (keep.Length < active.Length)
                {
                    x = SelectClasses(x, b, active.Length, keep);
                    for (int i = stage; i < 3; i++) costGuidance[i] = SelectClasses(costGuidance[i], b, active.Length, keep);
                    active = keep.Select(i => active[i]).ToArray();
                }
            }
            x = RunStage(Decoders[stage], x, b, guidance[stage], costGuidance[stage]);
        }
        var logits = Classes(Head.Forward(x), b);
        if (active.Length < t) logits = Scatter(logits, active, t);
        var outputs = new List<Tensor<T>> { logits };
        outputs.AddRange(auxiliary);
        return outputs;
    }

    private Tensor<T> RunStage(UpStage stage, Tensor<T> x, int b, Tensor<T> guidance, Tensor<T> costGuidance)
    {
        var engine = AiDotNetEngine.Current;
        int bt = x.Shape[0], t = bt / b, ch = x.Shape[1], h = x.Shape[2], w = x.Shape[3];
        x = stage.Block.Forward(x);
        x = engine.Reshape(stage.Classes.Forward(engine.Reshape(x, new[] { b, t, ch, h, w }), null), new[] { bt, ch, h, w });
        x = stage.Up.Forward(x);
        int g = guidance.Shape[1], gh = guidance.Shape[2], gw = guidance.Shape[3];
        var repeated = engine.Reshape(engine.TensorBroadcastTo(engine.Reshape(guidance, new[] { b, 1, g, gh, gw }), new[] { b, t, g, gh, gw }),
            new[] { bt, g, gh, gw });
        return stage.Conv.Forward(engine.TensorConcatenate(new[] { x, repeated, costGuidance }, 1));
    }

    private static Tensor<T> Classes(Tensor<T> maps, int b)
        => AiDotNetEngine.Current.Reshape(maps, new[] { b, maps.Shape[0] / b, maps.Shape[2], maps.Shape[3] });

    // SED's get_valid_idx_from_mask: the classes in the top K of some pixel of some image.
    private static int[] Surviving(Tensor<T> aux, int topK)
    {
        int b = aux.Shape[0], t = aux.Shape[1], pixels = aux.Shape[2] * aux.Shape[3];
        var span = aux.Cast<double>().ToArray();
        var keep = new bool[t];
        var order = new int[t];
        for (int i = 0; i < b; i++)
            for (int p = 0; p < pixels; p++)
            {
                for (int k = 0; k < t; k++) order[k] = k;
                int image = i, pixel = p;
                Array.Sort(order, (x, y) => span[(image * t + y) * pixels + pixel].CompareTo(span[(image * t + x) * pixels + pixel]));
                for (int k = 0; k < Math.Min(topK, t); k++) keep[order[k]] = true;
            }
        return Enumerable.Range(0, t).Where(k => keep[k]).ToArray();
    }

    private static Tensor<T> SelectClasses(Tensor<T> x, int b, int t, int[] keep)
    {
        var engine = AiDotNetEngine.Current;
        var shape = x.Shape.ToArray();
        var grouped = engine.Reshape(x, new[] { b, t }.Concat(shape.Skip(1)).ToArray());
        var selected = engine.TensorIndexSelect(grouped, new Tensor<int>(keep, new[] { keep.Length }), 1);
        return engine.Reshape(selected, new[] { b * keep.Length }.Concat(shape.Skip(1)).ToArray());
    }

    private static Tensor<T> Scatter(Tensor<T> logits, int[] kept, int classes)
    {
        var engine = AiDotNetEngine.Current;
        int b = logits.Shape[0], h = logits.Shape[2], w = logits.Shape[3];
        var filler = new Tensor<T>(new[] { b, 1, h, w }, new Vector<T>(Enumerable.Repeat(NumOps.FromDouble(-100.0), b * h * w).ToArray()));
        var columns = new Tensor<T>[classes];
        for (int k = 0; k < kept.Length; k++) columns[kept[k]] = engine.TensorNarrow(logits, 1, k, 1);
        for (int k = 0; k < classes; k++) columns[k] ??= filler;
        return engine.TensorConcatenate(columns, 1);
    }
}
