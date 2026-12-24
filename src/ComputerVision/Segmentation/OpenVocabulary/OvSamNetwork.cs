using AiDotNet.ActivationFunctions;
using AiDotNet.ComputerVision.Segmentation.Foundation;
using AiDotNet.Helpers;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.ComputerVision.Segmentation.OpenVocabulary;

/// <summary>
/// Open-Vocabulary SAM's image side (HarborYuan/ovsam <c>ovsam_coco_rn50x16_point.py</c>): the CLIP ResNet
/// (<c>OpenCLIPBackbone</c>, <c>RN50x16</c> by default), the SAM2CLIP neck (<c>MultiLayerTransformerNeck</c>) and the CLIP2SAM
/// recognition head's FPN and RoI widths.
/// </summary>
internal sealed record OvSamEncoderConfiguration
{
    /// <summary>The CLIP ResNet's base width (<c>vision_width</c>; 96 for RN50x16): stage <c>i</c> outputs <c>4·width·2^i</c>
    /// channels.</summary>
    public int ClipWidth { get; init; } = 96;

    /// <summary>Bottleneck blocks per CLIP ResNet stage (RN50x16: 6, 8, 18, 8).</summary>
    public int[] ClipLayers { get; init; } = { 6, 8, 18, 8 };

    /// <summary>The CLIP joint embedding width (the attention pool's output and the text embeddings'; 768 for RN50x16).</summary>
    public int EmbedDim { get; init; } = 768;

    /// <summary>The RoI side (<c>RoIAlign(output_size=12)</c>), equal to the CLIP attention pool's grid (384 / 32).</summary>
    public int RoiSize { get; init; } = 12;

    /// <summary>The CLIP2SAM FPN width (<c>FPN(out_channels=256)</c>).</summary>
    public int FpnChannels { get; init; } = 256;

    /// <summary>mmdet <c>SingleRoIExtractor</c>'s <c>finest_scale</c> (56).</summary>
    public double FinestScale { get; init; } = 56;

    /// <summary>The CLIP attention pool's heads (<c>vision_width · 32 / 64</c>).</summary>
    public int ClipHeads => ClipWidth * 32 / 64;

    /// <summary>The channels of the CLIP stage <paramref name="stage"/> (0-3).</summary>
    public int StageChannels(int stage) => 4 * ClipWidth << stage;
}

/// <summary>
/// Open-Vocabulary SAM's image encoder (Yuan et al. 2024, Sec. 3.2): a frozen CLIP ResNet whose four stages feed the
/// SAM2CLIP adapter, a SAM-style transformer that is distilled to reproduce SAM ViT-H's image embedding.
/// </summary>
/// <remarks>
/// <para><b>CLIP ResNet</b> (open_clip <c>ModifiedResNet</c>): a stem of three 3×3 convolutions (the first stride 2), each with
/// BatchNorm and ReLU, and a 2×2 average pool; four stages of bottlenecks whose stride is applied by an average pool before
/// the last 1×1 convolution (and before the projection shortcut); and the attention pool (a learned position table over
/// the mean token and the grid, multi-head attention from the mean token, a projection to the joint embedding), which
/// OVSAM runs on RoI-aligned stage-4 features.</para>
/// <para><b>SAM2CLIP</b> (<c>MultiLayerTransformerNeck</c>): each stage is brought to stride 16 by a patch embedding
/// (stride-4 and stride-2 convolutions, a 1×1 convolution, a stride-2 transposed convolution), a learned level encoding is
/// added and the four are summed; five SAM ViT blocks (16 heads, 14×14 windows, the last global, decomposed relative
/// positions) and SAM's neck give the 256-channel embedding SAM's prompt encoder and mask decoder take. Before the blocks
/// the neck adds its <c>pos_embed</c>: a buffer, not a parameter, that the SAM2CLIP checkpoint fills with SAM ViT-H's
/// position table (<c>embedding_path='sam_vit_h'</c>) and that is zero until a checkpoint is loaded.</para>
/// </remarks>
internal sealed class OvSamImageEncoder<T> : SamImageEncoder<T>
{
    /// <summary>A CLIP bottleneck (<c>Bottleneck</c>): its convolutions and the projection shortcut, if any.</summary>
    internal sealed record Bottleneck(ConvBatchNorm Conv1, ConvBatchNorm Conv2, ConvBatchNorm Conv3, ConvBatchNorm? Downsample, int Stride);

    public OvSamImageEncoder(IEngine engine, Func<LayerBase<T>, LayerBase<T>> own, SamConfiguration c)
        : base(engine, own, c)
    {
        var o = c.OvSam;
        if (c.ImageSize % 32 != 0) throw new ArgumentException("OVSAM's CLIP ResNet needs an image side that is a multiple of 32.");
        if (o.ClipLayers.Length != 4 || o.ClipLayers.Any(n => n < 1)) throw new ArgumentException("The CLIP ResNet has four stages of at least one block.");
        if (o.ClipWidth < 2 || o.ClipWidth % 2 != 0) throw new ArgumentException("The CLIP ResNet width must be even.");
        if (c.EncoderDim % c.EncoderHeads != 0) throw new ArgumentException("The SAM2CLIP width must divide by its head count.");
        int w = o.ClipWidth;
        Stem.Add(ConvBn(c.Channels, w / 2, 3, 2, 1));
        Stem.Add(ConvBn(w / 2, w / 2, 3, 1, 1));
        Stem.Add(ConvBn(w / 2, w, 3, 1, 1));
        int inplanes = w;
        for (int s = 0; s < 4; s++)
        {
            int planes = w << s, stride = s == 0 ? 1 : 2;
            var blocks = new List<Bottleneck>();
            for (int i = 0; i < o.ClipLayers[s]; i++)
            {
                int blockStride = i == 0 ? stride : 1;
                bool project = blockStride > 1 || inplanes != planes * 4;
                blocks.Add(new Bottleneck(ConvBn(inplanes, planes, 1, 1, 0), ConvBn(planes, planes, 3, 1, 1), ConvBn(planes, planes * 4, 1, 1, 0),
                    project ? ConvBn(inplanes, planes * 4, 1, 1, 0) : null, blockStride));
                inplanes = planes * 4;
            }
            Stages.Add(blocks);
        }

        int ec = o.StageChannels(3), r = o.RoiSize;
        PoolPositions = Values((r * r + 1) * ec);
        PoolQuery = Linear(ec);
        PoolKey = Linear(ec);
        PoolValue = Linear(ec);
        PoolOutput = Linear(o.EmbedDim);

        int d = c.EncoderDim, grid = c.Grid, headDim = d / c.EncoderHeads;
        for (int s = 0; s < 3; s++)
        {
            int k = 4 >> s;                                                       // strides 4, 8, 16 → 16
            PatchEmbeddings.Add(Conv(o.StageChannels(s), d, k, k, 0, bias: true));
        }
        TopEmbedding = new TransposedConvolution2x2<T>(engine, l => Own(l), o.StageChannels(3), d);   // stride 32 → 16
        LevelEncoding = Values(4 * d);
        int mlp = (int)(d * c.MlpRatio);
        for (int i = 0; i < c.EncoderDepth; i++)
        {
            int window = c.GlobalAttention.Contains(i) ? 0 : c.WindowSize;
            int span = window == 0 ? grid : window;
            Blocks.Add(new SamViTImageEncoder<T>.EncoderBlock(Norm(d, 1e-6), Linear(3 * d), Linear(d),
                Values((2 * span - 1) * headDim), Values((2 * span - 1) * headDim), Norm(d, 1e-6), Linear(mlp), Linear(d), window, span));
        }
        BuildNeck(d);
    }

    public List<ConvBatchNorm> Stem { get; } = new();
    public List<List<Bottleneck>> Stages { get; } = new();
    public BiasFreeLinearLayer<T> PoolPositions { get; }
    public DenseLayer<T> PoolQuery { get; }
    public DenseLayer<T> PoolKey { get; }
    public DenseLayer<T> PoolValue { get; }
    public DenseLayer<T> PoolOutput { get; }
    public List<ConvolutionalLayer<T>> PatchEmbeddings { get; } = new();
    public TransposedConvolution2x2<T> TopEmbedding { get; }
    public BiasFreeLinearLayer<T> LevelEncoding { get; }
    public List<SamViTImageEncoder<T>.EncoderBlock> Blocks { get; } = new();

    // SAM2CLIP's pos_embed buffer [1, Grid, Grid, EncoderDim]; null (no term) until loaded.
    private double[]? _neckPositions;
    private Tensor<T>? _neckPositionTensor;

    /// <summary>SAM2CLIP's <c>pos_embed</c> buffer <c>[1, Grid, Grid, EncoderDim]</c> (row-major), or null before any is
    /// loaded.</summary>
    internal Vector<double>? NeckPositions() => _neckPositions is null ? null : new Vector<double>((double[])_neckPositions.Clone());

    /// <summary>Installs SAM2CLIP's <c>pos_embed</c> buffer <c>[1, Grid, Grid, EncoderDim]</c> (row-major).</summary>
    internal void SetNeckPositions(Vector<double> values)
    {
        var c = Configuration;
        int count = c.Grid * c.Grid * c.EncoderDim;
        if (values.Length != count)
            throw new InvalidOperationException($"SAM2CLIP's position table has {values.Length} values; this encoder needs {count}.");
        _neckPositions = values.AsSpan().ToArray();
        _neckPositionTensor = new Tensor<double>((double[])_neckPositions.Clone(), new[] { 1, c.Grid, c.Grid, c.EncoderDim }).Cast<T>();
    }

    /// <summary>The CLIP stage outputs of the last encoded batch (strides 4, 8, 16, 32), which CLIP2SAM's FPN and the
    /// CLIP classifier read.</summary>
    [AiDotNet.Attributes.Scratch]
    public IReadOnlyList<Tensor<T>> LastFeatures { get; private set; } = Array.Empty<Tensor<T>>();

    /// <summary>The CLIP ResNet's four stage outputs of a preprocessed batch.</summary>
    /// <remarks>The tower is frozen, as the reference's CLIP backbone is: its BatchNorms always use their running
    /// statistics (also while the model trains) and it runs outside the gradient tape, so no training step reaches its
    /// weights. Nothing trainable lies upstream of it.</remarks>
    public List<Tensor<T>> ClipFeatures(Tensor<T> x)
    {
        foreach (var unit in ClipConvUnits())
        {
            unit.Norm.SetTrainingMode(false);
            unit.Norm.KeepsRunningStatistics = true;
        }

        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            foreach (var conv in Stem) x = Engine.ReLU(conv.Forward(x));
            x = Engine.AvgPool2D(x, new[] { 2, 2 }, new[] { 2, 2 });
            var outputs = new List<Tensor<T>>(4);
            foreach (var stage in Stages)
            {
                foreach (var block in stage) x = RunBottleneck(block, x);
                outputs.Add(x);
            }
            return outputs;
        }
    }

    /// <summary>Every layer of the frozen CLIP tower: the stem's and bottlenecks' convolutions and BatchNorms, and the
    /// attention pool that classifies the mask regions.</summary>
    internal IEnumerable<LayerBase<T>> ClipLayers()
    {
        foreach (var unit in ClipConvUnits())
        {
            yield return unit.Conv;
            yield return unit.Norm;
        }
        yield return PoolPositions;
        yield return PoolQuery;
        yield return PoolKey;
        yield return PoolValue;
        yield return PoolOutput;
    }

    /// <summary>The frozen CLIP tower's convolution and BatchNorm units: the stem and every bottleneck's.</summary>
    private IEnumerable<ConvBatchNorm> ClipConvUnits()
    {
        foreach (var unit in Stem) yield return unit;
        foreach (var stage in Stages)
            foreach (var block in stage)
            {
                yield return block.Conv1;
                yield return block.Conv2;
                yield return block.Conv3;
                if (block.Downsample is { } downsample) yield return downsample;
            }
    }

    private Tensor<T> RunBottleneck(Bottleneck block, Tensor<T> x)
    {
        var y = Engine.ReLU(block.Conv1.Forward(x));
        y = Engine.ReLU(block.Conv2.Forward(y));
        if (block.Stride > 1) y = Engine.AvgPool2D(y, new[] { block.Stride, block.Stride }, new[] { block.Stride, block.Stride });
        y = block.Conv3.Forward(y);
        var identity = x;
        if (block.Downsample is not null)
        {
            if (block.Stride > 1) identity = Engine.AvgPool2D(identity, new[] { block.Stride, block.Stride }, new[] { block.Stride, block.Stride });
            identity = block.Downsample.Forward(identity);
        }
        return Engine.ReLU(Engine.TensorAdd(y, identity));
    }

    /// <summary>The CLIP attention pool (<c>AttentionPool2d</c>) of RoI features <c>[N, C, r, r]</c>: the joint embeddings
    /// <c>[N, EmbedDim]</c>. Part of the frozen CLIP tower, it runs outside the gradient tape (its input, a RoI of the
    /// frozen features at a box computed from mask values, carries no gradient either).</summary>
    public Tensor<T> AttentionPool(Tensor<T> roi)
    {
        using var frozen = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        int n = roi.Shape[0], ch = roi.Shape[1], r = roi.Shape[2], tokens = r * roi.Shape[3];
        if (tokens + 1 != PoolPositions.Weights.Length / ch)
            throw new ArgumentException($"The attention pool's position table is for a {Configuration.OvSam.RoiSize}-cell grid.", nameof(roi));
        var grid = Engine.TensorPermute(Engine.Reshape(roi, new[] { n, ch, tokens }), new[] { 0, 2, 1 });   // [N, HW, C]
        var x = Engine.TensorConcatenate(new[] { Engine.ReduceMean(grid, new[] { 1 }, true), grid }, 1);    // [N, 1 + HW, C]
        x = Engine.TensorAdd(x, Engine.TensorBroadcastTo(Engine.Reshape(Value(PoolPositions), new[] { 1, tokens + 1, ch }), x.Shape.ToArray()));
        int heads = Configuration.OvSam.ClipHeads, hd = ch / heads;
        var q = Rows(PoolQuery, Engine.TensorSlice(x, new[] { 0, 0, 0 }, new[] { n, 1, ch }));
        Tensor<T> Split(Tensor<T> t, int length)
            => Engine.Reshape(Engine.TensorPermute(Engine.Reshape(t, new[] { n, length, heads, hd }), new[] { 0, 2, 1, 3 }), new[] { n * heads, length, hd });
        var qh = Split(q, 1);
        var kh = Split(Rows(PoolKey, x), tokens + 1);
        var vh = Split(Rows(PoolValue, x), tokens + 1);
        var scores = Engine.TensorMultiplyScalar(Engine.BatchMatMul(qh, Engine.TensorPermute(kh, new[] { 0, 2, 1 })), NumOps.FromDouble(1.0 / Math.Sqrt(hd)));
        var context = Engine.BatchMatMul(Engine.Softmax(scores, axis: 2), vh);                                // [N·h, 1, hd]
        context = Engine.Reshape(context, new[] { n, ch });
        return PoolOutput.Forward(context);
    }

    /// <inheritdoc />
    /// <remarks>The SAM2CLIP neck on the CLIP stages: the four patch embeddings at stride 16, plus each level's encoding,
    /// summed, plus the position buffer; the SAM ViT blocks; SAM's neck.</remarks>
    public override Tensor<T> Encode(Tensor<T> preprocessed)
    {
        var features = ClipFeatures(preprocessed);
        LastFeatures = features;
        var c = Configuration;
        int b = preprocessed.Shape[0], g = c.Grid, d = c.EncoderDim;
        var levels = Engine.Reshape(Value(LevelEncoding), new[] { 4, d });
        Tensor<T>? sum = null;
        for (int s = 0; s < 4; s++)
        {
            var embedded = ChannelsLast(s < 3 ? PatchEmbeddings[s].Forward(features[s]) : TopEmbedding.Forward(features[s]));   // [B, g, g, D]
            var level = Engine.Reshape(Engine.TensorSlice(levels, new[] { s, 0 }, new[] { 1, d }), new[] { 1, 1, 1, d });
            embedded = Engine.TensorAdd(embedded, Engine.TensorBroadcastTo(level, new[] { b, g, g, d }));
            sum = sum is null ? embedded : Engine.TensorAdd(sum, embedded);
        }
        var x = sum ?? throw new InvalidOperationException("SAM2CLIP has four feature levels.");
        if (_neckPositionTensor is not null) x = Engine.TensorAdd(x, Engine.TensorBroadcastTo(_neckPositionTensor, new[] { b, g, g, d }));
        foreach (var block in Blocks) x = RunViTBlock(block, x);
        return Neck(ChannelsFirst(x));
    }

    /// <inheritdoc />
    /// <remarks>Names below <c>image_encoder.</c>: the CLIP visual tower as <c>backbone.*</c> (open_clip's
    /// <c>ModifiedResNet</c> names) and SAM2CLIP as <c>neck.*</c> (<c>MultiLayerTransformerNeck</c>'s names).</remarks>
    public override void Load(TorchTensorSource source)
    {
        var c = Configuration;
        var o = c.OvSam;
        void BatchNormed(ConvBatchNorm unit, string conv, string norm)
        {
            TorchParameters.Conv2d(unit.Conv, source, $"{conv}.weight", new[] { unit.Conv.OutputDepth, unit.InputsPerGroup, unit.Kernel, unit.Kernel }, null);
            TorchParameters.BatchNorm(unit.Norm, source, $"{norm}.", unit.Conv.OutputDepth);
        }
        for (int i = 0; i < 3; i++) BatchNormed(Stem[i], $"backbone.conv{i + 1}", $"backbone.bn{i + 1}");
        for (int s = 0; s < 4; s++)
            for (int i = 0; i < Stages[s].Count; i++)
            {
                var block = Stages[s][i];
                string n = $"backbone.layer{s + 1}.{i}";
                BatchNormed(block.Conv1, $"{n}.conv1", $"{n}.bn1");
                BatchNormed(block.Conv2, $"{n}.conv2", $"{n}.bn2");
                BatchNormed(block.Conv3, $"{n}.conv3", $"{n}.bn3");
                if (block.Downsample is not null) BatchNormed(block.Downsample, $"{n}.downsample.0", $"{n}.downsample.1");
            }
        int ec = o.StageChannels(3), r = o.RoiSize;
        TorchParameters.Linear(PoolPositions, 1, (r * r + 1) * ec, source, "backbone.attnpool.positional_embedding", new[] { r * r + 1, ec });
        TorchParameters.Linear(Engine, PoolQuery, ec, ec, source, "backbone.attnpool.q_proj.weight", "backbone.attnpool.q_proj.bias");
        TorchParameters.Linear(Engine, PoolKey, ec, ec, source, "backbone.attnpool.k_proj.weight", "backbone.attnpool.k_proj.bias");
        TorchParameters.Linear(Engine, PoolValue, ec, ec, source, "backbone.attnpool.v_proj.weight", "backbone.attnpool.v_proj.bias");
        TorchParameters.Linear(Engine, PoolOutput, ec, o.EmbedDim, source, "backbone.attnpool.c_proj.weight", "backbone.attnpool.c_proj.bias");

        int d = c.EncoderDim, hd = d / c.EncoderHeads, mlp = (int)(d * c.MlpRatio);
        for (int s = 0; s < 3; s++)
        {
            int k = 4 >> s;
            TorchParameters.Conv2d(PatchEmbeddings[s], source, $"neck.patch_embeds.{s}.projection.weight", new[] { d, o.StageChannels(s), k, k },
                $"neck.patch_embeds.{s}.projection.bias");
        }
        TopEmbedding.Load(source, "neck.patch_embeds.3.projection.weight", "neck.patch_embeds.3.projection.bias");
        TorchParameters.Linear(LevelEncoding, 1, 4 * d, source, "neck.level_encoding.weight", new[] { 4, d });
        SetNeckPositions(new Vector<double>(source.Read("neck.pos_embed", new[] { 1, c.Grid, c.Grid, d })));
        for (int i = 0; i < Blocks.Count; i++)
        {
            var b = Blocks[i];
            string n = $"neck.blocks.{i}";
            TorchParameters.LayerNorm(Engine, b.Norm1, source, $"{n}.norm1.weight", $"{n}.norm1.bias");
            TorchParameters.Linear(Engine, b.Qkv, d, 3 * d, source, $"{n}.attn.qkv.weight", $"{n}.attn.qkv.bias");
            TorchParameters.Linear(Engine, b.Projection, d, d, source, $"{n}.attn.proj.weight", $"{n}.attn.proj.bias");
            TorchParameters.Linear(b.RelativeHeight ?? throw new InvalidOperationException($"{n} has no relative positions."), 1, (2 * b.Span - 1) * hd, source, $"{n}.attn.rel_pos_h", new[] { 2 * b.Span - 1, hd });
            TorchParameters.Linear(b.RelativeWidth ?? throw new InvalidOperationException($"{n} has no relative positions."), 1, (2 * b.Span - 1) * hd, source, $"{n}.attn.rel_pos_w", new[] { 2 * b.Span - 1, hd });
            TorchParameters.LayerNorm(Engine, b.Norm2, source, $"{n}.norm2.weight", $"{n}.norm2.bias");
            TorchParameters.Linear(Engine, b.Mlp1, d, mlp, source, $"{n}.mlp.lin1.weight", $"{n}.mlp.lin1.bias");
            TorchParameters.Linear(Engine, b.Mlp2, mlp, d, source, $"{n}.mlp.lin2.weight", $"{n}.mlp.lin2.bias");
        }
        LoadNeck(source.WithPrefix("neck."));
    }

    /// <summary>The reference's own starting values for what SAM's generic initialization cannot tell from the names:
    /// BatchNorm scale 1, shift 0 and statistics 0 and 1; the attention pool's positions N(0, 1/C); the level encoding
    /// N(0, 1) (<c>normal_init(std=1)</c>).</summary>
    public void InitializeLikeReference(Random random)
    {
        double Normal() => Math.Sqrt(-2.0 * Math.Log(1.0 - random.NextDouble())) * Math.Cos(2.0 * Math.PI * random.NextDouble());
        foreach (var unit in Stem.Concat(Stages.SelectMany(s => s.SelectMany(b => new[] { b.Conv1, b.Conv2, b.Conv3, b.Downsample }))))
        {
            if (unit is null) continue;
            int ch = unit.Conv.OutputDepth;
            TorchParameters.BatchNorm(unit.Norm, Enumerable.Repeat(1.0, ch).ToArray(), new double[ch], new double[ch], Enumerable.Repeat(1.0, ch).ToArray());
        }
        int ec = Configuration.OvSam.StageChannels(3), rows = PoolPositions.Weights.Length / ec;
        double std = 1.0 / Math.Sqrt(ec);
        TorchParameters.Linear(PoolPositions, 1, rows * ec, () => Normal() * std);
        TorchParameters.Linear(LevelEncoding, 1, LevelEncoding.Weights.Length, Normal);
    }

    /// <summary>The parameters this encoder builds for <paramref name="c"/>, counted as the construction above builds them.</summary>
    internal static long ParameterCount(SamConfiguration c)
    {
        var o = c.OvSam;
        static long Cbn(long inputs, long outputs, long k) => inputs * outputs * k * k + 2 * outputs;   // bias-free conv + BN affine
        int w = o.ClipWidth;
        long total = Cbn(c.Channels, w / 2, 3) + Cbn(w / 2, w / 2, 3) + Cbn(w / 2, w, 3);
        long inplanes = w;
        for (int s = 0; s < 4; s++)
        {
            long planes = (long)w << s;
            for (int i = 0; i < o.ClipLayers[s]; i++)
            {
                bool project = (i == 0 && s > 0) || inplanes != planes * 4;
                total += Cbn(inplanes, planes, 1) + Cbn(planes, planes, 3) + Cbn(planes, planes * 4, 1);
                if (project) total += Cbn(inplanes, planes * 4, 1);
                inplanes = planes * 4;
            }
        }
        long ec = o.StageChannels(3), r = o.RoiSize;
        total += (r * r + 1) * ec + 3 * (ec * ec + ec) + ec * o.EmbedDim + o.EmbedDim;
        long d = c.EncoderDim, hd = d / c.EncoderHeads, mlp = (long)(d * c.MlpRatio);
        for (int s = 0; s < 3; s++)
        {
            long k = 4 >> s;
            total += o.StageChannels(s) * d * k * k + d;
        }
        total += o.StageChannels(3) * d * 4 + d;                                                      // the transposed 2×2 convolution
        total += 4 * d;
        for (int i = 0; i < c.EncoderDepth; i++)
        {
            long span = c.GlobalAttention.Contains(i) ? c.Grid : c.WindowSize;
            total += 4 * d + d * 3 * d + 3 * d + d * d + d + 2 * (2 * span - 1) * hd + d * mlp + mlp + mlp * d + d;
        }
        long outC = c.OutChannels;
        total += d * outC + 2 * outC + outC * outC * 9 + 2 * outC;                                    // SAM's neck
        return total;
    }
}

/// <summary>
/// Open-Vocabulary SAM (Yuan et al. 2024) as HarborYuan/ovsam's <c>OVSAM</c> detector builds it for
/// <c>ovsam_coco_rn50x16_point.py</c>: the CLIP ResNet and SAM2CLIP neck (<see cref="OvSamImageEncoder{T}"/>) feeding SAM
/// ViT-H's prompt encoder and a mask decoder whose first output token is a label token (<c>OVSAMHead</c>,
/// <c>with_iou=False</c>, one mask token), and the CLIP2SAM recognition head.
/// </summary>
/// <remarks>
/// <para><b>CLIP2SAM.</b> An FPN (mmdet <c>FPN</c>: 1×1 lateral and 3×3 output convolutions, nearest top-down) on the CLIP
/// stages; the mask's bounding box (<c>gen_box</c>: the box of <c>sigmoid &gt; 0.5</c> on the stride-4 logits, times 4)
/// is RoI-aligned (12×12, the level chosen by mmdet's <c>SingleRoIExtractor</c> rule) on that FPN, projected by a bias-free
/// 1×1 convolution and ReLU to the CLIP embedding and averaged: the query embedding. The label token's MLP is computed and,
/// as in the reference (<c>roi_feats + 0 * cls_embed</c>), contributes nothing but a zero term.</para>
/// <para><b>Open-vocabulary inference</b> (<c>open_voc_inference</c>): the prompt box is RoI-aligned on the CLIP stage-4
/// features and classified by CLIP's attention pool; both embeddings are scored against the class text embeddings
/// (cosine × exp(4.6052) ≈ 100.003) with a zero-embedding background class, and fused by the geometric ensemble
/// <c>q^(1−β)·c^β</c> (β = 0.9 for the classes, α = 0.1 for the background, both 0 when the mask misses every CLIP
/// cell).</para>
/// </remarks>
internal sealed class OvSamNetwork<T> : ILayerAliasOwner<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;

    /// <inheritdoc />
    public void RebindLayerAliases(IReadOnlyList<AiDotNet.Interfaces.ILayer<T>> previousLayers, IReadOnlyList<AiDotNet.Interfaces.ILayer<T>> replacementLayers)
        => LayerAliasGraph.RebindFixedGraph(this, previousLayers, replacementLayers, "Open-Vocabulary SAM");

    /// <summary>Builds the network; its layers are appended to <paramref name="layers"/>.</summary>
    internal OvSamNetwork(IEngine engine, List<LayerBase<T>> layers, SamConfiguration configuration)
    {
        if (layers is null) throw new ArgumentNullException(nameof(layers));
        if (configuration is null) throw new ArgumentNullException(nameof(configuration));
        if (configuration.Encoder != SamEncoderKind.OvSamClip || configuration.IouPrediction || configuration.MultimaskOutputs != 0)
            throw new ArgumentException("OVSAM's network is the OVSAM encoder with a single-mask, label-token decoder.", nameof(configuration));
        _constructionEngine = engine;
        Sam = new SamNetwork<T>(engine, layers, configuration);
        Encoder = (OvSamImageEncoder<T>)Sam.ImageEncoder;
        var o = configuration.OvSam;
        int f = o.FpnChannels, p = configuration.PromptDim;
        TLayer Add<TLayer>(TLayer layer) where TLayer : LayerBase<T>
        {
            layers.Add(layer);
            return layer;
        }
        for (int s = 0; s < 4; s++)
        {
            FpnLateral.Add(Add(ConvolutionalLayer<T>.WithInputDepth(o.StageChannels(s), f, 1, 1, padding: 0, biasMode: Enums.BiasMode.Always)));
            FpnOutput.Add(Add(ConvolutionalLayer<T>.WithInputDepth(f, f, 3, 1, padding: 1, biasMode: Enums.BiasMode.Always)));
        }
        LabelMlp = new[] { Add(new DenseLayer<T>(p)), Add(new DenseLayer<T>(p)), Add(new DenseLayer<T>(o.EmbedDim)) };
        RoiConv = Add(ConvolutionalLayer<T>.WithInputDepth(f, o.EmbedDim, 1, 1, padding: 0, biasMode: Enums.BiasMode.Never));
    }

    /// <summary>The SAM prompt encoder and mask decoder on the OVSAM encoder.</summary>
    internal SamNetwork<T> Sam { get; }

    internal OvSamImageEncoder<T> Encoder { get; }

    internal SamConfiguration Configuration => Sam.Configuration;

    internal List<ConvolutionalLayer<T>> FpnLateral { get; } = new();

    internal List<ConvolutionalLayer<T>> FpnOutput { get; } = new();

    internal DenseLayer<T>[] LabelMlp { get; }

    internal ConvolutionalLayer<T> RoiConv { get; }

    /// <summary>SAM's initialization for the SAM parts, the reference's for CLIP's, PyTorch's defaults for CLIP2SAM.</summary>
    internal void InitializeLikeReference(Random random)
    {
        Sam.InitializeLikeReference(random);
        Encoder.InitializeLikeReference(random);
        int p = Configuration.PromptDim;
        Func<double> Uniform(int fanIn) => () => (2 * random.NextDouble() - 1) / Math.Sqrt(fanIn);
        TorchParameters.Linear(_engine, LabelMlp[0], p, p, Uniform(p), Uniform(p));
        TorchParameters.Linear(_engine, LabelMlp[1], p, p, Uniform(p), Uniform(p));
        TorchParameters.Linear(_engine, LabelMlp[2], p, Configuration.OvSam.EmbedDim, Uniform(p), Uniform(p));
    }

    /// <summary>The whole network's parameters for <paramref name="c"/>, counted as the construction builds them.</summary>
    internal static long ParameterCount(SamConfiguration c)
    {
        long p = c.PromptDim, m = c.MaskTokens, q = c.MaskInChannels / 4, mi = c.MaskInChannels;
        long prompt = 4 * p + p + p + (1 * q * 4 + q) + 2 * q + (q * mi * 4 + mi) + 2 * mi + (mi * p + p);
        long Attention(long down) => 3 * (p * (p / down) + p / down) + (p / down) * p + p;
        long decoder = p + m * p;                                                                    // label token, mask tokens
        decoder += c.DecoderDepth * (Attention(1) + 2 * p + Attention(c.AttentionDownsample) + 2 * p
            + p * c.DecoderMlp + c.DecoderMlp + c.DecoderMlp * p + p + 4 * p + Attention(c.AttentionDownsample));
        decoder += Attention(c.AttentionDownsample) + 2 * p;
        decoder += (p * (p / 4) * 4 + p / 4) + 2 * (p / 4) + ((p / 4) * (p / 8) * 4 + p / 8);
        decoder += m * ((p * p + p) * 2 + p * (p / 8) + p / 8);
        var o = c.OvSam;
        long f = o.FpnChannels, e = o.EmbedDim;
        long clip2Sam = 0;
        for (int s = 0; s < 4; s++) clip2Sam += o.StageChannels(s) * f + f + f * f * 9 + f;
        clip2Sam += 2 * (p * p + p) + p * e + e + f * e;
        return OvSamImageEncoder<T>.ParameterCount(c) + prompt + decoder + clip2Sam;
    }

    /// <summary>
    /// Loads HarborYuan/ovsam's <c>OVSAM</c> detector state dict: <c>backbone.*</c> (<c>OpenCLIPBackbone</c>: the CLIP
    /// ResNet's stem regrouped as <c>stem.0</c>–<c>stem.7</c>, its stages, the attention pool as <c>head.*</c>),
    /// <c>neck.*</c> (SAM2CLIP), <c>pe.*</c> (<c>SAMPromptEncoder</c>), <c>mask_decoder.*</c> (<c>OVSAMHead</c>: SAM's
    /// decoder below <c>mask_decoder.mask_decoder.</c>, <c>label_token</c>, <c>label_mlp</c>, <c>roi_conv</c>) and
    /// <c>fpn_neck.*</c> (mmdet's <c>FPN</c>).
    /// </summary>
    internal void LoadTorchWeights(TorchTensorSource source)
    {
        if (source is null) throw new ArgumentNullException(nameof(source));
        Sam.LoadTorchWeights(source.WithNames(OfficialName));
        var o = Configuration.OvSam;
        int f = o.FpnChannels, p = Configuration.PromptDim;
        for (int s = 0; s < 4; s++)
        {
            TorchParameters.Conv2d(FpnLateral[s], source, $"fpn_neck.lateral_convs.{s}.conv.weight", new[] { f, o.StageChannels(s), 1, 1 },
                $"fpn_neck.lateral_convs.{s}.conv.bias");
            TorchParameters.Conv2d(FpnOutput[s], source, $"fpn_neck.fpn_convs.{s}.conv.weight", new[] { f, f, 3, 3 }, $"fpn_neck.fpn_convs.{s}.conv.bias");
        }
        for (int i = 0; i < 3; i++)
            TorchParameters.Linear(_engine, LabelMlp[i], p, i == 2 ? o.EmbedDim : p, source, $"mask_decoder.label_mlp.layers.{i}.weight",
                $"mask_decoder.label_mlp.layers.{i}.bias");
        TorchParameters.Conv2d(RoiConv, source, "mask_decoder.roi_conv.0.conv.weight", new[] { o.EmbedDim, f, 1, 1 }, null);
    }

    /// <summary>The <c>OVSAM</c> state-dict name of a name <c>SamNetwork.LoadTorchWeights</c>
    /// reads (SAM's <c>image_encoder.</c>, <c>prompt_encoder.</c> and <c>mask_decoder.</c> names, the encoder's open_clip
    /// <c>ModifiedResNet</c> names).</summary>
    internal static string OfficialName(string name)
    {
        const string clip = "image_encoder.backbone.", encoder = "image_encoder.", prompt = "prompt_encoder.", decoder = "mask_decoder.";
        if (name.StartsWith(clip, StringComparison.Ordinal))
        {
            string rest = name.Substring(clip.Length);
            // OpenCLIPBackbone.stem = Sequential(conv1, bn1, act1, conv2, bn2, act2, conv3, bn3, act3); attnpool is its head.
            for (int i = 1; i <= 3; i++)
            {
                if (rest.StartsWith($"conv{i}.", StringComparison.Ordinal)) return $"backbone.stem.{3 * (i - 1)}.{rest.Substring(6)}";
                if (rest.StartsWith($"bn{i}.", StringComparison.Ordinal)) return $"backbone.stem.{3 * (i - 1) + 1}.{rest.Substring(4)}";
            }
            if (rest.StartsWith("attnpool.", StringComparison.Ordinal)) return "backbone.head." + rest.Substring("attnpool.".Length);
            return "backbone." + rest;
        }
        if (name.StartsWith(encoder, StringComparison.Ordinal)) return name.Substring(encoder.Length);
        if (name.StartsWith(prompt, StringComparison.Ordinal)) return "pe." + name.Substring(prompt.Length);
        if (name == "mask_decoder.label_token.weight") return name;
        if (name.StartsWith(decoder, StringComparison.Ordinal)) return "mask_decoder.mask_decoder." + name.Substring(decoder.Length);
        return name;
    }

    /// <summary>The FPN on the CLIP stages (strides 4 to 32).</summary>
    private List<Tensor<T>> Fpn(IReadOnlyList<Tensor<T>> features)
    {
        var laterals = new Tensor<T>[4];
        for (int s = 0; s < 4; s++) laterals[s] = FpnLateral[s].Forward(features[s]);
        for (int s = 3; s > 0; s--)
        {
            var up = _engine.Interpolate(laterals[s], new[] { laterals[s - 1].Shape[2], laterals[s - 1].Shape[3] }, InterpolateMode.Nearest, false);
            laterals[s - 1] = _engine.TensorAdd(laterals[s - 1], up);
        }
        var outputs = new List<Tensor<T>>(4);
        for (int s = 0; s < 4; s++) outputs.Add(FpnOutput[s].Forward(laterals[s]));
        return outputs;
    }

    private Tensor<T> Rows(LayerBase<T> layer, Tensor<T> x) => layer.Forward(x);

    /// <summary>
    /// One whole-image box prompt per image of a raw batch <c>[B, C, h, w]</c> (h, w at most the encoder size): the mask
    /// logits at the image's size <c>[B, 1, h, w]</c>, the CLIP2SAM query embeddings <c>[B, E]</c>, the CLIP embeddings of
    /// the box <c>[B, E]</c> and whether the mask covers a CLIP cell <c>[B, 1]</c> (1 or 0).
    /// </summary>
    internal (Tensor<T> Masks, Tensor<T> Query, Tensor<T> Clip, Tensor<T> Valid) Forward(Tensor<T> images)
    {
        int b = images.Shape[0], h = images.Shape[2], w = images.Shape[3];
        var c = Configuration;
        var embeddings = Sam.EncodeImage(Sam.Preprocess(images));
        var features = Encoder.LastFeatures;
        var fpn = Fpn(features);
        var positional = Sam.DensePositional();
        int p = c.PromptDim, g = c.Grid, low = 4 * g, r = c.OvSam.RoiSize;
        var masks = new Tensor<T>[b];
        var queries = new Tensor<T>[b];
        var clips = new Tensor<T>[b];
        var valid = new Tensor<T>[b];
        double finest = c.OvSam.FinestScale;
        var promptBox = new Tensor<double>(new double[] { 0, 0, w, h }, new[] { 1, 4 }).Cast<T>();
        for (int i = 0; i < b; i++)
        {
            var embedding = _engine.TensorSlice(embeddings, new[] { i, 0, 0, 0 }, new[] { 1, p, g, g });
            var (sparse, dense) = Sam.EncodePrompts(null, null, promptBox, null);
            var (logits, _, tokens) = Sam.DecodeMasksAndTokens(embedding, positional, sparse, dense, multimask: false);   // [1, 1, 4g, 4g]
            var labelToken = _engine.Reshape(_engine.TensorSlice(tokens, new[] { 0, 0, 0 }, new[] { 1, 1, p }), new[] { 1, p });
            var label = LabelMlp[2].Forward(_engine.ReLU(LabelMlp[1].Forward(_engine.ReLU(LabelMlp[0].Forward(labelToken)))));

            // The mask's box, the FPN level it is read from and whether it covers a CLIP cell come from this step's mask,
            // so a compiled plan computes them again on every replay.
            var top = features[3];
            var atClip = _engine.Interpolate(_engine.StopGradient(logits), new[] { top.Shape[2], top.Shape[3] }, InterpolateMode.Bilinear, false);
            var region = Training.CompiledStepHostValue<T>.Compute("OvSamMaskRegion", new[] { _engine.StopGradient(logits), atClip },
                new[] { 1, RegionLength }, (inputs, output) => MaskRegion(inputs[0], inputs[1], low, finest, output));
            var rois = _engine.TensorSlice(region, new[] { 0, 0 }, new[] { 1, 5 });
            valid[i] = _engine.TensorSlice(region, new[] { 0, RegionLength - 1 }, new[] { 1, 1 });
            // The RoI of every level, of which only the box's own level counts; the others get a zero gradient, as in
            // mmdet's single-level RoI extractor.
            Tensor<T>? roi = null;
            for (int l = 0; l < fpn.Count; l++)
            {
                var pooled = _engine.RoIAlign(_engine.TensorSlice(fpn[l], new[] { i, 0, 0, 0 }, new[] { 1, fpn[l].Shape[1], fpn[l].Shape[2], fpn[l].Shape[3] }),
                    rois, r, r, (float)(1.0 / (4 << l)), 0, true);
                var isLevel = _engine.Reshape(_engine.TensorSlice(region, new[] { 0, 5 + l }, new[] { 1, 1 }), new[] { 1, 1, 1, 1 });
                pooled = _engine.TensorMultiply(pooled, _engine.TensorBroadcastTo(isLevel, pooled.Shape.ToArray()));
                roi = roi is null ? pooled : _engine.TensorAdd(roi, pooled);
            }
            if (roi is null) throw new InvalidOperationException("CLIP2SAM's feature pyramid has no level.");
            var query = _engine.ReduceMean(_engine.ReLU(RoiConv.Forward(roi)), new[] { 2, 3 }, false);               // [1, E]
            queries[i] = _engine.TensorAdd(query, _engine.TensorMultiplyScalar(label, NumOps.Zero));

            var clipRoi = _engine.RoIAlign(_engine.TensorSlice(top, new[] { i, 0, 0, 0 }, new[] { 1, top.Shape[1], top.Shape[2], top.Shape[3] }),
                Rois(new double[] { 0, 0, w, h }), r, r, (float)(1.0 / 32), 0, true);
            clips[i] = Encoder.AttentionPool(clipRoi);
            masks[i] = Sam.Postprocess(logits, h, w, h, w);
        }
        return (_engine.TensorConcatenate(masks, 0), _engine.TensorConcatenate(queries, 0), _engine.TensorConcatenate(clips, 0), _engine.TensorConcatenate(valid, 0));
    }

    // A mask's RoI row (image index, x0, y0, x1, y1), its FPN level one-hot (4) and whether it covers a CLIP cell.
    private const int RegionLength = 10;

    /// <summary>gen_box: the box of sigmoid(logits) &gt; 0.5 on the stride-4 logits, scaled to the encoder frame, with the
    /// FPN level of its size.</summary>
    private static void MaskRegion(Tensor<T> logits, Tensor<T> atClip, int low, double finestScale, Tensor<T> output)
    {
        var values = logits.Contiguous().Cast<double>().ToArray();
        int x0 = int.MaxValue, y0 = int.MaxValue, x1 = -1, y1 = -1;
        for (int y = 0; y < low; y++)
            for (int x = 0; x < low; x++)
                if (values[y * low + x] > 0)
                {
                    x0 = Math.Min(x0, x); y0 = Math.Min(y0, y); x1 = Math.Max(x1, x + 1); y1 = Math.Max(y1, y + 1);
                }
        var box = x1 < 0 ? new double[4] : new double[] { 4.0 * x0, 4.0 * y0, 4.0 * x1, 4.0 * y1 };
        double scale = Math.Sqrt((box[2] - box[0]) * (box[3] - box[1]));
        int level = Math.Max(0, Math.Min(3, (int)Math.Floor(Math.Log(scale / finestScale + 1e-6, 2))));
        var region = new double[RegionLength];
        box.CopyTo(region, 1);
        region[5 + level] = 1.0;
        region[RegionLength - 1] = atClip.Contiguous().Cast<double>().ToArray().Any(v => v > 0) ? 1.0 : 0.0;
        new Tensor<double>(region, new[] { RegionLength }).Cast<T>().AsSpan().CopyTo(output.AsWritableSpan());
    }

    private static Tensor<T> Rois(double[] box) => new Tensor<double>(new[] { 0.0, box[0], box[1], box[2], box[3] }, new[] { 1, 5 }).Cast<T>();
}
