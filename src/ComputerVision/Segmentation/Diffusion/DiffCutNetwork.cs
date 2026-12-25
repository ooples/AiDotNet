using AiDotNet.ActivationFunctions;
using AiDotNet.ComputerVision.Segmentation.Common;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Helpers;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.ComputerVision.Segmentation.Diffusion;

/// <summary>
/// The sizes of DiffCut's network (PaulCouairon/DiffCut with <c>segmind/SSD-1B</c>): the SDXL VAE encoder and the
/// SSD-1B U-Net's encoder up to the tapped self-attention, then the recursive normalized cut.
/// </summary>
internal sealed record DiffCutConfiguration
{
    /// <summary>The side images are resized to (1024).</summary>
    public int ImageSize { get; init; } = 1024;

    /// <summary>The VAE's base width (128) and per-level multipliers ([1, 2, 4, 4]).</summary>
    public int VaeBase { get; init; } = 128;

    public int[] VaeMultipliers { get; init; } = { 1, 2, 4, 4 };

    /// <summary>The latent channels (4).</summary>
    public int LatentChannels { get; init; } = 4;

    /// <summary>The SDXL VAE's <c>scaling_factor</c> (0.13025).</summary>
    public double VaeScaling { get; init; } = 0.13025;

    /// <summary>The U-Net's <c>block_out_channels</c> ([320, 640, 1280]).</summary>
    public int[] BlockChannels { get; init; } = { 320, 640, 1280 };

    /// <summary>The transformer blocks in each down block's attentions ([0, 2, 4]; 0: a <c>DownBlock2D</c>).</summary>
    public int[] TransformerDepths { get; init; } = { 0, 2, 4 };

    /// <summary>The attention head width (64: 10 heads at 640, 20 at 1280).</summary>
    public int HeadDim { get; init; } = 64;

    /// <summary>The residual blocks per down block (<c>layers_per_block</c>, 2).</summary>
    public int LayersPerBlock { get; init; } = 2;

    /// <summary>The cross-attention width (2048) and the text tokens of the empty prompt (77).</summary>
    public int ContextDim { get; init; } = 2048;

    public int ContextTokens { get; init; } = 77;

    /// <summary>The pooled text width (1280) and the per-condition Fourier width (<c>addition_time_embed_dim</c>, 256).</summary>
    public int PooledDim { get; init; } = 1280;

    public int AddTimeDim { get; init; } = 256;

    /// <summary>The diffusion step the latent is noised to (50 of 1000, scaled-linear betas 0.00085 to 0.012).</summary>
    public int Timestep { get; init; } = 50;

    /// <summary>The affinity exponent (10), the recursion threshold on the NCut value (0.5) and the bipartition thresholds (100).</summary>
    public double Alpha { get; init; } = 10;

    public double Tau { get; init; } = 0.5;

    public int Thresholds { get; init; } = 100;

    /// <summary>The side of the label map the clusters are assigned at (128).</summary>
    public int MaskSize { get; init; } = 128;

    /// <summary>The seed of the fixed noise (42).</summary>
    public int NoiseSeed { get; init; } = 42;

    public int TimeDim => 4 * BlockChannels[0];

    public int LatentSize => ImageSize / VaeStride;

    public int VaeStride => 1 << (VaeMultipliers.Length - 1);

    /// <summary>The tapped feature grid's side and width.</summary>
    public int Grid => LatentSize >> (BlockChannels.Length - 1);

    public int FeatureDim => BlockChannels[^1];

    public int AddEmbeddingInput => PooledDim + 6 * AddTimeDim;
}

/// <summary>
/// DiffCut (Couairon et al., NeurIPS 2024): features from the last self-attention of an SDXL-class U-Net's encoder,
/// cut recursively into segments.
/// </summary>
/// <remarks>
/// <para>
/// The image (in [0, 1]) is resized to <see cref="DiffCutConfiguration.ImageSize"/>, mapped to [-1, 1] and encoded by
/// the VAE (posterior mean times the scaling factor); the latent is noised to step 50 with fixed noise and run through
/// the U-Net's <c>conv_in</c>, time and SDXL add embeddings (the empty prompt's pooled embedding and the size
/// conditions) and down blocks. The output of <c>down_blocks[-1].attentions[-1].transformer_blocks[-1].attn1</c> is the
/// feature map (32x32x1280 at 1024). The empty prompt's text embeddings are constants of the released text encoders,
/// held as state (<see cref="NullPrompt"/>), not parameters; the U-Net's middle and up blocks never affect the tapped
/// features and are not built.
/// </para>
/// <para>
/// The recursive normalized cut (Shi and Malik) runs on the L2-normalized features: the affinity <c>FᵀF</c>, min-max
/// normalized and raised to the power alpha; the Fiedler vector of the symmetric normalized Laplacian is thresholded at
/// the cut with the lowest NCut value among 100, and each half is cut again while that value is below tau, with the
/// explored region masked out of the affinity. Each segment's embedding is its mean feature; the features, bilinearly
/// upsampled to <see cref="DiffCutConfiguration.MaskSize"/>, are scored against them.
/// </para>
/// </remarks>
internal sealed class DiffCutNetwork<T> : ILayerAliasOwner<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly List<(DenseLayer<T> Layer, int Inputs, int Outputs)> _linears = new();
    private double _signalScale;
    private double _noiseScale;
    private Tensor<T>? _noise;

    internal sealed record DownBlock(List<DiffusionResBlock<T>> Resnets, List<UNetTransformer2DLayer<T>> Attentions, ConvolutionalLayer<T>? Downsample);

    public DiffCutNetwork(IEngine engine, List<LayerBase<T>> layers, DiffCutConfiguration configuration)
    {
        Validate(configuration);
        _constructionEngine = engine;
        Configuration = configuration;
        var c = configuration;
        TLayer Add<TLayer>(TLayer layer) where TLayer : LayerBase<T>
        {
            layers.Add(layer);
            return layer;
        }
        DenseLayer<T> Linear(int inputs, int outputs, IActivationFunction<T> activation)
        {
            var layer = Add(new DenseLayer<T>(outputs, activation));
            _linears.Add((layer, inputs, outputs));
            return layer;
        }
        var identity = (IActivationFunction<T>)new IdentityActivation<T>();
        Vae = Add(new VAEEncoder<T>(3, c.LatentChannels, c.VaeBase, c.VaeMultipliers, 2, 32, c.ImageSize));
        ConvIn = Add(ConvolutionalLayer<T>.WithInputDepth(c.LatentChannels, c.BlockChannels[0], 3, 1, 1, identity));
        TimeMlp1 = Linear(c.BlockChannels[0], c.TimeDim, new SiLUActivation<T>());
        TimeMlp2 = Linear(c.TimeDim, c.TimeDim, identity);
        AddMlp1 = Linear(c.AddEmbeddingInput, c.TimeDim, new SiLUActivation<T>());
        AddMlp2 = Linear(c.TimeDim, c.TimeDim, identity);
        int previous = c.BlockChannels[0], size = c.LatentSize;
        for (int level = 0; level < c.BlockChannels.Length; level++)
        {
            int channels = c.BlockChannels[level];
            var resnets = new List<DiffusionResBlock<T>>();
            var attentions = new List<UNetTransformer2DLayer<T>>();
            for (int i = 0; i < c.LayersPerBlock; i++)
            {
                resnets.Add(Add(new DiffusionResBlock<T>(previous, channels, size, c.TimeDim)));
                previous = channels;
                if (c.TransformerDepths[level] > 0)
                    attentions.Add(Add(new UNetTransformer2DLayer<T>(channels, c.ContextDim, channels / c.HeadDim, c.TransformerDepths[level])));
            }
            ConvolutionalLayer<T>? downsample = null;
            if (level < c.BlockChannels.Length - 1)
            {
                downsample = Add(ConvolutionalLayer<T>.WithInputDepth(channels, channels, 3, 2, 1, identity));
                size /= 2;
            }
            Blocks.Add(new DownBlock(resnets, attentions, downsample));
        }
        NullPrompt = new Tensor<T>(new[] { 1, c.ContextTokens * c.ContextDim + c.PooledDim });

        (_signalScale, _noiseScale) = ScheduleScales(c.Timestep);
    }

    public DiffCutConfiguration Configuration { get; private set; }

    /// <summary>
    /// Applies a restored configuration to this network: the timestep (and its schedule scales), the cut settings, the
    /// mask size and the noise seed take the new values, while the layers and their weights stay as they are.
    /// </summary>
    /// <exception cref="InvalidOperationException">The configuration describes a different network shape.</exception>
    public void Reconfigure(DiffCutConfiguration configuration)
    {
        Validate(configuration);
        var c = Configuration;
        if (configuration.ImageSize != c.ImageSize || configuration.VaeBase != c.VaeBase || configuration.LatentChannels != c.LatentChannels
            || !configuration.VaeMultipliers.SequenceEqual(c.VaeMultipliers) || !configuration.BlockChannels.SequenceEqual(c.BlockChannels)
            || !configuration.TransformerDepths.SequenceEqual(c.TransformerDepths) || configuration.HeadDim != c.HeadDim
            || configuration.LayersPerBlock != c.LayersPerBlock || configuration.ContextDim != c.ContextDim
            || configuration.ContextTokens != c.ContextTokens || configuration.PooledDim != c.PooledDim || configuration.AddTimeDim != c.AddTimeDim)
            throw new InvalidOperationException("The restored DiffCut configuration describes a different network shape than this instance's layers.");
        if (configuration.NoiseSeed != c.NoiseSeed) _noise = null;
        Configuration = configuration;
        (_signalScale, _noiseScale) = ScheduleScales(configuration.Timestep);
    }

    /// <summary>
    /// sqrt(alpha_bar_t) and sqrt(1 - alpha_bar_t) of DDPMScheduler/DDIMScheduler's scaled-linear betas
    /// (0.00085 to 0.012 over 1000 steps): alpha_bar_t = prod_{i &lt;= t} (1 - beta_i).
    /// </summary>
    private static (double Signal, double Noise) ScheduleScales(int timestep)
    {
        double alphaBar = 1;
        for (int i = 0; i <= timestep; i++)
        {
            double root = Math.Sqrt(0.00085) + (Math.Sqrt(0.012) - Math.Sqrt(0.00085)) * i / 999.0;
            alphaBar *= 1 - root * root;
        }
        return (Math.Sqrt(alphaBar), Math.Sqrt(1 - alphaBar));
    }

    public VAEEncoder<T> Vae { get; }

    public ConvolutionalLayer<T> ConvIn { get; }

    public DenseLayer<T> TimeMlp1 { get; }

    public DenseLayer<T> TimeMlp2 { get; }

    public DenseLayer<T> AddMlp1 { get; }

    public DenseLayer<T> AddMlp2 { get; }

    public List<DownBlock> Blocks { get; } = new();

    /// <summary>
    /// The empty prompt's text embeddings through SDXL's two text encoders, flattened: the context
    /// <c>[ContextTokens, ContextDim]</c>, then the pooled embedding <c>[PooledDim]</c>. Constants of the released text
    /// encoders, held as model state.
    /// </summary>
    public Tensor<T> NullPrompt { get; private set; }

    /// <summary>Replaces <see cref="NullPrompt"/>.</summary>
    internal void SetNullPrompt(Vector<double> values)
    {
        if (values.Length != NullPrompt.Length)
            throw new ArgumentException($"The empty prompt's embeddings hold {NullPrompt.Length} values, not {values.Length}.", nameof(values));
        NullPrompt = new Tensor<double>(values.ToArray(), NullPrompt.Shape.ToArray()).Cast<T>();
    }

    public void RebindLayerAliases(IReadOnlyList<AiDotNet.Interfaces.ILayer<T>> previous, IReadOnlyList<AiDotNet.Interfaces.ILayer<T>> replacement)
        => LayerAliasGraph.RebindFixedGraph(this, previous, replacement, "DiffCutNetwork");

    /// <summary>PyTorch's default initialization of the embedding projections; the rest initialize themselves.</summary>
    public void Initialize(Random random)
    {
        foreach (var (layer, inputs, outputs) in _linears) TwoWayTransformer<T>.InitializeLinear(_engine, layer, inputs, outputs, random);
    }

    /// <summary>The tapped features <c>[B, FeatureDim, Grid, Grid]</c> of images <c>[B, 3, H, W]</c> in [0, 1].</summary>
    public Tensor<T> Features(Tensor<T> images)
    {
        var c = Configuration;
        int b = images.Shape[0];
        var x = images.Shape[2] == c.ImageSize && images.Shape[3] == c.ImageSize
            ? images
            : _engine.Interpolate(images, new[] { c.ImageSize, c.ImageSize }, InterpolateMode.Bilinear, false);
        x = _engine.TensorAddScalar(_engine.TensorMultiplyScalar(x, NumOps.FromDouble(2)), NumOps.FromDouble(-1));
        var latent = _engine.TensorMultiplyScalar(Vae.EncodeWithDistribution(x).Mean, NumOps.FromDouble(c.VaeScaling));
        _noise ??= Noise();
        var noise = b == 1 ? _noise : _engine.TensorBroadcastTo(_noise, latent.Shape.ToArray());
        latent = _engine.TensorAdd(_engine.TensorMultiplyScalar(latent, NumOps.FromDouble(_signalScale)),
            _engine.TensorMultiplyScalar(noise, NumOps.FromDouble(_noiseScale)));

        var flat = NullPrompt;
        int contextLength = c.ContextTokens * c.ContextDim;
        var context = _engine.Reshape(_engine.TensorSlice(flat, new[] { 0, 0 }, new[] { 1, contextLength }), new[] { 1, c.ContextTokens, c.ContextDim });
        var pooled = _engine.TensorSlice(flat, new[] { 0, contextLength }, new[] { 1, c.PooledDim });
        // diffusers' time_proj (flip_sin_to_cos, shift 0) and add_time_ids (original size, crop (0, 0), target size).
        var time = TimeMlp2.Forward(TimeMlp1.Forward(SdxlAddConditions<T>.FourierEmbed(
            new Tensor<double>(new double[] { c.Timestep }, new[] { 1 }).Cast<T>(), c.BlockChannels[0])));
        var conditions = new Tensor<double>(new double[] { c.ImageSize, c.ImageSize, 0, 0, c.ImageSize, c.ImageSize }, new[] { 6 }).Cast<T>();
        var added = AddMlp2.Forward(AddMlp1.Forward(SdxlAddConditions<T>.Concatenate(pooled, conditions, c.AddTimeDim)));
        var embedding = _engine.TensorAdd(time, added);
        if (b > 1)
        {
            embedding = _engine.TensorBroadcastTo(embedding, new[] { b, c.TimeDim });
            context = _engine.TensorBroadcastTo(context, new[] { b, c.ContextTokens, c.ContextDim });
        }

        var h = ConvIn.Forward(latent);
        for (int level = 0; level < Blocks.Count; level++)
        {
            var block = Blocks[level];
            for (int i = 0; i < block.Resnets.Count; i++)
            {
                h = block.Resnets[i].Forward(h, embedding);
                if (block.Attentions.Count == 0) continue;
                if (level == Blocks.Count - 1 && i == block.Resnets.Count - 1)
                {
                    var tokens = block.Attentions[i].LastSelfAttention(h, context);   // [B, g*g, C]
                    int g = h.Shape[2], w = h.Shape[3];
                    return _engine.Reshape(_engine.TensorPermute(tokens, new[] { 0, 2, 1 }), new[] { b, tokens.Shape[2], g, w });
                }
                h = block.Attentions[i].Forward(h, context);
            }
            if (block.Downsample is not null) h = block.Downsample.Forward(h);
        }
        throw new InvalidOperationException("DiffCut taps the last down block's attention; the configuration has none.");
    }

    /// <summary>The fixed noise <c>[1, LatentChannels, LatentSize, LatentSize]</c> (one draw, shared by every image).</summary>
    private Tensor<T> Noise()
    {
        var c = Configuration;
        var noise = new Tensor<T>(new[] { 1, c.LatentChannels, c.LatentSize, c.LatentSize });
        SeededNoiseTensors.WriteStandardNormalPairs(noise.AsWritableSpan(), AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(c.NoiseSeed));
        return noise;
    }

    /// <summary>
    /// The segments of one image's features <c>[C, g, g]</c>: each pixel of the <see cref="DiffCutConfiguration.MaskSize"/>
    /// grid scored against each segment's embedding, <c>[segments, MaskSize, MaskSize]</c>, largest segment first.
    /// </summary>
    public (double[][,] Scores, int Segments) Segment(double[,] features, int grid)
    {
        var c = Configuration;
        int channels = features.GetLength(0), n = grid * grid;
        // F.normalize over the channels.
        var f = new double[channels, n];
        for (int j = 0; j < n; j++)
        {
            double norm = 0;
            for (int k = 0; k < channels; k++) norm += features[k, j] * features[k, j];
            norm = Math.Max(Math.Sqrt(norm), 1e-12);
            for (int k = 0; k < channels; k++) f[k, j] = features[k, j] / norm;
        }
        var labels = RecursiveNormalizedCut(f, n);
        int segments = labels.Max() + 1;
        var embeddings = new double[segments, channels];
        var area = new int[segments];
        for (int j = 0; j < n; j++)
        {
            area[labels[j]]++;
            for (int k = 0; k < channels; k++) embeddings[labels[j], k] += f[k, j];
        }
        for (int s = 0; s < segments; s++)
            for (int k = 0; k < channels; k++) embeddings[s, k] /= area[s] + 1e-8;
        var order = Enumerable.Range(0, segments).OrderByDescending(s => area[s]).ThenBy(s => s).ToArray();

        // torch.nn.Upsample(size, mode='bilinear') (align_corners False) of the normalized features, scored per segment.
        int m = c.MaskSize;
        var scores = new double[segments][,];
        for (int s = 0; s < segments; s++) scores[s] = new double[m, m];
        var pixel = new double[channels];
        double scale = (double)grid / m;
        for (int y = 0; y < m; y++)
        {
            double sy = Math.Max((y + 0.5) * scale - 0.5, 0);
            int y0 = Math.Min((int)sy, grid - 1), y1 = Math.Min(y0 + 1, grid - 1);
            double wy = sy - y0;
            for (int x = 0; x < m; x++)
            {
                double sx = Math.Max((x + 0.5) * scale - 0.5, 0);
                int x0 = Math.Min((int)sx, grid - 1), x1 = Math.Min(x0 + 1, grid - 1);
                double wx = sx - x0;
                for (int k = 0; k < channels; k++)
                    pixel[k] = (1 - wy) * ((1 - wx) * f[k, y0 * grid + x0] + wx * f[k, y0 * grid + x1])
                        + wy * ((1 - wx) * f[k, y1 * grid + x0] + wx * f[k, y1 * grid + x1]);
                for (int s = 0; s < segments; s++)
                {
                    double dot = 0;
                    for (int k = 0; k < channels; k++) dot += pixel[k] * embeddings[order[s], k];
                    scores[s][y, x] = dot;
                }
            }
        }
        return (scores, segments);
    }

    /// <summary>DiffCut's recursive normalized cut over the normalized features <c>[C, n]</c>: a segment label per patch.</summary>
    private int[] RecursiveNormalizedCut(double[,] f, int n)
    {
        var c = Configuration;
        int channels = f.GetLength(0);
        var affinity = new double[n, n];
        double min = double.MaxValue, max = double.MinValue;
        for (int i = 0; i < n; i++)
            for (int j = i; j < n; j++)
            {
                double dot = 0;
                for (int k = 0; k < channels; k++) dot += f[k, i] * f[k, j];
                affinity[i, j] = affinity[j, i] = dot;
                min = Math.Min(min, dot);
                max = Math.Max(max, dot);
            }
        double range = max - min;
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                affinity[i, j] = range > 0 ? Math.Pow((affinity[i, j] - min) / range, c.Alpha) : 1.0;

        var accumulated = new List<bool[]>();
        Cut(affinity, new bool[n], new bool[n], level: 0, accumulated);
        // assemble_clusters: mask += max_value * cluster; max_value = mask.max() + 1; then the unique values relabelled.
        var value = new double[n];
        double next = 1;
        foreach (var cluster in accumulated)
        {
            for (int j = 0; j < n; j++) if (cluster[j]) value[j] += next;
            next = value.Max() + 1;
        }
        var unique = value.Distinct().OrderBy(v => v).ToList();
        return value.Select(v => unique.IndexOf(v)).ToArray();
    }

    [AiDotNet.Attributes.ScalarKernel("The normalized cut's eigenproblem and threshold scan are scalar double algorithms on a small graph.")]
    private void Cut(double[,] parentAffinity, bool[] parentPainting, bool[] mask, int level, List<bool[]> accumulated)
    {
        var c = Configuration;
        int n = parentAffinity.GetLength(0);
        // get_masked_affinity_matrix: the painting gains the mask; painted pairs leave the affinity.
        var painting = new bool[n];
        for (int j = 0; j < n; j++) painting[j] = parentPainting[j] || mask[j];
        var affinity = new double[n, n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                affinity[i, j] = painting[i] && painting[j] ? 0 : parentAffinity[i, j];
        // get_affinity_matrix: below the first level, the rows holding a zero leave the problem.
        var keep = new List<int>();
        for (int i = 0; i < n; i++)
        {
            bool hasZero = false;
            if (level > 0)
                for (int j = 0; j < n && !hasZero; j++) hasZero = affinity[i, j] == 0;
            if (!hasZero) keep.Add(i);
        }
        int size = keep.Count;
        if (size <= 1) return;
        var degree = new double[size];
        for (int a = 0; a < size; a++)
            for (int bIndex = 0; bIndex < size; bIndex++) degree[a] += affinity[keep[a], keep[bIndex]];
        if (degree.Any(d => !(d > 0))) return;   // torch's eigh fails on a singular degree: no further cut
        var laplacian = new Matrix<double>(size, size);
        for (int a = 0; a < size; a++)
            for (int bIndex = 0; bIndex < size; bIndex++)
                laplacian[a, bIndex] = ((a == bIndex ? degree[a] : 0) - affinity[keep[a], keep[bIndex]]) / Math.Sqrt(degree[a] * degree[bIndex]);
        var eigen = new AiDotNet.DecompositionMethods.MatrixDecomposition.EigenDecomposition<double>(laplacian, Enums.AlgorithmTypes.EigenAlgorithmType.Jacobi);
        var ascending = Enumerable.Range(0, size).OrderBy(i => eigen.EigenValues[i]).ToArray();
        int second = ascending[Math.Min(1, size - 1)];
        var y = new double[size];
        int largest = 0;
        for (int a = 0; a < size; a++)
        {
            y[a] = eigen.EigenVectors[a, second] / Math.Sqrt(degree[a]);
            if (Math.Abs(y[a]) > Math.Abs(y[largest])) largest = a;
        }
        double sign = Math.Sign(y[largest]);
        for (int a = 0; a < size; a++) y[a] *= sign;

        // get_bipartition: the threshold among linspace(0.99 min, 0.99 max) with the lowest NCut value.
        double low = y.Min() * 0.99, high = y.Max() * 0.99, totalDegree = degree.Sum();
        double best = double.MaxValue;
        bool[]? bestPartition = null;
        for (int t = 0; t < c.Thresholds; t++)
        {
            double threshold = c.Thresholds == 1 ? low : low + (high - low) * t / (c.Thresholds - 1);
            var x = y.Select(v => v > threshold).ToArray();
            double k = 0;
            for (int a = 0; a < size; a++) if (x[a]) k += degree[a];
            k /= totalDegree;
            double ratio = k / (1 - k);
            var z = x.Select(v => v ? 2.0 : -2.0 * ratio).ToArray();   // (1 + x) - b (1 - x) with x in {-1, 1}
            double numerator = 0, denominator = 0;
            for (int a = 0; a < size; a++)
            {
                denominator += z[a] * z[a] * degree[a];
                double row = degree[a] * z[a];
                for (int bIndex = 0; bIndex < size; bIndex++) row -= affinity[keep[a], keep[bIndex]] * z[bIndex];
                numerator += z[a] * row;
            }
            double value = numerator / denominator;
            if (double.IsNaN(value)) continue;
            if (value < best)
            {
                best = value;
                bestPartition = x;
            }
        }
        if (bestPartition is null || !(best < c.Tau)) return;
        var bipartition = new bool[n];
        for (int a = 0; a < size; a++) bipartition[keep[a]] = bestPartition[a];
        accumulated.Add(bipartition);
        Cut(affinity, painting, bipartition.Select(v => !v).ToArray(), level + 1, accumulated);
        Cut(affinity, painting, bipartition, level + 1, accumulated);
    }

    /// <summary>Validates a configuration.</summary>
    internal static void Validate(DiffCutConfiguration c)
    {
        if (c.BlockChannels.Length != c.TransformerDepths.Length || c.BlockChannels.Length == 0)
            throw new ArgumentException("Give one transformer depth per U-Net level.");
        if (c.TransformerDepths[^1] <= 0) throw new ArgumentException("DiffCut taps the last level's attention, which needs transformer blocks.");
        if (c.BlockChannels.Any(ch => ch <= 0 || ch % 32 != 0)) throw new ArgumentException("U-Net widths must be positive multiples of 32 (GroupNorm).");
        for (int l = 0; l < c.BlockChannels.Length; l++)
            if (c.TransformerDepths[l] > 0 && c.BlockChannels[l] % c.HeadDim != 0)
                throw new ArgumentException("Attention widths must be multiples of the head width.");
        if (c.VaeBase <= 0 || c.VaeBase % 32 != 0) throw new ArgumentException("The VAE width must be a positive multiple of 32.");
        if (c.ImageSize % (c.VaeStride << (c.BlockChannels.Length - 1)) != 0)
            throw new ArgumentException("The image side must divide by the VAE and U-Net strides.");
        if (c.AddTimeDim <= 0 || c.AddTimeDim % 2 != 0) throw new ArgumentException("The Fourier width must be positive and even.");
        if (c.Timestep < 0 || c.Timestep > 999) throw new ArgumentException("The timestep must lie in [0, 999].");
        if (c.Tau <= 0 || c.Alpha <= 0 || c.Thresholds <= 0 || c.MaskSize <= 0 || c.ContextTokens <= 0 || c.PooledDim <= 0 || c.ContextDim <= 0)
            throw new ArgumentException("The cut and conditioning settings must be positive.");
        if (double.IsNaN(c.Alpha) || double.IsInfinity(c.Alpha) || double.IsNaN(c.Tau) || double.IsInfinity(c.Tau))
            throw new ArgumentException("The cut's Alpha and Tau must be finite.");
    }

    /// <summary>The VAE encoder's parameters, <c>quant_conv</c> included (SDXL VAE: 34,163,664).</summary>
    public static long VaeParameterCount(DiffCutConfiguration c)
    {
        long Res(long i, long o) => 2 * i + i * o * 9 + o + 2 * o + o * o * 9 + o + (i != o ? i * o + o : 0);
        long total = 3L * c.VaeBase * 9 + c.VaeBase, previous = c.VaeBase;
        for (int l = 0; l < c.VaeMultipliers.Length; l++)
        {
            long channels = (long)c.VaeBase * c.VaeMultipliers[l];
            for (int r = 0; r < 2; r++)
            {
                total += Res(previous, channels);
                previous = channels;
            }
            if (l < c.VaeMultipliers.Length - 1) total += channels * channels * 9 + channels;
        }
        long top = previous, latent2 = 2L * c.LatentChannels;
        total += 2 * Res(top, top) + 2 * top + 4 * (top * top + top);   // middle: two resnets and the attention
        total += 2 * top + top * latent2 * 9 + latent2;                  // norm_out, conv_out
        return total + latent2 * latent2 + latent2;                      // quant_conv
    }

    /// <summary>
    /// The U-Net parameters up to the tap: <c>conv_in</c>, the time and add embeddings and the down blocks
    /// (SSD-1B: 413,179,520).
    /// </summary>
    public static long UNetParameterCount(DiffCutConfiguration c)
    {
        long t = c.TimeDim, ctx = c.ContextDim;
        long Res(long i, long o) => 2 * i + i * o * 9 + o + t * o + o + 2 * o + o * o * 9 + o + (i != o ? i * o + o : 0);
        long Block(long ch) => 2 * ch + 3 * ch * ch + ch * ch + ch + 2 * ch + ch * ch + 2 * ctx * ch + ch * ch + ch
            + 2 * ch + ch * 8 * ch + 8 * ch + 4 * ch * ch + ch;
        long Transformer(long ch, int depth) => 2 * ch + ch * ch + ch + depth * Block(ch) + ch * ch + ch;
        long total = (long)c.LatentChannels * c.BlockChannels[0] * 9 + c.BlockChannels[0];
        total += (long)c.BlockChannels[0] * t + t + t * t + t;
        total += (long)c.AddEmbeddingInput * t + t + t * t + t;
        long previous = c.BlockChannels[0];
        for (int l = 0; l < c.BlockChannels.Length; l++)
        {
            long ch = c.BlockChannels[l];
            for (int i = 0; i < c.LayersPerBlock; i++)
            {
                total += Res(previous, ch);
                previous = ch;
                if (c.TransformerDepths[l] > 0) total += Transformer(ch, c.TransformerDepths[l]);
            }
            if (l < c.BlockChannels.Length - 1) total += ch * ch * 9 + ch;
        }
        return total;
    }

    public static long ParameterCount(DiffCutConfiguration c) => VaeParameterCount(c) + UNetParameterCount(c);
}
