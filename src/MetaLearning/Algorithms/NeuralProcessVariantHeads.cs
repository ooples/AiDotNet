using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.MetaLearning.Algorithms;

/// <summary>
/// The representation path of a neural process head: how the context and a target input become the target's
/// representation the decoder reads. Each value is one paper's architecture.
/// </summary>
internal enum NeuralProcessArchitecture
{
    /// <summary>
    /// Encoder MLP with mean pooling or cross-attention, optional relative-position self-attention and latent path
    /// (Garnelo et al. 2018a, 2018b; Kim et al. 2019; Ashman et al. 2024). The decoder also reads the target input.
    /// </summary>
    Attentive,

    /// <summary>
    /// TNP-D (Nguyen &amp; Grover 2022): context tokens <c>[x_i, y_i, 0]</c> and target tokens <c>[x_t, 0, 1]</c>
    /// pass through transformer layers whose mask lets every token attend only to the context tokens.
    /// </summary>
    Transformer,

    /// <summary>
    /// Swin-TNP (Ashman et al. 2024, gridded TNPs): the context tokens attend within local windows of their
    /// ordering along the input, the windows shifted by half a window in alternate layers (Liu et al. 2021), and the
    /// target tokens cross-attend to the encoded context.
    /// </summary>
    SwinTransformer,

    /// <summary>
    /// Relational CNP (Huang et al. 2023): <c>r_t = mean_i g([x_t - x_i, y_i])</c>, which depends on the inputs only
    /// through their displacements, so it is translation equivariant.
    /// </summary>
    Relational,

    /// <summary>
    /// ConvCNP (Gordon et al. 2020): a SetConv with an RBF kernel puts density and normalized signal channels on a
    /// uniform grid, a CNN maps them to a functional representation, and a second SetConv reads it at the targets.
    /// The input location is a learned projection of the embedding onto a line.
    /// </summary>
    Convolutional,

    /// <summary>
    /// ConvNP (Foong et al. 2020): the ConvCNP encoder outputs a Gaussian latent function on the grid; draws of it
    /// pass a second CNN and SetConv. Trained with the maximum-likelihood objective
    /// <c>-log mean_k p(y_T | z_k)</c>, <c>z_k</c> drawn from the context's latent distribution.
    /// </summary>
    ConvolutionalLatent,

    /// <summary>
    /// LBANP (Feng et al. 2023): a fixed number of learned latent vectors cross-attend to the context tokens and
    /// self-attend among themselves; each target query cross-attends to the latents, so inference costs
    /// <c>O(latents)</c> per target.
    /// </summary>
    LatentBottleneck,

    /// <summary>
    /// SteerCNP (Holderrieth et al. 2021) for scalar targets: the steerable kernels of the trivial representation are
    /// radial, <c>K(x) = sum_b phi_b(|x|) W_b</c>, so the representation is invariant to rotations and translations
    /// of the inputs. One radial convolution encodes the context onto itself and a second reads it at the targets.
    /// </summary>
    Steerable,

    /// <summary>
    /// EquivCNP (Kawano et al. 2021) for the translation group: a LieConv layer is a continuous convolution whose
    /// kernel is an MLP of the group displacement, <c>h(u) = mean_v k(u - v) * (f(v) W)</c>; one layer encodes the
    /// context onto itself and a second reads it at the targets.
    /// </summary>
    LieGroup,
}

internal sealed partial class NeuralProcessHead<T>
{
    /// <summary>Transformer layers of the TNP, Swin-TNP and LBANP encoders.</summary>
    internal const int TransformerLayers = 2;

    /// <summary>Context tokens per attention window of the Swin-TNP encoder.</summary>
    internal const int SwinWindow = 4;

    /// <summary>Learned latent vectors of the LBANP bottleneck.</summary>
    internal const int BottleneckLatents = 8;

    /// <summary>Radial basis functions of a steerable kernel's radial profile.</summary>
    internal const int RadialBands = 8;

    /// <summary>Layout blocks of one transformer layer: attention (7), feed-forward MLP (4) and its layer norm (2).</summary>
    private const int LayerBlocks = 13;

    private int _vEmbed = -1;
    private int _vQueryEmbed = -1;
    private int _vLayers = -1;
    private int _vFinal = -1;
    private int _vLatents = -1;
    private int _vNorm = -1;
    private int _vProject = -1;
    private int _vScaleIn = -1;
    private int _vScaleOut = -1;
    private int _vConv = -1;
    private int _vKernel = -1;
    private int _vKernel2 = -1;
    private int _vValue = -1;
    private int _vValue2 = -1;

    /// <summary>The width of one draw of the noise the head needs: the latent width, or a latent function's grid values.</summary>
    internal int NoiseWidth => Spec.Architecture switch
    {
        NeuralProcessArchitecture.ConvolutionalLatent => Spec.GridPoints * Spec.Latent,
        NeuralProcessArchitecture.Attentive => Spec.Latent,
        _ => 0,
    };

    private int VariantHeads => Math.Max(1, Math.Min(Spec.AttentionHeads > 0 ? Spec.AttentionHeads : 4, Spec.Representation));

    private int VariantKeyDim => Math.Max(1, Spec.Representation / VariantHeads);

    private void AddVariantBlocks(HeadLayout layout, int d, int dy, NeuralProcessSpec spec)
    {
        int r = spec.Representation;
        int k = spec.KernelSize;
        switch (spec.Architecture)
        {
            case NeuralProcessArchitecture.Transformer:
                _vEmbed = HeadOps<T>.AddMlp(layout, d + dy + 1, r, r, hiddenLayers: 1);
                _vLayers = AddLayers(layout, TransformerLayers);
                _vNorm = layout.LayerNorm(r);
                break;
            case NeuralProcessArchitecture.SwinTransformer:
                _vEmbed = HeadOps<T>.AddMlp(layout, d + dy + 1, r, r, hiddenLayers: 1);
                _vLayers = AddLayers(layout, TransformerLayers);
                _vFinal = AddLayers(layout, 1);
                _vNorm = layout.LayerNorm(r);
                break;
            case NeuralProcessArchitecture.Relational:
                _vEmbed = HeadOps<T>.AddMlp(layout, d + dy, r, r, hiddenLayers: 2);
                break;
            case NeuralProcessArchitecture.Convolutional:
                AddSetConv(layout, d);
                _vConv = layout.Linear(k * (1 + dy), r);
                layout.Linear(k * r, r);
                layout.Linear(k * r, r);
                break;
            case NeuralProcessArchitecture.ConvolutionalLatent:
                AddSetConv(layout, d);
                _vConv = layout.Linear(k * (1 + dy), r);
                layout.Linear(k * r, 2 * spec.Latent);
                layout.Linear(k * spec.Latent, r);
                layout.Linear(k * r, r);
                break;
            case NeuralProcessArchitecture.LatentBottleneck:
                _vLatents = layout.Add(BottleneckLatents, r);
                _vEmbed = HeadOps<T>.AddMlp(layout, d + dy, r, r, hiddenLayers: 1);
                _vQueryEmbed = HeadOps<T>.AddMlp(layout, d, r, r, hiddenLayers: 1);
                _vLayers = AddLayers(layout, 2 * TransformerLayers);
                _vFinal = AddLayers(layout, 1);
                _vNorm = layout.LayerNorm(r);
                break;
            case NeuralProcessArchitecture.Steerable:
                _vKernel = layout.Linear(RadialBands * (1 + dy), r);
                _vKernel2 = layout.Linear(RadialBands * r, r);
                break;
            case NeuralProcessArchitecture.LieGroup:
                _vValue = layout.Linear(1 + dy, r);
                _vKernel = HeadOps<T>.AddMlp(layout, d, r, r, hiddenLayers: 1);
                _vValue2 = layout.Linear(r, r);
                _vKernel2 = HeadOps<T>.AddMlp(layout, d, r, r, hiddenLayers: 1);
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(spec), $"Unknown neural process architecture {spec.Architecture}.");
        }
    }

    private void AddSetConv(HeadLayout layout, int d)
    {
        _vProject = layout.Add(d, 1);
        _vScaleIn = layout.Add(1, 1, HeadInit.Zeros);
        _vScaleOut = layout.Add(1, 1, HeadInit.Zeros);
    }

    private int AddLayers(HeadLayout layout, int count)
    {
        int first = -1;
        int r = Spec.Representation;
        for (int l = 0; l < count; l++)
        {
            int attention = HeadOps<T>.AddAttentionBlock(layout, r, VariantHeads, VariantKeyDim);
            HeadOps<T>.AddMlp(layout, r, r, r, hiddenLayers: 1);
            layout.LayerNorm(r);
            if (first < 0) first = attention;
        }

        return first;
    }

    /// <summary>
    /// One pre-norm transformer layer (Xiong et al. 2020): <c>h = x + MHA(LN(x), c)</c>, then <c>h + FFN(LN(h))</c>.
    /// The context <c>c</c> is <paramref name="context"/>, normalized by the same layer norm when
    /// <paramref name="normalizeContext"/> (it is part of the same token sequence, as in a masked self-attention), or
    /// <c>LN(x)</c> itself when null (self-attention). Normalizing the keys and values of a cross-attention as well
    /// follows the Perceiver-style latent bottleneck LBANP builds on (Jaegle et al. 2021). The pre-norm placement keeps training stable at the learning
    /// rates the family is trained with; the stream is normalized once more before it is read (see <see cref="FinalNorm"/>).
    /// </summary>
    private Tensor<T> Layer(Tensor<T> x, Tensor<T>? context, Tensor<T>[] e, int first, Tensor<T>? mask = null, bool normalizeContext = false)
    {
        var engine = Engine;
        var normalized = HeadOps<T>.LayerNorm(x, e[first + 5], e[first + 6]);
        var source = context is null
            ? normalized
            : normalizeContext ? HeadOps<T>.LayerNorm(context, e[first + 5], e[first + 6]) : context;
        var attended = HeadOps<T>.MultiHeadAttention(
            normalized, source, source, e[first], e[first + 1], e[first + 2], e[first + 3], e[first + 4], VariantHeads, mask);
        var h = engine.TensorAdd(x, attended);
        var ff = HeadOps<T>.Mlp(HeadOps<T>.LayerNorm(h, e[first + 11], e[first + 12]), e, first + 7, hiddenLayers: 1);
        return engine.TensorAdd(h, ff);
    }

    /// <summary>The final layer norm of a pre-norm transformer stack.</summary>
    private Tensor<T> FinalNorm(Tensor<T> x, Tensor<T>[] e) => HeadOps<T>.LayerNorm(x, e[_vNorm], e[_vNorm + 1]);

    private Tensor<T> VariantLoss(
        Tensor<T>[] e, Tensor<T>[] dp, Tensor<T> contextZ, Tensor<T> contextY, Tensor<T> targetZ, Tensor<T> targetY,
        Tensor<T>? epsilons)
    {
        if (Spec.Architecture != NeuralProcessArchitecture.ConvolutionalLatent)
        {
            var (mean, std) = Decode(dp, targetZ, Represent(e, contextZ, contextY, targetZ, null), null);
            return TargetLoss(mean, std, targetY);
        }

        // Maximum-likelihood objective of the ConvNP (Foong et al. 2020, eq. 7):
        // -(1/m) log (1/K) sum_k exp(log p(y_T | z_k)), with the log-sum-exp shifted by its (constant) maximum.
        var engine = Engine;
        var eps = epsilons ?? throw new ArgumentNullException(nameof(epsilons), "A latent neural process needs noise.");
        int samples = eps.Shape[0];
        if (samples == 0) throw new ArgumentException("At least one latent draw is needed.", nameof(epsilons));
        int m = targetZ.Shape[0];
        var logLikelihoods = new Tensor<T>[samples];
        var negativeCount = Ops.FromDouble(-m);
        for (int k = 0; k < samples; k++)
        {
            var (mean, std) = Decode(dp, targetZ, Represent(e, contextZ, contextY, targetZ, NoiseRow(eps, k)), null);
            logLikelihoods[k] = engine.TensorMultiplyScalar(TargetLoss(mean, std, targetY), negativeCount);
        }

        double shift = Values(Engine.TensorConcatenate(logLikelihoods, 0)).Max();

        if (double.IsNaN(shift) || double.IsInfinity(shift)) shift = 0;
        Tensor<T>? total = null;
        foreach (var ll in logLikelihoods)
        {
            var term = engine.TensorExp(engine.TensorAddScalar(ll, Ops.FromDouble(-shift)));
            total = total is null ? term : engine.TensorAdd(total, term);
        }

        var logMean = engine.TensorAddScalar(
            engine.TensorLog(engine.TensorMultiplyScalar(
                total ?? throw new ArgumentException("At least one latent draw is needed.", nameof(epsilons)),
                Ops.FromDouble(1.0 / samples))),
            Ops.FromDouble(shift));
        return engine.TensorMultiplyScalar(logMean, Ops.FromDouble(-1.0 / Math.Max(m, 1)));
    }

    private (Tensor<T> Mean, Tensor<T> Std) VariantPredict(
        Tensor<T>[] e, Tensor<T>[] dp, Tensor<T> contextZ, Tensor<T> contextY, Tensor<T> targetZ, Tensor<T>? epsilons)
    {
        var engine = Engine;
        if (Spec.Architecture != NeuralProcessArchitecture.ConvolutionalLatent)
        {
            var (logitsOrMean, std) = Decode(dp, targetZ, Represent(e, contextZ, contextY, targetZ, null), null);
            return (logitsOrMean, std ?? NeuralProcessClasses<T>.NoSpread(logitsOrMean));
        }

        var eps = epsilons ?? throw new ArgumentNullException(nameof(epsilons), "A latent neural process needs noise.");
        int samples = eps.Shape[0];
        if (samples == 0) throw new ArgumentException("At least one latent draw is needed.", nameof(epsilons));
        var means = new Tensor<T>[samples];
        var variances = new Tensor<T>[samples];
        for (int k = 0; k < samples; k++)
        {
            var (mean, std) = Decode(dp, targetZ, Represent(e, contextZ, contextY, targetZ, NoiseRow(eps, k)), null);
            means[k] = mean;
            variances[k] = std is null ? NeuralProcessClasses<T>.NoSpread(mean) : engine.TensorMultiply(std, std);
        }

        if (ClassLoss is not null) return NeuralProcessClasses<T>.Mixture(means);
        var scale = Ops.FromDouble(1.0 / samples);
        var predictiveMean = engine.TensorMultiplyScalar(Sum(means), scale);
        var spread = new Tensor<T>[samples];
        for (int k = 0; k < samples; k++)
        {
            var gap = engine.TensorSubtract(means[k], predictiveMean);
            spread[k] = engine.TensorMultiply(gap, gap);
        }

        var variance = engine.TensorMultiplyScalar(engine.TensorAdd(Sum(variances), Sum(spread)), scale);
        return (predictiveMean, engine.TensorSqrt(engine.TensorClampMin(variance, Ops.FromDouble(1e-30))));
    }

    private Tensor<T> NoiseRow(Tensor<T> eps, int k)
        => Engine.Reshape(Engine.TensorSlice(eps, new[] { k, 0 }, new[] { 1, NoiseWidth }), new[] { Spec.GridPoints, Spec.Latent });

    /// <summary>Each target's representation <c>[m, R]</c> under the head's architecture.</summary>
    private Tensor<T> Represent(Tensor<T>[] e, Tensor<T> contextZ, Tensor<T> contextY, Tensor<T> targetZ, Tensor<T>? latentNoise)
    {
        return Spec.Architecture switch
        {
            NeuralProcessArchitecture.Transformer => TransformerRepresentation(e, contextZ, contextY, targetZ),
            NeuralProcessArchitecture.SwinTransformer => SwinRepresentation(e, contextZ, contextY, targetZ),
            NeuralProcessArchitecture.Relational => RelationalRepresentation(e, contextZ, contextY, targetZ),
            NeuralProcessArchitecture.Convolutional => ConvolutionalRepresentation(e, contextZ, contextY, targetZ, null),
            NeuralProcessArchitecture.ConvolutionalLatent => ConvolutionalRepresentation(e, contextZ, contextY, targetZ,
                latentNoise ?? throw new ArgumentNullException(nameof(latentNoise), "A ConvNP needs a latent draw.")),
            NeuralProcessArchitecture.LatentBottleneck => BottleneckRepresentation(e, contextZ, contextY, targetZ),
            NeuralProcessArchitecture.Steerable => SteerableRepresentation(e, contextZ, contextY, targetZ),
            NeuralProcessArchitecture.LieGroup => LieGroupRepresentation(e, contextZ, contextY, targetZ),
            _ => throw new InvalidOperationException($"No variant representation for {Spec.Architecture}."),
        };
    }

    /// <summary>The values of <paramref name="x"/> as doubles, read off the tape (for grid bounds, orderings and shifts).</summary>
    private static double[] Values(Tensor<T> x) => x.Cast<double>().ToVector().ToArray();

    private static Tensor<T> Constant(double[] values, int[] shape) => new Tensor<double>(values, shape).Cast<T>();

    private static Tensor<T> Filled(int rows, int cols, double value)
    {
        var values = new double[rows * cols];
        if (value != 0) for (int i = 0; i < values.Length; i++) values[i] = value;
        return Constant(values, new[] { rows, cols });
    }

    /// <summary>Tokens <c>MLP([z, y, flag])</c>: flag 0 for context pairs, 1 for targets, whose labels are zero.</summary>
    private Tensor<T> Tokens(Tensor<T>[] e, Tensor<T> contextZ, Tensor<T> contextY, Tensor<T> targetZ, out Tensor<T> targetTokens)
    {
        var engine = Engine;
        int n = contextZ.Shape[0];
        int m = targetZ.Shape[0];
        var context = HeadOps<T>.Mlp(
            engine.TensorConcatenate(new[] { contextZ, contextY, Filled(n, 1, 0) }, 1), e, _vEmbed, hiddenLayers: 1);
        targetTokens = HeadOps<T>.Mlp(
            engine.TensorConcatenate(new[] { targetZ, Filled(m, OutputWidth, 0), Filled(m, 1, 1) }, 1), e, _vEmbed, hiddenLayers: 1);
        return context;
    }

    private Tensor<T> TransformerRepresentation(Tensor<T>[] e, Tensor<T> contextZ, Tensor<T> contextY, Tensor<T> targetZ)
    {
        int n = contextZ.Shape[0];
        int m = targetZ.Shape[0];
        var context = Tokens(e, contextZ, contextY, targetZ, out var targets);
        var tokens = Engine.TensorConcatenate(new[] { context, targets }, 0);
        for (int l = 0; l < TransformerLayers; l++)
        {
            // The TNP-D mask: every token (context or target) attends only to the context tokens of this layer.
            tokens = Layer(tokens, HeadOps<T>.Rows(tokens, 0, n), e, _vLayers + l * LayerBlocks, normalizeContext: true);
        }

        return FinalNorm(HeadOps<T>.Rows(tokens, n, m), e);
    }

    private Tensor<T> SwinRepresentation(Tensor<T>[] e, Tensor<T> contextZ, Tensor<T> contextY, Tensor<T> targetZ)
    {
        int n = contextZ.Shape[0];
        var context = Tokens(e, contextZ, contextY, targetZ, out var targets);

        // Order the context along the input (the mean of its embedding) and attend within windows of that order,
        // shifting the windows by half a window in every other layer so information crosses window boundaries.
        var location = Values(Engine.ReduceMean(contextZ, new[] { 1 }, keepDims: false));
        var order = Enumerable.Range(0, n).OrderBy(i => location[i]).ThenBy(i => i).ToArray();
        var rank = new int[n];
        for (int i = 0; i < n; i++) rank[order[i]] = i;
        for (int l = 0; l < TransformerLayers; l++)
        {
            int shift = l % 2 == 1 ? SwinWindow / 2 : 0;
            var mask = new double[n * n];
            for (int i = 0; i < n; i++)
            {
                for (int j = 0; j < n; j++)
                    mask[i * n + j] = (rank[i] + shift) / SwinWindow == (rank[j] + shift) / SwinWindow ? 0.0 : -1e9;
            }

            context = Layer(context, null, e, _vLayers + l * LayerBlocks, Constant(mask, new[] { n, n }));
        }

        return FinalNorm(Layer(targets, context, e, _vFinal), e);
    }

    /// <summary>The displacements <c>a_t - b_i</c> of every pair, <c>[rows(a) * rows(b), d]</c>, target-major.</summary>
    private static Tensor<T> Displacements(Tensor<T> a, Tensor<T> b)
    {
        var engine = Engine;
        int m = a.Shape[0];
        int n = b.Shape[0];
        int d = a.Shape[1];
        var left = engine.TensorBroadcastTo(engine.Reshape(a, new[] { m, 1, d }), new[] { m, n, d });
        var right = engine.TensorBroadcastTo(engine.Reshape(b, new[] { 1, n, d }), new[] { m, n, d });
        return engine.Reshape(engine.TensorSubtract(left, right), new[] { m * n, d });
    }

    /// <summary>The rows of <paramref name="x"/> <c>[n, c]</c> repeated for each of <paramref name="m"/> targets, <c>[m * n, c]</c>.</summary>
    private static Tensor<T> Tiled(Tensor<T> x, int m)
    {
        var engine = Engine;
        int n = x.Shape[0];
        int c = x.Shape[1];
        return engine.Reshape(engine.TensorBroadcastTo(engine.Reshape(x, new[] { 1, n, c }), new[] { m, n, c }), new[] { m * n, c });
    }

    /// <summary>The mean over the context of pair features <c>[m * n, c]</c>, <c>[m, c]</c>.</summary>
    private static Tensor<T> PairMean(Tensor<T> pairs, int m, int n)
    {
        var engine = Engine;
        int c = pairs.Shape[1];
        return engine.ReduceMean(engine.Reshape(pairs, new[] { m, n, c }), new[] { 1 }, keepDims: false);
    }

    private Tensor<T> RelationalRepresentation(Tensor<T>[] e, Tensor<T> contextZ, Tensor<T> contextY, Tensor<T> targetZ)
    {
        int m = targetZ.Shape[0];
        int n = contextZ.Shape[0];
        var pairs = Engine.TensorConcatenate(new[] { Displacements(targetZ, contextZ), Tiled(contextY, m) }, 1);
        return PairMean(HeadOps<T>.Mlp(pairs, e, _vEmbed, hiddenLayers: 2), m, n);
    }

    private Tensor<T> BottleneckRepresentation(Tensor<T>[] e, Tensor<T> contextZ, Tensor<T> contextY, Tensor<T> targetZ)
    {
        var context = HeadOps<T>.Mlp(Engine.TensorConcatenate(new[] { contextZ, contextY }, 1), e, _vEmbed, hiddenLayers: 1);
        var latents = e[_vLatents];
        for (int l = 0; l < TransformerLayers; l++)
        {
            latents = Layer(latents, context, e, _vLayers + 2 * l * LayerBlocks, normalizeContext: true);
            latents = Layer(latents, null, e, _vLayers + (2 * l + 1) * LayerBlocks);
        }

        var queries = HeadOps<T>.Mlp(targetZ, e, _vQueryEmbed, hiddenLayers: 1);
        return FinalNorm(Layer(queries, latents, e, _vFinal, normalizeContext: true), e);
    }

    /// <summary>A layer of rows times <c>k</c> neighbouring grid points, zero-padded: a 1-D convolution as one matmul.</summary>
    private Tensor<T> GridConv(Tensor<T> grid, Tensor<T>[] e, int weight)
    {
        var engine = Engine;
        int g = grid.Shape[0];
        int c = grid.Shape[1];
        int k = Spec.KernelSize;
        int left = k / 2;
        int right = k - 1 - left;
        var parts = new List<Tensor<T>>();
        if (left > 0) parts.Add(Filled(left, c, 0));
        parts.Add(grid);
        if (right > 0) parts.Add(Filled(right, c, 0));
        var padded = parts.Count == 1 ? grid : engine.TensorConcatenate(parts.ToArray(), 0);
        var windows = new Tensor<T>[k];
        for (int o = 0; o < k; o++) windows[o] = engine.TensorSlice(padded, new[] { o, 0 }, new[] { g, c });
        var unfolded = k == 1 ? windows[0] : engine.TensorConcatenate(windows, 1);
        return HeadOps<T>.Linear(unfolded, e[weight], e[weight + 1]);
    }

    /// <summary>RBF weights <c>exp(-(a_i - b_j)^2 / (2 l^2))</c> for columns <c>a [p, 1]</c> and <c>b [q, 1]</c>, <c>[p, q]</c>.</summary>
    private static Tensor<T> RbfWeights(Tensor<T> a, Tensor<T> b, Tensor<T> lengthScale)
    {
        var engine = Engine;
        int p = a.Shape[0];
        int q = b.Shape[0];
        var gap = engine.TensorSubtract(
            engine.TensorBroadcastTo(a, new[] { p, q }),
            engine.TensorBroadcastTo(engine.TensorTranspose(b), new[] { p, q }));
        var twiceVariance = engine.TensorMultiplyScalar(engine.TensorMultiply(lengthScale, lengthScale), Ops.FromDouble(2.0));
        return engine.TensorExp(engine.TensorMultiplyScalar(
            engine.TensorDivide(engine.TensorMultiply(gap, gap), engine.TensorBroadcastTo(twiceVariance, new[] { p, q })),
            Ops.FromDouble(-1.0)));
    }

    private Tensor<T> ConvolutionalRepresentation(
        Tensor<T>[] e, Tensor<T> contextZ, Tensor<T> contextY, Tensor<T> targetZ, Tensor<T>? latentNoise)
    {
        var engine = Engine;
        int n = contextZ.Shape[0];
        int g = Spec.GridPoints;

        // Input locations: a learned projection of the embedding onto a line.
        var contextX = engine.TensorMatMul(contextZ, e[_vProject]);
        var targetX = engine.TensorMatMul(targetZ, e[_vProject]);

        // A uniform grid over the span of every location, with a 10% margin on each side.
        var locations = Values(contextX).Concat(Values(targetX)).ToArray();
        double low = locations.Min();
        double high = locations.Max();

        double span = Math.Max(high - low, 1e-3);
        low -= 0.1 * span;
        high += 0.1 * span;
        double spacing = (high - low) / (g - 1);
        var points = new double[g];
        for (int i = 0; i < g; i++) points[i] = low + i * spacing;
        var grid = Constant(points, new[] { g, 1 });

        // Learned length scales, initialized at two grid spacings.
        var scaleIn = engine.TensorMultiplyScalar(engine.TensorExp(e[_vScaleIn]), Ops.FromDouble(2.0 * spacing));
        var scaleOut = engine.TensorMultiplyScalar(engine.TensorExp(e[_vScaleOut]), Ops.FromDouble(2.0 * spacing));

        // SetConv onto the grid: a density channel and the density-normalized signal.
        var weights = RbfWeights(grid, contextX, scaleIn);
        var density = engine.TensorMatMul(weights, Filled(n, 1, 1));
        var signal = engine.TensorMatMul(weights, contextY);
        var normalized = engine.TensorDivide(
            signal, engine.TensorBroadcastTo(engine.TensorAddScalar(density, Ops.FromDouble(1e-8)), signal.Shape.ToArray()));
        var features = engine.TensorConcatenate(new[] { density, normalized }, 1);

        var hidden = HeadOps<T>.Relu(GridConv(features, e, _vConv));
        Tensor<T> functional;
        if (Spec.Architecture == NeuralProcessArchitecture.ConvolutionalLatent)
        {
            int l = Spec.Latent;
            var latentParams = GridConv(hidden, e, _vConv + 2);
            var mean = engine.TensorSlice(latentParams, new[] { 0, 0 }, new[] { g, l });
            var std = engine.TensorAddScalar(
                engine.TensorMultiplyScalar(HeadOps<T>.Sigmoid(engine.TensorSlice(latentParams, new[] { 0, l }, new[] { g, l })), Ops.FromDouble(0.9)),
                Ops.FromDouble(0.1));
            var noise = latentNoise ?? throw new ArgumentNullException(nameof(latentNoise), "A ConvNP needs a latent draw.");
            var latent = engine.TensorAdd(mean, engine.TensorMultiply(std, noise));
            functional = GridConv(HeadOps<T>.Relu(GridConv(latent, e, _vConv + 4)), e, _vConv + 6);
        }
        else
        {
            functional = GridConv(HeadOps<T>.Relu(GridConv(hidden, e, _vConv + 2)), e, _vConv + 4);
        }

        // SetConv off the grid at the target locations.
        return engine.TensorMatMul(RbfWeights(targetX, grid, scaleOut), functional);
    }

    /// <summary>Distances <c>|a_t - b_i|</c>, <c>[rows(a), rows(b)]</c>.</summary>
    private static Tensor<T> Distances(Tensor<T> a, Tensor<T> b)
    {
        var engine = Engine;
        var gap = Displacements(a, b);
        var squared = engine.ReduceSum(engine.TensorMultiply(gap, gap), new[] { 1 }, keepDims: false);
        return engine.TensorSqrt(engine.TensorAddScalar(
            engine.Reshape(squared, new[] { a.Shape[0], b.Shape[0] }), Ops.FromDouble(1e-12)));
    }

    /// <summary>
    /// A radial (rotation- and translation-equivariant) convolution: <c>concat_b (phi_b(D) H / n) W + bias</c> with
    /// Gaussian bumps <c>phi_b</c> centred at evenly spaced radii up to <paramref name="reach"/>.
    /// </summary>
    private Tensor<T> RadialConv(Tensor<T> distances, Tensor<T> values, double reach, Tensor<T>[] e, int weight)
    {
        var engine = Engine;
        int n = values.Shape[0];
        double width = reach / (RadialBands - 1);
        var parts = new Tensor<T>[RadialBands];
        for (int b = 0; b < RadialBands; b++)
        {
            var offset = engine.TensorAddScalar(distances, Ops.FromDouble(-b * width));
            var bump = engine.TensorExp(engine.TensorMultiplyScalar(
                engine.TensorMultiply(offset, offset), Ops.FromDouble(-1.0 / (2.0 * width * width))));
            parts[b] = engine.TensorMultiplyScalar(engine.TensorMatMul(bump, values), Ops.FromDouble(1.0 / n));
        }

        return HeadOps<T>.Linear(engine.TensorConcatenate(parts, 1), e[weight], e[weight + 1]);
    }

    private Tensor<T> SteerableRepresentation(Tensor<T>[] e, Tensor<T> contextZ, Tensor<T> contextY, Tensor<T> targetZ)
    {
        int n = contextZ.Shape[0];
        var contextDistances = Distances(contextZ, contextZ);
        double reach = Values(contextDistances).Max();
        if (!(reach > 1e-6)) reach = 1.0;
        var values = Engine.TensorConcatenate(new[] { Filled(n, 1, 1), contextY }, 1);
        var encoded = HeadOps<T>.Relu(RadialConv(contextDistances, values, reach, e, _vKernel));
        return RadialConv(Distances(targetZ, contextZ), encoded, reach, e, _vKernel2);
    }

    /// <summary>A LieConv layer of the translation group: <c>mean_i k(u_t - v_i) * values_i</c>, <c>[rows(u), R]</c>.</summary>
    private Tensor<T> LieConv(Tensor<T> queries, Tensor<T> sources, Tensor<T> values, Tensor<T>[] e, int kernel)
    {
        int m = queries.Shape[0];
        int n = sources.Shape[0];
        var weights = HeadOps<T>.Mlp(Displacements(queries, sources), e, kernel, hiddenLayers: 1);
        return PairMean(Engine.TensorMultiply(weights, Tiled(values, m)), m, n);
    }

    private Tensor<T> LieGroupRepresentation(Tensor<T>[] e, Tensor<T> contextZ, Tensor<T> contextY, Tensor<T> targetZ)
    {
        int n = contextZ.Shape[0];
        var lifted = HeadOps<T>.Linear(Engine.TensorConcatenate(new[] { Filled(n, 1, 1), contextY }, 1), e[_vValue], e[_vValue + 1]);
        var encoded = HeadOps<T>.Relu(LieConv(contextZ, contextZ, lifted, e, _vKernel));
        var values = HeadOps<T>.Linear(encoded, e[_vValue2], e[_vValue2 + 1]);
        return LieConv(targetZ, contextZ, values, e, _vKernel2);
    }
}
