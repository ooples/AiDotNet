using AiDotNet.Helpers;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.ComputerVision.Segmentation.Common;

/// <summary>
/// (Dilated) neighborhood attention over a 2-D token map, as NATTEN's <c>NeighborhoodAttention2D</c> computes it
/// (Hassani et al., "Neighborhood Attention Transformer", CVPR 2023; Hassani &amp; Shi, "Dilated Neighborhood Attention
/// Transformer", 2022; SHI-Labs/NATTEN v0.14.6): every query attends to the <c>k x k</c> keys of its neighborhood, taken
/// every <c>dilation</c> pixels, plus a learned relative positional bias <c>rpb [heads, 2k - 1, 2k - 1]</c>.
/// </summary>
/// <remarks>
/// The neighborhoods are NATTEN's (<c>get_window_start</c> / <c>get_pb_start</c>): a window near a border is shifted
/// inside the map rather than padded, so every query sees exactly <c>k x k</c> keys, and with a dilation <c>d</c> a query
/// only meets keys of its own residue class mod <c>d</c>. A map smaller than <c>k * d</c> along an axis is zero-padded at
/// its bottom/right first, as the NATTEN module does; the padded tokens are zeros before the qkv projection, so they are
/// realized here as one extra zero token (whose keys and values are the qkv bias) rather than as a padded map, and the
/// padded queries, which NATTEN crops, are never computed. The gathers are engine index selects driven by host-side
/// neighborhood tables, so the attention is differentiable through the tape.
/// </remarks>
internal sealed class NeighborhoodAttention2D<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly Dictionary<(int H, int W), (Tensor<int> Keys, Tensor<int> Biases, bool Padded)> _tables = new();
    private readonly object _tablesLock = new();

    public NeighborhoodAttention2D(IEngine engine, List<LayerBase<T>> layers, int dim, int heads, int kernelSize, int dilation, Random random)
    {
        if (dim <= 0 || heads <= 0 || dim % heads != 0)
            throw new ArgumentException($"The width {dim} must be a positive multiple of the {heads} heads.", nameof(heads));
        if (kernelSize <= 1 || kernelSize % 2 == 0)
            throw new ArgumentOutOfRangeException(nameof(kernelSize), "The neighborhood size must be an odd number greater than 1.");
        if (dilation < 1) throw new ArgumentOutOfRangeException(nameof(dilation), "The dilation must be at least 1.");
        _constructionEngine = engine;
        Dim = dim;
        Heads = heads;
        KernelSize = kernelSize;
        Dilation = dilation;
        Qkv = new DenseLayer<T>(3 * dim);
        layers.Add(Qkv);
        int table = (2 * kernelSize - 1) * (2 * kernelSize - 1);
        RelativePositionBias = new BiasFreeLinearLayer<T>(1, heads * table);
        layers.Add(RelativePositionBias);
        Projection = new DenseLayer<T>(dim);
        layers.Add(Projection);
        // NATTEN: trunc_normal_(rpb, std=0.02, a=-2, b=2), a bound 100 standard deviations out.
        TorchParameters.Linear(RelativePositionBias, 1, heads * table,
            () => 0.02 * Math.Sqrt(-2.0 * Math.Log(1.0 - random.NextDouble())) * Math.Cos(2.0 * Math.PI * random.NextDouble()));
    }

    public int Dim { get; }

    public int Heads { get; }

    public int KernelSize { get; }

    public int Dilation { get; }

    /// <summary><c>qkv</c>: <c>Linear(dim, 3 dim)</c>.</summary>
    public DenseLayer<T> Qkv { get; }

    /// <summary><c>rpb</c>, flattened <c>[heads, 2k - 1, 2k - 1]</c>.</summary>
    public BiasFreeLinearLayer<T> RelativePositionBias { get; }

    /// <summary><c>proj</c>: <c>Linear(dim, dim)</c>.</summary>
    public DenseLayer<T> Projection { get; }

    /// <summary>The parameters of one module (qkv, rpb, proj).</summary>
    public static long ParameterCount(int dim, int heads, int kernelSize)
        => 3L * dim * dim + 3L * dim + (long)heads * (2 * kernelSize - 1) * (2 * kernelSize - 1) + (long)dim * dim + dim;

    /// <summary>Attends over a row-major <c>[B, H·W, C]</c> token map of <paramref name="height"/> x
    /// <paramref name="width"/>; returns <c>[B, H·W, C]</c>.</summary>
    public Tensor<T> Forward(Tensor<T> x, int height, int width)
    {
        int b = x.Shape[0], n = height * width, c = Dim, heads = Heads, hd = c / heads, kk = KernelSize * KernelSize;
        if (x.Rank != 3 || x.Shape[1] != n || x.Shape[2] != c)
            throw new ArgumentException($"Expected [B, {n}, {c}] tokens, got [{string.Join(", ", x.Shape.ToArray())}].", nameof(x));
        var (keys, biases, padded) = Table(height, width);
        int m = padded ? n + 1 : n;
        var source = padded ? _engine.TensorConcatenate(new[] { x, new Tensor<T>(new[] { b, 1, c }) }, 1) : x;

        var qkv = _engine.Reshape(Qkv.Forward(_engine.Reshape(source, new[] { b * m, c })), new[] { b, m, 3, heads, hd });
        qkv = _engine.Reshape(_engine.TensorPermute(qkv, new[] { 2, 0, 3, 1, 4 }), new[] { 3, b * heads, m, hd });
        Tensor<T> Part(int i, int rows) => _engine.Reshape(
            _engine.TensorSlice(qkv, new[] { i, 0, 0, 0 }, new[] { 1, b * heads, rows, hd }), new[] { b * heads, rows, hd });
        var q = _engine.TensorMultiplyScalar(Part(0, n), NumOps.FromDouble(1.0 / Math.Sqrt(hd)));
        var neighborKeys = _engine.Reshape(_engine.TensorIndexSelect(Part(1, m), keys, 1), new[] { b * heads * n, kk, hd });
        var logits = _engine.BatchMatMul(_engine.Reshape(q, new[] { b * heads * n, 1, hd }),
            _engine.TensorPermute(neighborKeys, new[] { 0, 2, 1 }));                                  // [B·heads·N, 1, kk]

        int table = (2 * KernelSize - 1) * (2 * KernelSize - 1);
        var one = new Tensor<T>(new[] { 1, 1 }, new Vector<T>(new[] { NumOps.One }));
        var rpb = _engine.Reshape(RelativePositionBias.Forward(one), new[] { heads, table });
        var bias = _engine.Reshape(_engine.TensorIndexSelect(rpb, biases, 1), new[] { 1, heads, n * kk });
        logits = _engine.TensorAdd(_engine.Reshape(logits, new[] { b, heads, n * kk }), _engine.TensorBroadcastTo(bias, new[] { b, heads, n * kk }));
        var attention = _engine.Softmax(_engine.Reshape(logits, new[] { b * heads * n, 1, kk }), 2);

        var neighborValues = _engine.Reshape(_engine.TensorIndexSelect(Part(2, m), keys, 1), new[] { b * heads * n, kk, hd });
        var context = _engine.Reshape(_engine.BatchMatMul(attention, neighborValues), new[] { b, heads, n, hd });
        context = _engine.Reshape(_engine.TensorPermute(context, new[] { 0, 2, 1, 3 }), new[] { b * n, c });
        return _engine.Reshape(Projection.Forward(context), new[] { b, n, c });
    }

    /// <summary>Loads NATTEN's <c>{prefix}qkv</c>, <c>{prefix}rpb</c> and <c>{prefix}proj</c>.</summary>
    public void LoadTorchWeights(TorchTensorSource source, string prefix)
    {
        int table = 2 * KernelSize - 1;
        TorchParameters.Linear(_engine, Qkv, Dim, 3 * Dim, source, $"{prefix}qkv.weight", $"{prefix}qkv.bias");
        TorchParameters.Linear(RelativePositionBias, 1, Heads * table * table, source, $"{prefix}rpb", new[] { Heads, table, table });
        TorchParameters.Linear(_engine, Projection, Dim, Dim, source, $"{prefix}proj.weight", $"{prefix}proj.bias");
    }

    /// <summary>
    /// The neighborhood of every query of a <paramref name="height"/> x <paramref name="width"/> map: the flat key index
    /// (<c>H·W</c> for a padded position) and the flat <c>rpb</c> index of each of its <c>k²</c> neighbors, row-major as
    /// NATTEN orders them (<c>ki · k + kj</c>).
    /// </summary>
    private (Tensor<int> Keys, Tensor<int> Biases, bool Padded) Table(int height, int width)
    {
        lock (_tablesLock)
        {
            if (_tables.TryGetValue((height, width), out var cached)) return cached;
            var (keys, biases, padded) = Neighborhoods(height, width, KernelSize, Dilation);
            var built = (new Tensor<int>(keys, new[] { keys.Length }), new Tensor<int>(biases, new[] { biases.Length }), padded);
            _tables[(height, width)] = built;
            return built;
        }
    }

    /// <summary>NATTEN's neighborhoods (see <see cref="Table"/>) as host arrays.</summary>
    internal static (int[] Keys, int[] Biases, bool Padded) Neighborhoods(int height, int width, int kernelSize, int dilation)
    {
        int window = kernelSize * dilation, ns = kernelSize / 2, side = 2 * kernelSize - 1, kk = kernelSize * kernelSize;
        // The module zero-pads the bottom/right of a map smaller than kernel_size * dilation; the kernels index the padded map.
        int paddedHeight = Math.Max(height, window), paddedWidth = Math.Max(width, window), n = height * width;
        var keys = new int[n * kk];
        var biases = new int[n * kk];
        var rowStart = new int[height];
        var rowBias = new int[height];
        var colStart = new int[width];
        var colBias = new int[width];
        for (int i = 0; i < height; i++)
        {
            rowStart[i] = WindowStart(i, paddedHeight, kernelSize, ns, dilation);
            rowBias[i] = BiasStart(i, paddedHeight, kernelSize, ns, dilation);
        }
        for (int j = 0; j < width; j++)
        {
            colStart[j] = WindowStart(j, paddedWidth, kernelSize, ns, dilation);
            colBias[j] = BiasStart(j, paddedWidth, kernelSize, ns, dilation);
        }
        int at = 0;
        for (int i = 0; i < height; i++)
            for (int j = 0; j < width; j++)
                for (int ki = 0; ki < kernelSize; ki++)
                {
                    int row = rowStart[i] + ki * dilation;
                    for (int kj = 0; kj < kernelSize; kj++, at++)
                    {
                        int col = colStart[j] + kj * dilation;
                        keys[at] = row < height && col < width ? row * width + col : n;
                        biases[at] = (rowBias[i] + ki) * side + colBias[j] + kj;
                    }
                }
        return (keys, biases, paddedHeight > height || paddedWidth > width);
    }

    // natten_cpu_commons.h get_window_start.
    private static int WindowStart(int index, int length, int kernelSize, int ns, int dilation)
    {
        if (dilation <= 1)
            return Math.Max(index - ns, 0) + (index + ns >= length ? length - index - ns - 1 : 0);
        int ni = index - ns * dilation;
        if (ni < 0) return index % dilation;
        if (index + ns * dilation >= length)
        {
            int imodd = index % dilation;
            int a = length / dilation * dilation;
            int b = length - a;
            return imodd < b ? length - b + imodd - 2 * ns * dilation : a + imodd - kernelSize * dilation;
        }
        return ni;
    }

    // natten_cpu_commons.h get_pb_start.
    private static int BiasStart(int index, int length, int kernelSize, int ns, int dilation)
    {
        if (dilation <= 1)
            return ns + (index < ns ? ns - index : 0) + (index + ns >= length ? length - index - 1 - ns : 0);
        if (index - ns * dilation < 0) return kernelSize - 1 - index / dilation;
        if (index + ns * dilation >= length) return (length - index - 1) / dilation;
        return ns;
    }
}
