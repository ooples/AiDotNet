using AiDotNet.ActivationFunctions;
using AiDotNet.Helpers;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.ComputerVision.Segmentation;

/// <summary>
/// Exact spatial resampling of NCHW maps as constant matrices on each axis, so it is differentiable through ordinary
/// matrix products: PyTorch's bilinear interpolation with <c>align_corners=False</c>, and adaptive average pooling.
/// </summary>
internal static class SpatialResampling
{
    /// <summary>The <c>[output, input]</c> weights of linear interpolation along one axis (<c>align_corners=False</c>):
    /// output o reads source (o + ½)·in/out − ½, clamped at 0.</summary>
    public static double[,] Bilinear(int input, int output)
    {
        var m = new double[output, input];
        double scale = (double)input / output;
        for (int o = 0; o < output; o++)
        {
            double source = Math.Max(0.0, (o + 0.5) * scale - 0.5);
            int low = Math.Min((int)Math.Floor(source), input - 1);
            int high = Math.Min(low + 1, input - 1);
            double lambda = source - low;
            m[o, low] += 1.0 - lambda;
            m[o, high] += lambda;
        }
        return m;
    }

    /// <summary>
    /// The <c>[output, input]</c> weights of PyTorch's antialiased bilinear resize along one axis
    /// (<c>F.interpolate(..., mode="bilinear", align_corners=False, antialias=True)</c>): a triangle filter whose support
    /// widens with the downscaling factor, normalized per output.
    /// </summary>
    public static double[,] BilinearAntialias(int input, int output)
    {
        var m = new double[output, input];
        double scale = (double)input / output;
        double support = scale >= 1.0 ? scale : 1.0;
        double inverse = scale >= 1.0 ? 1.0 / scale : 1.0;
        for (int o = 0; o < output; o++)
        {
            double center = scale * (o + 0.5);
            int start = Math.Max((int)(center - support + 0.5), 0);
            int end = Math.Min((int)(center + support + 0.5), input);
            double total = 0;
            for (int j = start; j < end; j++)
            {
                double w = Math.Max(0.0, 1.0 - Math.Abs((j - center + 0.5) * inverse));
                m[o, j] = w;
                total += w;
            }
            if (total > 0)
                for (int j = start; j < end; j++) m[o, j] /= total;
        }
        return m;
    }

    /// <summary>
    /// The <c>[output, input]</c> weights of PyTorch's antialiased bicubic resize along one axis
    /// (<c>F.interpolate(..., mode="bicubic", align_corners=False, antialias=True)</c>): Keys' cubic kernel with a = −0.5
    /// on a support of 2 that widens with the downscaling factor, normalized per output. For values of any range;
    /// <see cref="ResizeBicubicAntialias"/> is for pixels, which it rounds to 8 bits.
    /// </summary>
    public static double[,] BicubicAntialias(int input, int output)
    {
        static double Cubic(double x)
        {
            const double a = -0.5;
            x = Math.Abs(x);
            if (x < 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
            if (x < 2) return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a;
            return 0;
        }
        var m = new double[output, input];
        double scale = (double)input / output;
        double factor = scale >= 1.0 ? scale : 1.0;
        double support = 2.0 * factor;
        for (int o = 0; o < output; o++)
        {
            double center = scale * (o + 0.5);
            int start = Math.Max((int)(center - support + 0.5), 0);
            int end = Math.Min((int)(center + support + 0.5), input);
            double total = 0;
            for (int j = start; j < end; j++)
            {
                double w = Cubic((j - center + 0.5) / factor);
                m[o, j] = w;
                total += w;
            }
            if (total != 0)
                for (int j = start; j < end; j++) m[o, j] /= total;
        }
        return m;
    }

    /// <summary>
    /// The <c>[output, input]</c> weights of PyTorch's bicubic interpolation along one axis
    /// (<c>F.interpolate(..., mode="bicubic", align_corners=False)</c> without antialiasing): Keys' cubic kernel with
    /// a = −0.75 on the four taps around source (o + ½)·in/out − ½, out-of-range taps clamped to the border.
    /// </summary>
    public static double[,] Bicubic(int input, int output) => Bicubic(input, output, (double)input / output);

    /// <summary>The same with the step between sample points given, as PyTorch computes it from a <c>scale_factor</c>.</summary>
    public static double[,] Bicubic(int input, int output, double scale)
    {
        const double a = -0.75;
        static double Near(double x) => ((a + 2) * x - (a + 3)) * x * x + 1;
        static double Far(double x) => ((a * x - 5 * a) * x + 8 * a) * x - 4 * a;
        var m = new double[output, input];
        for (int o = 0; o < output; o++)
        {
            double real = (o + 0.5) * scale - 0.5;
            int floor = (int)Math.Floor(real);
            double t = real - floor;
            var weights = new[] { Far(t + 1), Near(t), Near(1 - t), Far(2 - t) };
            for (int k = 0; k < 4; k++) m[o, Math.Min(Math.Max(floor - 1 + k, 0), input - 1)] += weights[k];
        }
        return m;
    }

    /// <summary>
    /// The <c>[output, input]</c> weights of <c>skimage.transform.resize(..., order=3, anti_aliasing=True)</c> along one
    /// axis (mode <c>"reflect"</c>, which scipy calls <c>"mirror"</c>): when downscaling by a factor s, a Gaussian of
    /// σ = (s − 1)/2 truncated at 4σ (<c>ndi.gaussian_filter</c>); then <c>ndi.zoom(order=3, grid_mode=True)</c>, the cubic
    /// B-spline through the samples (its coefficients from the mirror-boundary prefilter) read at (o + ½)·in/out − ½.
    /// </summary>
    public static double[,] SkimageCubic(int input, int output)
    {
        if (input < 1 || output < 1) throw new ArgumentOutOfRangeException(nameof(input), "Sizes must be positive.");
        int Mirror(int i)
        {
            if (input == 1) return 0;
            int period = 2 * input - 2;
            i = Math.Abs(i) % period;
            return i >= input ? period - i : i;
        }
        double factor = (double)input / output;

        // The B-spline sampled at the outputs, W [output, input].
        var w = new double[output, input];
        for (int o = 0; o < output; o++)
        {
            double x = (o + 0.5) * factor - 0.5;
            int floor = (int)Math.Floor(x);
            for (int j = floor - 1; j <= floor + 2; j++)
            {
                double d = Math.Abs(x - j);
                double weight = d < 1 ? 2.0 / 3.0 - d * d + d * d * d / 2.0 : d < 2 ? (2 - d) * (2 - d) * (2 - d) / 6.0 : 0.0;
                w[o, Mirror(j)] += weight;
            }
        }

        // R = W · B⁻¹, where B is the tridiagonal sampling matrix of the B-spline under mirror boundaries: each row r of R
        // solves Bᵀ rᵀ = wᵀ (Thomas' algorithm).
        var r = new double[output, input];
        if (input == 1)
        {
            for (int o = 0; o < output; o++) r[o, 0] = w[o, 0];
        }
        else
        {
            var b = new double[input, 3]; // b[i, k] = B[i, i + k − 1]
            for (int i = 0; i < input; i++)
                for (int t = -1; t <= 1; t++) b[i, Mirror(i + t) - i + 1] += t == 0 ? 4.0 / 6.0 : 1.0 / 6.0;
            // Bᵀ[i, i−1] = B[i−1, i], Bᵀ[i, i] = B[i, i], Bᵀ[i, i+1] = B[i+1, i].
            var lower = new double[input];
            var diagonal = new double[input];
            var upper = new double[input];
            for (int i = 0; i < input; i++)
            {
                diagonal[i] = b[i, 1];
                if (i > 0) lower[i] = b[i - 1, 2];
                if (i < input - 1) upper[i] = b[i + 1, 0];
            }
            var c = new double[input];
            var d = new double[input];
            for (int o = 0; o < output; o++)
            {
                c[0] = upper[0] / diagonal[0];
                d[0] = w[o, 0] / diagonal[0];
                for (int i = 1; i < input; i++)
                {
                    double m = diagonal[i] - lower[i] * c[i - 1];
                    c[i] = upper[i] / m;
                    d[i] = (w[o, i] - lower[i] * d[i - 1]) / m;
                }
                r[o, input - 1] = d[input - 1];
                for (int i = input - 2; i >= 0; i--) r[o, i] = d[i] - c[i] * r[o, i + 1];
            }
        }
        if (factor <= 1) return r;

        // R · G, where G is the mirror-boundary Gaussian (rows are outputs of the filter, columns its inputs).
        double sigma = (factor - 1) / 2;
        int radius = (int)(4.0 * sigma + 0.5);
        var kernel = new double[2 * radius + 1];
        double total = 0;
        for (int t = -radius; t <= radius; t++) total += kernel[t + radius] = Math.Exp(-0.5 * t * t / (sigma * sigma));
        for (int t = 0; t < kernel.Length; t++) kernel[t] /= total;
        var result = new double[output, input];
        for (int o = 0; o < output; o++)
            for (int i = 0; i < input; i++)
            {
                double v = r[o, i];
                if (v == 0) continue;
                for (int t = -radius; t <= radius; t++) result[o, Mirror(i + t)] += v * kernel[t + radius];
            }
        return result;
    }

    /// <summary>
    /// <c>skimage.transform.resize(image, size, order=3, preserve_range=True, anti_aliasing=True)</c> of each image of an
    /// NCHW batch (MedSAM's inference resize): the separable filter and cubic B-spline of <see cref="SkimageCubic"/>, then
    /// each image clipped to its own value range, as skimage clips the output to the input's minimum and maximum.
    /// </summary>
    /// <remarks>
    /// The dense <see cref="SkimageCubic"/> matrix is the definition, but its prefilter inverse fills every entry, so a
    /// product with it costs input × output per line. The resize runs the same three steps per line instead: the banded
    /// mirror-boundary Gaussian, the tridiagonal spline prefilter solved in place (Thomas' algorithm, factored once per
    /// size), and the four-tap B-spline read, each axis's plan cached per (input, output). The image is preprocessing (no
    /// gradient flows into it), so it is resized on the host in double precision.
    /// </remarks>
    public static Tensor<T> ResizeSkimageCubic<T>(IEngine engine, Tensor<T> x, int height, int width)
    {
        if (x.Rank != 4) throw new ArgumentException("ResizeSkimageCubic resizes an NCHW batch.", nameof(x));
        int b = x.Shape[0], c = x.Shape[1], h = x.Shape[2], w = x.Shape[3];
        var rows = SkimageCubicAxis.For(h, height);
        var columns = SkimageCubicAxis.For(w, width);
        var source = x.Contiguous().Cast<double>().ToArray();
        var output = new double[b * c * height * width];
        var line = new double[Math.Max(h, w)];
        var resized = new double[Math.Max(height, width)];
        var scratch = new double[Math.Max(h, w)];
        var across = new double[h * width];
        int plane = h * w, planeOut = height * width, image = c * plane;
        for (int n = 0; n < b; n++)
        {
            // skimage clips each image's output to its input's range.
            double low = double.PositiveInfinity, high = double.NegativeInfinity;
            for (int i = n * image; i < (n + 1) * image; i++)
            {
                low = Math.Min(low, source[i]);
                high = Math.Max(high, source[i]);
            }
            for (int k = 0; k < c; k++)
            {
                int inBase = (n * c + k) * plane, outBase = (n * c + k) * planeOut;
                for (int y = 0; y < h; y++)
                {
                    Array.Copy(source, inBase + y * w, line, 0, w);
                    columns.Apply(line, scratch, resized);
                    Array.Copy(resized, 0, across, y * width, width);
                }
                for (int xo = 0; xo < width; xo++)
                {
                    for (int y = 0; y < h; y++) line[y] = across[y * width + xo];
                    rows.Apply(line, scratch, resized);
                    for (int yo = 0; yo < height; yo++)
                        output[outBase + yo * width + xo] = Math.Max(Math.Min(resized[yo], high), low);
                }
            }
        }
        return new Tensor<double>(output, new[] { b, c, height, width }).Cast<T>();
    }

    /// <summary>One axis of <see cref="SkimageCubic"/> as a per-line plan: the Gaussian taps (when downscaling), the
    /// factored tridiagonal prefilter, and each output's four B-spline taps.</summary>
    private sealed class SkimageCubicAxis
    {
        private static readonly System.Collections.Concurrent.ConcurrentDictionary<(int, int), SkimageCubicAxis> Cache = new();

        private readonly int _input, _output, _radius;
        private readonly double[]? _kernel;
        private readonly int[] _mirror;
        private readonly double[] _sub, _ratio, _pivot;
        private readonly int[] _taps;
        private readonly double[] _weights;

        internal static SkimageCubicAxis For(int input, int output)
        {
            if (input < 1 || output < 1) throw new ArgumentOutOfRangeException(nameof(input), "Sizes must be positive.");
            return Cache.GetOrAdd((input, output), key => new SkimageCubicAxis(key.Item1, key.Item2));
        }

        private SkimageCubicAxis(int input, int output)
        {
            _input = input;
            _output = output;
            int Mirror(int i)
            {
                if (input == 1) return 0;
                int period = 2 * input - 2;
                i = Math.Abs(i) % period;
                return i >= input ? period - i : i;
            }
            double factor = (double)input / output;
            if (factor > 1)
            {
                double sigma = (factor - 1) / 2;
                _radius = (int)(4.0 * sigma + 0.5);
                _kernel = new double[2 * _radius + 1];
                double total = 0;
                for (int t = -_radius; t <= _radius; t++) total += _kernel[t + _radius] = Math.Exp(-0.5 * t * t / (sigma * sigma));
                for (int t = 0; t < _kernel.Length; t++) _kernel[t] /= total;
            }
            // Mirror(i + t) for every input i and Gaussian offset t, so the filter reads by table.
            _mirror = new int[input * (2 * _radius + 1)];
            for (int i = 0; i < input; i++)
                for (int t = -_radius; t <= _radius; t++) _mirror[i * (2 * _radius + 1) + t + _radius] = Mirror(i + t);

            // B c = g, B the B-spline's tridiagonal sampling matrix under mirror boundaries (B[i, i] = 4/6, neighbours
            // 1/6 folded by the mirror): forward elimination factors, so a solve is two passes.
            _sub = new double[input];
            _ratio = new double[input];
            _pivot = new double[input];
            if (input > 1)
            {
                var band = new double[input, 3];
                for (int i = 0; i < input; i++)
                    for (int t = -1; t <= 1; t++) band[i, Mirror(i + t) - i + 1] += t == 0 ? 4.0 / 6.0 : 1.0 / 6.0;
                _pivot[0] = band[0, 1];
                _ratio[0] = band[0, 2] / _pivot[0];
                for (int i = 1; i < input; i++)
                {
                    _sub[i] = band[i, 0];
                    _pivot[i] = band[i, 1] - _sub[i] * _ratio[i - 1];
                    _ratio[i] = i < input - 1 ? band[i, 2] / _pivot[i] : 0.0;
                }
            }

            _taps = new int[4 * output];
            _weights = new double[4 * output];
            for (int o = 0; o < output; o++)
            {
                double x = (o + 0.5) * factor - 0.5;
                int floor = (int)Math.Floor(x);
                for (int k = 0; k < 4; k++)
                {
                    int j = floor - 1 + k;
                    double d = Math.Abs(x - j);
                    _taps[4 * o + k] = Mirror(j);
                    _weights[4 * o + k] = d < 1 ? 2.0 / 3.0 - d * d + d * d * d / 2.0 : d < 2 ? (2 - d) * (2 - d) * (2 - d) / 6.0 : 0.0;
                }
            }
        }

        /// <summary>Resizes <paramref name="line"/> (its first <c>input</c> values; overwritten) into
        /// <paramref name="result"/>'s first <c>output</c> values.</summary>
        internal void Apply(double[] line, double[] scratch, double[] result)
        {
            int n = _input;
            if (_kernel is { } kernel)
            {
                int span = kernel.Length;
                for (int i = 0; i < n; i++)
                {
                    double sum = 0;
                    int row = i * span;
                    for (int t = 0; t < span; t++) sum += kernel[t] * line[_mirror[row + t]];
                    scratch[i] = sum;
                }
                Array.Copy(scratch, line, n);
            }
            if (n > 1)
            {
                line[0] /= _pivot[0];
                for (int i = 1; i < n; i++) line[i] = (line[i] - _sub[i] * line[i - 1]) / _pivot[i];
                for (int i = n - 2; i >= 0; i--) line[i] -= _ratio[i] * line[i + 1];
            }
            for (int o = 0; o < _output; o++)
            {
                int at = 4 * o;
                result[o] = _weights[at] * line[_taps[at]] + _weights[at + 1] * line[_taps[at + 1]]
                    + _weights[at + 2] * line[_taps[at + 2]] + _weights[at + 3] * line[_taps[at + 3]];
            }
        }
    }

    /// <summary><c>F.interpolate(x, size, mode="bicubic", align_corners=False)</c>.</summary>
    public static Tensor<T> ResizeBicubic<T>(IEngine engine, Tensor<T> x, int height, int width)
        => Apply(engine, x, Bicubic(x.Shape[2], height), Bicubic(x.Shape[3], width));

    /// <summary>Resize video frames in [0, 1] with PIL's antialiased bicubic filter and 8-bit rounding on each axis.</summary>
    public static Tensor<T> ResizeBicubicAntialias<T>(IEngine engine, Tensor<T> x, int height, int width)
        => AiDotNet.VisionLanguage.VisualPixels<T>.ResizeScaled(engine, x, height, width);

    /// <summary><c>F.interpolate(x, size, mode="bilinear", align_corners=False, antialias=True)</c>.</summary>
    public static Tensor<T> ResizeAntialias<T>(IEngine engine, Tensor<T> x, int height, int width)
        => Apply(engine, x, BilinearAntialias(x.Shape[2], height), BilinearAntialias(x.Shape[3], width));

    /// <summary>The <c>[output, input]</c> weights of adaptive average pooling along one axis: output i averages
    /// inputs ⌊i·in/out⌋ to ⌈(i+1)·in/out⌉ − 1.</summary>
    public static double[,] AdaptiveAverage(int input, int output)
    {
        var m = new double[output, input];
        for (int i = 0; i < output; i++)
        {
            int start = i * input / output;
            int end = ((i + 1) * input + output - 1) / output;
            for (int j = start; j < end; j++) m[i, j] = 1.0 / (end - start);
        }
        return m;
    }

    private static class WeightMatrixCache<T>
    {
        internal static readonly System.Collections.Concurrent.ConcurrentDictionary<(int, int), Tensor<T>> Bilinear = new();
        internal static readonly System.Collections.Concurrent.ConcurrentDictionary<(int, int), Tensor<T>> AdaptiveAverage = new();
    }

    private static Tensor<T> TransposedMatrix<T>(double[,] m)
    {
        int outputs = m.GetLength(0), inputs = m.GetLength(1);
        var flat = new double[inputs * outputs];
        for (int i = 0; i < inputs; i++)
        {
            int rowOff = i * outputs;
            for (int o = 0; o < outputs; o++)
                flat[rowOff + o] = m[o, i];
        }
        return new Tensor<double>(flat, new[] { inputs, outputs }).Cast<T>();
    }

    private static Tensor<T> ApplyCached<T>(IEngine engine, Tensor<T> x, Tensor<T>? rowMatrix, int h2, Tensor<T>? colMatrix, int w2)
    {
        int b = x.Shape[0], c = x.Shape[1], h = x.Shape[2], w = x.Shape[3];
        if (rowMatrix is null && colMatrix is null) return x;
        var y = x;
        if (colMatrix is not null)
        {
            y = engine.TensorMatMul(engine.Reshape(y, new[] { b * c * h, w }), colMatrix);                       // [B·C·H, W′]
            y = engine.Reshape(y, new[] { b, c, h, w2 });
        }
        if (rowMatrix is not null)
        {
            y = engine.TensorPermute(y, new[] { 0, 1, 3, 2 });                                                   // [B, C, W′, H]
            y = engine.TensorMatMul(engine.Reshape(y, new[] { b * c * w2, h }), rowMatrix);                      // [B·C·W′, H′]
            y = engine.TensorPermute(engine.Reshape(y, new[] { b, c, w2, h2 }), new[] { 0, 1, 3, 2 });           // [B, C, H′, W′]
        }
        return y;
    }

    /// <summary>Applies <paramref name="rows"/> <c>[H′, H]</c> and <paramref name="columns"/> <c>[W′, W]</c> to an NCHW map.</summary>
    public static Tensor<T> Apply<T>(IEngine engine, Tensor<T> x, double[,] rows, double[,] columns)
        => ApplyCached(engine, x, TransposedMatrix<T>(rows), rows.GetLength(0), TransposedMatrix<T>(columns), columns.GetLength(0));

    private const int MaxCachedMatrixElements = 64 * 1024;
    private const int MatrixCacheClearThreshold = 256;

    /// <summary><c>F.interpolate(x, size, mode="bilinear", align_corners=False)</c>.</summary>
    public static Tensor<T> Resize<T>(IEngine engine, Tensor<T> x, int height, int width)
    {
        int h = x.Shape[2], w = x.Shape[3];
        if (h == height && w == width) return x;
        var cache = WeightMatrixCache<T>.Bilinear;
        if (cache.Count > MatrixCacheClearThreshold) cache.Clear();
        Tensor<T>? rowMatrix = h == height ? null
            : (long)h * height > MaxCachedMatrixElements ? TransposedMatrix<T>(Bilinear(h, height))
            : cache.GetOrAdd((h, height), static k => TransposedMatrix<T>(Bilinear(k.Item1, k.Item2)));
        Tensor<T>? colMatrix = w == width ? null
            : (long)w * width > MaxCachedMatrixElements ? TransposedMatrix<T>(Bilinear(w, width))
            : cache.GetOrAdd((w, width), static k => TransposedMatrix<T>(Bilinear(k.Item1, k.Item2)));
        return ApplyCached(engine, x, rowMatrix, height, colMatrix, width);
    }

    /// <summary><c>nn.AdaptiveAvgPool2d(size)</c>.</summary>
    public static Tensor<T> AdaptiveAveragePool<T>(IEngine engine, Tensor<T> x, int size)
    {
        int h = x.Shape[2], w = x.Shape[3];
        if (h == size && w == size) return x;
        var cache = WeightMatrixCache<T>.AdaptiveAverage;
        if (cache.Count > MatrixCacheClearThreshold) cache.Clear();
        Tensor<T>? rowMatrix = h == size ? null
            : (long)h * size > MaxCachedMatrixElements ? TransposedMatrix<T>(AdaptiveAverage(h, size))
            : cache.GetOrAdd((h, size), static k => TransposedMatrix<T>(AdaptiveAverage(k.Item1, k.Item2)));
        Tensor<T>? colMatrix = w == size ? null
            : (long)w * size > MaxCachedMatrixElements ? TransposedMatrix<T>(AdaptiveAverage(w, size))
            : cache.GetOrAdd((w, size), static k => TransposedMatrix<T>(AdaptiveAverage(k.Item1, k.Item2)));
        return ApplyCached(engine, x, rowMatrix, size, colMatrix, size);
    }
}

/// <summary>An mmcv <c>ConvModule</c>: a bias-free convolution, BatchNorm and ReLU.</summary>
internal sealed record ConvModule<T>(ConvolutionalLayer<T> Conv, BatchNormalizationLayer<T> Norm)
{
    public static ConvModule<T> Create(Func<LayerBase<T>, LayerBase<T>> own, int inputs, int outputs, int kernel)
        => new((ConvolutionalLayer<T>)own(ConvolutionalLayer<T>.WithInputDepth(inputs, outputs, kernel, 1, padding: kernel / 2,
                initializationStrategy: new Initialization.ZeroInitializationStrategy<T>(), biasMode: Enums.BiasMode.Never)),
            (BatchNormalizationLayer<T>)own(new BatchNormalizationLayer<T>(outputs, 1e-5, 0.9)));

    public Tensor<T> Forward(IEngine engine, Tensor<T> x) => engine.ReLU(Norm.Forward(Conv.Forward(x)));

    /// <summary>mmcv's initialization: Kaiming-normal (fan-out, ReLU) convolution, BatchNorm scale 1 and shift 0.</summary>
    public void Initialize(Random random)
    {
        int k = Conv.KernelSize, outputs = Conv.OutputDepth;
        Conv.SetParameters(TorchParameters.Gaussian<T>(random, outputs * Conv.InputDepth * k * k, Math.Sqrt(2.0 / ((double)outputs * k * k))));
        TorchParameters.BatchNorm(Norm, Enumerable.Repeat(1.0, outputs).ToArray(), new double[outputs], new double[outputs],
            Enumerable.Repeat(1.0, outputs).ToArray());
    }

    public void Load(AiDotNet.ModelLoading.TorchTensorSource source, string name)
    {
        int k = Conv.KernelSize, outputs = Conv.OutputDepth;
        TorchParameters.Conv2d(Conv, source, $"{name}.conv.weight", new[] { outputs, Conv.InputDepth, k, k }, null);
        TorchParameters.BatchNorm(Norm, source, $"{name}.bn.", outputs);
    }
}

/// <summary>A 1×1 classifier convolution with a bias (mmseg's <c>conv_seg</c>), after dropout.</summary>
internal sealed class SegmentationClassifier<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;

    public SegmentationClassifier(IEngine engine, Func<LayerBase<T>, LayerBase<T>> own, int inputs, int classes, double dropout)
    {
        _constructionEngine = engine;
        Dropout = dropout;
        Conv = (ConvolutionalLayer<T>)own(ConvolutionalLayer<T>.WithInputDepth(inputs, classes, 1, 1, padding: 0,
            initializationStrategy: new Initialization.ZeroInitializationStrategy<T>()));
    }

    public ConvolutionalLayer<T> Conv { get; }
    public double Dropout { get; }

    public Tensor<T> Forward(Tensor<T> x, bool training, Random random)
    {
        if (training && Dropout > 0)
        {
            // nn.Dropout2d: whole channels.
            // A per-step draw, so a compiled training plan redraws it on every replay.
            var mask = AiDotNet.Training.CompiledStepRandom<T>.InvertedDropoutMask(new[] { x.Shape[0], x.Shape[1], 1, 1 }, random, Dropout);
            x = _engine.TensorMultiply(x, _engine.TensorBroadcastTo(mask, x.Shape.ToArray()));
        }
        return Conv.Forward(x);
    }

    /// <summary>mmseg's initialization: N(0, 0.01²) weight, zero bias.</summary>
    public void Initialize(Random random)
    {
        int classes = Conv.OutputDepth, inputs = Conv.InputDepth;
        var v = TorchParameters.Gaussian<T>(random, classes * inputs, 0.01);
        var full = new Vector<T>(classes * inputs + classes);
        for (int i = 0; i < v.Length; i++) full[i] = v[i];
        Conv.SetParameters(full);
    }

    public void Load(AiDotNet.ModelLoading.TorchTensorSource source, string name)
        => TorchParameters.Conv2d(Conv, source, $"{name}.weight", new[] { Conv.OutputDepth, Conv.InputDepth, 1, 1 }, $"{name}.bias");
}

/// <summary>
/// UPerNet's decode head (Xiao et al. 2018) as mmsegmentation's <c>UPerHead</c> builds it: a pyramid pooling module
/// on the coarsest input, lateral 1×1 convolutions on the others, a top-down path adding each coarser map, upsampled,
/// to the next finer one, 3×3 convolutions on the finer three, every level upsampled to the finest and concatenated,
/// a 3×3 fusion convolution, dropout and a 1×1 classifier.
/// </summary>
internal sealed class UPerNetHead<T>
{
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;

    public UPerNetHead(IEngine engine, List<LayerBase<T>> layers, int[] inputChannels, int channels, int classes,
        int[] poolScales, double dropout = 0.1)
    {
        _constructionEngine = engine;
        PoolScales = poolScales;
        LayerBase<T> Own(LayerBase<T> layer)
        {
            layers.Add(layer);
            return layer;
        }
        int last = inputChannels[^1];
        foreach (var _ in poolScales) PoolConvs.Add(ConvModule<T>.Create(Own, last, channels, 1));
        Bottleneck = ConvModule<T>.Create(Own, last + poolScales.Length * channels, channels, 3);
        for (int i = 0; i < inputChannels.Length - 1; i++) Laterals.Add(ConvModule<T>.Create(Own, inputChannels[i], channels, 1));
        for (int i = 0; i < inputChannels.Length - 1; i++) FpnConvs.Add(ConvModule<T>.Create(Own, channels, channels, 3));
        FpnBottleneck = ConvModule<T>.Create(Own, inputChannels.Length * channels, channels, 3);
        Classifier = new SegmentationClassifier<T>(engine, Own, channels, classes, dropout);
    }

    public int[] PoolScales { get; }
    public List<ConvModule<T>> PoolConvs { get; } = new();
    public ConvModule<T> Bottleneck { get; }
    public List<ConvModule<T>> Laterals { get; } = new();
    public List<ConvModule<T>> FpnConvs { get; } = new();
    public ConvModule<T> FpnBottleneck { get; }
    public SegmentationClassifier<T> Classifier { get; }

    /// <summary>The class logits at the finest input's resolution.</summary>
    public Tensor<T> Forward(IReadOnlyList<Tensor<T>> inputs, bool training, Random random)
    {
        var laterals = new List<Tensor<T>>();
        for (int i = 0; i < Laterals.Count; i++) laterals.Add(Laterals[i].Forward(_engine, inputs[i]));
        laterals.Add(PyramidPooling(inputs[^1]));
        for (int i = laterals.Count - 1; i > 0; i--)
            laterals[i - 1] = _engine.TensorAdd(laterals[i - 1],
                SpatialResampling.Resize(_engine, laterals[i], laterals[i - 1].Shape[2], laterals[i - 1].Shape[3]));
        var outputs = new List<Tensor<T>>();
        for (int i = 0; i < FpnConvs.Count; i++) outputs.Add(FpnConvs[i].Forward(_engine, laterals[i]));
        outputs.Add(laterals[^1]);
        int h = outputs[0].Shape[2], w = outputs[0].Shape[3];
        for (int i = 1; i < outputs.Count; i++) outputs[i] = SpatialResampling.Resize(_engine, outputs[i], h, w);
        var fused = FpnBottleneck.Forward(_engine, _engine.TensorConcatenate(outputs.ToArray(), 1));
        return Classifier.Forward(fused, training, random);
    }

    private Tensor<T> PyramidPooling(Tensor<T> x)
    {
        int h = x.Shape[2], w = x.Shape[3];
        var parts = new List<Tensor<T>> { x };
        for (int i = 0; i < PoolScales.Length; i++)
            parts.Add(SpatialResampling.Resize(_engine,
                PoolConvs[i].Forward(_engine, SpatialResampling.AdaptiveAveragePool(_engine, x, PoolScales[i])), h, w));
        return Bottleneck.Forward(_engine, _engine.TensorConcatenate(parts.ToArray(), 1));
    }

    public void Initialize(Random random)
    {
        foreach (var m in PoolConvs.Append(Bottleneck).Concat(Laterals).Concat(FpnConvs).Append(FpnBottleneck)) m.Initialize(random);
        Classifier.Initialize(random);
    }

    /// <summary>Loads an mmseg <c>UPerHead</c> state dict under <paramref name="prefix"/>.</summary>
    public void Load(AiDotNet.ModelLoading.TorchTensorSource source, string prefix)
    {
        for (int i = 0; i < PoolConvs.Count; i++) PoolConvs[i].Load(source, $"{prefix}.psp_modules.{i}.1");
        Bottleneck.Load(source, $"{prefix}.bottleneck");
        for (int i = 0; i < Laterals.Count; i++) Laterals[i].Load(source, $"{prefix}.lateral_convs.{i}");
        for (int i = 0; i < FpnConvs.Count; i++) FpnConvs[i].Load(source, $"{prefix}.fpn_convs.{i}");
        FpnBottleneck.Load(source, $"{prefix}.fpn_bottleneck");
        Classifier.Load(source, $"{prefix}.conv_seg");
    }
}

/// <summary>mmsegmentation's <c>FCNHead</c> with one 3×3 ConvModule and no input concatenation: the auxiliary head.</summary>
internal sealed class FcnHead<T>
{
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;

    public FcnHead(IEngine engine, List<LayerBase<T>> layers, int inputChannels, int channels, int classes, double dropout = 0.1)
    {
        _constructionEngine = engine;
        LayerBase<T> Own(LayerBase<T> layer)
        {
            layers.Add(layer);
            return layer;
        }
        Conv = ConvModule<T>.Create(Own, inputChannels, channels, 3);
        Classifier = new SegmentationClassifier<T>(engine, Own, channels, classes, dropout);
    }

    public ConvModule<T> Conv { get; }
    public SegmentationClassifier<T> Classifier { get; }

    public Tensor<T> Forward(Tensor<T> x, bool training, Random random) => Classifier.Forward(Conv.Forward(_engine, x), training, random);

    public void Initialize(Random random)
    {
        Conv.Initialize(random);
        Classifier.Initialize(random);
    }

    public void Load(AiDotNet.ModelLoading.TorchTensorSource source, string prefix)
    {
        Conv.Load(source, $"{prefix}.convs.0");
        Classifier.Load(source, $"{prefix}.conv_seg");
    }
}
