using System.Buffers;
using System.Runtime.InteropServices;
using AiDotNet.Enums;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;
using Lanes = System.Numerics.Vector<double>;

namespace AiDotNet.NeuralNetworks.Layers.SSM;

/// <summary>
/// S4's kernel K[h, l] = C_h A'_h^l B'_h and its causal convolution on the CPU, each with one tape entry.
/// </summary>
/// <remarks>
/// <para>
/// The kernel is computed one channel at a time. Every channel's state matrix is small (N x N), so a tape entry per batched operation spends most of a training step on
/// copying H x N x N intermediates that no longer fit a core's cache. Here a channel's whole computation, forward and
/// backward, stays in one small workspace, and the tape holds a single entry. The backward pass recomputes the channel's
/// forward values instead of keeping them, which costs less than reading them back from memory.
/// </para>
/// <para>
/// With m columns, K[i m + j] = (C P^i)(A'^j B') for P = A'^m, which repeated squaring gives. The gradient runs these
/// recursions in reverse. Arithmetic is in double precision for every numeric type.
/// </para>
/// </remarks>
internal static class S4CpuOperations
{
    // Taylor degree of the zero-order-hold matrix exponential once the argument is scaled to norm <= 1/2:
    // the truncation error is below 0.5^13 / 13! ~ 2e-14, under double precision.
    internal const int ExponentialTaylorDegree = 12;

    /// <summary>
    /// Computes the kernel [H, L] of A = A_N - P^T P and records its gradient on the active tape.
    /// </summary>
    /// <param name="normal">A_N, [H, N, N].</param>
    /// <param name="lowRank">P, [H, r, N], or null for A = A_N.</param>
    /// <param name="input">B, [H, N].</param>
    /// <param name="output">C, [H, N].</param>
    /// <param name="logStep">log(dt), [H].</param>
    /// <param name="discretization">Bilinear or zero-order hold.</param>
    /// <param name="length">The number of kernel values L.</param>
    /// <param name="withEngine">The same kernel from the same tensors in engine operations, which a backward pass that must
    /// itself be differentiable goes through.</param>
    public static Tensor<T> Compute<T>(Tensor<T> normal, Tensor<T>? lowRank, Tensor<T> input, Tensor<T> output,
        Tensor<T> logStep, S4Discretization discretization, int length, Func<Tensor<T>> withEngine)
    {
        var plan = new Plan(input.Shape[0], input.Shape[1], lowRank?.Shape[1] ?? 0, length, discretization);
        Tensor<T>[] inputs = lowRank is null ? [normal, input, output, logStep] : [normal, input, output, logStep, lowRank];

        var values = Read(inputs);
        var kernel = new double[plan.Channels * length];
        plan.Run(values, kernel, kernelGradient: null, gradients: null);
        var result = Write<T>(kernel, [plan.Channels, length]);

        DifferentiableOps.RecordIfActive("S4Kernel", result, inputs, (gradOutput, sources, _, _, engine, grads) =>
        {
            if (BackwardFunctions<T>.TryCompositeBackward(gradOutput, sources, engine, grads, _ => withEngine())) return;
            var gradients = Array.ConvertAll(sources, source => new double[source.Length]);
            plan.Run(Read(sources), kernel: null, ToDoubles(gradOutput), gradients);
            for (int i = 0; i < sources.Length; i++)
                DifferentiableOps.AccumulateGrad(grads, sources[i], Write<T>(gradients[i], (int[])sources[i]._shape.Clone()), engine);
        });
        return result;
    }

    private static double[][] Read<T>(Tensor<T>[] tensors) => Array.ConvertAll(tensors, ToDoubles);

    private static double[] ToDoubles<T>(Tensor<T> tensor)
    {
        var values = tensor.ToArray();
        return values as double[] ?? ConversionsHelper.ToDoubles<T>(values);
    }

    private static Tensor<T> Write<T>(double[] values, int[] shape)
    {
        if (values is T[] same) return new Tensor<T>(same, shape);
        var result = new T[values.Length];
        ConversionsHelper.FromDoubles<T>(values, result);
        return new Tensor<T>(result, shape);
    }

    /// <summary>
    /// The causal convolution y[b, h, t] = sum over j &lt;= t of K[h, j] u[b, h, t - j] as a product of spectra, with one tape
    /// entry whose backward pass is the matching correlations.
    /// </summary>
    /// <param name="engine">The engine whose Fourier transforms are used.</param>
    /// <param name="signal">u, [B, H, L].</param>
    /// <param name="kernel">K, [H, L].</param>
    /// <param name="size">The transform length, at least 2L - 1 so that the circular convolution does not wrap.</param>
    /// <param name="withEngine">The same convolution of the same tensors in engine operations, which a backward pass that
    /// must itself be differentiable goes through.</param>
    public static Tensor<T> CausalConvolution<T>(IEngine engine, Tensor<T> signal, Tensor<T> kernel, int size,
        Func<Tensor<T>> withEngine)
    {
        int batch = signal.Shape[0], channels = signal.Shape[1], length = signal.Shape[2];
        int width = 2 * (size / 2 + 1);                                                       // interleaved bins
        double[] signalSpectrum, kernelSpectrum;
        Tensor<T> result;
        using (new NoGradScope<T>())
        {
            signalSpectrum = Spectrum(engine, signal, size);
            kernelSpectrum = Spectrum(engine, kernel, size);
            var product = new double[batch * channels * width];
            for (int b = 0; b < batch; b++)
                AddProduct(signalSpectrum.AsSpan(b * channels * width, channels * width), kernelSpectrum, 1.0,
                    product.AsSpan(b * channels * width, channels * width));
            result = engine.IRFFT(Write<T>(product, [batch, channels, width]), length);
        }

        DifferentiableOps.RecordIfActive("S4CausalConvolution", result, [signal, kernel], (gradOutput, inputs, _, _, eng, grads) =>
        {
            if (BackwardFunctions<T>.TryCompositeBackward(gradOutput, inputs, eng, grads, _ => withEngine())) return;
            var spectrum = Spectrum(eng, gradOutput, size);
            var signalGradient = new double[spectrum.Length];
            var kernelGradient = new double[channels * width];
            for (int b = 0; b < batch; b++)
            {
                var gradient = spectrum.AsSpan(b * channels * width, channels * width);
                AddProduct(gradient, kernelSpectrum, -1.0, signalGradient.AsSpan(b * channels * width, channels * width));
                AddProduct(gradient, signalSpectrum.AsSpan(b * channels * width, channels * width), -1.0, kernelGradient);
            }

            DifferentiableOps.AccumulateGrad(grads, inputs[0], eng.IRFFT(Write<T>(signalGradient, [batch, channels, width]), length), eng);
            DifferentiableOps.AccumulateGrad(grads, inputs[1], eng.IRFFT(Write<T>(kernelGradient, [channels, width]), length), eng);
        });
        return result;
    }

    // The transform of x padded with zeros to size, as interleaved real and imaginary parts.
    private static double[] Spectrum<T>(IEngine engine, Tensor<T> x, int size)
    {
        int length = x.Shape[x.Rank - 1];
        var values = x.ToArray();
        var shape = (int[])x._shape.Clone();
        shape[shape.Length - 1] = size;
        var padded = new T[values.Length / length * size];
        for (int row = 0; row * length < values.Length; row++) Array.Copy(values, row * length, padded, row * size, length);
        return ToDoubles(engine.RFFT(new Tensor<T>(padded, shape)));
    }

    // target += x y for interleaved complex values, or x conj(y) for sign -1.
    private static void AddProduct(ReadOnlySpan<double> x, ReadOnlySpan<double> y, double sign, Span<double> target)
    {
        for (int i = 0; i + 1 < target.Length; i += 2)
        {
            double yImaginary = sign * y[i + 1];
            target[i] += x[i] * y[i] - x[i + 1] * yImaginary;
            target[i + 1] += x[i] * yImaginary + x[i + 1] * y[i];
        }
    }

    private sealed class Plan
    {
        private readonly int _n;
        private readonly int _rank;
        private readonly int _length;
        private readonly int _columns;
        private readonly int _rows;
        private readonly int _squarings;
        private readonly S4Discretization _discretization;

        public Plan(int channels, int stateDimension, int rank, int length, S4Discretization discretization)
        {
            Channels = channels;
            _n = stateDimension;
            _rank = rank;
            _length = length;
            _discretization = discretization;
            _columns = 1;
            while ((long)_columns * _columns < length) { _columns *= 2; _squarings++; }
            _rows = (length + _columns - 1) / _columns;
            if (_rows == 1) _squarings = 0;
        }

        public int Channels { get; }

        // Inputs and gradients are ordered A_N, B, C, log(dt) and, with a correction, P.
        public void Run(double[][] inputs, double[]? kernel, double[]? kernelGradient, double[][]? gradients)
        {
            long cube = (long)_n * _n * _n;
            CpuParallelSettings.ParallelForOrSerial(0, Channels, Channels * cube * (kernelGradient is null ? 8 : 26),
                channel => RunChannel(channel, inputs, kernel, kernelGradient, gradients));
        }

        private void RunChannel(int channel, double[][] inputs, double[]? kernel, double[]? kernelGradient, double[][]? gradients)
        {
            int n = _n, square = n * n, m = _columns;
            var b = inputs[1].AsSpan(channel * n, n);
            var c = inputs[2].AsSpan(channel * n, n);
            double step = Math.Exp(inputs[3][channel]);
            var p = _rank > 0 ? inputs[4].AsSpan(channel * _rank * n, _rank * n) : default;

            using var state = new Workspace(square);
            var a = state.Take(square);
            inputs[0].AsSpan(channel * square, square).CopyTo(a);
            for (int r = 0; r < _rank; r++)
            {
                var row = p.Slice(r * n, n);
                for (int i = 0; i < n; i++) AddScaled(a.Slice(i * n, n), row, -row[i]);
            }

            // Discretization. powers[k] = A'^(2^k), each [N, N]; right[j] = A'^j B', left[i] = C P^i, both stored by rows.
            using var body = new Workspace((_squarings + 1) * square + (m + _rows) * n);
            var powers = body.Take((_squarings + 1) * square);
            var right = body.Take(m * n);
            var left = body.Take(_rows * n);
            var discreteA = powers.Slice(0, square);
            using var discretization = _discretization == S4Discretization.ZOH
                ? HoldWorkspace(a, b, step, out int holdSquarings)
                : BilinearWorkspace(out holdSquarings);
            var held = discretization.Take(discretization.Length);
            if (_discretization == S4Discretization.ZOH) Hold(held, a, b, step, holdSquarings, discreteA, right.Slice(0, n));
            else Bilinear(held, a, b, step, discreteA, right.Slice(0, n));

            for (int k = 0; k < _squarings; k++)
            {
                var from = powers.Slice(k * square, square);
                Multiply(from, n, 1, from, powers.Slice((k + 1) * square, square), n, n, n);
            }

            var power = powers.Slice(_squarings * square, square);
            for (int j = 1; j < m; j++) MatrixTimesVector(discreteA, right.Slice((j - 1) * n, n), right.Slice(j * n, n));
            c.CopyTo(left);
            for (int i = 1; i < _rows; i++)
                Multiply(left.Slice((i - 1) * n, n), n, 1, power, left.Slice(i * n, n), 1, n, n);

            if (kernel is not null)
            {
                var target = kernel.AsSpan(channel * _length, _length);
                for (int i = 0; i < _rows; i++)
                {
                    int count = Math.Min(m, _length - i * m);
                    MatrixTimesVector(right.Slice(0, count * n), left.Slice(i * n, n), target.Slice(i * m, count));
                }
            }

            if (kernelGradient is null || gradients is null) return;

            // The last row of blocks may be partial; its missing values have no gradient.
            using var reverse = new Workspace(_rows * m + (_rows + m + 1) * n + 4 * square);
            var g = reverse.Take(_rows * m);
            g.Clear();
            kernelGradient.AsSpan(channel * _length, _length).CopyTo(g);
            var leftGradient = reverse.Take(_rows * n);
            var rightGradient = reverse.Take(m * n);
            var gradient = reverse.Take(square);
            var next = reverse.Take(square);
            var transposed = reverse.Take(square);
            var stateGradient = reverse.Take(square);
            Multiply(g, m, 1, right, leftGradient, _rows, m, n);
            Multiply(g, 1, m, left, rightGradient, m, _rows, n);

            // left[i + 1] = left[i] P
            var carried = reverse.Take(n);
            for (int i = _rows - 2; i >= 0; i--)
            {
                MatrixTimesVector(power, leftGradient.Slice((i + 1) * n, n), carried);
                AddScaled(leftGradient.Slice(i * n, n), carried, 1.0);
            }

            leftGradient.Slice(0, n).CopyTo(gradients[2].AsSpan(channel * n, n));
            Multiply(left, 1, n, leftGradient.Slice(_rows > 1 ? n : 0), gradient, n, _rows - 1, n);

            // powers[k + 1] = powers[k] powers[k]
            for (int k = _squarings - 1; k >= 0; k--)
            {
                var from = powers.Slice(k * square, square);
                Transpose(from, transposed, n, n);
                Multiply(gradient, n, 1, transposed, next, n, n, n);
                Multiply(transposed, n, 1, gradient, next, n, n, n, accumulate: true);
                next.CopyTo(gradient);
            }

            // right[j + 1] = A' right[j], so the gradient of right[j] gains A'^T times that of right[j + 1].
            for (int j = m - 2; j >= 0; j--)
                Multiply(rightGradient.Slice((j + 1) * n, n), n, 1, discreteA, rightGradient.Slice(j * n, n), 1, n, n, accumulate: true);

            Multiply(rightGradient.Slice(m > 1 ? n : 0), 1, n, right, gradient, n, m - 1, n, accumulate: true);

            var inputGradient = gradients[1].AsSpan(channel * n, n);
            double logStepGradient = _discretization == S4Discretization.ZOH
                ? HoldGradient(held, holdSquarings, gradient, rightGradient.Slice(0, n), step, stateGradient, inputGradient)
                : BilinearGradient(held, a, b, step, gradient, rightGradient.Slice(0, n), right.Slice(0, n), next, transposed,
                    stateGradient, inputGradient);
            gradients[3][channel] = logStepGradient;
            stateGradient.CopyTo(gradients[0].AsSpan(channel * square, square));

            // A = A_N - P^T P gives dP = -P (dA + dA^T).
            if (_rank > 0)
            {
                var correction = gradients[4].AsSpan(channel * _rank * n, _rank * n);
                Transpose(stateGradient, transposed, n, n);
                AddScaled(transposed, stateGradient, 1.0);
                Multiply(p, n, 1, transposed, correction, _rank, n, n);
                for (int i = 0; i < correction.Length; i++) correction[i] = -correction[i];
            }
        }

        // Bilinear (Tustin): with V = (I - dt/2 A)^-1, A' = V (I + dt/2 A) = 2V - I and B' = dt V B.
        private Workspace BilinearWorkspace(out int squarings)
        {
            squarings = 0;
            return new Workspace(3 * _n * _n);
        }

        private void Bilinear(Span<double> held, ReadOnlySpan<double> a, ReadOnlySpan<double> b, double step,
            Span<double> discreteA, Span<double> discreteB)
        {
            int n = _n;
            var inverse = held.Slice(0, n * n);
            var system = held.Slice(n * n, 2 * n * n);
            system.Clear();
            for (int i = 0; i < n; i++)
            {
                var row = system.Slice(2 * i * n, 2 * n);
                AddScaled(row.Slice(0, n), a.Slice(i * n, n), -0.5 * step);
                row[i] += 1.0;
                row[n + i] = 1.0;
            }

            Invert(system, inverse, n);
            MatrixTimesVector(inverse, b, discreteB);
            for (int i = 0; i < n; i++) discreteB[i] *= step;
            for (int i = 0; i < discreteA.Length; i++) discreteA[i] = 2.0 * inverse[i];
            for (int i = 0; i < n; i++) discreteA[i * n + i] -= 1.0;
        }

        // dV = 2 dA' + dt dB' B^T, then d(I - dt/2 A) = -V^T dV V^T. Returns the gradient of log(dt).
        private double BilinearGradient(ReadOnlySpan<double> held, ReadOnlySpan<double> a, ReadOnlySpan<double> b, double step,
            Span<double> discreteAGradient, ReadOnlySpan<double> discreteBGradient, ReadOnlySpan<double> discreteB,
            Span<double> scratch, Span<double> transposed, Span<double> stateGradient, Span<double> inputGradient)
        {
            int n = _n;
            Transpose(held.Slice(0, n * n), transposed, n, n);
            for (int i = 0; i < n; i++)
            {
                var row = discreteAGradient.Slice(i * n, n);
                AddScaled(row, row, 1.0);
                AddScaled(row, b, step * discreteBGradient[i]);
            }

            Multiply(transposed, n, 1, discreteAGradient, scratch, n, n, n);
            Multiply(scratch, n, 1, transposed, stateGradient, n, n, n);
            for (int i = 0; i < stateGradient.Length; i++) stateGradient[i] *= 0.5 * step;
            MatrixTimesVector(transposed, discreteBGradient, inputGradient);
            for (int i = 0; i < n; i++) inputGradient[i] *= step;
            return Dot(stateGradient, a) + Dot(discreteBGradient, discreteB);
        }

        // Zero-order hold through Van Loan's block exponential: exp(dt [[A, B], [0, 0]]) = [[A', B'], [0, 1]], by scaling and
        // squaring a Taylor series in Horner form, E_j = I + X E_(j+1) / j. Layout: X, E_1 .. E_d, then the squarings of E_1.
        private Workspace HoldWorkspace(ReadOnlySpan<double> a, ReadOnlySpan<double> b, double step, out int squarings)
        {
            int n = _n;
            using var sums = new Workspace(n + 1);
            var columns = sums.Take(n + 1);
            columns.Clear();
            for (int i = 0; i < n; i++)
            {
                for (int j = 0; j < n; j++) columns[j] += Math.Abs(a[i * n + j]);
                columns[n] += Math.Abs(b[i]);
            }

            double norm = 0;
            for (int j = 0; j <= n; j++) norm = Math.Max(norm, step * columns[j]);
            squarings = norm > 0.5 && norm <= double.MaxValue ? (int)Math.Ceiling(Math.Log(norm / 0.5, 2.0)) : 0;
            return new Workspace((ExponentialTaylorDegree + squarings + 1) * (n + 1) * (n + 1));
        }

        private void Hold(Span<double> held, ReadOnlySpan<double> a, ReadOnlySpan<double> b, double step, int squarings,
            Span<double> discreteA, Span<double> discreteB)
        {
            int n = _n, q = n + 1, square = q * q;
            var x = held.Slice(0, square);
            double scale = step * Math.Pow(2.0, -squarings);
            x.Clear();
            for (int i = 0; i < n; i++)
            {
                AddScaled(x.Slice(i * q, n), a.Slice(i * n, n), scale);
                x[i * q + n] = scale * b[i];
            }

            var last = held.Slice(ExponentialTaylorDegree * square, square);
            for (int i = 0; i < square; i++) last[i] = x[i] / ExponentialTaylorDegree;
            for (int i = 0; i < q; i++) last[i * q + i] += 1.0;
            for (int j = ExponentialTaylorDegree - 1; j >= 1; j--)
            {
                var term = held.Slice(j * square, square);
                Multiply(x, q, 1, held.Slice((j + 1) * square, square), term, q, q, q);
                for (int i = 0; i < square; i++) term[i] /= j;
                for (int i = 0; i < q; i++) term[i * q + i] += 1.0;
            }

            var result = held.Slice(square, square);
            for (int s = 0; s < squarings; s++)
            {
                var to = held.Slice((ExponentialTaylorDegree + 1 + s) * square, square);
                Multiply(result, q, 1, result, to, q, q, q);
                result = to;
            }

            for (int i = 0; i < n; i++)
            {
                result.Slice(i * q, n).CopyTo(discreteA.Slice(i * n, n));
                discreteB[i] = result[i * q + n];
            }
        }

        private double HoldGradient(ReadOnlySpan<double> held, int squarings, ReadOnlySpan<double> discreteAGradient,
            ReadOnlySpan<double> discreteBGradient, double step, Span<double> stateGradient, Span<double> inputGradient)
        {
            int n = _n, q = n + 1, square = q * q;
            using var workspace = new Workspace(4 * square);
            var gradient = workspace.Take(square);
            var next = workspace.Take(square);
            var transposed = workspace.Take(square);
            var argument = workspace.Take(square);
            gradient.Clear();
            for (int i = 0; i < n; i++)
            {
                discreteAGradient.Slice(i * n, n).CopyTo(gradient.Slice(i * q, n));
                gradient[i * q + n] = discreteBGradient[i];
            }

            for (int s = squarings - 1; s >= 0; s--)
            {
                Transpose(held.Slice((s == 0 ? 1 : ExponentialTaylorDegree + s) * square, square), transposed, q, q);
                Multiply(gradient, q, 1, transposed, next, q, q, q);
                Multiply(transposed, q, 1, gradient, next, q, q, q, accumulate: true);
                next.CopyTo(gradient);
            }

            var x = held.Slice(0, square);
            argument.Clear();
            for (int j = 1; j < ExponentialTaylorDegree; j++)
            {
                for (int i = 0; i < square; i++) gradient[i] /= j;
                Transpose(held.Slice((j + 1) * square, square), transposed, q, q);
                Multiply(gradient, q, 1, transposed, argument, q, q, q, accumulate: true);
                Multiply(x, 1, q, gradient, next, q, q, q);
                next.CopyTo(gradient);
            }

            AddScaled(argument, gradient, 1.0 / ExponentialTaylorDegree);
            double scale = step * Math.Pow(2.0, -squarings), logStepGradient = 0;
            for (int i = 0; i < n; i++)
            {
                logStepGradient += Dot(argument.Slice(i * q, q), x.Slice(i * q, q));
                for (int j = 0; j < n; j++) stateGradient[i * n + j] = scale * argument[i * q + j];
                inputGradient[i] = scale * argument[i * q + n];
            }

            return logStepGradient;
        }
    }

    // Gauss-Jordan elimination with partial pivoting of [M | I], [N, 2N]. A singular M gives non-finite values.
    private static void Invert(Span<double> system, Span<double> inverse, int n)
    {
        int width = 2 * n;
        for (int column = 0; column < n; column++)
        {
            int pivot = column;
            for (int i = column + 1; i < n; i++)
                if (Math.Abs(system[i * width + column]) > Math.Abs(system[pivot * width + column])) pivot = i;

            // Columns before this one are finished, and those right of N + column can only be filled by a row exchange.
            var row = system.Slice(column * width + column, width - column);
            if (pivot != column)
            {
                var other = system.Slice(pivot * width + column, width - column);
                for (int j = 0; j < row.Length; j++) (row[j], other[j]) = (other[j], row[j]);
            }

            double scale = 1.0 / row[0];
            for (int j = 0; j < row.Length; j++) row[j] *= scale;
            for (int i = 0; i < n; i++)
                if (i != column) AddScaled(system.Slice(i * width + column, width - column), row, -system[i * width + column]);
        }

        for (int i = 0; i < n; i++) system.Slice(i * width + n, n).CopyTo(inverse.Slice(i * n, n));
    }

    // target = left right for left[i, k] at i * rowStride + k * columnStride, so a transposed left factor needs no copy.
    private static void Multiply(ReadOnlySpan<double> left, int rowStride, int columnStride, ReadOnlySpan<double> right,
        Span<double> target, int rows, int inner, int columns, bool accumulate = false)
    {
        for (int i = 0; i < rows; i++)
        {
            var row = target.Slice(i * columns, columns);
            if (!accumulate) row.Clear();
            var wide = MemoryMarshal.Cast<double, Lanes>(row);
            int k = 0;
            for (; k + 4 <= inner; k += 4)
            {
                double x0 = left[i * rowStride + k * columnStride], x1 = left[i * rowStride + (k + 1) * columnStride];
                double x2 = left[i * rowStride + (k + 2) * columnStride], x3 = left[i * rowStride + (k + 3) * columnStride];
                var r0 = right.Slice(k * columns, columns);
                var r1 = right.Slice((k + 1) * columns, columns);
                var r2 = right.Slice((k + 2) * columns, columns);
                var r3 = right.Slice((k + 3) * columns, columns);
                var w0 = MemoryMarshal.Cast<double, Lanes>(r0);
                var w1 = MemoryMarshal.Cast<double, Lanes>(r1);
                var w2 = MemoryMarshal.Cast<double, Lanes>(r2);
                var w3 = MemoryMarshal.Cast<double, Lanes>(r3);
                Lanes v0 = new(x0), v1 = new(x1), v2 = new(x2), v3 = new(x3);
                for (int j = 0; j < wide.Length; j++) wide[j] += v0 * w0[j] + v1 * w1[j] + (v2 * w2[j] + v3 * w3[j]);
                for (int j = wide.Length * Lanes.Count; j < columns; j++)
                    row[j] += x0 * r0[j] + x1 * r1[j] + (x2 * r2[j] + x3 * r3[j]);
            }

            for (; k < inner; k++) AddScaled(row, right.Slice(k * columns, columns), left[i * rowStride + k * columnStride]);
        }
    }

    private static void MatrixTimesVector(ReadOnlySpan<double> matrix, ReadOnlySpan<double> vector, Span<double> target)
    {
        for (int i = 0; i < target.Length; i++) target[i] = Dot(matrix.Slice(i * vector.Length, vector.Length), vector);
    }

    private static double Dot(ReadOnlySpan<double> x, ReadOnlySpan<double> y)
    {
        var wideX = MemoryMarshal.Cast<double, Lanes>(x);
        var wideY = MemoryMarshal.Cast<double, Lanes>(y);
        Lanes sum0 = Lanes.Zero, sum1 = Lanes.Zero;
        int j = 0;
        for (; j + 2 <= wideX.Length; j += 2)
        {
            sum0 += wideX[j] * wideY[j];
            sum1 += wideX[j + 1] * wideY[j + 1];
        }

        for (; j < wideX.Length; j++) sum0 += wideX[j] * wideY[j];
        double total = System.Numerics.Vector.Dot(sum0 + sum1, Lanes.One);
        for (int i = wideX.Length * Lanes.Count; i < x.Length; i++) total += x[i] * y[i];
        return total;
    }

    private static void AddScaled(Span<double> target, ReadOnlySpan<double> source, double scale)
    {
        var wideTarget = MemoryMarshal.Cast<double, Lanes>(target);
        var wideSource = MemoryMarshal.Cast<double, Lanes>(source);
        var factor = new Lanes(scale);
        for (int j = 0; j < wideTarget.Length; j++) wideTarget[j] += factor * wideSource[j];
        for (int j = wideTarget.Length * Lanes.Count; j < target.Length; j++) target[j] += scale * source[j];
    }

    private static void Transpose(ReadOnlySpan<double> source, Span<double> target, int rows, int columns)
    {
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < columns; j++) target[j * rows + i] = source[i * columns + j];
    }

    // A pooled block handed out front to back. Its contents are not cleared.
    private sealed class Workspace : IDisposable
    {
        private readonly double[] _values;
        private int _used;

        public Workspace(int length)
        {
            Length = length;
            _values = ArrayPool<double>.Shared.Rent(length);
            _used = 0;
        }

        public int Length { get; }

        public Span<double> Take(int length)
        {
            var block = _values.AsSpan(_used, length);
            _used += length;
            return block;
        }

        public void Dispose() => ArrayPool<double>.Shared.Return(_values);
    }
}
