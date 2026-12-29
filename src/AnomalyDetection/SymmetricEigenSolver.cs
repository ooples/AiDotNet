using System.Buffers;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Helpers;
using Lanes = System.Numerics.Vector<double>;

namespace AiDotNet.AnomalyDetection;

/// <summary>
/// All eigenvalues of a symmetric matrix, and as many eigenvectors as are asked for.
/// </summary>
/// <remarks>
/// Householder reduction to a tridiagonal matrix, then the implicit QL iteration (EISPACK's tred2 and tql2). Both work on
/// whole rows, split over threads in a way that does not change the result. The library's general solver uses Jacobi
/// rotations, which take minutes on a few thousand rows.
/// </remarks>
internal sealed class SymmetricEigenSolver
{
    private const double Epsilon = 2.220446049250313e-16;
    private const int MaxIterations = 60;
    private const int PanelSize = 32;
    private const int Parts = 8;
    private const long SerialWork = 1 << 19;
    // Rotations collected before they are applied
    private const int RotationBatch = 1 << 15;
    // Vectors transformed back together, and the columns of a pass over them, so that a pass stays in cache
    private const int VectorGroup = 16;
    private const int BlockColumns = 256;

    private readonly int _n;
    private readonly double[] _diagonal;
    private readonly double[] _offDiagonal;
    // Reflector k acts on the entries from k + 1 on: x - scale (v'x) v
    private readonly double[][] _reflectors;
    private readonly double[] _reflectorScales;
    // The eigenvectors of the tridiagonal matrix, one per row
    private readonly double[] _rows;
    private readonly int[] _order;

    /// <summary>Decomposes a matrix given row by row; only its symmetric part should be non-zero.</summary>
    internal SymmetricEigenSolver(double[] matrix, int n)
    {
        _n = n;
        _diagonal = new double[n];
        _offDiagonal = new double[n];
        _reflectors = new double[Math.Max(0, n - 2)][];
        _reflectorScales = new double[Math.Max(0, n - 2)];
        _rows = new double[checked(n * n)];
        for (int i = 0; i < n; i++) _rows[i * n + i] = 1.0;

        Reduce((double[])matrix.Clone());
        Iterate();
        _order = Enumerable.Range(0, n).OrderByDescending(i => _diagonal[i]).ToArray();
        Values = _order.Select(i => _diagonal[i]).ToArray();
    }

    /// <summary>The eigenvalues in descending order.</summary>
    internal double[] Values { get; }

    /// <summary>The unit eigenvectors of the <paramref name="count"/> largest eigenvalues, one per row.</summary>
    internal double[] Vectors(int count)
    {
        var cancellation = BuildCancellation.Token;
        cancellation.ThrowIfCancellationRequested();
        var result = new double[checked(count * _n)];
        // Reflectors first .. first + size - 1 together are 1 - V' T V with V holding one reflector per row
        int panels = (_reflectors.Length + PanelSize - 1) / PanelSize;
        var factors = new double[panels][];
        CpuParallelSettings.ParallelForOrSerial(0, panels, (long)panels * PanelSize * PanelSize * _n, p =>
        {
            cancellation.ThrowIfCancellationRequested();
            factors[p] = PanelFactor(p * PanelSize);
        });
        CpuParallelSettings.ParallelForOrSerial(0, (count + VectorGroup - 1) / VectorGroup, 4L * count * _n * _n, group =>
        {
            cancellation.ThrowIfCancellationRequested();
            int from = group * VectorGroup;
            int to = Math.Min(count, from + VectorGroup);
            for (int c = from; c < to; c++) Array.Copy(_rows, _order[c] * _n, result, c * _n, _n);
            var along = new double[VectorGroup * PanelSize];
            for (int p = panels - 1; p >= 0; p--) ApplyPanel(p * PanelSize, factors[p], result, from, to, along);
        });
        return result;
    }

    private int SizeOfPanel(int first) => Math.Min(PanelSize, _reflectors.Length - first);

    // The upper triangular matrix T of a panel
    private double[] PanelFactor(int first)
    {
        int size = SizeOfPanel(first);
        var factor = new double[PanelSize * PanelSize];
        var products = new double[size];
        for (int j = 0; j < size; j++)
        {
            int start = first + j + 1;
            double scale = _reflectorScales[first + j];
            for (int i = 0; i < j; i++) products[i] = Dot(_reflectors[first + i], start, _reflectors[first + j], start, _n - start);
            for (int i = 0; i < j; i++)
            {
                double sum = 0.0;
                for (int m = i; m < j; m++) sum += factor[i * PanelSize + m] * products[m];
                factor[i * PanelSize + j] = -scale * sum;
            }

            factor[j * PanelSize + j] = scale;
        }

        return factor;
    }

    // Applies a panel of reflectors to the vectors `from` .. `to` - 1
    private void ApplyPanel(int first, double[] factor, double[] vectors, int from, int to, double[] along)
    {
        int size = SizeOfPanel(first);
        Array.Clear(along, 0, along.Length);
        for (int start = first + 1; start < _n; start += BlockColumns)
        {
            int length = Math.Min(BlockColumns, _n - start);
            for (int c = from; c < to; c++)
            {
                int target = (c - from) * PanelSize;
                int j = 0;
                for (; j <= size - 4; j += 4) FourDots(vectors, c * _n + start, first + j, start, length, along, target + j);
                for (; j < size; j++) along[target + j] += Dot(_reflectors[first + j], start, vectors, c * _n + start, length);
            }
        }

        for (int c = 0; c < to - from; c++)
        {
            for (int i = 0; i < size; i++)
            {
                double sum = 0.0;
                for (int j = i; j < size; j++) sum += factor[i * PanelSize + j] * along[c * PanelSize + j];
                along[c * PanelSize + i] = -sum;
            }
        }

        for (int start = first + 1; start < _n; start += BlockColumns)
        {
            int length = Math.Min(BlockColumns, _n - start);
            for (int c = from; c < to; c++)
            {
                int source = (c - from) * PanelSize;
                int j = 0;
                for (; j <= size - 4; j += 4) AddFourScaled(vectors, c * _n + start, first + j, start, length, along, source + j);
                for (; j < size; j++) AddScaled(vectors, c * _n + start, _reflectors[first + j], start, along[source + j], length);
            }
        }
    }

    // Adds the dot products of part of a vector with four reflectors to `sums`
    private void FourDots(double[] vectors, int offset, int reflector, int start, int length, double[] sums, int target)
    {
        double[] a = _reflectors[reflector], b = _reflectors[reflector + 1], c = _reflectors[reflector + 2], d = _reflectors[reflector + 3];
        Lanes sumA = Lanes.Zero, sumB = Lanes.Zero, sumC = Lanes.Zero, sumD = Lanes.Zero;
        int j = 0;
        for (; j <= length - Lanes.Count; j += Lanes.Count)
        {
            var x = new Lanes(vectors, offset + j);
            sumA += x * new Lanes(a, start + j);
            sumB += x * new Lanes(b, start + j);
            sumC += x * new Lanes(c, start + j);
            sumD += x * new Lanes(d, start + j);
        }

        double restA = 0.0, restB = 0.0, restC = 0.0, restD = 0.0;
        for (; j < length; j++)
        {
            double x = vectors[offset + j];
            restA += x * a[start + j];
            restB += x * b[start + j];
            restC += x * c[start + j];
            restD += x * d[start + j];
        }

        sums[target] += restA + System.Numerics.Vector.Dot(sumA, Lanes.One);
        sums[target + 1] += restB + System.Numerics.Vector.Dot(sumB, Lanes.One);
        sums[target + 2] += restC + System.Numerics.Vector.Dot(sumC, Lanes.One);
        sums[target + 3] += restD + System.Numerics.Vector.Dot(sumD, Lanes.One);
    }

    // Adds four reflectors, each times its factor, to part of a vector
    private void AddFourScaled(double[] vectors, int offset, int reflector, int start, int length, double[] factors, int source)
    {
        double[] a = _reflectors[reflector], b = _reflectors[reflector + 1], c = _reflectors[reflector + 2], d = _reflectors[reflector + 3];
        double byA = factors[source], byB = factors[source + 1], byC = factors[source + 2], byD = factors[source + 3];
        Lanes scaleA = new(byA), scaleB = new(byB), scaleC = new(byC), scaleD = new(byD);
        int j = 0;
        for (; j <= length - Lanes.Count; j += Lanes.Count)
        {
            (new Lanes(vectors, offset + j)
                + (scaleA * new Lanes(a, start + j) + scaleB * new Lanes(b, start + j))
                + (scaleC * new Lanes(c, start + j) + scaleD * new Lanes(d, start + j))).CopyTo(vectors, offset + j);
        }

        for (; j < length; j++)
        {
            vectors[offset + j] += byA * a[start + j] + byB * b[start + j] + (byC * c[start + j] + byD * d[start + j]);
        }
    }

    // Reflector k zeroes row k beyond its second entry and changes the rest of the matrix to a - v w' - w v'. Those changes
    // are collected for a panel of steps and then subtracted together, so most steps only read the matrix. Only the part on
    // and above the diagonal is read or changed.
    private void Reduce(double[] a)
    {
        int n = _n;
        var panelV = new List<double[]>(PanelSize);
        var panelW = new List<double[]>(PanelSize);
        var sums = new double[Parts][];
        for (int part = 0; part < Parts; part++) sums[part] = new double[n];
        for (int k = 0; k < n; k++)
        {
            BuildCancellation.ThrowIfRequested();
            Subtract(a, k, k, panelV, panelW);
            _diagonal[k] = a[k * n + k];
            if (k == n - 1) break;
            if (k == n - 2)
            {
                _offDiagonal[k] = a[k * n + k + 1];
                continue;
            }

            int start = k + 1;
            int length = n - start;
            var v = new double[n];
            Array.Copy(a, k * n + start, v, start, length);
            double scale = Reflector(v, start, out _offDiagonal[k]);
            _reflectors[k] = v;
            _reflectorScales[k] = scale;
            if (scale != 0.0)
            {
                var w = new double[n];
                ForParts(start, n, 1, (part, first, last) =>
                {
                    var sum = sums[part];
                    Array.Clear(sum, first, n - first);
                    for (int i = first; i < last; i++)
                    {
                        sum[i] += a[i * n + i] * v[i] + DotAndAddScaled(a, i * n + i + 1, v, sum, i + 1, v[i], n - i - 1);
                    }
                });
                for (int part = 0; part < Parts; part++)
                {
                    int first = PartStart(start, n, part);
                    AddScaled(w, first, sums[part], first, 1.0, n - first);
                }

                for (int j = 0; j < panelV.Count; j++)
                {
                    double alongW = Dot(panelW[j], start, v, start, length);
                    double alongV = Dot(panelV[j], start, v, start, length);
                    AddScaled(w, start, panelV[j], start, -alongW, length);
                    AddScaled(w, start, panelW[j], start, -alongV, length);
                }

                for (int j = start; j < n; j++) w[j] *= scale;
                AddScaled(w, start, v, start, -0.5 * scale * Dot(w, start, v, start, length), length);
                panelV.Add(v);
                panelW.Add(w);
            }

            if (panelV.Count == PanelSize)
            {
                ForParts(start, n, 2 * PanelSize, (_, first, last) =>
                {
                    for (int i = first; i < last; i++) Subtract(a, i, i, panelV, panelW);
                });
                panelV.Clear();
                panelW.Clear();
            }
        }
    }

    // Turns v, from `start` on, into the vector of the reflector that maps it to a multiple of the first unit vector.
    // Returns the reflector's scale, 0 when v is such a multiple already.
    private static double Reflector(double[] v, int start, out double mapped)
    {
        double largest = 0.0;
        for (int j = start + 1; j < v.Length; j++) largest = Math.Max(largest, Math.Abs(v[j]));
        mapped = v[start];
        if (largest == 0.0) return 0.0;

        largest = Math.Max(largest, Math.Abs(v[start]));
        for (int j = start; j < v.Length; j++) v[j] /= largest;
        double norm = Math.Sqrt(Dot(v, start, v, start, v.Length - start));
        if (v[start] > 0.0) norm = -norm;
        mapped = norm * largest;
        v[start] -= norm;
        return 2.0 / Dot(v, start, v, start, v.Length - start);
    }

    // Row `row` minus the panel's changes, for the columns from `start` on.
    private void Subtract(double[] a, int row, int start, List<double[]> panelV, List<double[]> panelW)
    {
        for (int j = 0; j < panelV.Count; j++)
        {
            AddTwoScaled(a, row * _n + start, panelW[j], -panelV[j][row], panelV[j], -panelW[j][row], start, _n - start);
        }
    }

    // Splits the rows from `start` on into a fixed number of parts, each with about the same share of the triangle on and
    // above the diagonal, so that the result does not depend on the number of threads.
    private static void ForParts(int start, int end, int passes, Action<int, int, int> action)
    {
        long work = (long)(end - start) * (end - start) / 2 * passes;
        if (work < SerialWork)
        {
            for (int part = 0; part < Parts; part++) action(part, PartStart(start, end, part), PartStart(start, end, part + 1));
            return;
        }

        CpuParallelSettings.ParallelForOrSerial(0, Parts, work, part =>
            action(part, PartStart(start, end, part), PartStart(start, end, part + 1)));
    }

    private static int PartStart(int start, int end, int part) =>
        end - (int)Math.Round((end - start) * Math.Sqrt((double)(Parts - part) / Parts));

    private void Iterate()
    {
        var d = _diagonal;
        var e = _offDiagonal;
        double limit = Epsilon * Enumerable.Range(0, _n).Max(i => Math.Abs(d[i]) + Math.Abs(e[i]));
        var rotations = new List<(int Row, double Cosine, double Sine)>();
        for (int l = 0; l < _n; l++)
        {
            for (int iteration = 0; ; iteration++)
            {
                int m = l;
                while (m < _n - 1 && Math.Abs(e[m]) > limit) m++;
                if (m == l) break;
                if (iteration == MaxIterations)
                {
                    throw new InvalidOperationException("The eigenvalues of the matrix did not converge. Check the data for extreme values.");
                }

                double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
                double r = Length(g, 1.0);
                g = d[m] - d[l] + e[l] / (g + (g >= 0.0 ? r : -r));
                double sine = 1.0;
                double cosine = 1.0;
                double shift = 0.0;
                int i = m - 1;
                for (; i >= l; i--)
                {
                    double f = sine * e[i];
                    double b = cosine * e[i];
                    r = Length(f, g);
                    e[i + 1] = r;
                    if (r == 0.0)
                    {
                        d[i + 1] -= shift;
                        e[m] = 0.0;
                        break;
                    }

                    sine = f / r;
                    cosine = g / r;
                    g = d[i + 1] - shift;
                    r = (d[i] - g) * sine + 2.0 * cosine * b;
                    shift = sine * r;
                    d[i + 1] = g + shift;
                    g = cosine * r - b;
                    rotations.Add((i, cosine, sine));
                }

                if (rotations.Count >= RotationBatch) Rotate(rotations);
                if (i >= l) continue;
                d[l] -= shift;
                e[l] = g;
                e[m] = 0.0;
            }
        }

        Rotate(rotations);
    }

    // Applies the rotations to the rows of the eigenvector matrix. Each thread copies four vectors' width of columns to one
    // compact block, which stays in cache for the whole batch. Within a sweep every rotation works on the upper row of the
    // one before, so that row is carried along instead of being written and read again.
    private void Rotate(List<(int Row, double Cosine, double Sine)> rotations)
    {
        if (rotations.Count == 0) return;
        var batch = rotations.ToArray();
        rotations.Clear();
        int top = batch.Min(r => r.Row);
        int count = batch.Max(r => r.Row) + 2 - top;
        int width = 4 * Lanes.Count;
        CpuParallelSettings.ParallelForOrSerial(0, (_n + width - 1) / width, 6L * batch.Length * _n, chunk =>
        {
            var block = ArrayPool<double>.Shared.Rent(count * width);
            int start = chunk * width;
            int columns = Math.Min(width, _n - start);
            Array.Clear(block, 0, count * width);
            for (int i = 0; i < count; i++) Array.Copy(_rows, (top + i) * _n + start, block, i * width, columns);
            RotateBlock(block, batch, top, width);
            for (int i = 0; i < count; i++) Array.Copy(block, i * width, _rows, (top + i) * _n + start, columns);
            ArrayPool<double>.Shared.Return(block);
        });
    }

    private static void RotateBlock(double[] block, (int Row, double Cosine, double Sine)[] batch, int top, int width)
    {
        int lanes = Lanes.Count;
        int carried = -1;
        Lanes first = Lanes.Zero, second = first, third = first, fourth = first;
        foreach (var (row, cosine, sine) in batch)
        {
            int upper = (row - top) * width;
            int lower = upper + width;
            if (lower != carried)
            {
                if (carried >= 0) Store(block, carried, first, second, third, fourth);
                first = new Lanes(block, lower);
                second = new Lanes(block, lower + lanes);
                third = new Lanes(block, lower + 2 * lanes);
                fourth = new Lanes(block, lower + 3 * lanes);
            }

            var c = new Lanes(cosine);
            var s = new Lanes(sine);
            var a = new Lanes(block, upper);
            var b = new Lanes(block, upper + lanes);
            var d = new Lanes(block, upper + 2 * lanes);
            var e = new Lanes(block, upper + 3 * lanes);
            Store(block, lower, s * a + c * first, s * b + c * second, s * d + c * third, s * e + c * fourth);
            first = c * a - s * first;
            second = c * b - s * second;
            third = c * d - s * third;
            fourth = c * e - s * fourth;
            carried = upper;
        }

        Store(block, carried, first, second, third, fourth);
    }

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
    private static void Store(double[] block, int offset, Lanes first, Lanes second, Lanes third, Lanes fourth)
    {
        first.CopyTo(block, offset);
        second.CopyTo(block, offset + Lanes.Count);
        third.CopyTo(block, offset + 2 * Lanes.Count);
        fourth.CopyTo(block, offset + 3 * Lanes.Count);
    }

    // sqrt(a^2 + b^2) without overflow
    private static double Length(double a, double b)
    {
        a = Math.Abs(a);
        b = Math.Abs(b);
        double larger = Math.Max(a, b);
        if (larger == 0.0) return 0.0;
        double ratio = Math.Min(a, b) / larger;
        return larger * Math.Sqrt(1.0 + ratio * ratio);
    }

    private static double Dot(double[] a, int aOffset, double[] b, int bOffset, int length)
    {
        int lanes = System.Numerics.Vector<double>.Count;
        var first = System.Numerics.Vector<double>.Zero;
        var second = first;
        int j = 0;
        for (; j <= length - 2 * lanes; j += 2 * lanes)
        {
            first += new System.Numerics.Vector<double>(a, aOffset + j) * new System.Numerics.Vector<double>(b, bOffset + j);
            second += new System.Numerics.Vector<double>(a, aOffset + j + lanes) * new System.Numerics.Vector<double>(b, bOffset + j + lanes);
        }

        double sum = System.Numerics.Vector.Dot(first + second, System.Numerics.Vector<double>.One);
        for (; j < length; j++) sum += a[aOffset + j] * b[bOffset + j];
        return sum;
    }

    // The dot product of a row with x, while adding `factor` times the row to `target`
    private static double DotAndAddScaled(double[] row, int rowOffset, double[] x, double[] target, int offset, double factor, int length)
    {
        int lanes = System.Numerics.Vector<double>.Count;
        var scale = new System.Numerics.Vector<double>(factor);
        var total = System.Numerics.Vector<double>.Zero;
        int j = 0;
        for (; j <= length - lanes; j += lanes)
        {
            var values = new System.Numerics.Vector<double>(row, rowOffset + j);
            total += values * new System.Numerics.Vector<double>(x, offset + j);
            (new System.Numerics.Vector<double>(target, offset + j) + scale * values).CopyTo(target, offset + j);
        }

        double sum = System.Numerics.Vector.Dot(total, System.Numerics.Vector<double>.One);
        for (; j < length; j++)
        {
            sum += row[rowOffset + j] * x[offset + j];
            target[offset + j] += factor * row[rowOffset + j];
        }

        return sum;
    }

    private static void AddTwoScaled(double[] target, int targetOffset, double[] first, double firstFactor, double[] second,
        double secondFactor, int offset, int length)
    {
        int lanes = System.Numerics.Vector<double>.Count;
        var firstScale = new System.Numerics.Vector<double>(firstFactor);
        var secondScale = new System.Numerics.Vector<double>(secondFactor);
        int j = 0;
        for (; j <= length - lanes; j += lanes)
        {
            (new System.Numerics.Vector<double>(target, targetOffset + j)
                + firstScale * new System.Numerics.Vector<double>(first, offset + j)
                + secondScale * new System.Numerics.Vector<double>(second, offset + j)).CopyTo(target, targetOffset + j);
        }

        for (; j < length; j++) target[targetOffset + j] += firstFactor * first[offset + j] + secondFactor * second[offset + j];
    }

    private static void AddScaled(double[] target, int targetOffset, double[] source, int sourceOffset, double factor, int length)
    {
        int lanes = System.Numerics.Vector<double>.Count;
        var scale = new System.Numerics.Vector<double>(factor);
        int j = 0;
        for (; j <= length - lanes; j += lanes)
        {
            (new System.Numerics.Vector<double>(target, targetOffset + j) + scale * new System.Numerics.Vector<double>(source, sourceOffset + j))
                .CopyTo(target, targetOffset + j);
        }

        for (; j < length; j++) target[targetOffset + j] += factor * source[sourceOffset + j];
    }
}
