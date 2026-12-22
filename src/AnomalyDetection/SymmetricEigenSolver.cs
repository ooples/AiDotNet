using AiDotNet.Tensors.Helpers;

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
    // Rotations collected before they are applied, and the columns one thread applies them to at a time
    private const int RotationBatch = 1 << 15;
    private const int ChunkColumns = 64;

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
        var result = new double[checked(count * _n)];
        CpuParallelSettings.ParallelForOrSerial(0, count, 4L * count * _n * _n, c =>
        {
            int offset = c * _n;
            Array.Copy(_rows, _order[c] * _n, result, offset, _n);
            for (int k = _reflectors.Length - 1; k >= 0; k--)
            {
                if (_reflectorScales[k] == 0.0) continue;
                int length = _n - k - 1;
                double product = Dot(_reflectors[k], k + 1, result, offset + k + 1, length);
                AddScaled(result, offset + k + 1, _reflectors[k], k + 1, -_reflectorScales[k] * product, length);
            }
        });
        return result;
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

    // Applies the rotations to the rows of the eigenvector matrix, a band of columns at a time so that it stays in cache.
    private void Rotate(List<(int Row, double Cosine, double Sine)> rotations)
    {
        var batch = rotations.ToArray();
        rotations.Clear();
        int lanes = System.Numerics.Vector<double>.Count;
        CpuParallelSettings.ParallelForOrSerial(0, (_n + ChunkColumns - 1) / ChunkColumns, 6L * batch.Length * _n, chunk =>
        {
            int start = chunk * ChunkColumns;
            int width = Math.Min(ChunkColumns, _n - start);
            foreach (var (row, cosine, sine) in batch)
            {
                int upper = row * _n + start;
                int lower = upper + _n;
                var c = new System.Numerics.Vector<double>(cosine);
                var s = new System.Numerics.Vector<double>(sine);
                int j = 0;
                for (; j <= width - lanes; j += lanes)
                {
                    var first = new System.Numerics.Vector<double>(_rows, upper + j);
                    var second = new System.Numerics.Vector<double>(_rows, lower + j);
                    (s * first + c * second).CopyTo(_rows, lower + j);
                    (c * first - s * second).CopyTo(_rows, upper + j);
                }

                for (; j < width; j++)
                {
                    double first = _rows[upper + j];
                    double second = _rows[lower + j];
                    _rows[lower + j] = sine * first + cosine * second;
                    _rows[upper + j] = cosine * first - sine * second;
                }
            }
        });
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
