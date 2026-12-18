using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Geometry;

/// <summary>
/// Whole-array mesh and point-cloud primitives shared by the geometry types, expressed as engine operations.
/// </summary>
/// <typeparam name="T">The numeric type of the coordinates.</typeparam>
internal static class GeometryEngineOps<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private static IEngine Engine => AiDotNetEngine.Current;

    private static bool IsDirectCpu()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null;

    private static bool IsDirectCpuFor<TValue>()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<TValue>.Current is null;

    private static bool IsDirectTensor<TValue>(Tensor<TValue> tensor)
        => tensor is not SparseTensor<TValue> && tensor.IsContiguous && !tensor.HasPendingGpuData;

    /// <summary>
    /// Returns one column of a [rows, columns] tensor as a rank-1 tensor.
    /// </summary>
    internal static Tensor<TValue> Column<TValue>(Tensor<TValue> table, int column)
    {
        int rows = table.Shape[0];
        if (IsDirectCpuFor<TValue>() && IsDirectTensor(table) && table.Rank == 2
            && (uint)column < (uint)table.Shape[1])
        {
            var result = new Tensor<TValue>(new[] { rows });
            if (rows == 0) return result;
            int cols = table.Shape[1];
            ref TValue src = ref MemoryMarshal.GetReference(table.AsSpan());
            ref TValue dst = ref MemoryMarshal.GetReference(result.AsWritableSpan());
            for (int r = 0; r < rows; r++)
                Unsafe.Add(ref dst, r) = Unsafe.Add(ref src, r * cols + column);
            return result;
        }

        return Engine.TensorSlice(table, new[] { 0, column }, new[] { rows, 1 }).Reshape(rows);
    }

    /// <summary>
    /// Returns the given corner of every face as a [faces, 3] tensor of positions.
    /// </summary>
    internal static Tensor<T> FaceCorner(Tensor<T> vertices, Tensor<int> faces, int corner)
    {
        if (IsDirectCpu() && IsDirectTensor(vertices) && IsDirectTensor(faces)
            && vertices.Rank == 2 && faces.Rank == 2 && (uint)corner < (uint)faces.Shape[1])
        {
            int numFaces = faces.Shape[0];
            int faceCols = faces.Shape[1];
            int numVerts = vertices.Shape[0];
            int width = vertices.Shape[1];
            ref int fRef = ref MemoryMarshal.GetReference(faces.AsSpan());
            bool valid = true;
            for (int f = 0; f < numFaces; f++)
            {
                if ((uint)Unsafe.Add(ref fRef, f * faceCols + corner) >= (uint)numVerts)
                {
                    valid = false;
                    break;
                }
            }

            if (valid)
            {
                var result = new Tensor<T>(new[] { numFaces, width });
                if (numFaces > 0 && width > 0)
                {
                    var vSpan = vertices.AsSpan();
                    var dSpan = result.AsWritableSpan();
                    for (int f = 0; f < numFaces; f++)
                    {
                        int vi = Unsafe.Add(ref fRef, f * faceCols + corner);
                        vSpan.Slice(vi * width, width).CopyTo(dSpan.Slice(f * width, width));
                    }
                }
                return result;
            }
        }

        return Engine.TensorIndexSelect(vertices, Column(faces, corner), 0);
    }

    /// <summary>
    /// Returns the unnormalized face normals (v1 - v0) x (v2 - v0) as a [faces, 3] tensor.
    /// </summary>
    internal static Tensor<T> FaceCrossProducts(Tensor<T> vertices, Tensor<int> faces)
    {
        if (IsDirectCpu() && IsDirectTensor(vertices) && IsDirectTensor(faces)
            && vertices.Rank == 2 && vertices.Shape[1] == 3
            && faces.Rank == 2 && faces.Shape[1] >= 3
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int numFaces = faces.Shape[0];
            int faceCols = faces.Shape[1];
            int numVerts = vertices.Shape[0];
            var result = new Tensor<T>(new[] { numFaces, 3 });
            if (numFaces == 0) return result;

            ref int fRef = ref MemoryMarshal.GetReference(faces.AsSpan());
            bool valid = true;
            for (int f = 0; f < numFaces; f++)
            {
                int fo = f * faceCols;
                if ((uint)Unsafe.Add(ref fRef, fo) >= (uint)numVerts
                    || (uint)Unsafe.Add(ref fRef, fo + 1) >= (uint)numVerts
                    || (uint)Unsafe.Add(ref fRef, fo + 2) >= (uint)numVerts)
                {
                    valid = false;
                    break;
                }
            }

            if (valid)
            {
                if (typeof(T) == typeof(double))
                {
                    ref double v = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(vertices.AsSpan()));
                    ref double d = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int f = 0; f < numFaces; f++)
                    {
                        int fo = f * faceCols;
                        int i0 = Unsafe.Add(ref fRef, fo) * 3;
                        int i1 = Unsafe.Add(ref fRef, fo + 1) * 3;
                        int i2 = Unsafe.Add(ref fRef, fo + 2) * 3;
                        double x0 = Unsafe.Add(ref v, i0), y0 = Unsafe.Add(ref v, i0 + 1), z0 = Unsafe.Add(ref v, i0 + 2);
                        double e1x = Unsafe.Add(ref v, i1) - x0, e1y = Unsafe.Add(ref v, i1 + 1) - y0, e1z = Unsafe.Add(ref v, i1 + 2) - z0;
                        double e2x = Unsafe.Add(ref v, i2) - x0, e2y = Unsafe.Add(ref v, i2 + 1) - y0, e2z = Unsafe.Add(ref v, i2 + 2) - z0;
                        int dstOff = f * 3;
                        Unsafe.Add(ref d, dstOff) = e1y * e2z - e1z * e2y;
                        Unsafe.Add(ref d, dstOff + 1) = e1z * e2x - e1x * e2z;
                        Unsafe.Add(ref d, dstOff + 2) = e1x * e2y - e1y * e2x;
                    }
                }
                else
                {
                    ref float v = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(vertices.AsSpan()));
                    ref float d = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int f = 0; f < numFaces; f++)
                    {
                        int fo = f * faceCols;
                        int i0 = Unsafe.Add(ref fRef, fo) * 3;
                        int i1 = Unsafe.Add(ref fRef, fo + 1) * 3;
                        int i2 = Unsafe.Add(ref fRef, fo + 2) * 3;
                        float x0 = Unsafe.Add(ref v, i0), y0 = Unsafe.Add(ref v, i0 + 1), z0 = Unsafe.Add(ref v, i0 + 2);
                        float e1x = Unsafe.Add(ref v, i1) - x0, e1y = Unsafe.Add(ref v, i1 + 1) - y0, e1z = Unsafe.Add(ref v, i1 + 2) - z0;
                        float e2x = Unsafe.Add(ref v, i2) - x0, e2y = Unsafe.Add(ref v, i2 + 1) - y0, e2z = Unsafe.Add(ref v, i2 + 2) - z0;
                        int dstOff = f * 3;
                        Unsafe.Add(ref d, dstOff) = e1y * e2z - e1z * e2y;
                        Unsafe.Add(ref d, dstOff + 1) = e1z * e2x - e1x * e2z;
                        Unsafe.Add(ref d, dstOff + 2) = e1x * e2y - e1y * e2x;
                    }
                }
                return result;
            }
        }

        var p0 = FaceCorner(vertices, faces, 0);
        var edge1 = Engine.TensorSubtract(FaceCorner(vertices, faces, 1), p0);
        var edge2 = Engine.TensorSubtract(FaceCorner(vertices, faces, 2), p0);
        return Engine.TensorCross(edge1, edge2, 1);
    }

    /// <summary>
    /// Returns the squared Euclidean length of every row of a [rows, 3] tensor as a [rows, 1] tensor.
    /// </summary>
    internal static Tensor<T> RowSquaredNorms(Tensor<T> rows)
    {
        if (IsDirectCpu() && IsDirectTensor(rows) && rows.Rank == 2
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int rCount = rows.Shape[0];
            int cCount = rows.Shape[1];
            var result = new Tensor<T>(new[] { rCount, 1 });
            if (rCount == 0 || cCount == 0) return result;
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(rows.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int r = 0; r < rCount; r++)
                {
                    int off = r * cCount;
                    double sum = 0.0;
                    for (int c = 0; c < cCount; c++)
                    {
                        double v = Unsafe.Add(ref src, off + c);
                        sum += v * v;
                    }
                    Unsafe.Add(ref dst, r) = sum;
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(rows.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int r = 0; r < rCount; r++)
                {
                    int off = r * cCount;
                    float sum = 0.0f;
                    for (int c = 0; c < cCount; c++)
                    {
                        float v = Unsafe.Add(ref src, off + c);
                        sum += v * v;
                    }
                    Unsafe.Add(ref dst, r) = sum;
                }
            }
            return result;
        }

        return Engine.ReduceSum(Engine.TensorSquare(rows), new[] { 1 }, true);
    }

    /// <summary>
    /// Multiplies every row of a [rows, columns] tensor by the matching entry of a [rows, 1] tensor.
    /// </summary>
    internal static Tensor<T> ScaleRows(Tensor<T> rows, Tensor<T> factors)
    {
        if (IsDirectCpu() && IsDirectTensor(rows) && IsDirectTensor(factors)
            && rows.Rank == 2 && factors.Length == rows.Shape[0]
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int rCount = rows.Shape[0];
            int cCount = rows.Shape[1];
            var result = new Tensor<T>(new[] { rCount, cCount });
            if (rCount == 0 || cCount == 0) return result;
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(rows.AsSpan()));
                ref double fac = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(factors.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int r = 0; r < rCount; r++)
                {
                    double f = Unsafe.Add(ref fac, r);
                    int off = r * cCount;
                    for (int c = 0; c < cCount; c++)
                        Unsafe.Add(ref dst, off + c) = Unsafe.Add(ref src, off + c) * f;
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(rows.AsSpan()));
                ref float fac = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(factors.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int r = 0; r < rCount; r++)
                {
                    float f = Unsafe.Add(ref fac, r);
                    int off = r * cCount;
                    for (int c = 0; c < cCount; c++)
                        Unsafe.Add(ref dst, off + c) = Unsafe.Add(ref src, off + c) * f;
                }
            }
            return result;
        }

        return Engine.TensorMultiply(rows, Engine.TensorBroadcastTo(factors, rows.Shape.ToArray()));
    }

    /// <summary>
    /// Scales every row to unit length; rows whose squared length is not positive (zero or NaN) become zero.
    /// </summary>
    internal static Tensor<T> NormalizeRowsOrZero(Tensor<T> rows)
    {
        if (rows.Shape[0] == 0)
        {
            return rows;
        }

        if (typeof(T) == typeof(Half))
        {
            return GeometryEngineOps<float>.NormalizeRowsOrZero(rows.Cast<float>()).Cast<T>();
        }

        if (IsDirectCpu() && IsDirectTensor(rows) && rows.Rank == 2
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int rCount = rows.Shape[0];
            int cCount = rows.Shape[1];
            var result = new Tensor<T>(new[] { rCount, cCount });
            if (cCount == 0) return result;
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(rows.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int r = 0; r < rCount; r++)
                {
                    int off = r * cCount;
                    double lenSq = 0.0;
                    for (int c = 0; c < cCount; c++)
                    {
                        double v = Unsafe.Add(ref src, off + c);
                        lenSq += v * v;
                    }
                    if (lenSq > 0.0)
                    {
                        double len = Math.Sqrt(lenSq);
                        for (int c = 0; c < cCount; c++)
                            Unsafe.Add(ref dst, off + c) = Unsafe.Add(ref src, off + c) / len;
                    }
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(rows.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int r = 0; r < rCount; r++)
                {
                    int off = r * cCount;
                    float lenSq = 0.0f;
                    for (int c = 0; c < cCount; c++)
                    {
                        float v = Unsafe.Add(ref src, off + c);
                        lenSq += v * v;
                    }
                    if (lenSq > 0.0f)
                    {
                        float len = (float)Math.Sqrt(lenSq);
                        for (int c = 0; c < cCount; c++)
                            Unsafe.Add(ref dst, off + c) = Unsafe.Add(ref src, off + c) / len;
                    }
                }
            }
            return result;
        }

        var shape = rows.Shape.ToArray();
        var lengthSquared = RowSquaredNorms(rows);
        var positive = Engine.TensorGreaterThan(lengthSquared, NumOps.Zero);
        var safeLength = Engine.TensorWhere(positive, Engine.TensorSqrt(lengthSquared), Engine.TensorOnesLike(lengthSquared));
        var quotient = Engine.TensorDivide(rows, Engine.TensorBroadcastTo(safeLength, shape));
        return Engine.TensorWhere(Engine.TensorBroadcastTo(positive, shape), quotient, Engine.TensorZerosLike(rows));
    }

    /// <summary>
    /// Divides every row by its length when that length exceeds <paramref name="minLength"/>; shorter rows are
    /// returned unchanged.
    /// </summary>
    internal static Tensor<T> NormalizeRowsAbove(Tensor<T> rows, T minLength)
    {
        if (rows.Shape[0] == 0)
        {
            return rows;
        }

        if (typeof(T) == typeof(Half))
        {
            return GeometryEngineOps<float>.NormalizeRowsAbove(rows.Cast<float>(), NumOps.ToFloat(minLength)).Cast<T>();
        }

        if (IsDirectCpu() && IsDirectTensor(rows) && rows.Rank == 2
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int rCount = rows.Shape[0];
            int cCount = rows.Shape[1];
            var result = new Tensor<T>(new[] { rCount, cCount });
            if (cCount == 0) return result;
            if (typeof(T) == typeof(double))
            {
                double minL = Unsafe.As<T, double>(ref minLength);
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(rows.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int r = 0; r < rCount; r++)
                {
                    int off = r * cCount;
                    double lenSq = 0.0;
                    for (int c = 0; c < cCount; c++)
                    {
                        double v = Unsafe.Add(ref src, off + c);
                        lenSq += v * v;
                    }
                    double len = Math.Sqrt(lenSq);
                    if (len > minL)
                    {
                        for (int c = 0; c < cCount; c++)
                            Unsafe.Add(ref dst, off + c) = Unsafe.Add(ref src, off + c) / len;
                    }
                    else
                    {
                        for (int c = 0; c < cCount; c++)
                            Unsafe.Add(ref dst, off + c) = Unsafe.Add(ref src, off + c);
                    }
                }
            }
            else
            {
                float minL = Unsafe.As<T, float>(ref minLength);
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(rows.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int r = 0; r < rCount; r++)
                {
                    int off = r * cCount;
                    float lenSq = 0.0f;
                    for (int c = 0; c < cCount; c++)
                    {
                        float v = Unsafe.Add(ref src, off + c);
                        lenSq += v * v;
                    }
                    float len = (float)Math.Sqrt(lenSq);
                    if (len > minL)
                    {
                        for (int c = 0; c < cCount; c++)
                            Unsafe.Add(ref dst, off + c) = Unsafe.Add(ref src, off + c) / len;
                    }
                    else
                    {
                        for (int c = 0; c < cCount; c++)
                            Unsafe.Add(ref dst, off + c) = Unsafe.Add(ref src, off + c);
                    }
                }
            }
            return result;
        }

        var length = Engine.TensorBroadcastTo(Engine.TensorSqrt(RowSquaredNorms(rows)), rows.Shape.ToArray());
        var usable = Engine.TensorGreaterThan(length, minLength);
        var safeLength = Engine.TensorWhere(usable, length, Engine.TensorOnesLike(length));
        return Engine.TensorWhere(usable, Engine.TensorDivide(rows, safeLength), rows);
    }

    /// <summary>
    /// Sums each face's row of <paramref name="faceValues"/> into its three vertices, in face then corner order.
    /// </summary>
    internal static Tensor<T> AccumulateToVertices(Tensor<T> faceValues, Tensor<int> faces, int numVertices)
    {
        int numFaces = faces.Shape[0];
        int width = faceValues.Shape[1];
        var sums = new Tensor<T>(new[] { numVertices, width });
        if (numFaces == 0)
        {
            return sums;
        }

        if (IsDirectCpu() && IsDirectTensor(faceValues) && IsDirectTensor(faces)
            && faceValues.Rank == 2 && faces.Rank == 2 && faces.Shape[1] == 3
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            ref int fRef = ref MemoryMarshal.GetReference(faces.AsSpan());
            bool valid = true;
            for (int i = 0; i < numFaces * 3; i++)
            {
                if ((uint)Unsafe.Add(ref fRef, i) >= (uint)numVertices)
                {
                    valid = false;
                    break;
                }
            }

            if (valid)
            {
                if (typeof(T) == typeof(double))
                {
                    ref double fv = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(faceValues.AsSpan()));
                    ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(sums.AsWritableSpan()));
                    for (int f = 0; f < numFaces; f++)
                    {
                        int fOff = f * width;
                        int iOff = f * 3;
                        for (int k = 0; k < 3; k++)
                        {
                            int dOff = Unsafe.Add(ref fRef, iOff + k) * width;
                            for (int c = 0; c < width; c++)
                                Unsafe.Add(ref dst, dOff + c) += Unsafe.Add(ref fv, fOff + c);
                        }
                    }
                }
                else
                {
                    ref float fv = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(faceValues.AsSpan()));
                    ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(sums.AsWritableSpan()));
                    for (int f = 0; f < numFaces; f++)
                    {
                        int fOff = f * width;
                        int iOff = f * 3;
                        for (int k = 0; k < 3; k++)
                        {
                            int dOff = Unsafe.Add(ref fRef, iOff + k) * width;
                            for (int c = 0; c < width; c++)
                                Unsafe.Add(ref dst, dOff + c) += Unsafe.Add(ref fv, fOff + c);
                        }
                    }
                }
                return sums;
            }
        }

        var cornerVertices = faces.Reshape(numFaces * 3);
        var cornerValues = Engine.TensorRepeatInterleave(faceValues, 3, 0);
        return Engine.TensorIndexAdd(sums, 0, cornerVertices, cornerValues);
    }

    /// <summary>
    /// Whether <c>-x</c> is exact for every value of <typeparamref name="T"/>: true for the floating and decimal
    /// types; integral types wrap (unsigned values, and the signed minimum), so their minima are not taken by
    /// negating a maximum.
    /// </summary>
    private static readonly bool NegationIsExact = !NumOps.Equals(NumOps.FromDouble(0.5), NumOps.Zero);

    /// <summary>
    /// The minimum of a rank-2 tensor along <paramref name="axis"/>: <c>-max(-x)</c> where negation is exact,
    /// otherwise the first entry of an ascending sort.
    /// </summary>
    internal static Tensor<T> AxisMin(Tensor<T> table, int axis)
    {
        if (NegationIsExact || table.Shape[axis] == 0)
        {
            return Engine.TensorNegate(Engine.ReduceMax(Engine.TensorNegate(table), new[] { axis }, false));
        }

        var (sorted, _) = Engine.TensorSort(table, axis, false);
        return Engine.TensorSliceAxis(sorted, axis, 0).Contiguous();
    }

    /// <summary>
    /// Returns the per-column minimum and maximum of a [rows, columns] tensor, ignoring NaN entries. The results
    /// start from <c>MaxValue</c> and <c>MinValue</c>, as a running comparison would, so they never exceed the
    /// type's finite range and an all-NaN column reports those start values.
    /// </summary>
    internal static (Tensor<T> min, Tensor<T> max) ColumnBounds(Tensor<T> rows)
    {
        if (IsDirectCpu() && IsDirectTensor(rows) && rows.Rank == 2
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int rCount = rows.Shape[0];
            int cCount = rows.Shape[1];
            var minT = new Tensor<T>(new[] { cCount });
            var maxT = new Tensor<T>(new[] { cCount });
            if (cCount == 0) return (minT, maxT);
            if (typeof(T) == typeof(double))
            {
                ref double pMin = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(minT.AsWritableSpan()));
                ref double pMax = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(maxT.AsWritableSpan()));
                for (int c = 0; c < cCount; c++)
                {
                    Unsafe.Add(ref pMin, c) = double.MaxValue;
                    Unsafe.Add(ref pMax, c) = double.MinValue;
                }
                if (rCount > 0)
                {
                    ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(rows.AsSpan()));
                    for (int r = 0; r < rCount; r++)
                    {
                        int off = r * cCount;
                        for (int c = 0; c < cCount; c++)
                        {
                            double v = Unsafe.Add(ref src, off + c);
                            if (v < Unsafe.Add(ref pMin, c)) Unsafe.Add(ref pMin, c) = v;
                            if (v > Unsafe.Add(ref pMax, c)) Unsafe.Add(ref pMax, c) = v;
                        }
                    }
                }
            }
            else
            {
                ref float pMin = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(minT.AsWritableSpan()));
                ref float pMax = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(maxT.AsWritableSpan()));
                for (int c = 0; c < cCount; c++)
                {
                    Unsafe.Add(ref pMin, c) = float.MaxValue;
                    Unsafe.Add(ref pMax, c) = float.MinValue;
                }
                if (rCount > 0)
                {
                    ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(rows.AsSpan()));
                    for (int r = 0; r < rCount; r++)
                    {
                        int off = r * cCount;
                        for (int c = 0; c < cCount; c++)
                        {
                            float v = Unsafe.Add(ref src, off + c);
                            if (v < Unsafe.Add(ref pMin, c)) Unsafe.Add(ref pMin, c) = v;
                            if (v > Unsafe.Add(ref pMax, c)) Unsafe.Add(ref pMax, c) = v;
                        }
                    }
                }
            }
            return (minT, maxT);
        }

        var isNan = Engine.TensorIsNan(rows);
        var forMin = Engine.TensorWhere(isNan, Engine.TensorFullLike(rows, NumOps.MaxValue), rows);
        var forMax = Engine.TensorWhere(isNan, Engine.TensorFullLike(rows, NumOps.MinValue), rows);
        var min = AxisMin(forMin, 0);
        var max = Engine.ReduceMax(forMax, new[] { 0 }, false);
        return (Engine.TensorMin(min, NumOps.MaxValue), Engine.TensorMax(max, NumOps.MinValue));
    }

    /// <summary>
    /// Returns a 1/0 mask over the columns of a [rows, columns] tensor marking the columns that contain NaN.
    /// </summary>
    internal static Tensor<T> ColumnHasNan(Tensor<T> rows)
    {
        if (IsDirectCpu() && IsDirectTensor(rows) && rows.Rank == 2
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int rCount = rows.Shape[0];
            int cCount = rows.Shape[1];
            var result = new Tensor<T>(new[] { cCount });
            if (rCount == 0 || cCount == 0) return result;
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(rows.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int r = 0; r < rCount; r++)
                {
                    int off = r * cCount;
                    for (int c = 0; c < cCount; c++)
                        if (double.IsNaN(Unsafe.Add(ref src, off + c))) Unsafe.Add(ref dst, c) = 1.0;
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(rows.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int r = 0; r < rCount; r++)
                {
                    int off = r * cCount;
                    for (int c = 0; c < cCount; c++)
                        if (float.IsNaN(Unsafe.Add(ref src, off + c))) Unsafe.Add(ref dst, c) = 1.0f;
                }
            }
            return result;
        }

        var isNan = Engine.TensorIsNan(rows);
        var flags = Engine.TensorWhere(isNan, Engine.TensorOnesLike(rows), Engine.TensorZerosLike(rows));
        return Engine.TensorGreaterThan(Engine.ReduceMax(flags, new[] { 0 }, false), NumOps.Zero);
    }

    /// <summary>
    /// Returns the xyz columns of a [points, features] tensor whose first three features are the position.
    /// </summary>
    internal static Tensor<T> Positions(Tensor<T> points)
    {
        int count = points.Shape[0];
        return points.Shape[1] == 3 ? points : Engine.TensorSlice(points, new[] { 0, 0 }, new[] { count, 3 });
    }

    /// <summary>
    /// Returns the [from, to] matrix of squared Euclidean distances between the xyz positions of two point sets,
    /// computed from the coordinate differences (not the less accurate |a|^2 + |b|^2 - 2ab expansion).
    /// </summary>
    internal static Tensor<T> PairwiseSquaredDistances(Tensor<T> from, Tensor<T> to)
    {
        int fromCount = from.Shape[0];
        int toCount = to.Shape[0];
        if (IsDirectCpu() && IsDirectTensor(from) && IsDirectTensor(to)
            && from.Rank == 2 && to.Rank == 2 && from.Shape[1] >= 3 && to.Shape[1] >= 3
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Tensor<T>(new[] { fromCount, toCount });
            if (fromCount == 0 || toCount == 0) return result;
            int fStride = from.Shape[1];
            int tStride = to.Shape[1];
            if (typeof(T) == typeof(double))
            {
                ref double pf = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(from.AsSpan()));
                ref double pt = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(to.AsSpan()));
                ref double pd = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < fromCount; i++)
                {
                    int fOff = i * fStride;
                    double fx = Unsafe.Add(ref pf, fOff), fy = Unsafe.Add(ref pf, fOff + 1), fz = Unsafe.Add(ref pf, fOff + 2);
                    int dOff = i * toCount;
                    for (int j = 0; j < toCount; j++)
                    {
                        int tOff = j * tStride;
                        double dx = fx - Unsafe.Add(ref pt, tOff);
                        double dy = fy - Unsafe.Add(ref pt, tOff + 1);
                        double dz = fz - Unsafe.Add(ref pt, tOff + 2);
                        Unsafe.Add(ref pd, dOff + j) = (dx * dx + dy * dy) + dz * dz;
                    }
                }
            }
            else
            {
                ref float pf = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(from.AsSpan()));
                ref float pt = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(to.AsSpan()));
                ref float pd = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < fromCount; i++)
                {
                    int fOff = i * fStride;
                    float fx = Unsafe.Add(ref pf, fOff), fy = Unsafe.Add(ref pf, fOff + 1), fz = Unsafe.Add(ref pf, fOff + 2);
                    int dOff = i * toCount;
                    for (int j = 0; j < toCount; j++)
                    {
                        int tOff = j * tStride;
                        float dx = fx - Unsafe.Add(ref pt, tOff);
                        float dy = fy - Unsafe.Add(ref pt, tOff + 1);
                        float dz = fz - Unsafe.Add(ref pt, tOff + 2);
                        Unsafe.Add(ref pd, dOff + j) = (dx * dx + dy * dy) + dz * dz;
                    }
                }
            }
            return result;
        }

        var shape = new[] { fromCount, toCount };
        var fromPositions = Positions(from);
        var toPositions = Positions(to);

        // Accumulated one axis at a time in x, y, z order (the order the reduction over the last axis used), so
        // only [from, to] tensors are ever allocated rather than a [from, to, 3] difference block.
        Tensor<T>? total = null;
        for (int axis = 0; axis < 3; axis++)
        {
            var left = Engine.TensorBroadcastTo(Column(fromPositions, axis).Reshape(fromCount, 1), shape);
            var right = Engine.TensorBroadcastTo(Column(toPositions, axis).Reshape(1, toCount), shape);
            var squared = Engine.TensorSquare(Engine.TensorSubtract(left, right));
            total = total is null ? squared : Engine.TensorAdd(total, squared);
        }

        return total ?? new Tensor<T>(shape);
    }

    /// <summary>The most distance-matrix entries one block of rows may hold (about 32 MB of double).</summary>
    internal const int DistanceBlockElements = 1 << 22;

    /// <summary>
    /// Yields the [from, to] squared-distance matrix in blocks of consecutive <paramref name="from"/> rows, each
    /// with its first row index, so callers that only reduce over rows or columns never hold the whole matrix.
    /// </summary>
    internal static IEnumerable<(int Start, Tensor<T> Distances)> SquaredDistanceBlocks(Tensor<T> from, Tensor<T> to)
    {
        int fromCount = from.Shape[0];
        int toCount = to.Shape[0];
        int features = from.Shape[1];
        int block = Math.Max(1, DistanceBlockElements / Math.Max(1, toCount));
        for (int start = 0; start < fromCount; start += block)
        {
            int count = Math.Min(block, fromCount - start);
            var rows = count == fromCount
                ? from
                : Engine.TensorSlice(from, new[] { start, 0 }, new[] { count, features });
            yield return (start, PairwiseSquaredDistances(rows, to));
        }
    }

    /// <summary>
    /// Returns, for every <paramref name="from"/> point and every <paramref name="to"/> point, the smallest squared
    /// distance to the other set, skipping NaN distances as <see cref="RowMinSkippingNan"/> does (an all-NaN row or
    /// column reports <c>MaxValue</c>). The distance matrix is processed in row blocks.
    /// </summary>
    internal static (Tensor<T> FromMin, Tensor<T> ToMin) NearestSquaredDistances(Tensor<T> from, Tensor<T> to)
    {
        int fromCount = from.Shape[0];
        int toCount = to.Shape[0];
        if (IsDirectCpu() && fromCount > 0 && toCount > 0
            && IsDirectTensor(from) && IsDirectTensor(to)
            && from.Rank == 2 && to.Rank == 2 && from.Shape[1] >= 3 && to.Shape[1] >= 3
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var fromMinT = new Tensor<T>(new[] { fromCount });
            var toMinT = new Tensor<T>(new[] { toCount });
            int fStride = from.Shape[1];
            int tStride = to.Shape[1];
            if (typeof(T) == typeof(double))
            {
                ref double pf = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(from.AsSpan()));
                ref double pt = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(to.AsSpan()));
                ref double pfm = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(fromMinT.AsWritableSpan()));
                ref double ptm = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(toMinT.AsWritableSpan()));
                for (int j = 0; j < toCount; j++)
                    Unsafe.Add(ref ptm, j) = double.MaxValue;
                for (int i = 0; i < fromCount; i++)
                {
                    int fOff = i * fStride;
                    double fx = Unsafe.Add(ref pf, fOff), fy = Unsafe.Add(ref pf, fOff + 1), fz = Unsafe.Add(ref pf, fOff + 2);
                    double bestI = double.MaxValue;
                    for (int j = 0; j < toCount; j++)
                    {
                        int tOff = j * tStride;
                        double dx = fx - Unsafe.Add(ref pt, tOff);
                        double dy = fy - Unsafe.Add(ref pt, tOff + 1);
                        double dz = fz - Unsafe.Add(ref pt, tOff + 2);
                        double dist = (dx * dx + dy * dy) + dz * dz;
                        if (dist < bestI) bestI = dist;
                        if (dist < Unsafe.Add(ref ptm, j)) Unsafe.Add(ref ptm, j) = dist;
                    }
                    Unsafe.Add(ref pfm, i) = bestI;
                }
            }
            else
            {
                ref float pf = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(from.AsSpan()));
                ref float pt = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(to.AsSpan()));
                ref float pfm = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(fromMinT.AsWritableSpan()));
                ref float ptm = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(toMinT.AsWritableSpan()));
                for (int j = 0; j < toCount; j++)
                    Unsafe.Add(ref ptm, j) = float.MaxValue;
                for (int i = 0; i < fromCount; i++)
                {
                    int fOff = i * fStride;
                    float fx = Unsafe.Add(ref pf, fOff), fy = Unsafe.Add(ref pf, fOff + 1), fz = Unsafe.Add(ref pf, fOff + 2);
                    float bestI = float.MaxValue;
                    for (int j = 0; j < toCount; j++)
                    {
                        int tOff = j * tStride;
                        float dx = fx - Unsafe.Add(ref pt, tOff);
                        float dy = fy - Unsafe.Add(ref pt, tOff + 1);
                        float dz = fz - Unsafe.Add(ref pt, tOff + 2);
                        float dist = (dx * dx + dy * dy) + dz * dz;
                        if (dist < bestI) bestI = dist;
                        if (dist < Unsafe.Add(ref ptm, j)) Unsafe.Add(ref ptm, j) = dist;
                    }
                    Unsafe.Add(ref pfm, i) = bestI;
                }
            }
            return (fromMinT, toMinT);
        }

        var fromMins = new List<Tensor<T>>();
        Tensor<T>? toMin = null;
        foreach (var (_, distances) in SquaredDistanceBlocks(from, to))
        {
            fromMins.Add(RowMinSkippingNan(distances));
            var blockMin = RowMinSkippingNan(Engine.TensorTranspose(distances));
            toMin = toMin is null ? blockMin : Engine.TensorWhere(Engine.TensorLessThan(blockMin, toMin), blockMin, toMin);
        }

        var fromMin = fromMins.Count == 1 ? fromMins[0] : Engine.TensorConcatenate(fromMins.ToArray(), 0);
        return (fromMin, toMin ?? new Tensor<T>(new[] { to.Shape[0] }));
    }

    /// <summary>
    /// Returns the minimum of every row of a [rows, columns] tensor the way a running "value &lt; best" scan
    /// starting from <c>MaxValue</c> finds it: NaN entries never win and an all-NaN row reports <c>MaxValue</c>.
    /// </summary>
    internal static Tensor<T> RowMinSkippingNan(Tensor<T> table)
    {
        if (IsDirectCpu() && IsDirectTensor(table) && table.Rank == 2
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int rCount = table.Shape[0];
            int cCount = table.Shape[1];
            var result = new Tensor<T>(new[] { rCount });
            if (rCount == 0) return result;
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(table.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int r = 0; r < rCount; r++)
                {
                    int off = r * cCount;
                    double best = double.MaxValue;
                    for (int c = 0; c < cCount; c++)
                    {
                        double v = Unsafe.Add(ref src, off + c);
                        if (v < best) best = v;
                    }
                    Unsafe.Add(ref dst, r) = best;
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(table.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int r = 0; r < rCount; r++)
                {
                    int off = r * cCount;
                    float best = float.MaxValue;
                    for (int c = 0; c < cCount; c++)
                    {
                        float v = Unsafe.Add(ref src, off + c);
                        if (v < best) best = v;
                    }
                    Unsafe.Add(ref dst, r) = best;
                }
            }
            return result;
        }

        var masked = Engine.TensorWhere(Engine.TensorIsNan(table), Engine.TensorFullLike(table, NumOps.MaxValue), table);
        var min = AxisMin(masked, 1);
        return Engine.TensorMin(min, NumOps.MaxValue);
    }

    /// <summary>
    /// Returns order-preserving integer keys for every entry of a [rows, columns] tensor, row-major: within a row
    /// equal values share a key and smaller values get smaller keys; NaN entries get -1. Comparing the keys gives
    /// the same outcome as comparing the values, so scalar selection and sort logic can run on integers.
    /// </summary>
    internal static int[] DenseRowRanks(Tensor<T> table)
    {
        int rows = table.Shape[0];
        int columns = table.Shape[1];
        var ranks = new int[rows * columns];
        if (rows == 0 || columns == 0)
        {
            return ranks;
        }

        var (sorted, order) = Engine.TensorSort(table, 1, false);
        var opensGroup = Engine.TensorOnesLike(Engine.TensorSlice(sorted, new[] { 0, 0 }, new[] { rows, 1 }));
        if (columns > 1)
        {
            var right = Engine.TensorSlice(sorted, new[] { 0, 1 }, new[] { rows, columns - 1 });
            var left = Engine.TensorSlice(sorted, new[] { 0, 0 }, new[] { rows, columns - 1 });
            opensGroup = Engine.TensorConcatenate(new[] { opensGroup, Engine.TensorNotEquals(right, left) }, 1);
        }

        var isStart = new bool[rows * columns];
        var starts = Engine.TensorNonzero(opensGroup).ToArray();
        for (int s = 0; s + 1 < starts.Length; s += 2)
        {
            isStart[starts[s] * columns + starts[s + 1]] = true;
        }

        var positions = order.ToArray();
        for (int row = 0; row < rows; row++)
        {
            int rank = -1;
            int rowOffset = row * columns;
            for (int p = 0; p < columns; p++)
            {
                if (isStart[rowOffset + p])
                {
                    rank++;
                }

                ranks[rowOffset + positions[rowOffset + p]] = rank;
            }
        }

        var nanFlags = Engine.TensorWhere(Engine.TensorIsNan(table), Engine.TensorOnesLike(table), Engine.TensorZerosLike(table));
        var nanCoordinates = Engine.TensorNonzero(nanFlags).ToArray();
        for (int c = 0; c + 1 < nanCoordinates.Length; c += 2)
        {
            ranks[nanCoordinates[c] * columns + nanCoordinates[c + 1]] = -1;
        }

        return ranks;
    }

    /// <summary>
    /// Returns the (row, column) pairs, row-major, where <paramref name="mask"/> is nonzero, as a flat int array.
    /// </summary>
    internal static int[] NonzeroPairs(Tensor<T> mask)
    {
        return Engine.TensorNonzero(mask).ToArray();
    }

    /// <summary>
    /// Returns <paramref name="points"/> with its xyz columns replaced by <paramref name="positions"/>; any further
    /// feature columns are kept unchanged.
    /// </summary>
    internal static Tensor<T> WithPositions(Tensor<T> points, Tensor<T> positions)
    {
        int count = points.Shape[0];
        int features = points.Shape[1];
        if (features == 3)
        {
            return positions;
        }

        var rest = Engine.TensorSlice(points, new[] { 0, 3 }, new[] { count, features - 3 });
        return Engine.TensorConcatenate(new[] { positions, rest }, 1);
    }

    /// <summary>
    /// Returns the per-column minimum and maximum the way a running comparison seeded with the first row finds
    /// them: later NaN entries are skipped, and a column whose first entry is NaN reports NaN.
    /// </summary>
    internal static (Tensor<T> min, Tensor<T> max) RunningColumnBounds(Tensor<T> rows)
    {
        int columns = rows.Shape[1];
        var first = Engine.TensorSlice(rows, new[] { 0, 0 }, new[] { 1, columns });
        var masked = Engine.TensorWhere(Engine.TensorIsNan(rows), Engine.TensorBroadcastTo(first, rows.Shape.ToArray()), rows);
        var min = AxisMin(masked, 0);
        var max = Engine.ReduceMax(masked, new[] { 0 }, false);
        var firstRow = first.Reshape(columns);
        var firstIsNan = Engine.TensorIsNan(firstRow);
        return (Engine.TensorWhere(firstIsNan, firstRow, min), Engine.TensorWhere(firstIsNan, firstRow, max));
    }

    /// <summary>
    /// Returns true when any entry of <paramref name="values"/> is NaN.
    /// </summary>
    internal static bool AnyNan(Tensor<T> values)
    {
        if (IsDirectCpu() && IsDirectTensor(values)
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = values.Length;
            if (n == 0) return false;
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(values.AsSpan()));
                for (int i = 0; i < n; i++)
                    if (double.IsNaN(Unsafe.Add(ref src, i))) return true;
                return false;
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(values.AsSpan()));
                for (int i = 0; i < n; i++)
                    if (float.IsNaN(Unsafe.Add(ref src, i))) return true;
                return false;
            }
        }

        var flags = Engine.TensorWhere(Engine.TensorIsNan(values), Engine.TensorOnesLike(values), Engine.TensorZerosLike(values));
        return Engine.TensorCountNonzero(flags) > 0;
    }

    /// <summary>
    /// Returns the per-column minimum and maximum the way Math.Min/Math.Max folds seeded with
    /// <c>MaxValue</c>/<c>MinValue</c> find them: a column containing NaN reports NaN for both bounds.
    /// </summary>
    internal static (Tensor<T> min, Tensor<T> max) PropagatingColumnBounds(Tensor<T> rows)
    {
        var (min, max) = ColumnBounds(rows);
        // Only a type that can hold NaN reaches the replacement; decimal cannot convert NaN at all.
        if (!AnyNan(rows))
        {
            return (min, max);
        }

        var hasNan = ColumnHasNan(rows);
        var nan = Engine.TensorFullLike(min, NumOps.FromDouble(double.NaN));
        return (Engine.TensorWhere(hasNan, nan, min), Engine.TensorWhere(hasNan, nan, max));
    }

    /// <summary>
    /// Returns the largest entry the way a Math.Max fold does: NaN when any entry is NaN.
    /// </summary>
    internal static T PropagatingMax(Tensor<T> values)
    {
        return AnyNan(values) ? NumOps.FromDouble(double.NaN) : Engine.TensorMaxValue(values);
    }
}
