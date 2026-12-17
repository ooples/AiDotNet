using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Helpers;

/// <summary>
/// Scores one query vector against many candidates with the semantics of
/// <see cref="VectorHelper.CosineSimilarity{T}(Vector{T}, Vector{T}, double)"/>, as whole-tensor engine operations.
/// </summary>
/// <remarks>
/// Each score is <c>dot / sqrt(|q|^2 |c|^2)</c> clamped to [-1, 1], or 0 when that denominator is not above
/// <c>epsilon</c> (zero vectors and NaN norms score 0, as in the scalar helper). Reductions and
/// normalization use double precision so low-precision norm products do not overflow.
/// </remarks>
internal static class BatchCosineSimilarity
{
    private static int BlockRows(int width) => Math.Max(1, Math.Min(1024, 262144 / Math.Max(1, width)));

    /// <summary>Cosine similarity of <paramref name="query"/> with each candidate, in candidate order.</summary>
    /// <exception cref="ArgumentNullException">The query or a candidate is null.</exception>
    /// <exception cref="ArgumentException">A candidate's length differs from the query's.</exception>
    public static Tensor<T> Scores<T>(Vector<T> query, IEnumerable<Vector<T>> candidates, double epsilon = 1e-10)
    {
        if (query is null) throw new ArgumentNullException(nameof(query));
        if (candidates is null) throw new ArgumentNullException(nameof(candidates));

        if (AiDotNetEngine.Current is CpuEngine && !GraphMode.IsActive)
        {
            if (typeof(T) == typeof(double))
            {
                return ScoresDouble(query, candidates, epsilon);
            }

            if (typeof(T) == typeof(float))
            {
                return ScoresFloat(query, candidates, epsilon);
            }
        }

        var rows = new List<Tensor<T>>();
        var scores = new List<T>();
        int blockRows = BlockRows(query.Length);
        foreach (var candidate in candidates)
        {
            if (candidate is null) throw new ArgumentNullException(nameof(candidates));
            if (candidate.Length != query.Length)
                throw new ArgumentException(
                    $"Vectors must have equal length for cosine similarity; got {query.Length} and {candidate.Length}.");
            // An iterator may reuse its vector buffer for the next candidate.
            rows.Add(new Tensor<T>(candidate.AsSpan().ToArray(), [query.Length]));
            if (rows.Count == blockRows)
            {
                scores.AddRange(RowScores(query, Tensor<T>.Stack(rows.ToArray()), epsilon).ToArray());
                rows.Clear();
            }
        }

        if (rows.Count > 0)
            scores.AddRange(RowScores(query, Tensor<T>.Stack(rows.ToArray()), epsilon).ToArray());
        return new Tensor<T>(scores.ToArray(), [scores.Count]);
    }

    /// <summary>Cosine similarity of <paramref name="query"/> with each row of a <c>[n, query.Length]</c> tensor.</summary>
    public static Tensor<T> RowScores<T>(Vector<T> query, Tensor<T> rows, double epsilon = 1e-10)
    {
        if (query is null) throw new ArgumentNullException(nameof(query));
        if (rows is null) throw new ArgumentNullException(nameof(rows));
        if (rows.Rank != 2 || rows.Shape[1] != query.Length)
            throw new ArgumentException(
                $"Vectors must have equal length for cosine similarity; got {query.Length} and {(rows.Rank == 2 ? rows.Shape[1] : rows.Length)}.");

        int count = rows.Shape[0];
        if (count == 0 || query.Length == 0)
            return new Tensor<T>(new[] { count });

        if (AiDotNetEngine.Current is CpuEngine && !GraphMode.IsActive && rows is not SparseTensor<T> && rows.IsContiguous)
        {
            if (typeof(T) == typeof(double))
            {
                return RowScoresDouble(query, rows, count, query.Length, epsilon);
            }

            if (typeof(T) == typeof(float))
            {
                return RowScoresFloat(query, rows, count, query.Length, epsilon);
            }
        }

        var result = new Tensor<T>([count]);
        int blockRows = BlockRows(query.Length);
        for (int start = 0; start < count;)
        {
            int blockCount = Math.Min(blockRows, count - start);
            var block = AiDotNetEngine.Current.TensorSlice(rows, [start, 0], [blockCount, query.Length]);
            RowScoresBlock(query, block, epsilon).CopyTo(result.AsWritableSpan().Slice(start, blockCount));
            start += blockCount;
        }
        return result;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double ClampCosine(double dot, double rowNormSq, double queryNormSq, double epsilon)
    {
        double denom = Math.Sqrt(rowNormSq * queryNormSq);
        if (!(denom > epsilon))
        {
            return 0.0;
        }

        double ratio = dot / denom;
        if (ratio > 1.0) return 1.0;
        if (ratio < -1.0) return -1.0;
        return ratio;
    }

    private static double SquaredNormDouble(ref double q, int width)
    {
        double sum = 0.0;
        for (int i = 0; i < width; i++)
        {
            double v = Unsafe.Add(ref q, i);
            sum += v * v;
        }

        return sum;
    }

    private static double SquaredNormFloatAsDouble(ref float q, int width)
    {
        double sum = 0.0;
        for (int i = 0; i < width; i++)
        {
            double v = Unsafe.Add(ref q, i);
            sum += v * v;
        }

        return sum;
    }

    private static double ScoreRowDouble(ref double q, ref double c, int width, double qNormSq, double epsilon)
    {
        double dot = 0.0;
        double cNormSq = 0.0;
        for (int i = 0; i < width; i++)
        {
            double qv = Unsafe.Add(ref q, i);
            double cv = Unsafe.Add(ref c, i);
            dot += qv * cv;
            cNormSq += cv * cv;
        }

        return ClampCosine(dot, cNormSq, qNormSq, epsilon);
    }

    private static float ScoreRowFloat(ref float q, ref float c, int width, double qNormSq, double epsilon)
    {
        double dot = 0.0;
        double cNormSq = 0.0;
        for (int i = 0; i < width; i++)
        {
            double qv = Unsafe.Add(ref q, i);
            double cv = Unsafe.Add(ref c, i);
            dot += qv * cv;
            cNormSq += cv * cv;
        }

        return (float)ClampCosine(dot, cNormSq, qNormSq, epsilon);
    }

    private static Tensor<T> ScoresDouble<T>(Vector<T> query, IEnumerable<Vector<T>> candidates, double epsilon)
    {
        int width = query.Length;
        ref double qRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(query.AsSpan()));
        double qNormSq = SquaredNormDouble(ref qRef, width);

        if (candidates is Vector<T>[] arr)
        {
            var result = new Tensor<T>(new[] { arr.Length });
            ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            for (int i = 0; i < arr.Length; i++)
            {
                var candidate = arr[i];
                if (candidate is null) throw new ArgumentNullException(nameof(candidates));
                if (candidate.Length != width)
                    throw new ArgumentException(
                        $"Vectors must have equal length for cosine similarity; got {width} and {candidate.Length}.");
                ref double cRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(candidate.AsSpan()));
                Unsafe.Add(ref dst, i) = width == 0 ? 0.0 : ScoreRowDouble(ref qRef, ref cRef, width, qNormSq, epsilon);
            }

            return result;
        }

        if (candidates is List<Vector<T>> srcList)
        {
            var result = new Tensor<T>(new[] { srcList.Count });
            ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            for (int i = 0; i < srcList.Count; i++)
            {
                var candidate = srcList[i];
                if (candidate is null) throw new ArgumentNullException(nameof(candidates));
                if (candidate.Length != width)
                    throw new ArgumentException(
                        $"Vectors must have equal length for cosine similarity; got {width} and {candidate.Length}.");
                ref double cRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(candidate.AsSpan()));
                Unsafe.Add(ref dst, i) = width == 0 ? 0.0 : ScoreRowDouble(ref qRef, ref cRef, width, qNormSq, epsilon);
            }

            return result;
        }

        if (candidates is ICollection<Vector<T>> col)
        {
            var result = new Tensor<T>(new[] { col.Count });
            ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            int idx = 0;
            foreach (var candidate in col)
            {
                if (candidate is null) throw new ArgumentNullException(nameof(candidates));
                if (candidate.Length != width)
                    throw new ArgumentException(
                        $"Vectors must have equal length for cosine similarity; got {width} and {candidate.Length}.");
                ref double cRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(candidate.AsSpan()));
                Unsafe.Add(ref dst, idx++) = width == 0 ? 0.0 : ScoreRowDouble(ref qRef, ref cRef, width, qNormSq, epsilon);
            }

            return result;
        }

        var list = new List<double>();
        foreach (var candidate in candidates)
        {
            if (candidate is null) throw new ArgumentNullException(nameof(candidates));
            if (candidate.Length != width)
                throw new ArgumentException(
                    $"Vectors must have equal length for cosine similarity; got {width} and {candidate.Length}.");
            ref double cRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(candidate.AsSpan()));
            list.Add(width == 0 ? 0.0 : ScoreRowDouble(ref qRef, ref cRef, width, qNormSq, epsilon));
        }

        var outTensor = new Tensor<T>(new[] { list.Count });
        if (list.Count > 0)
        {
            ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outTensor.AsWritableSpan()));
            for (int i = 0; i < list.Count; i++)
            {
                Unsafe.Add(ref dst, i) = list[i];
            }
        }

        return outTensor;
    }

    private static Tensor<T> ScoresFloat<T>(Vector<T> query, IEnumerable<Vector<T>> candidates, double epsilon)
    {
        int width = query.Length;
        ref float qRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(query.AsSpan()));
        double qNormSq = SquaredNormFloatAsDouble(ref qRef, width);

        if (candidates is Vector<T>[] arr)
        {
            var result = new Tensor<T>(new[] { arr.Length });
            ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            for (int i = 0; i < arr.Length; i++)
            {
                var candidate = arr[i];
                if (candidate is null) throw new ArgumentNullException(nameof(candidates));
                if (candidate.Length != width)
                    throw new ArgumentException(
                        $"Vectors must have equal length for cosine similarity; got {width} and {candidate.Length}.");
                ref float cRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(candidate.AsSpan()));
                Unsafe.Add(ref dst, i) = width == 0 ? 0.0f : ScoreRowFloat(ref qRef, ref cRef, width, qNormSq, epsilon);
            }

            return result;
        }

        if (candidates is List<Vector<T>> srcList)
        {
            var result = new Tensor<T>(new[] { srcList.Count });
            ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            for (int i = 0; i < srcList.Count; i++)
            {
                var candidate = srcList[i];
                if (candidate is null) throw new ArgumentNullException(nameof(candidates));
                if (candidate.Length != width)
                    throw new ArgumentException(
                        $"Vectors must have equal length for cosine similarity; got {width} and {candidate.Length}.");
                ref float cRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(candidate.AsSpan()));
                Unsafe.Add(ref dst, i) = width == 0 ? 0.0f : ScoreRowFloat(ref qRef, ref cRef, width, qNormSq, epsilon);
            }

            return result;
        }

        if (candidates is ICollection<Vector<T>> col)
        {
            var result = new Tensor<T>(new[] { col.Count });
            ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            int idx = 0;
            foreach (var candidate in col)
            {
                if (candidate is null) throw new ArgumentNullException(nameof(candidates));
                if (candidate.Length != width)
                    throw new ArgumentException(
                        $"Vectors must have equal length for cosine similarity; got {width} and {candidate.Length}.");
                ref float cRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(candidate.AsSpan()));
                Unsafe.Add(ref dst, idx++) = width == 0 ? 0.0f : ScoreRowFloat(ref qRef, ref cRef, width, qNormSq, epsilon);
            }

            return result;
        }

        var list = new List<float>();
        foreach (var candidate in candidates)
        {
            if (candidate is null) throw new ArgumentNullException(nameof(candidates));
            if (candidate.Length != width)
                throw new ArgumentException(
                    $"Vectors must have equal length for cosine similarity; got {width} and {candidate.Length}.");
            ref float cRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(candidate.AsSpan()));
            list.Add(width == 0 ? 0.0f : ScoreRowFloat(ref qRef, ref cRef, width, qNormSq, epsilon));
        }

        var outTensor = new Tensor<T>(new[] { list.Count });
        if (list.Count > 0)
        {
            ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outTensor.AsWritableSpan()));
            for (int i = 0; i < list.Count; i++)
            {
                Unsafe.Add(ref dst, i) = list[i];
            }
        }

        return outTensor;
    }

    private static Tensor<T> RowScoresDouble<T>(Vector<T> query, Tensor<T> rows, int count, int width, double epsilon)
    {
        var result = new Tensor<T>(new[] { count });
        ref double qRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(query.AsSpan()));
        ref double rRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(rows.AsSpan()));
        ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
        double qNormSq = SquaredNormDouble(ref qRef, width);
        for (int r = 0; r < count; r++)
        {
            Unsafe.Add(ref dst, r) = ScoreRowDouble(ref qRef, ref Unsafe.Add(ref rRef, r * width), width, qNormSq, epsilon);
        }

        return result;
    }

    private static Tensor<T> RowScoresFloat<T>(Vector<T> query, Tensor<T> rows, int count, int width, double epsilon)
    {
        var result = new Tensor<T>(new[] { count });
        ref float qRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(query.AsSpan()));
        ref float rRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(rows.AsSpan()));
        ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
        double qNormSq = SquaredNormFloatAsDouble(ref qRef, width);
        for (int r = 0; r < count; r++)
        {
            Unsafe.Add(ref dst, r) = ScoreRowFloat(ref qRef, ref Unsafe.Add(ref rRef, r * width), width, qNormSq, epsilon);
        }

        return result;
    }

    private static Tensor<T> RowScoresBlock<T>(Vector<T> query, Tensor<T> rows, double epsilon)
    {
        int count = rows.Shape[0];
        var engine = AiDotNetEngine.Current;
        var queryColumn = Tensor<T>.FromVector(query, new[] { query.Length, 1 }).Cast<double>();
        var wideRows = rows.Cast<double>();
        var dots = engine.Reshape(engine.TensorMatMul(wideRows, queryColumn), new[] { count });
        double querySquaredNorm = engine.DotProduct(queryColumn.ToVector(), queryColumn.ToVector());
        var rowSquaredNorms = engine.ReduceSum(engine.TensorSquare(wideRows), new[] { 1 }, false);
        var denominators = engine.TensorSqrt(engine.TensorMultiplyScalar(rowSquaredNorms, querySquaredNorm));

        var valid = engine.TensorGreaterThan(denominators, epsilon);
        var ones = new Tensor<double>(new[] { count });
        ones.Fill(1.0);
        var safeDenominators = engine.TensorWhere(valid, denominators, ones);
        var ratios = engine.TensorClamp(engine.TensorDivide(dots, safeDenominators), -1.0, 1.0);
        return engine.TensorWhere(valid, ratios, new Tensor<double>(new[] { count })).Cast<T>();
    }
}
