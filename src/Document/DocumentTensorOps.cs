using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Audio;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Document;

/// <summary>
/// Whole-tensor helpers shared by the document models (input normalization, greedy decoding, score
/// maps), written with engine operations so callers do not loop over elements.
/// </summary>
internal static class DocumentTensorOps
{
    private static bool IsDirectCpu<T>(IEngine engine)
        => engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null;

    private static bool IsDirectTensor<T>(Tensor<T> tensor)
        => tensor is not SparseTensor<T> && tensor.IsContiguous && !tensor.HasPendingGpuData;
    /// <summary>ImageNet channel means on the [0, 1] pixel scale.</summary>
    internal static readonly double[] ImageNetMean = { 0.485, 0.456, 0.406 };

    /// <summary>ImageNet channel standard deviations on the [0, 1] pixel scale.</summary>
    internal static readonly double[] ImageNetStd = { 0.229, 0.224, 0.225 };

    /// <summary>The 0.5 / 0.5 statistics of BEiT, DiT, LayoutLMv3, UDOP and Donut (maps [0, 1] to [-1, 1]).</summary>
    internal static readonly double[] HalfStatistics = { 0.5, 0.5, 0.5 };

    /// <summary>OpenAI CLIP channel means.</summary>
    internal static readonly double[] ClipMean = { 0.48145466, 0.4578275, 0.40821073 };

    /// <summary>OpenAI CLIP channel standard deviations.</summary>
    internal static readonly double[] ClipStd = { 0.26862954, 0.26130258, 0.27577711 };

    /// <summary>
    /// <c>(x - mean[c]) / std[c]</c> over a <c>[B, C, H, W]</c> image, where channels past the end of the
    /// tables use <paramref name="fallback"/> for both the mean and the standard deviation.
    /// </summary>
    internal static Tensor<T> NormalizeChannels<T>(
        IEngine engine, Tensor<T> image, double[] means, double[] stds, double fallback = 0.5)
    {
        if (IsDirectCpu<T>(engine) && IsDirectTensor(image) && image.Rank == 4
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int b = image.Shape[0];
            int c = image.Shape[1];
            int h = image.Shape[2];
            int w = image.Shape[3];
            int hw = h * w;
            var result = new Tensor<T>(new[] { b, c, h, w });
            if (b == 0 || c == 0 || hw == 0)
                return result;

            var buf = ArrayPool<double>.Shared.Rent(c * 2);
            try
            {
                for (int ch = 0; ch < c; ch++)
                {
                    buf[ch] = ch < means.Length ? means[ch] : fallback;
                    buf[c + ch] = 1.0 / (ch < stds.Length ? stds[ch] : fallback);
                }

                if (typeof(T) == typeof(double))
                {
                    ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(image.AsSpan()));
                    ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    int idx = 0;
                    for (int bi = 0; bi < b; bi++)
                    {
                        for (int ch = 0; ch < c; ch++)
                        {
                            double m = buf[ch];
                            double inv = buf[c + ch];
                            int end = idx + hw;
                            for (; idx < end; idx++)
                                Unsafe.Add(ref dst, idx) = (Unsafe.Add(ref src, idx) - m) * inv;
                        }
                    }
                }
                else
                {
                    ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(image.AsSpan()));
                    ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    int idx = 0;
                    for (int bi = 0; bi < b; bi++)
                    {
                        for (int ch = 0; ch < c; ch++)
                        {
                            float m = (float)buf[ch];
                            float inv = (float)buf[c + ch];
                            int end = idx + hw;
                            for (; idx < end; idx++)
                                Unsafe.Add(ref dst, idx) = (Unsafe.Add(ref src, idx) - m) * inv;
                        }
                    }
                }
            }
            finally
            {
                ArrayPool<double>.Shared.Return(buf);
            }

            return result;
        }

        var numOps = MathHelper.GetNumericOperations<T>();
        int channels = image.Shape[1];
        var mean = Enumerable.Range(0, channels).Select(c => c < means.Length ? means[c] : fallback).ToArray();
        var inverse = Enumerable.Range(0, channels).Select(c => 1.0 / (c < stds.Length ? stds[c] : fallback)).ToArray();
        var shape = image.Shape.ToArray();
        var meanTensor = new Tensor<T>(new[] { 1, channels, 1, 1 }, new Vector<T>(mean.Select(numOps.FromDouble).ToArray()));
        var inverseTensor = new Tensor<T>(new[] { 1, channels, 1, 1 }, new Vector<T>(inverse.Select(numOps.FromDouble).ToArray()));
        return engine.TensorMultiply(
            engine.TensorSubtract(image, engine.TensorBroadcastTo(meanTensor, shape)),
            engine.TensorBroadcastTo(inverseTensor, shape));
    }

    /// <summary>
    /// The greedy token of every row of a <c>[rows, vocab]</c> score matrix: the first strict maximum of the
    /// row (later ties never replace it, NaN never wins, 0 when nothing beats -infinity). The column index is
    /// produced as an int by the engine's arg-max, never compared in T: Half holds every integer only up to
    /// 2048, so an index ramp in T would merge neighbouring vocabulary ids.
    /// </summary>
    internal static int[] RowArgMax<T>(IEngine engine, Tensor<T> scores)
    {
        int rows = scores.Shape[0];
        if (rows == 0)
            return Array.Empty<int>();
        if (scores.Length == 0)
            return new int[rows];

        if (IsDirectCpu<T>(engine) && IsDirectTensor(scores) && scores.Rank == 2
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int cols = scores.Shape[1];
            var result = new int[rows];
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scores.AsSpan()));
                for (int r = 0; r < rows; r++)
                {
                    int off = r * cols;
                    double best = double.NegativeInfinity;
                    int bestIdx = 0;
                    for (int c = 0; c < cols; c++)
                    {
                        double v = Unsafe.Add(ref src, off + c);
                        if (v > best)
                        {
                            best = v;
                            bestIdx = c;
                        }
                    }

                    result[r] = bestIdx;
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scores.AsSpan()));
                for (int r = 0; r < rows; r++)
                {
                    int off = r * cols;
                    float best = float.NegativeInfinity;
                    int bestIdx = 0;
                    for (int c = 0; c < cols; c++)
                    {
                        float v = Unsafe.Add(ref src, off + c);
                        if (v > best)
                        {
                            best = v;
                            bestIdx = c;
                        }
                    }

                    result[r] = bestIdx;
                }
            }

            return result;
        }

        var ranked = engine.TensorWhere(engine.TensorIsNan(scores),
            Tensor<T>.CreateDefault(scores.Shape.ToArray(), AudioEngineOps.NegativeInfinityOrMin<T>()), scores);
        return engine.TensorArgMax(ranked, 1).ToArray();
    }

    /// <summary>
    /// The token of each of the first <c>min(rows, maxLength)</c> rows of a decoder output whose first axis is the
    /// sequence (the remaining axes are the vocabulary), with its softmax probability: the greedy token at
    /// <paramref name="temperature"/> 0, otherwise a temperature sample (one seeded engine draw per row, see
    /// <see cref="SampleWithProbabilities{T}"/>).
    /// </summary>
    internal static (int[] Tokens, T[] Probabilities) DecodeRows<T>(IEngine engine, Tensor<T> output, int maxLength, double temperature, int seed)
    {
        // Document decoders emit [Batch, Time, Classes]; a single page's batch axis is dropped so the rows are the steps.
        if (output.Rank == 3 && output.Shape[0] == 1)
            output = engine.Reshape(output, new[] { output.Shape[1], output.Shape[2] });
        int rows = output.Rank == 0 ? 0 : Math.Min(output.Shape[0], maxLength);
        if (rows <= 0 || output.Length == 0)
            return (Array.Empty<int>(), Array.Empty<T>());
        int vocab = output.Length / output.Shape[0];
        var matrix = engine.Reshape(output, new[] { output.Shape[0], vocab });
        var head = rows == output.Shape[0] ? matrix : engine.TensorSlice(matrix, new[] { 0, 0 }, new[] { rows, vocab });
        var (tokens, probabilities) = temperature > 0.0
            ? SampleWithProbabilities(engine, head, MathHelper.GetNumericOperations<T>().FromDouble(temperature), seed)
            : GreedyWithProbabilities(engine, head);
        return (tokens, probabilities.ToArray());
    }

    /// <summary>
    /// The rows <c>i &lt; min(rows, limit)</c> of an output viewed as <c>[rows, columns]</c> whose value in
    /// <paramref name="column"/> is at least <paramref name="threshold"/> (NaN never qualifies), in ascending
    /// row order, with those values.
    /// </summary>
    internal static (int[] Rows, T[] Scores) RowsAtLeast<T>(IEngine engine, Tensor<T> output, int limit, int column, T threshold)
    {
        var scores = ColumnHead(engine, output, limit, column);
        if (scores.Length == 0)
            return (Array.Empty<int>(), Array.Empty<T>());
        var hit = engine.TensorGreaterEqual(scores, Tensor<T>.CreateDefault(new[] { scores.Length }, threshold));
        int[] rows = engine.TensorNonzero(hit).ToArray();
        if (rows.Length == 0)
            return (rows, Array.Empty<T>());
        var picked = engine.TensorIndexSelect(scores, new Tensor<int>((int[])rows.Clone(), new[] { rows.Length }), 0);
        return (rows, picked.ToArray());
    }

    /// <summary>
    /// Column <paramref name="column"/> of the first <c>min(rows, limit)</c> rows of an output viewed as
    /// <c>[rows, columns]</c> (its first axis is the row axis).
    /// </summary>
    internal static Tensor<T> ColumnHead<T>(IEngine engine, Tensor<T> output, int limit, int column)
    {
        int rows = output.Rank == 0 ? 0 : Math.Min(output.Shape[0], limit);
        if (rows <= 0 || output.Length == 0)
            return new Tensor<T>(new[] { 0 });
        int columns = output.Length / output.Shape[0];
        if (column < 0 || column >= columns)
            throw new IndexOutOfRangeException($"Column {column} is outside the output's {columns} columns.");
        var matrix = engine.Reshape(output, new[] { output.Shape[0], columns });
        return engine.Reshape(engine.TensorSlice(matrix, new[] { 0, column }, new[] { rows, 1 }), new[] { rows });
    }

    /// <summary>
    /// The greedy token of every row of <c>[rows, vocab]</c> logits and its softmax probability
    /// <c>1 / sum_v exp(l_v - max)</c>; the probability is 0 where that sum is not positive (NaN rows).
    /// </summary>
    internal static (int[] Tokens, Tensor<T> Probabilities) GreedyWithProbabilities<T>(IEngine engine, Tensor<T> logits)
    {
        if (IsDirectCpu<T>(engine) && IsDirectTensor(logits) && logits.Rank == 2
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int rCount = logits.Shape[0];
            int vocab = logits.Shape[1];
            var toks = rCount == 0 ? Array.Empty<int>() : new int[rCount];
            var probs = new Tensor<T>(new[] { rCount });
            if (rCount == 0 || vocab == 0)
                return (toks, probs);

            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(logits.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(probs.AsWritableSpan()));
                for (int r = 0; r < rCount; r++)
                {
                    int off = r * vocab;
                    double best = double.NegativeInfinity;
                    int bestIdx = 0;
                    bool hasNan = false;
                    for (int v = 0; v < vocab; v++)
                    {
                        double val = Unsafe.Add(ref src, off + v);
                        if (double.IsNaN(val))
                            hasNan = true;
                        else if (val > best)
                        {
                            best = val;
                            bestIdx = v;
                        }
                    }

                    toks[r] = bestIdx;
                    if (hasNan)
                    {
                        Unsafe.Add(ref dst, r) = 0.0;
                    }
                    else
                    {
                        double rowSumExp = 0.0;
                        for (int v = 0; v < vocab; v++)
                            rowSumExp += Math.Exp(Unsafe.Add(ref src, off + v) - best);
                        Unsafe.Add(ref dst, r) = rowSumExp > 0.0 ? 1.0 / rowSumExp : 0.0;
                    }
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(logits.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(probs.AsWritableSpan()));
                for (int r = 0; r < rCount; r++)
                {
                    int off = r * vocab;
                    float best = float.NegativeInfinity;
                    int bestIdx = 0;
                    bool hasNan = false;
                    for (int v = 0; v < vocab; v++)
                    {
                        float val = Unsafe.Add(ref src, off + v);
                        if (float.IsNaN(val))
                            hasNan = true;
                        else if (val > best)
                        {
                            best = val;
                            bestIdx = v;
                        }
                    }

                    toks[r] = bestIdx;
                    if (hasNan)
                    {
                        Unsafe.Add(ref dst, r) = 0.0f;
                    }
                    else
                    {
                        double rowSumExp = 0.0;
                        for (int v = 0; v < vocab; v++)
                            rowSumExp += (float)Math.Exp(Unsafe.Add(ref src, off + v) - best);
                        Unsafe.Add(ref dst, r) = rowSumExp > 0.0 ? (float)(1.0 / rowSumExp) : 0.0f;
                    }
                }
            }

            return (toks, probs);
        }

        int rows = logits.Shape[0];
        var shape = logits.Shape.ToArray();
        int[] tokens = RowArgMax(engine, logits);
        var max = engine.TensorBroadcastTo(engine.ReduceMax(logits, new[] { 1 }, true), shape);
        // The partition function is summed in double: a Half running sum stops growing once its spacing exceeds
        // the addends (at 2048 for terms near 1), so a large vocabulary would report too high a probability.
        var sumExp = engine.ReduceSum(Wide(engine.TensorExp(engine.TensorSubtract(logits, max))), new[] { 1 }, false);
        var zeros = Tensor<double>.CreateDefault(new[] { rows }, 0.0);
        var ones = Tensor<double>.CreateDefault(new[] { rows }, 1.0);
        var positive = engine.TensorGreaterThan(sumExp, 0.0);
        var probabilities = engine.TensorWhere(positive, engine.TensorDivide(ones, engine.TensorWhere(positive, sumExp, ones)), zeros);
        return (tokens, probabilities.Cast<T>());
    }

    /// <summary>
    /// Temperature sampling of one token per row of <c>[rows, vocab]</c> logits: with scores
    /// <c>s_v = exp(l_v / t - max)</c>, the token is the first v whose cumulative score reaches
    /// <c>u * sum(s)</c> for a uniform draw u (the last token, with probability 0, when rounding leaves
    /// none), and its probability is <c>s_v / sum(s)</c>. Rows whose sum is not positive give token 0 with
    /// probability 0. The draws come from one seeded engine call.
    /// </summary>
    /// <remarks>
    /// The cumulative scores are accumulated in double (a Half running sum stalls at 2048 and loses every
    /// later term), and the chosen index is found and gathered as an int: it is the engine's first arg-max of
    /// the "cumulative share reached the draw" mask, never a count or an index ramp held in T, which Half
    /// cannot represent past 2048.
    /// </remarks>
    internal static (int[] Tokens, Tensor<T> Probabilities) SampleWithProbabilities<T>(
        IEngine engine, Tensor<T> logits, T temperature, int seed)
    {
        int rows = logits.Shape[0];
        int vocab = logits.Shape[1];
        var shape = new[] { rows, vocab };
        var column = new[] { rows, 1 };
        // Shifted by the row maximum before the temperature, so every shifted logit is at most 0, then divided in
        // double: a quotient past Half's 65,504 was +inf, inf - inf made the row NaN and it fell to the zero-mass branch.
        var shifted = engine.TensorSubtract(logits, engine.TensorBroadcastTo(engine.ReduceMax(logits, new[] { 1 }, true), shape));
        var scores = engine.TensorExp(engine.TensorDivideScalar(
            shifted.Cast<double>(), MathHelper.GetNumericOperations<T>().ToDouble(temperature)));
        var cumulative = engine.TensorCumSum(scores, 1);
        var sum = engine.TensorSlice(cumulative, new[] { 0, vocab - 1 }, column);
        var positive = engine.TensorGreaterThan(sum, 0.0);
        var safeSum = engine.TensorWhere(positive, sum, Tensor<double>.CreateDefault(column, 1.0));
        var normalized = engine.TensorDivide(cumulative, engine.TensorBroadcastTo(safeSum, shape));
        var draw = engine.TensorUniform<double>(column, 0.0, 1.0, seed);
        var reached = engine.TensorGreaterEqual(normalized, engine.TensorBroadcastTo(draw, shape));
        var (first, any) = RowMax(engine, reached, vocab);
        double[] anyReached = any.ToArray();
        double[] total = sum.ToArray();

        // Rows with no positive mass give token 0 (probability 0); rows where rounding left the draw unreached
        // give the last token (probability 0); every other row gives its first reaching token.
        int[] tokens = Enumerable.Range(0, rows)
            .Select(r => !(total[r] > 0.0) ? 0 : anyReached[r] > 0.0 ? first[r] : vocab - 1).ToArray();
        int[] flat = tokens.Select((token, r) => (r * vocab) + token).ToArray();
        var picked = engine.TensorIndexSelect(engine.Reshape(scores, new[] { rows * vocab }), new Tensor<int>(flat, new[] { rows }), 0);
        var valid = new Tensor<double>(Enumerable.Range(0, rows)
            .Select(r => total[r] > 0.0 && anyReached[r] > 0.0 ? 1.0 : 0.0).ToArray(), new[] { rows });
        var probability = engine.TensorWhere(valid,
            engine.TensorDivide(picked, engine.Reshape(safeSum, new[] { rows })), Tensor<double>.CreateDefault(new[] { rows }, 0.0));
        return (tokens, probability.Cast<T>());
    }

    /// <summary>
    /// The mean of the positive values among the first <paramref name="count"/> of <paramref name="values"/>,
    /// or 0 when none is positive.
    /// </summary>
    internal static T MeanOfPositivePrefix<T>(IEngine engine, Tensor<T> values, int count)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        if (count <= 0)
            return numOps.Zero;

        if (IsDirectCpu<T>(engine) && IsDirectTensor(values) && values.Length >= count
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            double sum = 0.0;
            int cnt = 0;
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(values.AsSpan()));
                for (int i = 0; i < count; i++)
                {
                    double v = Unsafe.Add(ref src, i);
                    if (v > 0.0) { sum += v; cnt++; }
                }

                double res = cnt > 0 ? sum / cnt : 0.0;
                return Unsafe.As<double, T>(ref res);
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(values.AsSpan()));
                for (int i = 0; i < count; i++)
                {
                    float v = Unsafe.Add(ref src, i);
                    if (v > 0.0f) { sum += v; cnt++; }
                }

                float res = cnt > 0 ? (float)(sum / cnt) : 0.0f;
                return Unsafe.As<float, T>(ref res);
            }
        }

        var head = count == values.Length ? values : engine.TensorSlice(values, new[] { 0 }, new[] { count });
        var positive = engine.TensorGreaterThan(head, numOps.Zero);
        int hits = engine.TensorCountNonzero(positive);
        if (hits == 0)
            return numOps.Zero;
        // Summed in double: a Half running sum of probabilities stalls at 2048 (a long decode has more steps).
        double total = engine.TensorSum(Wide(engine.TensorWhere(positive, head, Tensor<T>.CreateDefault(new[] { count }, numOps.Zero))));
        return numOps.FromDouble(total / hits);
    }

    /// <summary>
    /// Category indices ordered by descending logit (ties in ascending index order, NaN last - the order a
    /// stable <c>OrderByDescending</c> gives) with their softmax probabilities in that order.
    /// </summary>
    internal static (int[] Order, T[] Probabilities) RankedSoftmax<T>(IEngine engine, Tensor<T> logits)
    {
        var flat = AudioEngineOps.Flatten(engine, logits);
        int n = flat.Length;
        if (n == 0)
            return (Array.Empty<int>(), Array.Empty<T>());
        int[] order = AudioEngineOps.StableDescendingOrder(engine, flat);
        var probabilities = engine.Softmax(flat, 0);
        var ranked = engine.TensorIndexSelect(probabilities, new Tensor<int>((int[])order.Clone(), new[] { n }), 0);
        return (order, ranked.ToArray());
    }

    /// <summary>
    /// The first <paramref name="count"/> values of row <paramref name="row"/> of an output viewed as
    /// <c>[rows, columns]</c>.
    /// </summary>
    internal static Tensor<T> RowHead<T>(IEngine engine, Tensor<T> output, int row, int count)
    {
        int columns = output.Length / output.Shape[0];
        var matrix = engine.Reshape(output, new[] { output.Shape[0], columns });
        return engine.Reshape(engine.TensorSlice(matrix, new[] { row, 0 }, new[] { 1, count }), new[] { count });
    }

    /// <summary>
    /// <c>sum_t scores[t, labels[t]]</c> over a <c>[steps, classes]</c> score matrix (for example the
    /// log-likelihood of a label sequence under per-step log-probabilities).
    /// </summary>
    internal static T PickedSum<T>(IEngine engine, Tensor<T> scores, int[] labels)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        int steps = labels.Length;
        if (steps == 0)
            return numOps.Zero;

        if (IsDirectCpu<T>(engine) && IsDirectTensor(scores) && scores.Shape[0] > 0
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int cls = scores.Length / scores.Shape[0];
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scores.AsSpan()));
                double sum = 0.0;
                for (int t = 0; t < steps; t++)
                    sum += Unsafe.Add(ref src, t * cls + labels[t]);
                return Unsafe.As<double, T>(ref sum);
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scores.AsSpan()));
                float sum = 0.0f;
                for (int t = 0; t < steps; t++)
                    sum += Unsafe.Add(ref src, t * cls + labels[t]);
                return Unsafe.As<float, T>(ref sum);
            }
        }

        // Gathered at int positions t * classes + labels[t]: comparing an index ramp in T with the labels would
        // merge neighbouring ids once a vocabulary passes 2048 in Half.
        int rows = scores.Shape[0];
        int classes = scores.Length / rows;
        var flat = engine.Reshape(scores, new[] { rows * classes });
        int[] positions = labels.Select((label, t) => (t * classes) + label).ToArray();
        return engine.TensorSum(engine.TensorIndexSelect(flat, new Tensor<int>(positions, new[] { steps }), 0));
    }

    /// <summary>
    /// For each row of an output viewed as <c>[rows, columns]</c> (first <paramref name="columns"/> columns),
    /// the first strict maximum's column and the row maximum.
    /// </summary>
    internal static (int[] Arg, Tensor<T> Max) RowMax<T>(IEngine engine, Tensor<T> output, int columns)
    {
        int rows = output.Shape[0];
        int width = output.Length / rows;
        var matrix = engine.Reshape(output, new[] { rows, width });
        var head = columns == width ? matrix : engine.TensorSlice(matrix, new[] { 0, 0 }, new[] { rows, columns });
        return (RowArgMax(engine, head), engine.ReduceMax(head, new[] { 1 }, false));
    }

    /// <summary>The 1-D 0/1 mask of the <paramref name="values"/> that are at least <paramref name="threshold"/>.</summary>
    internal static Tensor<T> AtLeast<T>(IEngine engine, Tensor<T> values, T threshold)
        => engine.TensorGreaterEqual(values, Tensor<T>.CreateDefault(values.Shape.ToArray(), threshold));

    /// <summary>The positions of the nonzero entries of a 1-D mask, ascending.</summary>
    internal static int[] Hits<T>(IEngine engine, Tensor<T> mask)
        => mask.Length == 0 ? Array.Empty<int>() : engine.TensorNonzero(mask).ToArray();

    /// <summary>The entries of a 1-D tensor at the given positions.</summary>
    internal static T[] Pick<T>(IEngine engine, Tensor<T> values, int[] positions)
        => positions.Length == 0
            ? Array.Empty<T>()
            : engine.TensorIndexSelect(values, new Tensor<int>((int[])positions.Clone(), new[] { positions.Length }), 0).ToArray();

    /// <summary>Integer values (pixel coordinates, counts) converted to T in one bulk cast.</summary>
    internal static T[] ToT<T>(int[] values)
        => values.Length == 0 ? Array.Empty<T>() : new Tensor<int>((int[])values.Clone(), new[] { values.Length }).Cast<T>().ToArray();

    /// <summary>The integer <paramref name="values"/> as a 1-D T tensor.</summary>
    internal static Tensor<T> IntTensor<T>(int[] values)
        => new Tensor<int>((int[])values.Clone(), new[] { values.Length }).Cast<T>();

    /// <summary>The mean of <paramref name="values"/>, or 0 when there are none.</summary>
    internal static T Mean<T>(IEngine engine, T[] values)
        => values.Length == 0
            ? MathHelper.GetNumericOperations<T>().Zero
            : Mean(engine, new Tensor<T>((T[])values.Clone(), new[] { values.Length }));

    /// <summary>A contiguous double copy of <paramref name="values"/>, for reductions Half cannot carry.</summary>
    internal static Tensor<double> Wide<T>(Tensor<T> values) => values.Contiguous().Cast<double>();

    /// <summary>
    /// The mean of every value of <paramref name="values"/> (0 when it is empty), reduced in double and
    /// returned in T: a Half running sum stalls at 2048 for values near 1 (and overflows at 65504), so a mean
    /// over a large region would come out far too small.
    /// </summary>
    internal static T Mean<T>(IEngine engine, Tensor<T> values)
        => values.Length == 0
            ? MathHelper.GetNumericOperations<T>().Zero
            : MathHelper.GetNumericOperations<T>().FromDouble(engine.TensorMean(Wide(values)));

    /// <summary>
    /// For each row of an output viewed as <c>[rows, columns]</c>: the rows whose best class (first strict
    /// maximum of the first <paramref name="classes"/> columns, above 0) is not the background class 0 and
    /// reaches <paramref name="threshold"/>, with that class and score.
    /// </summary>
    internal static (int[] Rows, int[] Classes, T[] Scores) ForegroundRows<T>(IEngine engine, Tensor<T> output, int classes, T threshold)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        if (output.Rank == 0 || output.Shape[0] == 0 || output.Length == 0 || classes <= 0)
            return (Array.Empty<int>(), Array.Empty<int>(), Array.Empty<T>());
        var (arg, max) = RowMax(engine, output, classes);
        var keep = engine.TensorMultiply(engine.TensorGreaterThan(max, numOps.Zero), AtLeast(engine, max, threshold));
        // The class test stays in int (class ids are indices).
        int[] rows = Hits(engine, keep).Where(r => arg[r] > 0).ToArray();
        return (rows, rows.Select(r => arg[r]).ToArray(), Pick(engine, max, rows));
    }

    /// <summary>
    /// Extractive span answering over a <c>[seq, hidden]</c> output whose column 0 holds start logits and
    /// column <c>min(1, hidden - 1)</c> end logits, decoded as BERT (Devlin et al. 2019, Sec. 4.2) and the
    /// LayoutLM-family DocVQA heads do: the span <c>(s, e)</c> with <c>s &lt;= e &lt; s + maxAnswerLength</c>
    /// maximizing <c>start[s] + end[e]</c> (first such pair in row-major order), its confidence the product of
    /// the start and end softmax probabilities <c>p_start(s) * p_end(e)</c> (the question-answering pipeline's
    /// score), and the greedy token (first maximum over the first <paramref name="vocab"/> columns, kept when
    /// above 0) of every position in the span. No span (an empty window) gives no tokens and confidence 0.
    /// </summary>
    internal static (List<int> Tokens, T Confidence) SpanAnswer<T>(IEngine engine, Tensor<T> output, int hidden, int vocab, int maxAnswerLength)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        int seqLen = output.Shape[0];
        var tokens = new List<int>();
        int window = Math.Min(maxAnswerLength, seqLen);
        if (seqLen == 0 || output.Length == 0 || window <= 0)
            return (tokens, numOps.Zero);

        if (IsDirectCpu<T>(engine) && IsDirectTensor(output)
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int cols = output.Length / seqLen;
            int endCol = Math.Max(0, Math.Min(1, Math.Min(hidden, cols) - 1));
            int w = Math.Min(Math.Min(hidden, vocab), cols);
            int bStart = 0;
            int bEnd = 0;
            double bestScore = double.NegativeInfinity;
            double maxS = double.NegativeInfinity;
            double maxE = double.NegativeInfinity;
            bool nanS = false;
            bool nanE = false;

            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(output.AsSpan()));
                for (int s = 0; s < seqLen; s++)
                {
                    double sv = Unsafe.Add(ref src, s * cols);
                    double ev = Unsafe.Add(ref src, s * cols + endCol);
                    if (double.IsNaN(sv)) nanS = true;
                    else if (sv > maxS) maxS = sv;
                    if (double.IsNaN(ev)) nanE = true;
                    else if (ev > maxE) maxE = ev;
                }

                for (int s = 0; s < seqLen; s++)
                {
                    double sv = Unsafe.Add(ref src, s * cols);
                    int eLim = Math.Min(seqLen, s + window);
                    for (int e = s; e < eLim; e++)
                    {
                        double sc = sv + Unsafe.Add(ref src, e * cols + endCol);
                        if (sc > bestScore)
                        {
                            bestScore = sc;
                            bStart = s;
                            bEnd = e;
                        }
                    }
                }

                if (w > 0)
                {
                    for (int t = bStart; t <= bEnd; t++)
                    {
                        int off = t * cols;
                        double bestV = double.NegativeInfinity;
                        int bestTok = 0;
                        for (int c = 0; c < w; c++)
                        {
                            double val = Unsafe.Add(ref src, off + c);
                            if (val > bestV) { bestV = val; bestTok = c; }
                        }

                        if (bestTok > 0)
                            tokens.Add(bestTok);
                    }
                }

                double sumS = 0.0;
                double sumE = 0.0;
                if (!nanS)
                {
                    for (int s = 0; s < seqLen; s++)
                        sumS += Math.Exp(Unsafe.Add(ref src, s * cols) - maxS);
                }

                if (!nanE)
                {
                    for (int e = 0; e < seqLen; e++)
                        sumE += Math.Exp(Unsafe.Add(ref src, e * cols + endCol) - maxE);
                }

                double pS = nanS ? double.NaN : Math.Exp(Unsafe.Add(ref src, bStart * cols) - maxS) / sumS;
                double pE = nanE ? double.NaN : Math.Exp(Unsafe.Add(ref src, bEnd * cols + endCol) - maxE) / sumE;
                double conf = pS * pE;
                return (tokens, Unsafe.As<double, T>(ref conf));
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(output.AsSpan()));
                for (int s = 0; s < seqLen; s++)
                {
                    float sv = Unsafe.Add(ref src, s * cols);
                    float ev = Unsafe.Add(ref src, s * cols + endCol);
                    if (float.IsNaN(sv)) nanS = true;
                    else if (sv > maxS) maxS = sv;
                    if (float.IsNaN(ev)) nanE = true;
                    else if (ev > maxE) maxE = ev;
                }

                float bestF = float.NegativeInfinity;
                for (int s = 0; s < seqLen; s++)
                {
                    float sv = Unsafe.Add(ref src, s * cols);
                    int eLim = Math.Min(seqLen, s + window);
                    for (int e = s; e < eLim; e++)
                    {
                        float sc = sv + Unsafe.Add(ref src, e * cols + endCol);
                        if (sc > bestF)
                        {
                            bestF = sc;
                            bStart = s;
                            bEnd = e;
                        }
                    }
                }

                if (w > 0)
                {
                    for (int t = bStart; t <= bEnd; t++)
                    {
                        int off = t * cols;
                        float bestV = float.NegativeInfinity;
                        int bestTok = 0;
                        for (int c = 0; c < w; c++)
                        {
                            float val = Unsafe.Add(ref src, off + c);
                            if (val > bestV) { bestV = val; bestTok = c; }
                        }

                        if (bestTok > 0)
                            tokens.Add(bestTok);
                    }
                }

                double sumS = 0.0;
                double sumE = 0.0;
                if (!nanS)
                {
                    for (int s = 0; s < seqLen; s++)
                        sumS += Math.Exp(Unsafe.Add(ref src, s * cols) - maxS);
                }

                if (!nanE)
                {
                    for (int e = 0; e < seqLen; e++)
                        sumE += Math.Exp(Unsafe.Add(ref src, e * cols + endCol) - maxE);
                }

                float pS = nanS ? float.NaN : (float)(Math.Exp(Unsafe.Add(ref src, bStart * cols) - maxS) / sumS);
                float pE = nanE ? float.NaN : (float)(Math.Exp(Unsafe.Add(ref src, bEnd * cols + endCol) - maxE) / sumE);
                float conf = pS * pE;
                return (tokens, Unsafe.As<float, T>(ref conf));
            }
        }

        int columns = output.Length / seqLen;
        var matrix = engine.Reshape(output, new[] { seqLen, columns });
        int endColumn = Math.Min(1, Math.Min(hidden, columns) - 1);
        var start = engine.Reshape(engine.TensorSlice(matrix, new[] { 0, 0 }, new[] { seqLen, 1 }), new[] { seqLen });
        var end = engine.Reshape(engine.TensorSlice(matrix, new[] { 0, Math.Max(0, endColumn) }, new[] { seqLen, 1 }), new[] { seqLen });

        // Every (start, end) pair's score; pairs outside the band e - s in [0, window) are excluded. The band is
        // built from int offsets, so no index is ever compared in T.
        var pairShape = new[] { seqLen, seqLen };
        var pairs = engine.TensorAdd(
            engine.TensorBroadcastTo(engine.Reshape(start, new[] { seqLen, 1 }), pairShape),
            engine.TensorBroadcastTo(engine.Reshape(end, new[] { 1, seqLen }), pairShape));
        var band = new Tensor<int>(Enumerable.Range(0, seqLen * seqLen)
            .Select(i => (i % seqLen) - (i / seqLen))
            .Select(offset => offset >= 0 && offset < window ? 1 : 0).ToArray(), pairShape).Cast<T>();
        var candidates = engine.TensorWhere(band, pairs, Tensor<T>.CreateDefault(pairShape, AudioEngineOps.NegativeInfinityOrMin<T>()));
        int best = RowArgMax(engine, engine.Reshape(candidates, new[] { 1, seqLen * seqLen }))[0];
        int bestStart = best / seqLen, bestEnd = best % seqLen;

        int width = Math.Min(Math.Min(hidden, vocab), columns);
        if (width > 0)
        {
            var span = engine.TensorSlice(matrix, new[] { bestStart, 0 }, new[] { bestEnd - bestStart + 1, width });
            tokens.AddRange(RowArgMax(engine, span).Where(t => t > 0));
        }

        T startProbability = Pick(engine, engine.Softmax(start, 0), new[] { bestStart })[0];
        T endProbability = Pick(engine, engine.Softmax(end, 0), new[] { bestEnd })[0];
        return (tokens, numOps.Multiply(startProbability, endProbability));
    }

    /// <summary>
    /// Indices of a 1-D tensor by descending value, ties in ascending index order and NaN last (the order a
    /// stable <c>OrderByDescending</c> gives).
    /// </summary>
    internal static int[] DescendingOrder<T>(IEngine engine, Tensor<T> values)
        => values.Length == 0 ? Array.Empty<int>() : AudioEngineOps.StableDescendingOrder(engine, values);

    /// <summary>
    /// Node classification for the graph layout models (Doc-GCN, LayoutGraph): each of the first
    /// <paramref name="maxNodes"/> rows of a <c>[nodes, width]</c> head holds <paramref name="classes"/> class logits,
    /// optionally followed by a normalized <c>[x1, y1, x2, y2]</c> box in its last four columns. A node's class is
    /// its softmax argmax (every class is a real layout class, so none is skipped as background) and it is kept
    /// when that probability reaches <paramref name="threshold"/>. Its box is the box head's when the output has
    /// one, otherwise the node's own normalized box from <paramref name="nodeBoxes"/> <c>[N, 4]</c>, scaled to the page
    /// and clamped to it; a node whose box has no area is dropped. With neither there is no geometry to report.
    /// </summary>
    /// <exception cref="InvalidOperationException">The output has no box head and no node boxes are given.</exception>
    internal static List<LayoutRegion<T>> GraphLayoutRegions<T>(
        IEngine engine, Tensor<T> output, int maxNodes, int classes, int imageSize, double threshold, Tensor<T>? nodeBoxes = null)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        // A page with no nodes has no regions (and no row width to divide the length by).
        if (output.Rank == 0 || output.Shape[0] == 0 || output.Length == 0)
            return new List<LayoutRegion<T>>();
        int numNodes = Math.Min(output.Shape[0], maxNodes);
        int width = output.Shape.Length > 1 ? output.Length / output.Shape[0] : classes;
        int numClasses = Math.Min(width, classes);
        if (numNodes <= 0 || numClasses <= 0)
            return new List<LayoutRegion<T>>();

        var rows = engine.TensorSlice(engine.Reshape(output, new[] { output.Shape[0], width }), new[] { 0, 0 }, new[] { numNodes, width });
        var probabilities = engine.Softmax(engine.TensorSlice(rows, new[] { 0, 0 }, new[] { numNodes, numClasses }), 1);
        var (labels, scores) = RowMax(engine, probabilities, numClasses);
        int[] kept = Hits(engine, AtLeast(engine, scores, numOps.FromDouble(threshold)));
        T[] confidences = Pick(engine, scores, kept);

        Tensor<T> normalized;
        if (width >= classes + 4)
            normalized = engine.TensorSlice(rows, new[] { 0, width - 4 }, new[] { numNodes, 4 });
        else if (nodeBoxes is not null && nodeBoxes.Rank == 2 && nodeBoxes.Shape[0] >= numNodes && nodeBoxes.Shape[1] == 4)
            normalized = engine.TensorSlice(nodeBoxes, new[] { 0, 0 }, new[] { numNodes, 4 });
        else
            throw new InvalidOperationException(
                $"Layout regions need a bounding-box head (rows of at least {classes} + 4 values, got {width}) or the nodes' [N, 4] boxes.");
        var (boxes, hasArea) = PageBoxes(engine, normalized, imageSize);

        return kept.Select((node, k) => (node, k)).Where(p => hasArea[p.node]).Select(p => new LayoutRegion<T>
        {
            ElementType = (LayoutElementType)Math.Min(labels[p.node], (int)LayoutElementType.Other),
            Confidence = confidences[p.k],
            Index = p.node,
            BoundingBox = new Vector<T>(boxes.Skip(4 * p.node).Take(4).ToArray())
        }).ToList();
    }

    /// <summary>
    /// Normalized <c>[x1, y1, x2, y2]</c> boxes <c>[n, 4]</c> scaled to a page of <paramref name="imageSize"/> pixels with
    /// every coordinate clamped to <c>[0, imageSize]</c> (flat, 4 per box), and whether each clamped box has positive
    /// width and height (a NaN coordinate never does).
    /// </summary>
    internal static (T[] Corners, bool[] HasArea) PageBoxes<T>(IEngine engine, Tensor<T> normalized, int imageSize)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        int n = normalized.Shape[0];
        T size = ops.FromDouble(imageSize);
        var box = engine.TensorClamp(engine.TensorMultiplyScalar(normalized, size), ops.Zero, size);
        var extent = engine.TensorGreaterThan(
            engine.TensorSlice(box, new[] { 0, 2 }, new[] { n, 2 }), engine.TensorSlice(box, new[] { 0, 0 }, new[] { n, 2 }));
        int[] area = engine.TensorMultiply(engine.TensorSlice(extent, new[] { 0, 0 }, new[] { n, 1 }),
            engine.TensorSlice(extent, new[] { 0, 1 }, new[] { n, 1 })).Cast<int>().ToArray();
        return (box.ToArray(), area.Select(a => a != 0).ToArray());
    }

    /// <summary>
    /// Per-image standardization (the Pix2Struct image processor, also used by MatCha): each image of the batch
    /// becomes <c>(x - mean) / max(std, 1 / sqrt(N))</c> with its own mean and unbiased (Bessel-corrected, N - 1) std over all
    /// its <c>N</c> values, as transformers' Pix2StructImageProcessor computes it (<c>torch.std</c>'s default). The floor keeps a flat page finite (it maps to zeros).
    /// </summary>
    internal static Tensor<T> StandardizePerImage<T>(IEngine engine, Tensor<T> batch)
    {
        int images = batch.Shape[0];
        int n = batch.Length / Math.Max(1, images);
        if (images == 0 || n == 0)
            return batch;

        if (IsDirectCpu<T>(engine) && IsDirectTensor(batch)
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Tensor<T>(batch.Shape.ToArray());
            double invN = 1.0 / n;
            double invVar = 1.0 / Math.Max(1, n - 1);
            double floor = 1.0 / Math.Sqrt(n);
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(batch.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int img = 0; img < images; img++)
                {
                    int off = img * n;
                    double sum = 0.0;
                    for (int i = 0; i < n; i++)
                        sum += Unsafe.Add(ref src, off + i);
                    double meanVal = sum * invN;
                    double corr = 0.0;
                    for (int i = 0; i < n; i++)
                        corr += Unsafe.Add(ref src, off + i) - meanVal;
                    meanVal += corr * invN;
                    double varSum = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double d = Unsafe.Add(ref src, off + i) - meanVal;
                        varSum += d * d;
                    }

                    double stdVal = Math.Max(Math.Sqrt(varSum * invVar), floor);
                    double invStd = 1.0 / stdVal;
                    for (int i = 0; i < n; i++)
                        Unsafe.Add(ref dst, off + i) = (Unsafe.Add(ref src, off + i) - meanVal) * invStd;
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(batch.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int img = 0; img < images; img++)
                {
                    int off = img * n;
                    double sum = 0.0;
                    for (int i = 0; i < n; i++)
                        sum += Unsafe.Add(ref src, off + i);
                    double meanVal = sum * invN;
                    double corr = 0.0;
                    for (int i = 0; i < n; i++)
                        corr += Unsafe.Add(ref src, off + i) - meanVal;
                    meanVal += corr * invN;
                    double varSum = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double d = Unsafe.Add(ref src, off + i) - meanVal;
                        varSum += d * d;
                    }

                    float meanF = (float)meanVal;
                    float stdF = (float)Math.Max(Math.Sqrt(varSum * invVar), floor);
                    float invStd = 1.0f / stdF;
                    for (int i = 0; i < n; i++)
                        Unsafe.Add(ref dst, off + i) = (Unsafe.Add(ref src, off + i) - meanF) * invStd;
                }
            }

            return result;
        }

        // The two moments are reduced in double and only they are brought back to T: a Half running sum over a
        // page (thousands of values) stalls at 2048 and overflows at 65504, which would wreck the mean and std.
        var shape = new[] { images, n };
        var flat = engine.Reshape(batch, shape);
        var wide = Wide(flat);
        var mean = engine.ReduceMean(wide, new[] { 1 }, keepDims: true);
        var deviation = engine.TensorSubtract(wide, engine.TensorBroadcastTo(mean, shape));
        // One correction step: the rounding error of a mean over N values is tiny, but the std floor divides
        // by as little as 1 / sqrt(N), which magnified it until a flat page no longer mapped to zeros. The mean
        // of the deviations is that error, and removing it leaves the mean exact to the last place.
        var correction = engine.ReduceMean(deviation, new[] { 1 }, keepDims: true);
        mean = engine.TensorAdd(mean, correction);
        deviation = engine.TensorSubtract(deviation, engine.TensorBroadcastTo(correction, shape));
        var std = engine.TensorMax(
            engine.TensorSqrt(engine.TensorMultiplyScalar(
                engine.ReduceMean(engine.TensorMultiply(deviation, deviation), new[] { 1 }, keepDims: true),
                n / (double)Math.Max(1, n - 1))),
            1.0 / Math.Sqrt(n));
        var centered = engine.TensorSubtract(flat, engine.TensorBroadcastTo(mean.Cast<T>(), shape));
        return engine.Reshape(engine.TensorDivide(centered, engine.TensorBroadcastTo(std.Cast<T>(), shape)), batch.Shape.ToArray());
    }

    /// <summary>
    /// Geometric reading order of page boxes: boxes are grouped into text lines by vertical overlap (a box joins a
    /// line when its vertical overlap with the line is at least half the smaller of the two heights), lines are read
    /// top to bottom and boxes left to right within a line. Unlike fixed-height row bands, two boxes on one line stay
    /// on one line wherever the line falls on the page and whatever its height.
    /// </summary>
    /// <param name="boxes">Row-major <c>(x1, y1, x2, y2)</c> per box, <c>4 * count</c> values.</param>
    /// <param name="count">Number of boxes.</param>
    /// <returns>The box indices in reading order.</returns>
    internal static int[] GeometricReadingOrder(double[] boxes, int count)
    {
        if (boxes is null) throw new ArgumentNullException(nameof(boxes));
        if (count < 0 || boxes.Length < 4 * count)
            throw new ArgumentException($"Expected {4 * count} box values, got {boxes.Length}.", nameof(boxes));
        if (count == 0) return Array.Empty<int>();

        double X1(int i) => Math.Min(boxes[4 * i], boxes[4 * i + 2]);
        double Y1(int i) => Math.Min(boxes[4 * i + 1], boxes[4 * i + 3]);
        double Y2(int i) => Math.Max(boxes[4 * i + 1], boxes[4 * i + 3]);
        double X2(int i) => Math.Max(boxes[4 * i], boxes[4 * i + 2]);

        // Visit boxes top-down so each line is seeded by its highest box.
        var visit = Enumerable.Range(0, count).OrderBy(Y1).ThenBy(X1).ThenBy(i => i).ToArray();
        var lineTop = new List<double>();
        var lineBottom = new List<double>();
        var lineMembers = new List<List<int>>();
        foreach (int i in visit)
        {
            double top = Y1(i), bottom = Y2(i), height = bottom - top;
            int best = -1;
            double bestOverlap = 0;
            for (int l = 0; l < lineMembers.Count; l++)
            {
                double overlap = Math.Min(lineBottom[l], bottom) - Math.Max(lineTop[l], top);
                double required = 0.5 * Math.Min(height, lineBottom[l] - lineTop[l]);
                if (overlap > 0 && overlap >= required && overlap > bestOverlap)
                {
                    best = l;
                    bestOverlap = overlap;
                }
            }

            if (best < 0)
            {
                lineTop.Add(top);
                lineBottom.Add(bottom);
                lineMembers.Add(new List<int> { i });
            }
            else
            {
                lineTop[best] = Math.Min(lineTop[best], top);
                lineBottom[best] = Math.Max(lineBottom[best], bottom);
                lineMembers[best].Add(i);
            }
        }

        return Enumerable.Range(0, lineMembers.Count)
            .OrderBy(l => lineTop[l])
            .ThenBy(l => l)
            .SelectMany(l => lineMembers[l].OrderBy(X1).ThenBy(X2).ThenBy(i => i))
            .ToArray();
    }

    /// <summary>
    /// <see cref="GeometricReadingOrder(double[], int)"/> for boxes held as <c>Vector&lt;T&gt;</c>
    /// <c>(x1, y1, x2, y2)</c>; boxes are converted in one bulk cast rather than element by element. Entries without
    /// four box values have no position on the page and follow the placed ones in their input order.
    /// </summary>
    internal static int[] GeometricReadingOrder<T>(IReadOnlyList<Vector<T>> boxes)
    {
        if (boxes is null) throw new ArgumentNullException(nameof(boxes));
        if (boxes.Count == 0) return Array.Empty<int>();
        var placed = Enumerable.Range(0, boxes.Count).Where(i => boxes[i] is { Length: >= 4 }).ToArray();
        var unplaced = Enumerable.Range(0, boxes.Count).Where(i => boxes[i] is not { Length: >= 4 });
        if (placed.Length == 0) return unplaced.ToArray();

        var flat = placed.SelectMany(i => boxes[i].ToArray().Take(4)).ToArray();
        var asDouble = new Tensor<T>(flat, new[] { placed.Length, 4 }).Cast<double>().ToArray();
        return GeometricReadingOrder(asDouble, placed.Length).Select(k => placed[k]).Concat(unplaced).ToArray();
    }
}
