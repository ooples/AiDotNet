using System;
using AiDotNet.Inference;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Inference;

/// <summary>
/// The reference attention and the KV cache now work on flat spans instead of per-element indexers. These tests
/// compare them with direct computations, for float and double.
/// </summary>
public class InferenceVectorizedEquivalenceTests
{
    private const int Batch = 2, Heads = 3, HeadDim = 5;

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void StandardAttention_Double_MatchesNaive(bool causal)
    {
        var (q, k, v) = MakeQkv(seqQ: 3, seqKV: 6);
        var result = StandardAttentionMath.Compute(
            Build<double>(q, 3, x => x), Build<double>(k, 6, x => x), Build<double>(v, 6, x => x), causal).ToArray();
        var expected = NaiveAttention(q, k, v, 3, 6, causal);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], result[i], 12);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void StandardAttention_Float_MatchesNaive(bool causal)
    {
        var (q, k, v) = MakeQkv(seqQ: 3, seqKV: 6);
        var qf = Array.ConvertAll(q, x => (double)(float)x);
        var kf = Array.ConvertAll(k, x => (double)(float)x);
        var vf = Array.ConvertAll(v, x => (double)(float)x);
        var result = StandardAttentionMath.Compute(
            Build<float>(qf, 3, x => (float)x), Build<float>(kf, 6, x => (float)x), Build<float>(vf, 6, x => (float)x), causal).ToArray();
        var expected = NaiveAttention(qf, kf, vf, 3, 6, causal);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], result[i], 5);
    }

    [Fact]
    public void KVCache_Double_AppendSlideAndRead_MatchesRows()
    {
        var cache = new KVCache<double>(new KVCacheConfig
        {
            NumLayers = 1, NumHeads = Heads, HeadDimension = HeadDim, MaxBatchSize = Batch,
            MaxSequenceLength = 8, UseSlidingWindow = true, WindowSize = 4, DataType = CacheDataType.Float32
        });
        var rng = new Random(7);
        var first = RandomValues(rng, Batch * Heads * 3 * HeadDim);
        var second = RandomValues(rng, Batch * Heads * 3 * HeadDim);

        cache.Append(0, Build<double>(first, 3, x => x), Build<double>(first, 3, x => -x));
        // 3 + 3 > window 4: two rows are evicted, row 2 of the first chunk moves to the front.
        var (keys, values) = cache.Append(0, Build<double>(second, 3, x => x), Build<double>(second, 3, x => -x));

        Assert.Equal(new[] { Batch, Heads, 4, HeadDim }, keys.Shape.ToArray());
        var k = keys.ToArray();
        var v = values.ToArray();
        for (int bh = 0; bh < Batch * Heads; bh++)
        {
            for (int s = 0; s < 4; s++)
            {
                for (int d = 0; d < HeadDim; d++)
                {
                    double expected = s == 0 ? first[(bh * 3 + 2) * HeadDim + d] : second[(bh * 3 + s - 1) * HeadDim + d];
                    Assert.Equal(expected, k[(bh * 4 + s) * HeadDim + d]);
                    Assert.Equal(-expected, v[(bh * 4 + s) * HeadDim + d]);
                }
            }
        }
    }

    [Fact]
    public void KVCache_FloatHalfStorage_RoundTripsThroughHalf()
    {
        var cache = new KVCache<float>(new KVCacheConfig
        {
            NumLayers = 1, NumHeads = Heads, HeadDimension = HeadDim, MaxBatchSize = Batch,
            MaxSequenceLength = 8, DataType = CacheDataType.Float16
        });
        var data = RandomValues(new Random(11), Batch * Heads * 4 * HeadDim);

        var (keys, values) = cache.Append(0, Build<float>(data, 4, x => (float)x), Build<float>(data, 4, x => (float)(2 * x)));

        var k = keys.ToArray();
        var v = values.ToArray();
        for (int i = 0; i < data.Length; i++)
        {
            Assert.Equal((float)(Half)(float)data[i], k[i]);
            Assert.Equal((float)(Half)(float)(2 * data[i]), v[i]);
        }
    }

    private static (double[] Q, double[] K, double[] V) MakeQkv(int seqQ, int seqKV)
    {
        var rng = new Random(2490);
        return (RandomValues(rng, Batch * Heads * seqQ * HeadDim), RandomValues(rng, Batch * Heads * seqKV * HeadDim),
            RandomValues(rng, Batch * Heads * seqKV * HeadDim));
    }

    private static double[] RandomValues(Random rng, int count)
    {
        var values = new double[count];
        for (int i = 0; i < count; i++) values[i] = rng.NextDouble() * 2 - 1;
        return values;
    }

    private static Tensor<T> Build<T>(double[] values, int seq, Func<double, T> convert)
        => new Tensor<T>(Array.ConvertAll(values, x => convert(x)), new[] { Batch, Heads, seq, HeadDim });

    // softmax(q·kᵀ/√d) v per (batch, head, query row), with the causal mask hiding keys after seqKV − seqQ + i.
    private static double[] NaiveAttention(double[] q, double[] k, double[] v, int seqQ, int seqKV, bool causal)
    {
        var output = new double[Batch * Heads * seqQ * HeadDim];
        for (int bh = 0; bh < Batch * Heads; bh++)
        {
            for (int i = 0; i < seqQ; i++)
            {
                var scores = new double[seqKV];
                double max = double.NegativeInfinity;
                for (int j = 0; j < seqKV; j++)
                {
                    if (causal && j > seqKV - seqQ + i) { scores[j] = double.NegativeInfinity; continue; }
                    double dot = 0;
                    for (int d = 0; d < HeadDim; d++)
                        dot += q[(bh * seqQ + i) * HeadDim + d] * k[(bh * seqKV + j) * HeadDim + d];
                    scores[j] = dot / Math.Sqrt(HeadDim);
                    max = Math.Max(max, scores[j]);
                }

                double total = 0;
                for (int j = 0; j < seqKV; j++) { scores[j] = Math.Exp(scores[j] - max); total += scores[j]; }
                for (int d = 0; d < HeadDim; d++)
                {
                    double sum = 0;
                    for (int j = 0; j < seqKV; j++) sum += scores[j] / total * v[(bh * seqKV + j) * HeadDim + d];
                    output[(bh * seqQ + i) * HeadDim + d] = sum;
                }
            }
        }

        return output;
    }
}
