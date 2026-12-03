using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Layers;

/// <summary>Unit tests for <see cref="EngramConditionalMemoryLayer{T}"/> (arXiv:2601.07372).</summary>
public class EngramConditionalMemoryLayerTests
{
    private const int D = 6;

    private static Tensor<double> R(int[] shape, int seed) => LayerGradientCheck.Random(shape, seed);

    private static Tensor<double> Ids(int batch, int seqLen, int seed, int vocab = 50)
    {
        var rng = new Random(seed);
        var ids = new Tensor<double>(new[] { batch, seqLen });
        for (int i = 0; i < ids.Length; i++) ids[i] = rng.Next(vocab);
        return ids;
    }

    private static EngramConditionalMemoryLayer<double> Create(int seed = 3)
    {
        LayerInitializationSeedScope.ResetForModelConstruction(seed);
        try
        {
            return new EngramConditionalMemoryLayer<double>(D, tableSize: 37, embeddingDimensionPerHead: 3, headsPerOrder: 2, maxNgramOrder: 3);
        }
        finally
        {
            LayerInitializationSeedScope.ResetForModelConstruction(null);
        }
    }

    // Gives the zero-initialised convolution (and every other parameter) non-trivial values.
    private static void Randomize(LayerBase<double> layer, int seed)
    {
        var p = layer.GetParameters();
        var rng = new Random(seed);
        for (int i = 0; i < p.Length; i++) p[i] = p[i] + (rng.NextDouble() - 0.5) * 0.6;
        layer.SetParameters(p);
    }

    [Fact(Timeout = 30000)]
    public void Forward_ProducesHiddenShape_ForBatchedAndUnbatched()
    {
        var layer = Create();
        Assert.Equal(new[] { 2, 7, D }, layer.Forward(R(new[] { 2, 7, D }, 1), Ids(2, 7, 1)).Shape.ToArray());
        var single = new Tensor<double>(new[] { 7 });
        for (int i = 0; i < 7; i++) single[i] = i;
        Assert.Equal(new[] { 7, D }, layer.Forward(R(new[] { 7, D }, 2), single).Shape.ToArray());
    }

    [Fact(Timeout = 30000)]
    public void Forward_PackedSingleInput_MatchesTwoInputForm()
    {
        var layer = Create();
        Randomize(layer, 5);
        var hidden = R(new[] { 2, 5, D }, 3);
        var ids = Ids(2, 5, 4);
        var packed = new Tensor<double>(new[] { 2, 5, D + 1 });
        for (int b = 0; b < 2; b++)
            for (int t = 0; t < 5; t++)
            {
                for (int d = 0; d < D; d++) packed[b, t, d] = hidden[b, t, d];
                packed[b, t, D] = ids[b, t];
            }

        var a = layer.Forward(hidden, ids);
        var p = layer.Forward(packed);
        for (int i = 0; i < a.Length; i++) Assert.Equal(a[i], p[i], 10);
    }

    [Fact(Timeout = 30000)]
    public void Hashing_IsDeterministic_AcrossCallsAndInstances()
    {
        var first = Create(seed: 1);
        var second = Create(seed: 999); // different weights, same hash configuration
        var ids = Ids(3, 9, 21, vocab: 100000);
        var a = first.ComputeHashIndices(ids, 3, 9).ToArray();
        var b = first.ComputeHashIndices(ids, 3, 9).ToArray();
        var c = second.ComputeHashIndices(ids, 3, 9).ToArray();
        Assert.Equal(a, b);
        Assert.Equal(a, c);
        Assert.Equal(3 * 9 * first.HeadCount, a.Length);
        Assert.Equal(4, first.HeadCount); // orders {2, 3} × 2 heads
    }

    [Fact(Timeout = 30000)]
    public void Hashing_DependsOnlyOnTheNgramSuffix()
    {
        var layer = Create();
        // Two sequences that share the suffix (7, 8, 9) at the last position but differ before it.
        var ids = new Tensor<double>(new[] { 2, 5 });
        double[] a = { 1, 2, 7, 8, 9 };
        double[] b = { 4, 5, 7, 8, 9 };
        for (int t = 0; t < 5; t++) { ids[0, t] = a[t]; ids[1, t] = b[t]; }
        var idx = layer.ComputeHashIndices(ids, 2, 5).ToArray();
        int heads = layer.HeadCount;
        for (int h = 0; h < heads; h++)
            Assert.Equal(idx[(0 * 5 + 4) * heads + h], idx[(1 * 5 + 4) * heads + h]);
        // One step earlier the bigram (7, 8) is shared but the trigrams (2, 7, 8) and (5, 7, 8) are not.
        Assert.Equal(idx[(0 * 5 + 3) * heads + 0], idx[(1 * 5 + 3) * heads + 0]); // 2-gram (7, 8)
        Assert.NotEqual(idx[(0 * 5 + 3) * heads + 2], idx[(1 * 5 + 3) * heads + 2]); // 3-gram differs
    }

    [Fact(Timeout = 30000)]
    public void Output_IsCausal_InTokensAndHiddenStates()
    {
        var layer = Create();
        Randomize(layer, 6);
        const int T = 9;
        var hidden = R(new[] { 1, T, D }, 7);
        var ids = Ids(1, T, 8);
        var baseline = layer.Forward(hidden, ids);

        for (int changed = 1; changed < T; changed++)
        {
            var ids2 = ids.Clone();
            ids2[0, changed] = ids2[0, changed] + 13;
            var hidden2 = hidden.Clone();
            for (int d = 0; d < D; d++) hidden2[0, changed, d] += 1.0;
            var perturbed = layer.Forward(hidden2, ids2);

            for (int t = 0; t < changed; t++)
                for (int d = 0; d < D; d++)
                    Assert.Equal(baseline[0, t, d], perturbed[0, t, d], 12);

            double diff = 0;
            for (int d = 0; d < D; d++) diff += Math.Abs(baseline[0, changed, d] - perturbed[0, changed, d]);
            Assert.True(diff > 1e-9, $"Changing position {changed} did not change its own output.");
        }
    }

    [Fact(Timeout = 30000)]
    public void Forward_RejectsNonFiniteOrMismatchedIds()
    {
        var layer = Create();
        var ids = Ids(1, 4, 1);
        ids[0, 2] = double.NaN;
        Assert.Throws<ArgumentException>(() => layer.Forward(R(new[] { 1, 4, D }, 1), ids));
        Assert.Throws<ArgumentException>(() => layer.Forward(R(new[] { 1, 4, D }, 1), Ids(1, 5, 1)));
    }

    [Fact(Timeout = 120000)]
    public void Gradients_MatchFiniteDifferences_ForEveryParameterAndTheHiddenInput()
    {
        var layer = Create();
        Randomize(layer, 9);
        layer.SetTrainingMode(false);
        var inputs = new[] { R(new[] { 2, 7, D }, 10), Ids(2, 7, 11, vocab: 6) };
        LayerGradientCheck.Check(layer, x => layer.Forward(x[0], x[1]), inputs, new[] { 0 }, maxSamplesPerTensor: 8);
    }
}
