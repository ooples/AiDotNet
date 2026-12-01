using System;
using AiDotNet.ActivationFunctions;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks.Layers;

/// <summary>
/// A packed expert bank (one [E, hidden, ffn] tensor per projection, run by the fused SwiGLU expert op) gives the
/// per-expert layer's output for the same weights, with and without top-k renormalization. The per-expert layer on a
/// device engine runs every expert on every token (masked); the packed layer computes only each token's top-k experts.
/// </summary>
public class MoEPackedExpertsTests
{
    private const int Hidden = 16, Ffn = 24, Experts = 8, TopK = 2, Tokens = 37;

    private static float[] Values(int n, int seed)
    {
        var rng = new Random(seed);
        var a = new float[n];
        for (int i = 0; i < n; i++) a[i] = (float)((rng.NextDouble() * 2 - 1) * 0.3);
        return a;
    }

    // The same router and experts in a per-expert layer and in a packed one.
    private static (MoEFeedForwardLayer<float> PerExpert, MoEFeedForwardLayer<float> Packed) Pair(bool normalizeTopK)
    {
        var perExpert = new MoEFeedForwardLayer<float>(Hidden, Ffn, Experts, TopK, new SiLUActivation<float>(), 0, normalizeTopK);
        var packed = new MoEFeedForwardLayer<float>(Hidden, Ffn, Experts, TopK, new SiLUActivation<float>(), 0, normalizeTopK,
            packedExperts: true);
        perExpert.Materialize();
        packed.Materialize();
        var router = new float[Hidden * Experts + Experts];
        Array.Copy(Values(Hidden * Experts, 1), router, Hidden * Experts);
        perExpert.Router.SetParameters(new Vector<float>(router));
        packed.Router.SetParameters(new Vector<float>(router));
        for (int e = 0; e < Experts; e++)
        {
            var gate = Values(Hidden * Ffn, 10 + e);
            var up = Values(Hidden * Ffn, 30 + e);
            var down = Values(Ffn * Hidden, 50 + e);
            perExpert.ExpertGate(e).SetParameters(new Vector<float>(WithZeroBias(gate, Ffn)));
            perExpert.ExpertUp(e).SetParameters(new Vector<float>(WithZeroBias(up, Ffn)));
            perExpert.ExpertDown(e).SetParameters(new Vector<float>(WithZeroBias(down, Hidden)));
            packed.SetPackedExpertWeights(e, gate, up, down);
        }
        perExpert.SetTrainingMode(false);
        packed.SetTrainingMode(false);
        return (perExpert, packed);
    }

    private static float[] WithZeroBias(float[] weight, int outDim)
    {
        var a = new float[weight.Length + outDim];
        Array.Copy(weight, a, weight.Length);
        return a;
    }

    private static void AssertSameOutput(bool normalizeTopK)
    {
        var (perExpert, packed) = Pair(normalizeTopK);
        var x = new Tensor<float>(new[] { 1, Tokens, Hidden }, new Vector<float>(Values(Tokens * Hidden, 99)));
        var expected = perExpert.Forward(x).ToVector();
        var actual = packed.Forward(x).ToVector();
        Assert.Equal(expected.Length, actual.Length);
        double worst = 0, scale = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            worst = Math.Max(worst, Math.Abs(expected[i] - actual[i]));
            scale = Math.Max(scale, Math.Abs(expected[i]));
        }
        Assert.True(scale > 1e-3, $"degenerate output (max |y| {scale})");
        Assert.True(worst <= 1e-5 * Math.Max(1, scale), $"max |packed - per-expert| {worst:E3} (max |y| {scale:E3})");
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void A_packed_bank_gives_the_per_expert_output_on_the_cpu(bool normalizeTopK)
    {
        using var cpu = AiDotNetEngine.UseInCurrentContext(new CpuEngine());
        AssertSameOutput(normalizeTopK);
    }

    [SkippableTheory]
    [InlineData(true)]
    [InlineData(false)]
    public void A_packed_bank_gives_the_per_expert_output_on_the_gpu(bool normalizeTopK)
    {
        DirectGpuTensorEngine gpu;
        try { gpu = new DirectGpuTensorEngine(); }
        catch (Exception ex) when (ex is not OutOfMemoryException) { Skip.If(true, "No GPU backend"); return; }
        if (!gpu.IsGpuAvailable) { gpu.Dispose(); Skip.If(true, "No GPU available"); return; }
        try
        {
            using var scope = AiDotNetEngine.UseInCurrentContext(gpu);
            AssertSameOutput(normalizeTopK);
        }
        finally { gpu.Dispose(); }
    }

    [Fact]
    public void A_packed_layer_exposes_its_bank_not_per_expert_layers()
    {
        var packed = new MoEFeedForwardLayer<float>(Hidden, Ffn, Experts, TopK, new SiLUActivation<float>(), 0, true,
            packedExperts: true);
        Assert.True(packed.PackedExperts);
        Assert.Throws<InvalidOperationException>(() => packed.ExpertGate(0));
        packed.Materialize();
        // Router (weights + bias) and three packed projections, no per-expert biases.
        Assert.Equal(Hidden * Experts + Experts + 3 * Experts * Hidden * Ffn, packed.ParameterCount);
        Assert.Throws<ArgumentException>(() =>
            packed.SetPackedExpertWeights(0, new float[3], new float[Hidden * Ffn], new float[Hidden * Ffn]));
    }

    private static MoEFeedForwardLayer<float> Packed()
        => new MoEFeedForwardLayer<float>(Hidden, Ffn, Experts, TopK, new SiLUActivation<float>(), 0, true, packedExperts: true);

    [Fact]
    public void A_bank_a_loader_writes_whole_is_not_random_filled_first()
    {
        // A loader writes every expert: the random initial values would all be overwritten, so none are drawn.
        using var cpu = AiDotNetEngine.UseInCurrentContext(new CpuEngine());
        var packed = Packed();
        for (int e = 0; e < Experts; e++)
            packed.SetPackedExpertWeights(e, Values(Hidden * Ffn, 10 + e), Values(Hidden * Ffn, 30 + e), Values(Ffn * Hidden, 50 + e));
        packed.SetTrainingMode(false);
        packed.Forward(new Tensor<float>(new[] { 1, Tokens, Hidden }, new Vector<float>(Values(Tokens * Hidden, 99))));
        Assert.Equal(0, packed.PackedRandomFillValues);
    }

    [Fact]
    public void Experts_a_loader_leaves_unwritten_get_their_random_init_before_use()
    {
        using var cpu = AiDotNetEngine.UseInCurrentContext(new CpuEngine());
        var packed = Packed();
        int slice = Hidden * Ffn;
        var written = new float[Experts - 1][];
        for (int e = 0; e < Experts - 1; e++)
        {
            written[e] = Values(slice, 10 + e);
            packed.SetPackedExpertWeights(e, written[e], written[e], written[e]);
        }
        packed.Materialize();
        // Only the last expert's three projections are drawn, within the dense layers' default bound.
        Assert.Equal(3L * slice, packed.PackedRandomFillValues);
        double bound = 1.0 / Math.Sqrt(Hidden);
        foreach (var field in new[] { "_packedGate", "_packedUp" })
        {
            var bank = Bank(packed, field);
            for (int e = 0; e < Experts - 1; e++)
                for (int i = 0; i < slice; i++) Assert.Equal(written[e][i], bank[e * slice + i]);
            bool anyNonZero = false;
            for (int i = 0; i < slice; i++)
            {
                float v = bank[(Experts - 1) * slice + i];
                Assert.True(Math.Abs(v) <= bound, $"{field} init {v} outside +-{bound}");
                anyNonZero |= v != 0;
            }
            Assert.True(anyNonZero, $"{field}: the unwritten expert was left zero");
        }
    }

    private static float[] Bank(MoEFeedForwardLayer<float> layer, string field)
    {
        var info = typeof(MoEFeedForwardLayer<float>).GetField(field,
            System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance);
        Assert.NotNull(info);
        var tensor = Assert.IsType<Tensor<float>>(info?.GetValue(layer));
        return tensor.ToVector().ToArray();
    }

    [Fact]
    public void A_bank_no_loader_writes_is_random_filled_whole_as_before()
    {
        var packed = Packed();
        packed.Materialize();
        Assert.Equal(3L * Experts * Hidden * Ffn, packed.PackedRandomFillValues);
    }

    [Fact]
    public void Packed_experts_require_a_silu_gate()
    {
        Assert.Throws<ArgumentException>(() =>
            new MoEFeedForwardLayer<float>(Hidden, Ffn, Experts, TopK, new ReLUActivation<float>(), 0, true, packedExperts: true));
    }
}
