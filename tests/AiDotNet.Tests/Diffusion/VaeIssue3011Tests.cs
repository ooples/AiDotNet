using System;
using System.Threading.Tasks;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Diffusion;

/// <summary>
/// Regression tests for the VAE bugs of issue #3011 and its follow-up comment.
/// </summary>
public class VaeIssue3011Tests
{
    private static Tensor<double> Uniform(int seed, params int[] shape)
    {
        var t = new Tensor<double>(shape);
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        for (int i = 0; i < t.Length; i++) t[i] = rng.NextDouble() * 2.0 - 1.0;
        return t;
    }

    private static void AssertEqual(Tensor<double> expected, Tensor<double> actual, double tolerance, string what)
    {
        Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance, $"{what}[{i}]: {actual[i]:R} vs {expected[i]:R}");
    }

    private static VAEModelBase<double> MakeVae(string kind) => kind switch
    {
        "StandardVAE" => new StandardVAE<double>(null, 3, 4, 32, new[] { 1, 2 }, 1, seed: 3),
        "SDXLVAEModel" => new SDXLVAEModel<double>(3, 4, 32, new[] { 1, 2 }, numResBlocks: 1, numGroups: 8, seed: 3),
        "AutoencoderKL" => new AutoencoderKL<double>(3, 4, 32, new[] { 1, 2 }, numResBlocks: 1, numGroups: 8, seed: 3),
        _ => throw new ArgumentOutOfRangeException(nameof(kind)),
    };

    /// <summary>
    /// Follow-up to #3011: the compiled encoder/decoder plans traced the caller's tensor as their input buffer, so every
    /// later call at the same shape copied its input INTO the first caller's tensor (Encode(A); Encode(B) left A equal
    /// to B, maxAbs 1.90), and a repeated Encode(A) returned B's encoding.
    /// </summary>
    [Theory(Timeout = 300000)]
    [InlineData("StandardVAE")]
    [InlineData("SDXLVAEModel")]
    [InlineData("AutoencoderKL")]
    public async Task EncodeAndDecode_NeverWriteToTheirArgument(string kind)
    {
        await Task.Yield();
        var vae = MakeVae(kind);
        var a = Uniform(1, 1, 3, 16, 16);
        var b = Uniform(2, 1, 3, 16, 16);
        var aCopy = a.Clone();
        var bCopy = b.Clone();

        var encA = vae.Encode(a, false);
        var encB = vae.Encode(b, false);
        AssertEqual(aCopy, a, 0.0, "image A after Encode(B)");
        AssertEqual(bCopy, b, 0.0, "image B");
        AssertEqual(encA, vae.Encode(a, false), 1e-12, "Encode(A) after Encode(B)");

        var zA = Uniform(3, encA.Shape.ToArray());
        var zB = Uniform(4, encA.Shape.ToArray());
        var zACopy = zA.Clone();
        var decA = vae.Decode(zA);
        vae.Decode(zB);
        AssertEqual(zACopy, zA, 0.0, "latent A after Decode(zB)");
        AssertEqual(decA, vae.Decode(zA), 1e-12, "Decode(zA) after Decode(zB)");

        var fresh = MakeVae(kind);
        AssertEqual(fresh.Encode(aCopy, false), encA, 1e-12, "Encode(A) vs a fresh instance");
    }

    // A small diffusers-layout AutoencoderKL whose weights are a fixed function of each tensor's name, with
    // logVarShift added to the log-variance half of quant_conv's bias (the posterior variance times e^shift).
    private static AutoencoderKL<double> KlWithLogVarianceShift(double logVarShift)
    {
        var vae = new AutoencoderKL<double>(3, 4, 32, new[] { 1, 2 }, numResBlocks: 1, numGroups: 8, seed: 3);
        vae.LoadDiffusersWeights((name, shape) =>
        {
            int count = 1;
            foreach (int d in shape) count *= d;
            int hash = 17;
            foreach (char c in name) hash = unchecked(hash * 31 + c);
            var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(hash & 0x7fffffff);
            bool norm = name.Contains("norm");
            var values = new double[count];
            for (int i = 0; i < count; i++)
                values[i] = norm && name.EndsWith("weight", StringComparison.Ordinal) ? 1.0 + 0.1 * (rng.NextDouble() - 0.5) : 0.1 * (rng.NextDouble() * 2 - 1);
            if (name == "quant_conv.bias")
                for (int i = count / 2; i < count; i++) values[i] += logVarShift;
            return values;
        });
        return vae;
    }

    /// <summary>
    /// Issue #3011 bug 3: Train decoded the posterior MEAN and scored plain MSE, so the log-variance never entered the
    /// objective: multiplying the posterior variance by e^4 left the trained model bit-identical. Train now decodes a
    /// reparameterized sample and adds KLWeight * KL(q(z|x) || N(0, I)) (LDM / diffusers AutoencoderKL training).
    /// </summary>
    [Fact(Timeout = 300000)]
    public async Task Train_DependsOnThePosteriorVariance()
    {
        await Task.Yield();
        var x = Uniform(7, 1, 3, 16, 16);
        var a = KlWithLogVarianceShift(0.0);
        var b = KlWithLogVarianceShift(4.0);
        // The posterior means agree, so before training the two reconstruct identically.
        AssertEqual(a.Decode(a.Encode(x, false)), b.Decode(b.Encode(x, false)), 0.0, "untrained reconstruction");

        for (int step = 0; step < 3; step++)
        {
            a.Train(x, x);
            b.Train(x, x);
        }

        var ra = a.Decode(a.Encode(x, false));
        var rb = b.Decode(b.Encode(x, false));
        double maxDifference = 0;
        for (int i = 0; i < ra.Length; i++) maxDifference = Math.Max(maxDifference, Math.Abs(ra[i] - rb[i]));
        Assert.True(maxDifference > 1e-6, $"Training ignored the posterior variance (difference {maxDifference:R}).");
    }

    [Fact]
    public void KLWeight_DefaultsToLatentDiffusionsAndRejectsInvalidValues()
    {
        var vae = new AutoencoderKL<double>(3, 4, 32, new[] { 1, 2 }, numResBlocks: 1, numGroups: 8, seed: 3);
        Assert.Equal(1e-6, vae.KLWeight);
        vae.KLWeight = 0.5;
        Assert.Equal(0.5, vae.KLWeight);
        Assert.Throws<ArgumentOutOfRangeException>(() => vae.KLWeight = -1.0);
        Assert.Throws<ArgumentOutOfRangeException>(() => vae.KLWeight = double.NaN);
    }
}
