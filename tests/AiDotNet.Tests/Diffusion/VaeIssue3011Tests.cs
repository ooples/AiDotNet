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
}
