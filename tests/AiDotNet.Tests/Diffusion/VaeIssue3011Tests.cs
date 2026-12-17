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

    private static Tensor<double> Row(Tensor<double> batch, int row)
    {
        var shape = batch.Shape.ToArray();
        int size = batch.Length / shape[0];
        shape[0] = 1;
        var result = new Tensor<double>(shape);
        for (int i = 0; i < size; i++) result[i] = batch[row * size + i];
        return result;
    }

    private static Tensor<double> Stack(Tensor<double> a, Tensor<double> b)
    {
        var shape = a.Shape.ToArray();
        shape[0] = 2;
        var result = new Tensor<double>(shape);
        for (int i = 0; i < a.Length; i++)
        {
            result[i] = a[i];
            result[a.Length + i] = b[i];
        }
        return result;
    }

    /// <summary>
    /// Issue #3011 bug 5: LiteVAEModel and ImprovedVideoVAE split the moments [B, 2L, h, w] at the middle of the flat
    /// buffer, so for batch 2 row 1's "mean" was row 0's log-variance (row 1 vs a single encode: 1.0e-1 and 2.2e-2).
    /// The split is per item along the channels (diffusers torch.chunk(moments, 2, dim=1)).
    /// </summary>
    [Theory(Timeout = 300000)]
    [InlineData("LiteVAEModel")]
    [InlineData("ImprovedVideoVAE")]
    public async Task EncodeWithDistribution_SplitsEachItemsChannels(string kind)
    {
        await Task.Yield();
        VAEModelBase<double> vae = kind == "LiteVAEModel"
            ? new LiteVAEModel<double>(3, 4, 32, seed: 3)
            : new ImprovedVideoVAE<double>(3, 4, 32, seed: 3);
        var x1 = Uniform(1, 1, 3, 16, 16);
        var x2 = Uniform(2, 1, 3, 16, 16);

        var (mean1, logVar1) = vae.EncodeWithDistribution(x1);
        var (mean2, logVar2) = vae.EncodeWithDistribution(x2);
        var (meanBoth, logVarBoth) = vae.EncodeWithDistribution(Stack(x1, x2));

        Assert.Equal(4, mean1.Shape[1]);
        AssertEqual(mean1, Row(meanBoth, 0), 1e-12, "row 0 mean");
        AssertEqual(mean2, Row(meanBoth, 1), 1e-12, "row 1 mean");
        AssertEqual(logVar1, Row(logVarBoth, 0), 1e-12, "row 0 log-variance");
        AssertEqual(logVar2, Row(logVarBoth, 1), 1e-12, "row 1 log-variance");
    }

    private static double FrameDifference(Tensor<double> a, Tensor<double> b, int frame)
    {
        // [batch, channels, frames, height, width]
        int channels = a.Shape[1], frames = a.Shape[2], plane = a.Shape[3] * a.Shape[4];
        double max = 0;
        for (int bi = 0; bi < a.Shape[0]; bi++)
            for (int c = 0; c < channels; c++)
                for (int i = 0; i < plane; i++)
                {
                    int index = ((bi * channels + c) * frames + frame) * plane + i;
                    max = Math.Max(max, Math.Abs(a[index] - b[index]));
                }
        return max;
    }

    /// <summary>
    /// Issue #3011 bug 4: TemporalVAE ignored causalMode (causal and plain encodings were identical, and changing only
    /// frame 3 changed latent frames 1 and 2), and the temporal convolution always padded 1, so kernel 5 threw.
    /// Causal mode pads k - 1 frames in front and none behind: latent frame t depends only on frames up to t.
    /// </summary>
    [Fact(Timeout = 300000)]
    public async Task TemporalVAE_CausalModeDependsOnlyOnPastFrames()
    {
        await Task.Yield();
        var causal = new TemporalVAE<double>(3, 4, 32, new[] { 1, 2 }, 1, 3, causalMode: true, seed: 3);
        var plain = new TemporalVAE<double>(3, 4, 32, new[] { 1, 2 }, 1, 3, causalMode: false, seed: 3);
        Assert.True(causal.IsCausal);
        var x = Uniform(5, 1, 3, 4, 16, 16);
        var x2 = x.Clone();
        var replacement = Uniform(6, 1, 3, 1, 16, 16);
        for (int c = 0; c < 3; c++)
            for (int i = 0; i < 256; i++)
                x2[(c * 4 + 3) * 256 + i] = replacement[c * 256 + i];

        var z = causal.Encode(x, false);
        var z2 = causal.Encode(x2, false);
        Assert.Equal(4, z.Shape[2]);
        for (int f = 0; f < 3; f++)
            Assert.Equal(0.0, FrameDifference(z, z2, f));
        Assert.True(FrameDifference(z, z2, 3) > 1e-9, "The changed frame must change its own latent frame.");

        // The centred (non-causal) kernel does read the next frame, so the two modes differ.
        var p = plain.Encode(x, false);
        var p2 = plain.Encode(x2, false);
        Assert.True(FrameDifference(p, p2, 2) > 1e-9, "The centred kernel must see frame 3 from frame 2.");
        Assert.True(FrameDifference(z, p, 0) > 1e-9, "Causal and centred encodings must differ.");
    }

    [Theory(Timeout = 300000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task TemporalVAE_KernelFiveKeepsTheFrameCount(bool causalMode)
    {
        await Task.Yield();
        var vae = new TemporalVAE<double>(3, 4, 32, new[] { 1, 2 }, 1, temporalKernelSize: 5, causalMode: causalMode, seed: 3);
        var latent = vae.Encode(Uniform(8, 1, 3, 6, 16, 16), false);
        Assert.Equal(new[] { 1, 4, 6, 8, 8 }, latent.Shape.ToArray());
        var decoded = vae.Decode(latent);
        Assert.Equal(new[] { 1, 3, 6, 16, 16 }, decoded.Shape.ToArray());
    }

    /// <summary>
    /// Follow-up to #3011, at the root: every CompiledModelHost caller that traced a closure over the caller's tensor
    /// (TextConditioningBase, VAEEncoder/VAEDecoder, the noise predictors, VAEModelBase) made the plan's input leaf the
    /// caller's tensor, so a replay at the same shape copied the new input into it. The input-taking overloads trace a
    /// host-owned copy: the caller's tensors are never written, and every replay still reflects its own input.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task CompiledModelHost_InputTakingForward_NeverWritesTheCallersTensor()
    {
        await Task.Yield();
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        using var host = new AiDotNet.NeuralNetworks.CompiledModelHost<double>(modelIdentity: nameof(VaeIssue3011Tests));
        Func<Tensor<double>, Tensor<double>> forward = x => engine.TensorAddScalar(engine.TensorMultiplyScalar(x, 2.0), 1.0);
        var a = Uniform(11, 2, 8);
        var b = Uniform(12, 2, 8);
        var c = Uniform(13, 2, 8);
        var aCopy = a.Clone();
        var bCopy = b.Clone();

        var ya = host.Predict(a, 0, forward).Clone();
        var yb = host.Predict(b, 0, forward).Clone();
        var yc = host.Predict(c, 0, forward).Clone();

        AssertEqual(aCopy, a, 0.0, "a after later calls");
        AssertEqual(bCopy, b, 0.0, "b after later calls");
        AssertEqual(forward(aCopy), ya, 1e-12, "f(a)");
        AssertEqual(forward(bCopy), yb, 1e-12, "f(b)");
        AssertEqual(forward(c), yc, 1e-12, "f(c)");
    }

    [Fact(Timeout = 120000)]
    public async Task CompiledModelHost_MultiInputForward_NeverWritesTheCallersTensors()
    {
        await Task.Yield();
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        using var host = new AiDotNet.NeuralNetworks.CompiledModelHost<double>(modelIdentity: nameof(VaeIssue3011Tests) + ".Multi");
        Func<System.Collections.Generic.IReadOnlyList<Tensor<double>>, Tensor<double>> forward =
            x => engine.TensorAdd(engine.TensorMultiplyScalar(x[0], 3.0), x[1]);
        var a0 = Uniform(21, 2, 8);
        var a1 = Uniform(22, 2, 8);
        var b0 = Uniform(23, 2, 8);
        var b1 = Uniform(24, 2, 8);
        var a0Copy = a0.Clone();
        var a1Copy = a1.Clone();

        host.Predict(new[] { a0, a1 }, 0, forward);
        var yb = host.Predict(new[] { b0, b1 }, 0, forward).Clone();

        AssertEqual(a0Copy, a0, 0.0, "a0 after a later call");
        AssertEqual(a1Copy, a1, 0.0, "a1 after a later call");
        AssertEqual(forward(new[] { b0, b1 }), yb, 1e-12, "f(b)");
    }
}
