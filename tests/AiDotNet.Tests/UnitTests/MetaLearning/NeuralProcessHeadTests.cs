using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.MetaLearning.Algorithms;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.MetaLearning;

/// <summary>
/// The neural process head shared by NP, ANP, TE-TNP, TNP, LBANP and RCNP against a PyTorch reimplementation (torch 2.15, float64):
/// the deterministic MLP encoder, multi-head cross-attention, the global latent with its ELBO, relative-position
/// self-attention, the nonlinear decoder and the mixture predictive.
/// </summary>
public class NeuralProcessHeadTests
{
    private static Tensor<double> T(int rows, int cols, params double[] values) => new(new[] { rows, cols }, new Vector<double>(values));

    private static Tensor<double> Packed(int length, Func<int, double> value) =>
        new(new[] { length }, new Vector<double>(Enumerable.Range(0, length).Select(value).ToArray()));

    private static void Close(double expected, double actual, double tolerance = 1e-10) =>
        Assert.True(Math.Abs(expected - actual) <= tolerance, $"expected {expected}, got {actual}");

    private static readonly Tensor<double> ContextZ = T(3, 2, 0.2, -0.4, 1.0, 0.3, -0.6, 0.9);
    private static readonly Tensor<double> ContextY = T(3, 1, 0.5, -1.2, 0.8);
    private static readonly Tensor<double> TargetZ = T(2, 2, 0.7, 0.1, -0.3, -0.8);
    private static readonly Tensor<double> TargetY = T(2, 1, 0.3, -0.9);
    private static readonly Tensor<double> Positions = new(new[] { 3 }, new Vector<double>(new[] { 0.1, 1.3, -0.4 }));

    private static (Tensor<double> Encoder, Tensor<double> Decoder) Parameters(NeuralProcessHead<double> head) =>
        (Packed(head.EncoderLength, i => 0.3 * Math.Sin(0.7 * i + 1)), Packed(head.DecoderLength, i => 0.3 * Math.Cos(0.9 * i + 1)));

    private static (double Loss, double EncoderSum, double EncoderNorm, double DecoderSum, double DecoderNorm) LossAndGradients(
        NeuralProcessHead<double> head, Tensor<double>? epsilons, Tensor<double>? positions)
    {
        var (encoder, decoder) = Parameters(head);
        using var tape = new GradientTape<double>();
        var loss = head.Loss(encoder, decoder, ContextZ, ContextY, TargetZ, TargetY, epsilons, positions);
        var gradients = tape.ComputeGradients(loss, new[] { encoder, decoder });
        var ge = gradients[encoder].ToVector().ToArray();
        var gd = gradients[decoder].ToVector().ToArray();
        return (loss[0], ge.Sum(), Math.Sqrt(ge.Sum(g => g * g)), gd.Sum(), Math.Sqrt(gd.Sum(g => g * g)));
    }

    [Fact]
    [Trait("category", "unit")]
    public void Attentive_latent_process_matches_torch()
    {
        var head = new NeuralProcessHead<double>(2, 1, new NeuralProcessSpec(4, latent: 2, attentionHeads: 2, klWeight: 0.7));
        Assert.Equal(108, head.EncoderLength);
        Assert.Equal(46, head.DecoderLength);

        var (loss, es, en, ds, dn) = LossAndGradients(head, T(2, 2, 0.3, -1.1, 0.8, 0.4), null);
        Close(0.95150004104621222, loss, 1e-12);
        Close(-0.0084749652320467508, es, 1e-12);
        Close(0.019213798912965097, en, 1e-12);
        Close(0.10404919725255156, ds, 1e-12);
        Close(0.39683889634772251, dn, 1e-12);

        var (encoder, decoder) = Parameters(head);
        var (mean, std) = head.Predict(encoder, decoder, ContextZ, ContextY, TargetZ, T(3, 2, 0.5, -0.2, -1.0, 0.7, 0.1, 1.3), null);
        Close(-0.35458569450105698, mean[0, 0], 1e-12);
        Close(-0.31137703593735028, mean[1, 0], 1e-12);
        Close(0.60576051620218663, std[0, 0], 1e-12);
        Close(0.61834918172798958, std[1, 0], 1e-12);
    }

    [Fact]
    [Trait("category", "unit")]
    public void Relative_position_process_matches_torch()
    {
        var head = new NeuralProcessHead<double>(2, 1,
            new NeuralProcessSpec(4, attentionHeads: 2, relativeBands: 2, relativeHeads: 2, equivarianceWeight: 0.3));
        Assert.Equal(62, head.EncoderLength);
        Assert.Equal(38, head.DecoderLength);

        var (loss, es, en, ds, dn) = LossAndGradients(head, null, Positions);
        Close(0.99819124678262972, loss, 1e-12);
        Close(-0.060329051882635154, es, 1e-12);
        Close(0.061786396195589635, en, 1e-12);
        Close(0.53743265693632103, ds, 1e-12);
        Close(0.71395335734472964, dn, 1e-12);

        var (encoder, decoder) = Parameters(head);
        var (mean, std) = head.Predict(encoder, decoder, ContextZ, ContextY, TargetZ, null, Positions);
        Close(-0.093200855247673978, mean[0, 0], 1e-12);
        Close(-0.05754757943112683, mean[1, 0], 1e-12);
        Close(0.61577763438581479, std[0, 0], 1e-12);
        Close(0.62419804461055117, std[1, 0], 1e-12);
    }

    /// <summary>
    /// The three paths that replace the pooled context: the values are a PyTorch reimplementation (float64) of the same
    /// blocks with the same parameters.
    /// </summary>
    [Theory]
    [Trait("category", "unit")]
    [InlineData("Transformer", 356, 1.1751875891418226, -0.15191355086613698, 0.18406659460918398, 1.1532018409512137, 1.050469418060646, 0.18989005963082833, 0.19058416539248443, 0.69899406327779945)]
    [InlineData("LatentBottleneck", 1080, 1.1727471938108684, -0.030051404052645891, 0.18701950345238907, 1.3521752749482883, 1.0492436461700545, 0.18718018783038848, 0.18741661766861267, 0.69742319052381041)]
    [InlineData("Relational", 36, 1.1617642166352629, -0.11061826641454919, 0.28087811176510447, 1.2374151936196236, 1.1096930584562963, 0.17787259423923371, 0.17950325922381621, 0.7106279056616982)]
    public void Transformer_bottleneck_and_relational_paths_match_torch(
        string path, int length, double loss, double encoderSum, double encoderNorm, double decoderSum, double decoderNorm,
        double firstMean, double secondMean, double firstStd)
    {
        var kind = (NeuralProcessPath)Enum.Parse(typeof(NeuralProcessPath), path);
        var head = new NeuralProcessHead<double>(2, 1, kind == NeuralProcessPath.Relational
            ? new NeuralProcessSpec(4, path: kind)
            : new NeuralProcessSpec(4, attentionHeads: 2, path: kind, layers: 2, bottleneck: 3));
        Assert.Equal(length, head.EncoderLength);
        Assert.Equal(30, head.DecoderLength);

        var (actual, es, en, ds, dn) = LossAndGradients(head, null, null);
        Close(loss, actual);
        Close(encoderSum, es);
        Close(encoderNorm, en);
        Close(decoderSum, ds);
        Close(decoderNorm, dn);

        var (encoder, decoder) = Parameters(head);
        var (mean, std) = head.Predict(encoder, decoder, ContextZ, ContextY, TargetZ, null, null);
        Close(firstMean, mean[0, 0]);
        Close(secondMean, mean[1, 0]);
        Close(firstStd, std[0, 0]);
    }

    /// <summary>One target asked alone gets the answer it gets among others, and the order of the context does not matter.</summary>
    [Theory]
    [Trait("category", "unit")]
    [InlineData("Transformer")]
    [InlineData("LatentBottleneck")]
    [InlineData("Relational")]
    public void Answers_do_not_depend_on_other_targets_or_the_order_of_the_context(string path)
    {
        var kind = (NeuralProcessPath)Enum.Parse(typeof(NeuralProcessPath), path);
        var head = new NeuralProcessHead<double>(2, 1, new NeuralProcessSpec(4, attentionHeads: 2, path: kind, layers: 2, bottleneck: 3));
        var (encoder, decoder) = Parameters(head);
        double together = head.Predict(encoder, decoder, ContextZ, ContextY, TargetZ, null, null).Mean[1, 0];
        double alone = head.Predict(encoder, decoder, ContextZ, ContextY, T(1, 2, -0.3, -0.8), null, null).Mean[0, 0];
        double reordered = head.Predict(encoder, decoder, T(3, 2, -0.6, 0.9, 0.2, -0.4, 1.0, 0.3), T(3, 1, 0.8, 0.5, -1.2), TargetZ, null, null).Mean[1, 0];
        Close(together, alone, 1e-12);
        Close(together, reordered, 1e-12);
    }

    [Fact]
    [Trait("category", "unit")]
    public void Relative_attention_is_translation_equivariant_and_reads_the_positions()
    {
        var reps = T(3, 4, 0.3, -0.1, 0.8, 0.2, -0.5, 0.4, 0.1, 0.9, 0.7, 0.6, -0.3, -0.2);
        var weights = T(5, 2, 0.4, -0.3, 0.2, 0.5, -0.6, 0.1, 0.3, 0.7, -0.2, 0.4);
        var shifted = new Tensor<double>(new[] { 3 }, new Vector<double>(new[] { 3.1, 4.3, 2.6 }));
        var moved = new Tensor<double>(new[] { 3 }, new Vector<double>(new[] { 0.1, 2.3, -0.4 }));

        var a = NeuralProcessHead<double>.RelativeSelfAttention(reps, Positions, weights, 2).ToVector().ToArray();
        var b = NeuralProcessHead<double>.RelativeSelfAttention(reps, shifted, weights, 2).ToVector().ToArray();
        var c = NeuralProcessHead<double>.RelativeSelfAttention(reps, moved, weights, 2).ToVector().ToArray();

        for (int i = 0; i < a.Length; i++) Assert.Equal(a[i], b[i], 10);
        Assert.True(a.Zip(c, (x, y) => Math.Abs(x - y)).Max() > 1e-6, "Moving one input did not change the attention.");
    }

    [Fact]
    [Trait("category", "unit")]
    public void Latent_samples_average_the_reconstruction_term()
    {
        // With one posterior draw per row of epsilons, the loss over two rows is the mean of the two single-row
        // losses: the KL term is the same for both and the reconstruction is a Monte Carlo average (Garnelo et al.
        // 2018b, eq. 4), so NumLatentSamples changes the estimate and not the objective.
        var head = new NeuralProcessHead<double>(2, 1, new NeuralProcessSpec(4, latent: 2, klWeight: 1.0));
        var (encoder, decoder) = Parameters(head);
        double Loss(Tensor<double> eps)
        {
            using var noGrad = new NoGradScope<double>();
            return head.Loss(encoder, decoder, ContextZ, ContextY, TargetZ, TargetY, eps, null)[0];
        }

        double first = Loss(T(1, 2, 0.3, -1.1));
        double second = Loss(T(1, 2, 0.8, 0.4));
        Close(0.5 * (first + second), Loss(T(2, 2, 0.3, -1.1, 0.8, 0.4)), 1e-12);
        Assert.True(Math.Abs(first - second) > 1e-6);
    }

    [Fact]
    [Trait("category", "unit")]
    public void Context_changes_how_predictions_vary_across_targets()
    {
        // With an affine decoder of [z_t, r] the context representation only shifts every target's mean by the same
        // amount, so the gap between two targets' means cannot depend on the context. The ReLU hidden layer couples
        // them, but only through a hidden unit that is active for one target and not the other: where every unit has
        // the same sign at both targets (as at TargetZ with these weights) the gap is context-free here too. The first
        // target below puts a unit on opposite sides for the two targets, so the context moves the gap. The values are
        // the float64 reference of the same parameters (numpy).
        var head = new NeuralProcessHead<double>(2, 1, new NeuralProcessSpec(4));
        var (encoder, decoder) = Parameters(head);
        var targets = T(2, 2, -0.8, 0.1, -0.3, -0.8);
        double Gap(Tensor<double> contextY)
        {
            var (mean, _) = head.Predict(encoder, decoder, ContextZ, contextY, targets, null, null);
            return mean[0, 0] - mean[1, 0];
        }

        double original = Gap(ContextY);
        double changed = Gap(T(3, 1, -2.5, 3.0, -1.5));
        Close(0.03634805772303651, original, 1e-12);
        Close(0.036584841011601255, changed, 1e-12);
        Assert.True(Math.Abs(original - changed) > 1e-4, $"The target gap did not move with the context: {original} vs {changed}.");
    }
}
