using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.LossFunctions;
using AiDotNet.MetaLearning.Algorithms;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.MetaLearning;

/// <summary>
/// #2979 leftovers: ContextMetaRL's recurrent (RL²) context head and NPBML's latent neural process, against PyTorch.
/// Reference values: <c>torch._VF.gru_cell</c> + <c>F.cross_entropy</c>, and the Neural Processes ELBO with
/// <c>torch.distributions.Normal</c> / <c>kl_divergence</c>, float64.
/// </summary>
public class RecurrentContextAndLatentProcessTests
{
    private static Tensor<double> T(int rows, int cols, params double[] values) => new(new[] { rows, cols }, new Vector<double>(values));

    private static Tensor<double> Packed(int length, Func<int, double> value) =>
        new(new[] { length }, new Vector<double>(Enumerable.Range(0, length).Select(value).ToArray()));

    private static void Close(double expected, double actual, double tolerance = 1e-10) =>
        Assert.True(Math.Abs(expected - actual) <= tolerance, $"expected {expected}, got {actual}");

    private const int Hidden = 3;
    private static readonly Tensor<double> SupportZ = T(4, 2, 0.5, -1.0, 1.5, 0.2, -0.3, 0.8, 0.9, -0.6);
    private static readonly Tensor<double> SupportOneHot = T(4, 2, 1, 0, 0, 1, 1, 0, 0, 1);
    private static readonly Tensor<double> QueryZ = T(3, 2, 0.4, 0.1, -0.7, 1.2, 1.1, -0.5);

    private static Tensor<double> Gru() => Packed(RecurrentContextHead<double>.GruParameterCount(4, Hidden), i => 0.1 * Math.Sin(i + 1));
    private static Tensor<double> Head() => Packed((2 + Hidden) * 2 + 2, i => 0.1 * Math.Cos(i + 1));

    [Fact]
    public void ContextMetaRL_recurrent_head_matches_torch_gru_cell()
    {
        var logits = RecurrentContextHead<double>.Logits(Gru(), Head(), SupportZ, SupportOneHot, QueryZ, Hidden);
        double[] expected = { 0.020097566216305, 0.070142531503893, -0.14823486205524, 0.044017885229081, 0.117318277423101, 0.080230870197409 };
        Assert.Equal(expected.Length, logits.Length);
        for (int i = 0; i < expected.Length; i++) Close(expected[i], logits.GetFlat(i), 1e-12);
    }

    [Fact]
    public void ContextMetaRL_backprop_through_time_matches_torch_autograd()
    {
        var gru = Gru();
        var head = Head();
        var target = new Tensor<double>(new[] { 3 }, new Vector<double>(new[] { 0.0, 1.0, 1.0 }));
        Dictionary<Tensor<double>, Tensor<double>> gradients;
        double loss;
        using (var tape = new GradientTape<double>())
        {
            var logits = RecurrentContextHead<double>.Logits(gru, head, SupportZ, SupportOneHot, QueryZ, Hidden);
            var lossTensor = new CrossEntropyWithLogitsLoss<double>().ComputeTapeLoss(logits, target);
            gradients = tape.ComputeGradients(lossTensor, new[] { gru, head });
            loss = lossTensor.GetFlat(0);
        }

        Close(0.6773264502252155, loss, 1e-12);
        var gruGrad = gradients[gru].ToVector();
        double[] firstEight = { 7.986322984047385e-05, -2.741217284971509e-05, 2.8835491506881928e-05, 8.60153583321149e-05,
            -0.0001825519651315309, 3.141390768686856e-05, -0.00010860760484625274, -0.00018801596632365503 };
        for (int i = 0; i < firstEight.Length; i++) Close(firstEight[i], gruGrad[i], 1e-12);
        double sum = 0, squares = 0;
        for (int i = 0; i < gruGrad.Length; i++) { sum += gruGrad[i]; squares += gruGrad[i] * gruGrad[i]; }
        Close(0.008480690613428325, sum, 1e-12);
        Close(0.023491426250561782, Math.Sqrt(squares), 1e-12);

        double[] headExpected = { 0.012911800263771867, -0.012911800263771867, 0.07887163696802851, -0.07887163696802851,
            0.010672384157007076, -0.010672384157007076, 0.005987816604477384, -0.005987816604477384,
            -0.004765643908388004, 0.004765643908388004, 0.1496154885179149, -0.1496154885179149 };
        var headGrad = gradients[head].ToVector();
        for (int i = 0; i < headExpected.Length; i++) Close(headExpected[i], headGrad[i], 1e-12);
    }

    [Fact]
    public void ContextMetaRL_prediction_follows_the_support_labels()
    {
        // The context is read from the labelled support set, so swapping the labels changes every query's logits.
        var swapped = T(4, 2, 0, 1, 1, 0, 0, 1, 1, 0);
        var original = RecurrentContextHead<double>.Logits(Gru(), Head(), SupportZ, SupportOneHot, QueryZ, Hidden);
        var relabeled = RecurrentContextHead<double>.Logits(Gru(), Head(), SupportZ, swapped, QueryZ, Hidden);
        double gap = 0;
        for (int i = 0; i < original.Length; i++) gap = Math.Max(gap, Math.Abs(original.GetFlat(i) - relabeled.GetFlat(i)));
        Assert.True(gap > 1e-4, $"Relabeling the support set moved the logits by only {gap}.");
    }

    private const int Latent = 2;
    private static readonly Tensor<double> ContextZ = T(3, 2, 0.2, -0.4, 1.0, 0.3, -0.6, 0.9);
    private static readonly Tensor<double> ContextY = T(3, 1, 0.5, -1.2, 0.8);
    private static readonly Tensor<double> TargetZ = T(2, 2, 0.7, 0.1, -0.3, -0.8);
    private static readonly Tensor<double> TargetY = T(2, 1, 0.4, -0.9);

    private static Tensor<double> Encoder() => Packed(LatentNeuralProcess<double>.EncoderParameterCount(2, 1, Latent), i => 0.2 * Math.Sin(0.7 * i + 0.3));
    private static Tensor<double> Decoder() => Packed(LatentNeuralProcess<double>.DecoderParameterCount(2, 1, Latent), i => 0.2 * Math.Cos(0.9 * i + 0.1));

    [Fact]
    public void NPBML_elbo_and_gradients_match_torch()
    {
        var encoder = Encoder();
        var decoder = Decoder();
        var epsilon = T(1, 2, 0.3, -0.7);
        Dictionary<Tensor<double>, Tensor<double>> gradients;
        double loss;
        using (var tape = new GradientTape<double>())
        {
            var lossTensor = LatentNeuralProcess<double>.Loss(encoder, decoder, ContextZ, ContextY, TargetZ, TargetY, Latent, epsilon, 1.0);
            gradients = tape.ComputeGradients(lossTensor, new[] { encoder, decoder });
            loss = lossTensor.GetFlat(0);
        }

        Close(0.983595178551, loss, 1e-11);
        double[] encoderExpected = { 0.0035800096813780554, 0.0009496149656570646, 0.0010505446606247268, 0.0006167821435201395,
            -0.0010194261020561404, -0.00016249430908487998, 0.01702665641030286, 0.004544547066620629, 0.01791637023437195,
            -0.017127119528159068, 0.01305486423779811, -0.012616139244005654, -0.10207765688612425, 0.10011427408024641,
            0.0011396728126396455, 0.0026716461288071452, 0.0008510050137815764, 0.0019680890750683466, -0.006875478030994707,
            -0.01561874101014499 };
        double[] decoderExpected = { -0.478443789152022, 0.23758532447512107, -0.7437811508143108, 0.17016886681497767,
            0.1751295467079208, 0.024413277219157092, -0.26597089181161926, -0.037076674016936886, 0.5909089444858321,
            0.08237344379741757 };
        var encoderGrad = gradients[encoder].ToVector();
        var decoderGrad = gradients[decoder].ToVector();
        for (int i = 0; i < encoderExpected.Length; i++) Close(encoderExpected[i], encoderGrad[i], 1e-11);
        for (int i = 0; i < decoderExpected.Length; i++) Close(decoderExpected[i], decoderGrad[i], 1e-11);
    }

    [Fact]
    public void NPBML_predictive_distribution_matches_torch_and_ignores_context_order()
    {
        var epsilons = T(2, 2, 0.3, -0.7, -1.1, 0.4);
        var (mean, std) = LatentNeuralProcess<double>.Predict(Encoder(), Decoder(), ContextZ, ContextY, TargetZ, Latent, epsilons);
        Close(0.23976302420548684, mean.GetFlat(0), 1e-12);
        Close(0.09895431318531234, mean.GetFlat(1), 1e-12);
        Close(0.7203879599495772, std.GetFlat(0), 1e-12);
        Close(0.7477526761070314, std.GetFlat(1), 1e-12);

        // The set encoding is a mean, so reversing the context changes nothing; changing its labels does.
        var reversedZ = T(3, 2, -0.6, 0.9, 1.0, 0.3, 0.2, -0.4);
        var reversedY = T(3, 1, 0.8, -1.2, 0.5);
        var (reversedMean, _) = LatentNeuralProcess<double>.Predict(Encoder(), Decoder(), reversedZ, reversedY, TargetZ, Latent, epsilons);
        for (int i = 0; i < 2; i++) Close(mean.GetFlat(i), reversedMean.GetFlat(i), 1e-12);
        var (relabeledMean, _) = LatentNeuralProcess<double>.Predict(Encoder(), Decoder(), ContextZ, T(3, 1, -0.5, 1.2, -0.8), TargetZ, Latent, epsilons);
        Assert.True(Math.Abs(relabeledMean.GetFlat(0) - mean.GetFlat(0)) > 1e-4, "The context labels must reach the prediction.");
    }
}
