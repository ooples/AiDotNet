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
    private static Tensor<double> Head() => Packed(RecurrentContextHead<double>.HeadParameterCount(2, Hidden, 2), i => 0.1 * Math.Cos(i + 1));

    [Fact]
    public void ContextMetaRL_recurrent_head_matches_torch_gru_cell()
    {
        var logits = RecurrentContextHead<double>.Logits(Gru(), Head(), SupportZ, SupportOneHot, QueryZ, Hidden);
        // torch: GRUCell over [z, onehot], then tanh([q, h] W_j + b_j) W_o + b_o.
        double[] expected = { 0.091534169630700643, 0.06714434691152385, 0.063468684800849967, 0.063097608404041911,
            0.10839748538346917, 0.069503104686280653 };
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

        Close(0.69571427228542804, loss, 1e-12);
        var gruGrad = gradients[gru].ToVector();
        double[] firstEight = { -1.5630855108987136e-05, 5.4869697626125043e-06, -5.471368386493933e-06, -1.6955894483771892e-05,
            2.9268406917911403e-05, -4.7917284456336255e-06, 1.7794160301831609e-05, 2.9848397226398888e-05 };
        for (int i = 0; i < firstEight.Length; i++) Close(firstEight[i], gruGrad[i], 1e-12);
        double sum = 0, squares = 0;
        for (int i = 0; i < gruGrad.Length; i++) { sum += gruGrad[i]; squares += gruGrad[i] * gruGrad[i]; }
        Close(0.0050106638431579101, sum, 1e-12);
        Close(0.00503930682061171, Math.Sqrt(squares), 1e-12);

        double[] headExpected = { 0.00057606556194340561, 0.00014211551718202979, -0.00094467340990946405, 0.0052216115512513034,
            0.0044809202986354612, -0.0083608026730147937, 0.00068638243038213686, 0.00055078434039840414,
            -0.0010975157241896118, 0.0003850997165394651, 0.00030902144922869491, -0.00061576895849113915,
            -0.00030649704883679022, -0.00024594710966544339, 0.00049008441304188, 0.0096223525241370348,
            0.0077214113495549424, -0.01538600455296683, -0.022332621681477757, 0.022332621681477757,
            -0.0023329574772310447, 0.0023329574772310447, 0.019472916195718989, -0.019472916195718989,
            0.17197076403119629, -0.17197076403119629 };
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

    [Fact]
    public void ContextMetaRL_relabelling_the_support_can_reorder_two_queries()
    {
        // With a linear readout [q, h] W + b, the class margin of query A minus that of query B is
        // (q_A - q_B) (W_q0 - W_q1): the context h cancels, so no support set can reverse which query leans to which
        // class. The joint hidden layer mixes q with h, so relabelling the support set moves that difference.
        double MarginGap(Tensor<double> oneHot)
        {
            var logits = RecurrentContextHead<double>.Logits(Gru(), Head(), SupportZ, oneHot, QueryZ, Hidden);
            return (logits[0, 0] - logits[0, 1]) - (logits[1, 0] - logits[1, 1]);
        }

        double original = MarginGap(SupportOneHot);
        double relabeled = MarginGap(T(4, 2, 0, 1, 1, 0, 0, 1, 1, 0));
        Assert.True(Math.Abs(original - relabeled) > 1e-6, $"The query margin gap ignored the context: {original} vs {relabeled}.");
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
        // The labels reach the prediction only through a tanh set encoder and a mean, so with these small weights the
        // move is about 2.6e-5: pinned to the float64 reference (numpy), well above rounding.
        var (relabeledMean, _) = LatentNeuralProcess<double>.Predict(Encoder(), Decoder(), ContextZ, T(3, 1, -0.5, 1.2, -0.8), TargetZ, Latent, epsilons);
        Close(0.2397372602119251, relabeledMean.GetFlat(0), 1e-12);
        Close(0.09892854919175059, relabeledMean.GetFlat(1), 1e-12);
        Assert.True(Math.Abs(relabeledMean.GetFlat(0) - mean.GetFlat(0)) > 1e-5, "The context labels must reach the prediction.");
    }

    [Fact]
    public void NPBML_predictive_variance_is_exact_for_large_means()
    {
        // Adding a constant to every draw's mean leaves the mixture variance unchanged. Subtracting the squared mean
        // from the averaged second moment lost it at 1e8 (a second moment near 1e16 has unit spacing).
        var epsilons = T(2, 2, 0.3, -0.7, -1.1, 0.4);
        var (_, std) = LatentNeuralProcess<double>.Predict(Encoder(), Decoder(), ContextZ, ContextY, TargetZ, Latent, epsilons);
        var shifted = Decoder().ToVector().ToArray();
        shifted[(2 + Latent) * 2] += 1e8; // the mean's bias (W_d [(d + L), 2 dy] comes first)
        var (shiftedMean, shiftedStd) = LatentNeuralProcess<double>.Predict(
            Encoder(), new Tensor<double>(new[] { shifted.Length }, new Vector<double>(shifted)), ContextZ, ContextY, TargetZ, Latent, epsilons);
        Assert.True(shiftedMean.GetFlat(0) > 9e7);
        for (int i = 0; i < 2; i++) Close(std.GetFlat(i), shiftedStd.GetFlat(i), 1e-7);
    }

    private static NPBMLAlgorithm<double, Matrix<double>, Vector<double>> Npbml()
    {
        var model = new AiDotNet.Tests.IntegrationTests.MetaLearning.LinearVectorModel(2);
        model.SetParameters(new Vector<double>(new[] { 0.8, -0.6, 0.3 }));
        return new NPBMLAlgorithm<double, Matrix<double>, Vector<double>>(
            new AiDotNet.MetaLearning.Options.NPBMLOptions<double, Matrix<double>, Vector<double>>(model)
            {
                LatentDim = 2, NumSamples = 4, RandomSeed = 5,
            });
    }

    private static AiDotNet.Models.Results.AiModelResult<double, Matrix<double>, Vector<double>> Facade()
        => new(new AiDotNet.Models.Options.AiModelResultOptions<double, Matrix<double>, Vector<double>>
        {
            MetaLearner = Npbml(),
            MetaTrainingResult = new AiDotNet.Models.Results.MetaTrainingResult<double>(
                new Vector<double>(new[] { 0.0 }), new Vector<double>(new[] { 0.0 }), TimeSpan.Zero),
        });

    [Fact]
    public void NPBML_facade_adapt_keeps_the_support_conditioned_model()
    {
        var supportX = new Matrix<double>(new[,] { { 0.1, 0.5 }, { 1.2, -0.4 }, { -0.7, 0.3 } });
        var supportY = new Vector<double>(new[] { 4.0, -3.0, 5.0 });
        var query = new Matrix<double>(new[,] { { 0.4, 0.2 }, { -1.0, 0.9 } });

        var result = Facade();
        var backbone = result.Predict(query).ToArray();
        result.Adapt(supportX, supportY);
        var adapted = result.Predict(query).ToArray();

        // The learner's own adapted model, from the same seed, is what the facade must serve.
        var expected = Npbml().Adapt(new AiDotNet.Data.Structures.MetaLearningTask<double, Matrix<double>, Vector<double>>
        {
            SupportSetX = supportX, SupportSetY = supportY, QuerySetX = supportX, QuerySetY = supportY,
        }).Predict(query).ToArray();
        for (int i = 0; i < expected.Length; i++) Close(expected[i], adapted[i], 1e-12);
        Assert.True(backbone.Zip(adapted, (a, b) => Math.Abs(a - b)).Max() > 1e-6, "The facade returned the backbone's predictions.");

        // Only the support labels change in a second run with the same seed: the predictions follow them.
        var relabeled = Facade();
        relabeled.Adapt(supportX, new Vector<double>(new[] { -4.0, 3.0, -5.0 }));
        var other = relabeled.Predict(query).ToArray();
        Assert.True(adapted.Zip(other, (a, b) => Math.Abs(a - b)).Max() > 1e-6, "The support labels did not reach the facade's predictions.");

        // The adapted model's predictive distribution reaches PredictWithUncertainty.
        var uncertainty = result.PredictWithUncertainty(query);
        Assert.Equal(AiDotNet.Enums.UncertaintyQuantificationMethod.BayesianNeuralNetwork, uncertainty.MethodUsed);
        for (int i = 0; i < adapted.Length; i++) Close(adapted[i], uncertainty.Prediction[i], 1e-12);
        Assert.NotNull(uncertainty.Variance);
        Assert.All(uncertainty.Variance?.ToArray() ?? Array.Empty<double>(), v => Assert.True(v > 0.0099));
    }
}
