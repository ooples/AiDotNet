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
/// #2979 leftovers: ContextMetaRL's recurrent (RL²) context head, against PyTorch. Reference values:
/// <c>torch._VF.gru_cell</c> + <c>F.cross_entropy</c>, float64. (NPBML's reference tests are in
/// <see cref="NPBMLAlgorithmPaperTests"/>.)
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
}
