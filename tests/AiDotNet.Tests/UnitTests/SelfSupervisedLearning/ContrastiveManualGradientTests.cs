using AiDotNet.SelfSupervisedLearning.Losses;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.SelfSupervisedLearning;

/// <summary>
/// Regression tests for issue #2913 item 1: the manual-gradient APIs of NT-Xent, InfoNCE and Barlow Twins return
/// dLoss/dz for the tensors passed in (through the L2-normalization / batch-standardization Jacobian), checked
/// against torch autograd values from the issue and against central finite differences of the returned loss.
/// </summary>
public class ContrastiveManualGradientTests
{
    private static Tensor<double> Make(int rows, int cols, Func<int, double> f)
    {
        var t = new Tensor<double>(new[] { rows, cols });
        for (int i = 0; i < t.Length; i++) t[i] = f(i);
        return t;
    }

    private static Tensor<double> Z1() => Make(4, 3, i => Math.Sin(i + 1));
    private static Tensor<double> Z2() => Make(4, 3, i => Math.Cos(0.7 * i + 0.3));
    private static Tensor<double> Neg() => Make(5, 3, i => Math.Sin(1.3 * i - 0.2));

    private static void AssertFiniteDifference(Tensor<double> z, Tensor<double> grad, Func<Tensor<double>, double> loss)
    {
        const double h = 1e-6;
        for (int i = 0; i < z.Length; i++)
        {
            var plus = Make(z.Shape[0], z.Shape[1], j => z[j]);
            var minus = Make(z.Shape[0], z.Shape[1], j => z[j]);
            plus[i] += h;
            minus[i] -= h;
            double numeric = (loss(plus) - loss(minus)) / (2 * h);
            Assert.True(Math.Abs(numeric - grad[i]) < 1e-6, $"entry {i}: analytic {grad[i]}, numeric {numeric}");
        }
    }

    private static void AssertPrefix(double[] expected, Tensor<double> grad)
    {
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(Math.Abs(expected[i] - grad[i]) < 1e-4, $"entry {i}: expected {expected[i]}, got {grad[i]}");
        }
    }

    [Fact(Timeout = 60000)]
    public async Task NTXent_GradientsAreWithRespectToRawInputs()
    {
        await Task.Yield();
        var nt = new NTXentLoss<double>(0.5);
        var z1 = Z1();
        var z2 = Z2();
        var (_, g1, g2) = nt.ComputeLossWithGradients(z1, z2);

        AssertPrefix(new[] { -0.0779, 0.0545, 0.1133, 0.0078, -0.0190, 0.0442 }, g1);
        AssertFiniteDifference(z1, g1, z => nt.ComputeLossWithGradients(z, z2).loss);
        AssertFiniteDifference(z2, g2, z => nt.ComputeLossWithGradients(z1, z).loss);
    }

    [Fact(Timeout = 60000)]
    public async Task InfoNCE_InBatchGradientsAreWithRespectToRawInputs()
    {
        await Task.Yield();
        var inf = new InfoNCELoss<double>(0.2);
        var z1 = Z1();
        var z2 = Z2();
        var (_, gq, gk) = inf.ComputeLossInBatchWithGradients(z1, z2);

        AssertPrefix(new[] { -0.0095, 0.0066, 0.0142, -0.0005, 0.0000, 0.0013 }, gq);
        AssertFiniteDifference(z1, gq, z => inf.ComputeLossInBatchWithGradients(z, z2).loss);
        AssertFiniteDifference(z2, gk, z => inf.ComputeLossInBatchWithGradients(z1, z).loss);
    }

    [Fact(Timeout = 60000)]
    public async Task InfoNCE_WithNegativesGradientsAreWithRespectToRawInputs()
    {
        await Task.Yield();
        var inf = new InfoNCELoss<double>(0.2);
        var z1 = Z1();
        var z2 = Z2();
        var neg = Neg();
        var (_, gq, gk) = inf.ComputeLossWithGradients(z1, z2, neg);

        AssertPrefix(new[] { -0.0641, 0.0639, -0.0293, 0.0394, -0.1085, 0.2655 }, gq);
        AssertFiniteDifference(z1, gq, z => inf.ComputeLossWithGradients(z, z2, neg).loss);
        AssertFiniteDifference(z2, gk, z => inf.ComputeLossWithGradients(z1, z, neg).loss);
    }

    [Fact(Timeout = 60000)]
    public async Task BarlowTwins_GradientsIncludeBatchNormBackward()
    {
        await Task.Yield();
        var bt = new BarlowTwinsLoss<double>(0.0051);
        var z1 = Z1();
        var z2 = Z2();
        var (_, g1, g2) = bt.ComputeLossWithGradients(z1, z2);

        AssertPrefix(new[] { -0.3008, -0.0226, 0.2112, 0.4629, 0.2749, 0.3025 }, g1);
        AssertFiniteDifference(z1, g1, z => bt.ComputeLossWithGradients(z, z2).loss);
        AssertFiniteDifference(z2, g2, z => bt.ComputeLossWithGradients(z1, z).loss);
    }
}
