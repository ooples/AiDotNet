using AiDotNet.ActivationFunctions;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.ActivationFunctions;

/// <summary>
/// Regression tests for issue #2895: vector Softmax/Softmin overflow, Mish derivative overflow, and the GELU
/// (tanh approximation) derivative constants. Reference values are PyTorch float64 results quoted in the issue
/// (torch.softmax / torch.softmin, autograd of F.mish and of F.gelu(approximate="tanh")).
/// </summary>
public sealed class ActivationNumericalStabilityTests
{
    private static readonly double[] TorchSoftmaxOfLargeLogits =
        { 0.0900305731703804, 0.2447284710547976, 0.6652409557748218 };

    [Fact]
    public void SoftmaxVector_LargeLogits_MatchesTorchAndTensorPath()
    {
        var softmax = new SoftmaxActivation<double>();
        var logits = new Vector<double>(new[] { 1000.0, 1001.0, 1002.0 });

        var vectorResult = softmax.Activate(logits);
        var tensorResult = softmax.Activate(new Tensor<double>(new[] { 1, 3 }, logits));

        for (int i = 0; i < 3; i++)
        {
            Assert.Equal(TorchSoftmaxOfLargeLogits[i], vectorResult[i], 14);
            Assert.Equal(tensorResult[i], vectorResult[i], 14);
        }
    }

    [Fact]
    public void SoftminVector_VeryNegativeInputs_MatchesTorch()
    {
        var result = new SoftminActivation<double>().Activate(new Vector<double>(new[] { -1000.0, -1001.0, -1002.0 }));

        for (int i = 0; i < 3; i++)
        {
            Assert.Equal(TorchSoftmaxOfLargeLogits[i], result[i], 14);
        }
    }

    [Fact]
    public void SoftmaxAndSoftminVector_OrdinaryInputs_Unchanged()
    {
        var x = new Vector<double>(new[] { -1.5, 0.25, 2.0, 0.0 });
        var softmax = new SoftmaxActivation<double>().Activate(x);
        var softmin = new SoftminActivation<double>().Activate(x);

        double sumMax = 0, sumMin = 0;
        for (int i = 0; i < x.Length; i++)
        {
            sumMax += Math.Exp(x[i]);
            sumMin += Math.Exp(-x[i]);
        }

        for (int i = 0; i < x.Length; i++)
        {
            Assert.Equal(Math.Exp(x[i]) / sumMax, softmax[i], 14);
            Assert.Equal(Math.Exp(-x[i]) / sumMin, softmin[i], 14);
        }
    }

    [Fact]
    public void SoftmaxAndSoftminVector_HalfLongerThanHalfMaxValue_SumToOne()
    {
        // 70,000 equal logits: the exp sum (70,000) exceeds Half.MaxValue (65,504). Accumulated in Half it would
        // overflow to infinity and every probability would collapse to zero.
        const int n = 70000;
        var logits = new Vector<Half>(n);
        logits.AsWritableSpan().Fill((Half)3.0);

        foreach (var probabilities in new[]
                 {
                     new SoftmaxActivation<Half>().Activate(logits),
                     new SoftminActivation<Half>().Activate(logits),
                 })
        {
            double total = 0;
            var span = probabilities.AsSpan();
            for (int i = 0; i < span.Length; i++)
            {
                total += (double)span[i];
            }

            Assert.Equal((double)(Half)(1.0 / n), (double)span[0], 12);
            Assert.Equal((double)(Half)(1.0 / n), (double)span[n - 1], 12);
            Assert.True(Math.Abs(total - 1.0) < 1e-2, $"Half probabilities sum to {total}");
        }
    }

    [Fact]
    public void SoftmaxVector_HalfMixedLogits_MatchesFloatReference()
    {
        var x = new[] { -2.0, 0.5, 1.0, 4.0 };
        var logits = new Vector<Half>(x.Length);
        var write = logits.AsWritableSpan();
        for (int i = 0; i < x.Length; i++)
        {
            write[i] = (Half)x[i];
        }

        var result = new SoftmaxActivation<Half>().Activate(logits);
        double sum = 0;
        for (int i = 0; i < x.Length; i++)
        {
            sum += Math.Exp(x[i] - 4.0);
        }

        for (int i = 0; i < x.Length; i++)
        {
            Assert.Equal(Math.Exp(x[i] - 4.0) / sum, (double)result[i], 3);
        }
    }

    [Fact]
    public void SoftmaxFamilyJacobians_LargeLogits_AreFinite()
    {
        var big = new Vector<double>(new[] { 1000.0, 1001.0, 1002.0 });
        var negBig = new Vector<double>(new[] { -1000.0, -1001.0, -1002.0 });

        var softmaxJ = new SoftmaxActivation<double>().Derivative(big);
        var softminJ = new SoftminActivation<double>().Derivative(negBig);
        var logSoftmaxJ = new LogSoftmaxActivation<double>().Derivative(big);

        var s = TorchSoftmaxOfLargeLogits;
        for (int i = 0; i < 3; i++)
        {
            for (int j = 0; j < 3; j++)
            {
                double softmaxExpected = i == j ? s[i] * (1 - s[i]) : -s[i] * s[j];
                Assert.Equal(softmaxExpected, softmaxJ[i, j], 14);
                Assert.Equal(-softmaxExpected, softminJ[i, j], 14);
                Assert.Equal((i == j ? 1.0 : 0.0) - s[j], logSoftmaxJ[i, j], 14);
            }
        }
    }

    [Theory]
    [InlineData(177.0)]
    [InlineData(178.0)]
    [InlineData(800.0)]
    public void MishDerivative_LargeInputs_IsOne(double x)
    {
        var mish = new MishActivation<double>();

        Assert.Equal(1.0, mish.Derivative(x), 14);
        var tensor = mish.Derivative(new Tensor<double>(new[] { 1 }, new Vector<double>(new[] { x })));
        Assert.Equal(1.0, tensor[0], 14);
    }

    // tanh(sp) + x * sigmoid(x) * sech^2(sp), sp = softplus(x), evaluated in float64.
    [Theory]
    [InlineData(-800.0, 0.0)]
    [InlineData(-30.0, -2.713710660963392e-12)]
    [InlineData(-5.0, -0.02674749801990194)]
    [InlineData(-1.0, 0.059216755877395)]
    [InlineData(0.0, 0.6)]
    [InlineData(1.0, 1.0490362200997922)]
    [InlineData(5.0, 1.0008002248320829)]
    public void MishDerivative_ScalarAndTensor_MatchReference(double x, double expected)
    {
        var mish = new MishActivation<double>();

        Assert.Equal(expected, mish.Derivative(x), 12);
        var tensor = mish.Derivative(new Tensor<double>(new[] { 1 }, new Vector<double>(new[] { x })));
        Assert.Equal(expected, tensor[0], 12);
    }

    [Fact]
    public void MishDerivative_MatchesFiniteDifferenceOfActivate()
    {
        var mish = new MishActivation<double>();
        const double h = 1e-6;
        foreach (double x in new[] { -4.0, -0.7, 0.3, 2.5, 19.0, 21.0 })
        {
            double numeric = (mish.Activate(x + h) - mish.Activate(x - h)) / (2 * h);
            Assert.Equal(numeric, mish.Derivative(x), 8);
        }
    }

    [Fact]
    public void MishDerivative_DecimalAndHalf_StayFiniteAndAccurate()
    {
        Assert.Equal(0m, Math.Round(new MishActivation<decimal>().Derivative(-100m), 10));
        Assert.Equal(1m, Math.Round(new MishActivation<decimal>().Derivative(100m), 10));

        // float64 reference -0.002347394; Half keeps ~3 significant digits.
        double half = (double)new MishActivation<Half>().Derivative((Half)(-8.0));
        Assert.True(Math.Abs(half - (-0.002347394)) < 5e-6, $"Half Mish'(-8) = {half}");
    }

    // Autograd of torch.nn.functional.gelu(x, approximate="tanh"), float64.
    [Theory]
    [InlineData(-3.0, -0.011584166630969516)]
    [InlineData(-1.0, -0.08296408384578252)]
    [InlineData(-0.5, 0.13263009646535762)]
    [InlineData(0.5, 0.8673699035346424)]
    [InlineData(1.0, 1.0829640838457826)]
    [InlineData(3.0, 1.0115841666309695)]
    public void GeluDerivative_ScalarAndTensor_MatchTorch(double x, double expected)
    {
        var gelu = new GELUActivation<double>();

        Assert.Equal(expected, gelu.Derivative(x), 14);
        var tensor = gelu.Derivative(new Tensor<double>(new[] { 1 }, new Vector<double>(new[] { x })));
        Assert.Equal(expected, tensor[0], 14);
    }

    [Fact]
    public void GeluDerivative_MatchesFiniteDifferenceOfActivate()
    {
        var gelu = new GELUActivation<double>();
        const double h = 1e-6;
        foreach (double x in new[] { -3.0, -1.0, -0.5, 0.5, 1.0, 3.0 })
        {
            double numeric = (gelu.Activate(x + h) - gelu.Activate(x - h)) / (2 * h);
            Assert.True(Math.Abs(numeric - gelu.Derivative(x)) < 1e-8,
                $"x={x}: finite difference {numeric} vs derivative {gelu.Derivative(x)}");
        }
    }
}
