using System.Linq;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.Fixtures;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Engines;

/// <summary>
/// <c>CalculateLossAndGradientGpu</c> for <c>double</c> must give the CPU loss and gradient to double precision: the
/// backends' loss kernels compute in single precision.
/// </summary>
[Collection(EngineCurrentGlobalStateCollection.Name)]
public class DoubleLossOnGpuEngineTests
{
    private static readonly Dictionary<string, Func<LossFunctionBase<double>>> Losses = new()
    {
        ["BinaryCrossEntropy"] = () => new BinaryCrossEntropyLoss<double>(),
        ["CategoricalCrossEntropy"] = () => new CategoricalCrossEntropyLoss<double>(),
        ["Charbonnier"] = () => new CharbonnierLoss<double>(),
        ["CrossEntropy"] = () => new CrossEntropyLoss<double>(),
        ["ElasticNet"] = () => new ElasticNetLoss<double>(),
        ["Exponential"] = () => new ExponentialLoss<double>(),
        ["Focal"] = () => new FocalLoss<double>(),
        ["Hinge"] = () => new HingeLoss<double>(),
        ["Huber"] = () => new HuberLoss<double>(),
        ["LogCosh"] = () => new LogCoshLoss<double>(),
        ["MeanAbsoluteError"] = () => new MeanAbsoluteErrorLoss<double>(),
        ["MeanSquaredError"] = () => new MeanSquaredErrorLoss<double>(),
        ["ModifiedHuber"] = () => new ModifiedHuberLoss<double>(),
        ["Poisson"] = () => new PoissonLoss<double>(),
        ["Quantile"] = () => new QuantileLoss<double>(),
        ["SquaredHinge"] = () => new SquaredHingeLoss<double>(),
        // No device kernel of its own: the base implementation, which uploads its gradient.
        ["RootMeanSquaredError"] = () => new RootMeanSquaredErrorLoss<double>(),
    };

    public static TheoryData<string> LossNames
    {
        get
        {
            var names = new TheoryData<string>();
            foreach (var name in Losses.Keys) names.Add(name);
            return names;
        }
    }

    private static T On<T>(IEngine engine, Func<T> action)
    {
        var saved = AiDotNetEngine.Current;
        try
        {
            AiDotNetEngine.Current = engine;
            return action();
        }
        finally
        {
            AiDotNetEngine.Current = saved;
        }
    }

    private static (double Loss, double[] Gradient) Read((double Loss, Tensor<double> Gradient) result) =>
        (result.Loss, result.Gradient.ToArray());

    [Theory]
    [MemberData(nameof(LossNames))]
    public void DoubleLossAndGradient_MatchTheCpu(string name)
    {
        // Three rows of probabilities and their one-hot classes: valid for every loss here.
        Tensor<double> Predicted() => new(new[] { 0.13, 0.27, 0.41, 0.19, 0.31, 0.11, 0.23, 0.35, 0.17, 0.37, 0.07, 0.39 }, new[] { 3, 4 });
        Tensor<double> Actual() => new(new[] { 0.0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1 }, new[] { 3, 4 });

        var expected = On(new CpuEngine(), () => Read(Losses[name]().ComputeLossAndGradient(Predicted(), Actual())));
        using var gpu = new DirectGpuTensorEngine();
        var actual = On(gpu, () => Read(Losses[name]().CalculateLossAndGradientGpu(Predicted(), Actual())));

        // A value that went through single precision is off by about 1e-8.
        Assert.Equal(expected.Loss, actual.Loss, 12);
        Assert.Equal(expected.Gradient.Length, actual.Gradient.Length);
        for (int i = 0; i < expected.Gradient.Length; i++) Assert.Equal(expected.Gradient[i], actual.Gradient[i], 12);
        Assert.Contains(actual.Gradient, g => g != 0);
    }

    [Theory]
    [InlineData("Hinge")]
    [InlineData("Huber")]
    [InlineData("LogCosh")]
    [InlineData("MeanAbsoluteError")]
    [InlineData("MeanSquaredError")]
    [InlineData("Poisson")]
    [InlineData("SquaredHinge")]
    public void DoubleScalarOutput_PairsTargetsByRow(string name)
    {
        var shape = new[] { 2, 1 };
        Tensor<double> Predictions(int[] dimensions) => new(new[] { 0.2, 0.8 }, dimensions);
        Tensor<double> Targets(int[] dimensions) => new(new[] { 1.0, name == "Poisson" ? 0.0 : -1.0 }, dimensions);
        var expected = On(new CpuEngine(), () => Read(Losses[name]().ComputeLossAndGradient(Predictions(shape), Targets(shape))));
        if (name == "Hinge") Assert.Equal(1.3, expected.Loss, 12);
        using var gpu = new DirectGpuTensorEngine();
        foreach (var output in new[] { new[] { 2 }, shape })
        foreach (var dimensions in new[] { new[] { 2 }, shape })
        {
            var actual = On(gpu, () => Losses[name]().CalculateLossAndGradientGpu(Predictions(output), Targets(dimensions)));
            Assert.Equal(output, actual.Gradient.Shape.ToArray());
            Assert.Equal(expected.Loss, actual.Loss, 12);
            var gradient = actual.Gradient.ToArray();
            for (int i = 0; i < gradient.Length; i++) Assert.Equal(expected.Gradient[i], gradient[i], 12);
        }
    }

    [Fact]
    public void PerfectCrossEntropy_IsNonNegativeOnBothTapePaths()
    {
        Tensor<double> Scores() => new(new[] { 1.0, 0.0 }, new[] { 1, 2 });
        var expected = On(new CpuEngine(), () => new CrossEntropyLoss<double>().CalculateLoss(
            new Vector<double>(Scores().ToArray()), new Vector<double>(Scores().ToArray())));
        var direct = On(new CpuEngine(), () => new CrossEntropyLoss<double>().ComputeTapeLoss(Scores(), Scores()).ToArray().Single());
        using var gpu = new DirectGpuTensorEngine();
        var actual = On(gpu, () => new CrossEntropyLoss<double>().CalculateLossAndGradientGpu(Scores(), Scores()));
        Assert.True(actual.Loss >= 0.0);
        Assert.Equal(expected, direct, 15);
        Assert.Equal(expected, actual.Loss, 15);
    }

    // The first three rows are torch 2.5.1's poisson_nll_loss(prediction, 1, log_input=False) in double precision. PyTorch
    // gives NaN for a negative rate; here the logarithm goes on along its tangent at 0.
    [Theory]
    [InlineData(0.0, 18.420680743952367, -99999999.0)]
    [InlineData(1e-7, 16.022785571153996, -9090908.090909092)]
    [InlineData(0.5, 1.1931471605599455, -0.9999999600000007)]
    [InlineData(-1e-9, 18.520680742952367, -99999999.0)]
    public void Poisson_PushesAZeroRateUp_AsPyTorch(double prediction, double loss, double derivative)
    {
        Tensor<double> Value(double x) => new(new[] { x }, new[] { 1 });
        var expected = On(new CpuEngine(), () => new PoissonLoss<double>().CalculateLoss(
            new Vector<double>(new[] { prediction }), new Vector<double>(new[] { 1.0 })));
        var direct = On(new CpuEngine(), () => new PoissonLoss<double>().ComputeTapeLoss(Value(prediction), Value(1)).ToArray().Single());
        using var gpu = new DirectGpuTensorEngine();
        var actual = On(gpu, () => new PoissonLoss<double>().CalculateLossAndGradientGpu(Value(prediction), Value(1)));
        Assert.Equal(expected, direct, 12);
        Assert.Equal(expected, actual.Loss, 12);
        Assert.Equal(loss, expected, 12);
        Assert.Equal(1.0, actual.Gradient.ToArray().Single() / derivative, 12);
    }

    [Theory]
    [InlineData(0.0)]
    [InlineData(1e-15)]
    [InlineData(0.25)]
    public void CrossEntropy_PushesAZeroProbabilityUp(double probability)
    {
        const double eps = NumericalStabilityHelper.SmallEpsilon;
        Tensor<double> Value(double x) => new(new[] { x }, new[] { 1 });
        var expected = On(new CpuEngine(), () => new CrossEntropyLoss<double>().CalculateLoss(
            new Vector<double>(new[] { probability }), new Vector<double>(new[] { 1.0 })));
        using var gpu = new DirectGpuTensorEngine();
        var actual = On(gpu, () => new CrossEntropyLoss<double>().CalculateLossAndGradientGpu(Value(probability), Value(1)));
        Assert.Equal(-Math.Log(probability + eps), expected, 12);
        Assert.Equal(expected, actual.Loss, 12);
        Assert.Equal(1.0, actual.Gradient.ToArray().Single() / (-1.0 / (probability + eps)), 12);
    }

    private const int Batch = 3, Features = 4;

    private static double[] Embeddings(int seed)
    {
        var random = new Random(seed);
        return Enumerable.Range(0, Batch * Features).Select(_ => random.NextDouble() - 0.5).ToArray();
    }

    private static Tensor<double> AsTensor(double[] values) => new((double[])values.Clone(), new[] { Batch, Features });

    private static Matrix<double> AsMatrix(double[] values)
    {
        var matrix = new Matrix<double>(Batch, Features);
        for (int i = 0; i < values.Length; i++) matrix[i / Features, i % Features] = values[i];
        return matrix;
    }

    [Fact]
    public void ContrastiveDoubleLossAndGradients_MatchTheCpuLoss()
    {
        var labels = new[] { 1.0, 0.0, 1.0 };
        // The CPU definition, one pair at a time, averaged over the batch.
        double CpuLoss(double[][] pair) => On(new CpuEngine(), () => Enumerable.Range(0, Batch).Average(row =>
            new ContrastiveLoss<double>().CalculateLoss(
                new Vector<double>(pair[0].Skip(row * Features).Take(Features).ToArray()),
                new Vector<double>(pair[1].Skip(row * Features).Take(Features).ToArray()), labels[row])));

        var inputs = new[] { Embeddings(1), Embeddings(2) };
        using var gpu = new DirectGpuTensorEngine();
        var (loss, gradients) = On(gpu, () =>
        {
            var result = new ContrastiveLoss<double>().CalculateLossAndGradientGpu(
                AsTensor(inputs[0]), AsTensor(inputs[1]), new Tensor<double>((double[])labels.Clone(), new[] { Batch }));
            return (result.Loss, new[] { result.Gradient1.ToArray(), result.Gradient2.ToArray() });
        });

        AssertIsTheDerivative(CpuLoss, inputs, loss, gradients);
    }

    [Fact]
    public void TripletDoubleLossAndGradients_MatchTheCpuLoss()
    {
        double CpuLoss(double[][] triplet) => On(new CpuEngine(), () =>
            new TripletLoss<double>().CalculateLoss(AsMatrix(triplet[0]), AsMatrix(triplet[1]), AsMatrix(triplet[2])));

        var inputs = new[] { Embeddings(3), Embeddings(4), Embeddings(5) };
        using var gpu = new DirectGpuTensorEngine();
        var (loss, gradients) = On(gpu, () =>
        {
            var result = new TripletLoss<double>().CalculateLossAndGradientGpu(
                AsTensor(inputs[0]), AsTensor(inputs[1]), AsTensor(inputs[2]));
            return (result.Loss, new[] { result.AnchorGradient.ToArray(), result.PositiveGradient.ToArray(), result.NegativeGradient.ToArray() });
        });

        AssertIsTheDerivative(CpuLoss, inputs, loss, gradients);
    }

    [Theory]
    [InlineData(1e-6, 1.0)]
    [InlineData(0.0, 0.0)]
    public void Triplet_PreservesNearCoincidentDistances(double positive, double positiveGradient)
    {
        Matrix<double> Row(double x) => new(new double[,] { { x } });
        Tensor<double> Sample(double x) => new(new[] { x }, new[] { 1, 1 });
        var expected = On(new CpuEngine(), () => new TripletLoss<double>().CalculateLoss(Row(0), Row(positive), Row(2e-6)));
        using var gpu = new DirectGpuTensorEngine();
        var actual = On(gpu, () => new TripletLoss<double>().CalculateLossAndGradientGpu(Sample(0), Sample(positive), Sample(2e-6)));
        Assert.Equal(1.0 + positive - 2e-6, expected, 12);
        Assert.Equal(expected, actual.Loss, 12);
        Assert.Equal(positiveGradient, actual.PositiveGradient.ToArray().Single(), 12);
        Assert.Equal(-1.0, actual.NegativeGradient.ToArray().Single(), 12);
        Assert.Equal(1.0 - positiveGradient, actual.AnchorGradient.ToArray().Single(), 12);
    }

    private static void AssertIsTheDerivative(Func<double[][], double> loss, double[][] inputs, double actualLoss, double[][] gradients)
    {
        // Other distance-based losses (contrastive) can include a small offset in the tape norm.
        Assert.Equal(loss(inputs), actualLoss, 10);
        Assert.Contains(gradients, g => g.Any(v => v != 0));
        const double step = 1e-5;
        for (int t = 0; t < inputs.Length; t++)
        {
            for (int i = 0; i < inputs[t].Length; i++)
            {
                double original = inputs[t][i];
                inputs[t][i] = original + step;
                double above = loss(inputs);
                inputs[t][i] = original - step;
                double below = loss(inputs);
                inputs[t][i] = original;
                Assert.Equal((above - below) / (2 * step), gradients[t][i], 8);
            }
        }
    }
}
