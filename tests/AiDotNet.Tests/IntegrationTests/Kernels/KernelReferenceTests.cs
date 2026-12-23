using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.Interfaces;
using AiDotNet.Kernels;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Kernels;

/// <summary>
/// The kernels against GPyTorch, scikit-learn and SciPy (scripts/reference-fixtures/kernels.py).
/// </summary>
public class KernelReferenceTests
{
    private static readonly Lazy<JsonElement> Reference = new(() => JsonDocument.Parse(File.ReadAllText(Path.Combine(
        AppContext.BaseDirectory, "IntegrationTests", "Kernels", "ReferenceData", "kernels.json"))).RootElement);

    private static double[] Row(JsonElement values) => values.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static double[][] Rows(JsonElement values) => values.EnumerateArray().Select(Row).ToArray();

    private static Vector<T> Point<T>(IEnumerable<double> values)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        return new Vector<T>(values.Select(ops.FromDouble).ToArray());
    }

    private static Matrix<T> Square<T>(double a, double b, double c)
        => Matrix<T>.FromRowVectors(new[] { Point<T>(new[] { a, b }), Point<T>(new[] { b, c }) });

    private static IKernelFunction<T> Kernel<T>(string name)
    {
        T N(double value) => MathHelper.GetNumericOperations<T>().FromDouble(value);
        var gaussian = new GaussianKernel<T>(0.8);
        return name switch
        {
            "Gaussian" => gaussian,
            "ARD" => new ARDKernel<T>(Point<T>(new[] { 0.5, 1.0, 2.0 }), 1.7),
            "Matern 0.5" => new MaternKernel<T>(0.5, 0.8),
            "Matern 1.5" => new MaternKernel<T>(1.5, 0.8),
            "Matern 2.5" => new MaternKernel<T>(2.5, 0.8),
            "Matern 1.2" => new MaternKernel<T>(1.2, 0.8),
            "RationalQuadratic" => new RationalQuadraticKernel<T>(0.8, 1.5),
            "ExpSineSquared" => new ExpSineSquaredKernel<T>(1.9, 0.8),
            "Cosine" => new CosineKernel<T>(),
            "Linear" => new LinearKernel<T>(),
            "DotProduct" => new DotProductKernel<T>(2.25),
            "Constant" => new ConstantKernel<T>(2.5),
            "SpectralMixture" => new SpectralMixtureKernel<T>(new[] { 0.6, 1.1 }, new[] { 0.2, 0.7 }, new[] { 0.1, 0.3 }),
            "ArcCosine 0" => new ArcKernel<T>(0),
            "ArcCosine 1" => new ArcKernel<T>(1),
            "ArcCosine 2" => new ArcKernel<T>(2),
            "NeuralNetwork" => new NeuralNetworkKernel<T>(1, 1.4, 0.3),
            "DeepNeuralNetwork" => new DeepNeuralNetworkKernel<T>(1, 1.4, 0.3, 2),
            "Laplacian" => new LaplacianKernel<T>(N(1.3)),
            "Exponential" => new ExponentialKernel<T>(N(1.3)),
            "Polynomial" => new PolynomialKernel<T>(N(3), N(0.7)),
            "Sigmoid" => new SigmoidKernel<T>(N(0.4), N(0.2)),
            "ANOVA" => new ANOVAKernel<T>(N(1.3), 2),
            "Bessel 0" => new BesselKernel<T>(N(0), N(0.07)),
            "Bessel 1.5" => new BesselKernel<T>(N(1.5), N(0.3)),
            "BSpline 3" => new BSplineKernel<T>(3, N(1.3)),
            "Cauchy" => new CauchyKernel<T>(N(1.3)),
            "Circular" => new CircularKernel<T>(N(2.5)),
            "Spherical" => new SphericalKernel<T>(N(2.5)),
            "GeneralizedTStudent" => new GeneralizedTStudentKernel<T>(N(3)),
            "Log" => new LogKernel<T>(N(3)),
            "Power" => new PowerKernel<T>(N(3)),
            "Multiquadric" => new MultiquadricKernel<T>(N(1.3)),
            "InverseMultiquadric" => new InverseMultiquadricKernel<T>(N(1.3)),
            "Wave" => new WaveKernel<T>(N(1.3)),
            "Gibbs" => GibbsKernel<T>.WithLinearLengthScale(0.3, 0.2, 1.7),
            "InducingPoint" => new InducingPointKernel<T>(gaussian, Matrix<T>.FromRowVectors(new[]
            {
                Point<T>(new[] { -1.0, 0.0, 0.5 }), Point<T>(new[] { 0.4, 0.3, -0.2 }), Point<T>(new[] { 1.1, -0.9, 0.0 }), Point<T>(new[] { 0.0, 1.2, 1.0 }),
            })),
            "GridInterpolation" => new GridInterpolationKernel<T>(gaussian,
                Enumerable.Range(0, 3).Select(_ => Point<T>(Enumerable.Range(0, 17).Select(i => -4.0 + 0.5 * i))).ToArray()),
            "LCM" => new LCMKernel<T>(new IKernelFunction<T>[] { gaussian, new MaternKernel<T>(1.5, 1.5) },
                new[] { Square<T>(1.0, 0.5, 2.0), Square<T>(0.7, -0.2, 0.4) }),
            "AdditiveChiSquared" => new AdditiveChiSquaredKernel<T>(),
            "HistogramIntersection" => new HistogramIntersectionKernel<T>(),
            "GeneralizedHistogramIntersection" => new GeneralizedHistogramIntersectionKernel<T>(N(0.6)),
            "Hellinger" => new HellingerKernel<T>(),
            "Spline" => new SplineKernel<T>(),
            "Tanimoto" => new TanimotoKernel<T>(),
            _ => throw new ArgumentException($"The test has no kernel {name}.", nameof(name)),
        };
    }

    private static void AssertValues<T>(string name, double[][] expected, Vector<T>[] rows, Vector<T>[] columns, double tolerance)
    {
        IKernelFunction<T> kernel = Kernel<T>(name);
        double size = expected.Max(row => row.Max(Math.Abs));
        for (int i = 0; i < rows.Length; i++)
        {
            for (int j = 0; j < columns.Length; j++)
            {
                double actual = Convert.ToDouble(kernel.Calculate(rows[i], columns[j]));
                Assert.True(Math.Abs(actual - expected[i][j]) <= tolerance * size,
                    $"{name}<{typeof(T).Name}> of row {i} and {j} is {actual} instead of {expected[i][j]}");
            }
        }
    }

    public static IEnumerable<object[]> Names() => new[] { "signed", "positive" }.SelectMany(
        set => Reference.Value.GetProperty(set).EnumerateObject().Select(kernel => new object[] { set, kernel.Name }));

    [Theory]
    [MemberData(nameof(Names))]
    public void A_kernel_has_the_values_of_the_reference(string set, string name)
    {
        double[][] expected = Rows(Reference.Value.GetProperty(set).GetProperty(name));
        double[][] rows = Rows(Reference.Value.GetProperty(set == "signed" ? "x" : "counts"));
        double[][] columns = Rows(Reference.Value.GetProperty(set == "signed" ? "z" : "others"));
        Vector<T>[] Points<T>(double[][] points)
            => points.Select((point, i) => Point<T>(name == "LCM" ? point.Append(i % 2) : point)).ToArray();

        // The solve with the inducing points loses digits, and the angle of equal vectors is only as exact as the square root of one.
        double loss = name switch { "InducingPoint" => 100.0, "ArcCosine 0" => 1000.0, _ => 1.0 };
        AssertValues(name, expected, Points<double>(rows), Points<double>(columns), 1e-10 * loss);
        AssertValues(name, expected, Points<float>(rows), Points<float>(columns), 1e-5 * loss);
    }

    [Fact]
    public void Derivatives_are_those_of_the_reference()
    {
        double[][] rows = Rows(Reference.Value.GetProperty("x")), columns = Rows(Reference.Value.GetProperty("z"));
        foreach (JsonElement test in Reference.Value.GetProperty("gradients").EnumerateArray())
        {
            string kind = test.GetProperty("kind").GetString() ?? string.Empty;
            var type = (GradientKernel<double>.GradientKernelType)Enum.Parse(typeof(GradientKernel<double>.GradientKernelType), kind);
            var kernel = new GradientKernel<double>(2, type, test.GetProperty("lengthScale").GetDouble(), test.GetProperty("outputScale").GetDouble());
            double[][] expected = Rows(test.GetProperty("values"));

            // Row 3 i + 1 + d belongs to feature d of point i, and d = -1 is the value.
            Vector<double> At(double[][] points, int row) => new(new[] { points[row / 3][0], points[row / 3][1], row % 3 - 1.0 });
            for (int i = 0; i < expected.Length; i++)
            {
                for (int j = 0; j < expected[i].Length; j++)
                {
                    double actual = kernel.Calculate(At(rows, i), At(columns, j));
                    Assert.True(Math.Abs(actual - expected[i][j]) < 1e-10, $"{test.GetProperty("kind")} at {i}, {j}: {actual} instead of {expected[i][j]}");
                }
            }
        }
    }

    [Fact]
    public void The_subsequence_kernel_counts_every_common_subsequence()
    {
        foreach (JsonElement test in Reference.Value.GetProperty("subsequences").EnumerateArray())
        {
            string first = test.GetProperty("first").GetString() ?? string.Empty, second = test.GetProperty("second").GetString() ?? string.Empty;
            var kernel = new StringKernel<double>(StringKernel<double>.KernelType.Subsequence, test.GetProperty("length").GetInt32(), test.GetProperty("decay").GetDouble());
            Assert.Equal(test.GetProperty("value").GetDouble(), kernel.Calculate(first, second), 12);
            Assert.Equal(test.GetProperty("value").GetDouble(), kernel.Calculate(second, first), 12);
        }

        var longer = new StringKernel<double>(StringKernel<double>.KernelType.Subsequence, 5);
        Assert.Equal(1.0, longer.Calculate("cat", "cat"));
        Assert.Equal(0.0, longer.Calculate("cat", "cab"));
        Assert.Equal(1.0, new StringKernel<double>(StringKernel<double>.KernelType.Subsequence, 100, 0.01).Calculate(new string('a', 200), new string('a', 200)), 12);
    }

    [Theory]
    [InlineData("Circular", 1.0)]
    [InlineData("Spherical", 1.0)]
    [InlineData("Bessel 0", 1.0)]
    [InlineData("Bessel 1.5", 0.26596152026762182)]
    [InlineData("Log", 0.0)]
    [InlineData("GeneralizedTStudent", 1.0)]
    public void A_point_compared_with_itself_has_the_highest_value(string name, double highest)
    {
        IKernelFunction<double> kernel = Kernel<double>(name);
        var x = Point<double>(new[] { 0.4, -1.0 });
        Assert.Equal(highest, kernel.Calculate(x, x), 12);
        Assert.True(kernel.Calculate(x, Point<double>(new[] { 0.5, -1.0 })) < highest);
    }

    [Fact]
    public void Impossible_input_is_refused()
    {
        var counts = Point<double>(new[] { 1.0, 2.0 });
        var negative = Point<double>(new[] { 1.0, -2.0 });
        Assert.Throws<ArgumentException>(() => new AdditiveChiSquaredKernel<double>().Calculate(counts, negative));
        Assert.Throws<ArgumentException>(() => new ChiSquareKernel<float>().Calculate(Point<float>(new[] { -1.0 }), Point<float>(new[] { 1.0 })));
        Assert.Throws<ArgumentException>(() => new BesselKernel<double>(-1.0, 1.0).Calculate(counts, negative));
    }
}
