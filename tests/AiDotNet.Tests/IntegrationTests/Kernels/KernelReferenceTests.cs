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

    private static Matrix<T> MatrixOf<T>(params double[][] rows) => Matrix<T>.FromRowVectors(rows.Select(row => Point<T>(row)).ToArray());

    private static IKernelFunction<T> Kernel<T>(string name)
    {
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
            "SpectralMixture features" => new SpectralMixtureKernel<T>(Point<T>(new[] { 0.6, 1.1 }),
                MatrixOf<T>(new[] { 0.2, 0.7, 0.4 }, new[] { 0.5, 0.1, 0.3 }), MatrixOf<T>(new[] { 0.1, 0.3, 0.2 }, new[] { 0.25, 0.15, 0.05 })),
            "SpectralDelta" => new SpectralDeltaKernel<T>(MatrixOf<T>(new[] { 0.2, 0.7, 0.4 }, new[] { 0.5, 0.1, 0.3 }), 0.8),
            "LocallyPeriodic" => new LocallyPeriodicKernel<T>(0.8, 1.9, 1.3, 1.5),
            "Polynomial defaults" => new PolynomialKernel<T>(),
            "Sigmoid defaults" => new SigmoidKernel<T>(),
            "PiecewisePolynomial 0" => new PiecewisePolynomialKernel<T>(0, 4.0),
            "PiecewisePolynomial 1" => new PiecewisePolynomialKernel<T>(1, 4.0),
            "PiecewisePolynomial 2" => new PiecewisePolynomialKernel<T>(2, 4.0),
            "PiecewisePolynomial 3" => new PiecewisePolynomialKernel<T>(3, 4.0),
            "Wavelet" => new WaveletKernel<T>(a: 1.3),
            "ChiSquare" => new ChiSquareKernel<T>(0.7),
            "ProbabilityProduct" => new ProbabilityProductKernel<T>(0.8),
            "ArcCosine 0" => new ArcKernel<T>(0),
            "ArcCosine 1" => new ArcKernel<T>(1),
            "ArcCosine 2" => new ArcKernel<T>(2),
            "NeuralNetwork" => new NeuralNetworkKernel<T>(1, 1.4, 0.3),
            "DeepNeuralNetwork" => new DeepNeuralNetworkKernel<T>(1, 1.4, 0.3, 2),
            "Laplacian" => new LaplacianKernel<T>(1.3),
            "Exponential" => new ExponentialKernel<T>(1.3),
            "Polynomial" => new PolynomialKernel<T>(3, 0.7, 1.0),
            "Sigmoid" => new SigmoidKernel<T>(0.4, 0.2),
            "ANOVA" => new ANOVAKernel<T>(1.3, 2),
            "Bessel 0" => new BesselKernel<T>(0, 0.07),
            "Bessel 1.5" => new BesselKernel<T>(1.5, 0.3),
            "BSpline 3" => new BSplineKernel<T>(3, 1.3),
            "Cauchy" => new CauchyKernel<T>(1.3),
            "Circular" => new CircularKernel<T>(2.5),
            "Spherical" => new SphericalKernel<T>(2.5),
            "GeneralizedTStudent" => new GeneralizedTStudentKernel<T>(3),
            "Log" => new LogKernel<T>(3),
            "Power" => new PowerKernel<T>(3),
            "Multiquadric" => new MultiquadricKernel<T>(1.3),
            "InverseMultiquadric" => new InverseMultiquadricKernel<T>(1.3),
            "Wave" => new WaveKernel<T>(1.3),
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
            "GeneralizedHistogramIntersection" => new GeneralizedHistogramIntersectionKernel<T>(0.6),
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
        Assert.Throws<ArgumentException>(() => new ProbabilityProductKernel<double>().Calculate(counts, negative));
        Assert.Throws<ArgumentOutOfRangeException>(() => new BesselKernel<double>(-1.0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new PiecewisePolynomialKernel<double>(4));
        Assert.Throws<ArgumentOutOfRangeException>(() => new ANOVAKernel<double>(1.0, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new WhiteNoiseKernel<double>(-1.0));
        var mixture = new SpectralMixtureKernel<double>(Point<double>(new[] { 1.0 }), MatrixOf<double>(new[] { 0.2, 0.7, 0.4 }), MatrixOf<double>(new[] { 0.1, 0.3, 0.2 }));
        Assert.Throws<ArgumentException>(() => mixture.Calculate(counts, counts));
    }

    [Theory]
    [InlineData(0.0)]
    [InlineData(-1.0)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void A_width_must_be_a_finite_number_above_zero(double width)
    {
        foreach (Func<IKernelFunction<double>> create in new Func<IKernelFunction<double>>[]
        {
            () => new ANOVAKernel<double>(width), () => new BesselKernel<double>(0.0, width), () => new BSplineKernel<double>(3, width),
            () => new CauchyKernel<double>(width), () => new ChiSquareKernel<double>(width), () => new CircularKernel<double>(width),
            () => new ExponentialKernel<double>(width), () => new GeneralizedHistogramIntersectionKernel<double>(width),
            () => new GeneralizedTStudentKernel<double>(width), () => new InverseMultiquadricKernel<double>(width),
            () => new LaplacianKernel<double>(width), () => new LocallyPeriodicKernel<double>(width),
            () => new LocallyPeriodicKernel<double>(decayLengthScale: width), () => new LogKernel<double>(width),
            () => new PiecewisePolynomialKernel<double>(2, width), () => new PolynomialKernel<double>(width),
            () => new PolynomialKernel<double>(gamma: width), () => new PowerKernel<double>(width),
            () => new ProbabilityProductKernel<double>(width), () => new SigmoidKernel<double>(width),
            () => new SphericalKernel<double>(width), () => new WaveKernel<double>(width), () => new WaveletKernel<double>(a: width),
        })
        {
            Assert.Throws<ArgumentOutOfRangeException>(create);
        }
    }

    [Theory]
    [MemberData(nameof(Names))]
    public void The_gradients_are_the_slopes_of_the_values(string set, string name)
    {
        if (Kernel<double>(name) is not ITrainableKernel<double> kernel) return;
        Vector<double>[] rows = Rows(Reference.Value.GetProperty(set == "signed" ? "x" : "counts")).Select(row => Point<double>(row)).ToArray();
        Vector<double>[] columns = Rows(Reference.Value.GetProperty(set == "signed" ? "z" : "others")).Select(row => Point<double>(row)).ToArray();
        CheckSlopes(kernel, rows, columns);
    }

    private static void CheckSlopes(ITrainableKernel<double> kernel, Vector<double>[] rows, Vector<double>[] columns)
    {
        double[] values = kernel.Parameters.Select(parameter => parameter.Value).ToArray();
        for (int p = 0; p < values.Length; p++)
        {
            if (kernel.Parameters[p].Name.EndsWith("Nu", StringComparison.Ordinal)) continue;
            double step = 1e-3 * values[p];
            ITrainableKernel<double> At(double places)
                => kernel.WithParameters(values.Select((value, i) => i == p ? value + places * step : value).ToArray());
            ITrainableKernel<double> farBelow = At(-2.0), below = At(-1.0), above = At(1.0), farAbove = At(2.0);
            foreach (Vector<double> x in rows)
            {
                foreach (Vector<double> z in columns)
                {
                    double slope = (farBelow.Calculate(x, z) - 8.0 * below.Calculate(x, z) + 8.0 * above.Calculate(x, z) - farAbove.Calculate(x, z)) / (12.0 * step);
                    double[] gradients = Enumerable.Repeat(1.0, values.Length).ToArray();
                    kernel.AddGradients(x, z, 2.0, gradients);
                    Assert.True(Math.Abs(gradients[p] - 1.0 - 2.0 * slope) <= 1e-6 * Math.Max(1.0, Math.Abs(slope)),
                        $"{kernel.GetType().Name}: {kernel.Parameters[p].Name} has the slope {slope}, not {(gradients[p] - 1.0) / 2.0}");
                }
            }
        }
    }

    [Fact]
    public void Parameters_of_combined_kernels_are_those_of_their_parts()
    {
        var shared = new GaussianKernel<double>(0.8);
        var periodic = new ExpSineSquaredKernel<double>(1.9, 0.7);
        Vector<double>[] rows = Rows(Reference.Value.GetProperty("x")).Select(row => Point<double>(row)).ToArray();
        Vector<double>[] columns = Rows(Reference.Value.GetProperty("z")).Select(row => Point<double>(row)).ToArray();
        var kernels = new (ITrainableKernel<double> Kernel, int Count)[]
        {
            (new ScaleKernel<double>(shared, 1.7), 2),
            (new SumKernel<double>(new ScaleKernel<double>(shared, 1.7), periodic, new LinearKernel<double>(), new WhiteNoiseKernel<double>(0.3)), 5),
            (new ProductKernel<double>(shared, periodic, new CosineKernel<double>(), shared), 4),
            (new AdditiveStructureKernel<double>(3, shared, Point<double>(new[] { 0.5, 1.0, 2.0 })), 1),
            (new AdditiveStructureKernel<double>(new IKernelFunction<double>[] { shared, periodic }, new[] { new[] { 0 }, new[] { 1, 2 } }), 3),
            (new ProductStructureKernel<double>(new IKernelFunction<double>[] { shared, periodic }, new[] { new[] { 0 }, new[] { 1, 2 } }), 3),
        };
        foreach ((ITrainableKernel<double> kernel, int count) in kernels)
        {
            Assert.Equal(count, kernel.Parameters.Count);
            Assert.Equal(count, kernel.Parameters.Select(parameter => parameter.Name).Distinct().Count());
            CheckSlopes(kernel, rows, columns);
            double[] doubled = kernel.Parameters.Select(parameter => 2.0 * parameter.Value).ToArray();
            Assert.Equal(doubled, kernel.WithParameters(doubled).Parameters.Select(parameter => parameter.Value));
            Assert.Throws<ArgumentException>(() => kernel.WithParameters(new double[count + 1]));
            Assert.Throws<ArgumentException>(() => kernel.AddGradients(rows[0], columns[0], 1.0, new double[count + 1]));
        }

        Assert.Equal(0.8, shared.Parameters[0].Value);
    }

    [Fact]
    public void Gradients_are_those_of_scikit_learn()
    {
        Vector<double>[] rows = Rows(Reference.Value.GetProperty("x")).Select(row => Point<double>(row)).ToArray();
        foreach (JsonElement test in Reference.Value.GetProperty("parameterGradients").EnumerateArray())
        {
            string name = test.GetProperty("kernel").GetString() ?? string.Empty;
            var kernel = Assert.IsAssignableFrom<ITrainableKernel<double>>(name switch
            {
                "Mixed" => new SumKernel<double>(
                    new ProductKernel<double>(new ConstantKernel<double>(1.4), new GaussianKernel<double>(0.8)), new WhiteNoiseKernel<double>(0.3)),
                _ => Kernel<double>(name),
            });
            int[] places = test.GetProperty("places").EnumerateArray().Select(place => place.GetInt32()).ToArray();
            double[][][] expected = test.GetProperty("values").EnumerateArray().Select(Rows).ToArray();
            for (int i = 0; i < rows.Length; i++)
            {
                for (int j = 0; j < rows.Length; j++)
                {
                    var gradients = new double[kernel.Parameters.Count];
                    kernel.AddGradients(rows[i], rows[j], 1.0, gradients);
                    for (int p = 0; p < places.Length; p++)
                    {
                        // scikit-learn's derivatives are with respect to the logarithm.
                        double actual = gradients[places[p]] * kernel.Parameters[places[p]].Value;
                        Assert.True(Math.Abs(actual - expected[i][j][p]) < 1e-12, $"{name} at {i}, {j}, {p}: {actual} instead of {expected[i][j][p]}");
                    }
                }
            }
        }
    }

    [Theory]
    [InlineData(1.0, 0.0, 2.0)]
    [InlineData(1.0, -1.0, 2.0)]
    [InlineData(1.0, 2.0, 1.0)]
    [InlineData(3.0, 1.0, 2.0)]
    [InlineData(double.NaN, 1.0, 2.0)]
    [InlineData(1.0, 0.5, double.PositiveInfinity)]
    public void A_parameter_lies_within_its_positive_bounds(double value, double lower, double upper)
        => Assert.Throws<ArgumentOutOfRangeException>(() => new KernelParameter("LengthScale", value, lower, upper));
}
