using System.IO;
using System.Threading.Tasks;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Partitioning;
using AiDotNet.Models.Results;
using AiDotNet.Preprocessing;
using AiDotNet.Preprocessing.DimensionalityReduction;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;
using static AiDotNet.Tests.IntegrationTests.Clustering.ClassicalUnsupervisedReference;

namespace AiDotNet.Tests.IntegrationTests.Preprocessing;

/// <summary>PCA against scikit-learn 1.10.0 for every solver, and saving it with a pipeline.</summary>
public class PCAScikitLearnTests
{
    public static IEnumerable<object[]> Cases => Names("pca");

    /// <summary>
    /// One deliberate difference from scikit-learn 1.10.0: for PCA(whiten=True) its get_covariance scales the components
    /// twice, so with every component kept it does not return np.cov(X), and its precision and scores follow from that.
    /// Whitening changes the output of Transform, not the covariance of the data, so the covariance, precision and scores
    /// of a whitened case are compared with scikit-learn's model without whitening.
    /// </summary>
    [Theory(Timeout = 120000)]
    [MemberData(nameof(Cases))]
    public async Task EverySolver_MatchesScikitLearn_Double(string name)
    {
        await Task.Yield();

        // scikit-learn's covariance solver subtracts n * mean^2, which loses digits when the mean is far from zero: on
        // the data around 10000 its own two solvers agree to 1e-7 only.
        AssertMatches<double>(name, name.StartsWith("offset", StringComparison.Ordinal) ? 1e-6 : 1e-8);
    }

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Cases))]
    public async Task EverySolver_MatchesScikitLearn_Float(string name)
    {
        await Task.Yield();

        // The rows around 10000 are rounded to 1e-3 in float, a thousandth of their spread, before PCA sees them.
        AssertMatches<float>(name, name.StartsWith("offset", StringComparison.Ordinal) ? 1e-2 : 2e-4);
    }

    private static void AssertMatches<T>(string name, double tolerance)
    {
        var reference = Case("pca", name);
        var data = Matrix<T>(reference, "data");
        double? components = Has(reference, "components") ? Number(reference, "components") : null;
        var pca = new PCA<T>(
            nComponents: components >= 1 ? (int)components : null,
            varianceRatio: components < 1 ? components : null,
            whiten: Field(reference, "whiten").Value<bool>(),
            solver: Text(reference, "solver") switch
            {
                "full" => PCASolver.Full,
                "covariance_eigh" => PCASolver.CovarianceEigen,
                _ => PCASolver.Auto,
            });
        var projected = pca.FitTransform(data);

        AssertComponents(Matrix<double>(reference, "axes"), Numbers(reference, "singular"), pca.Components, tolerance);
        AssertClose(Numbers(reference, "mean"), pca.Mean, tolerance, "mean");
        AssertClose(Numbers(reference, "variance"), pca.ExplainedVariance, tolerance, "explained variance");
        AssertClose(Numbers(reference, "ratio"), pca.ExplainedVarianceRatio, tolerance, "explained variance ratio");
        AssertClose(Numbers(reference, "singular"), pca.SingularValues, tolerance, "singular values");
        AssertClose(Matrix<double>(reference, "transformed"), projected, tolerance, "transformed");
        AssertClose(Matrix<double>(reference, "restored"), pca.InverseTransform(projected), tolerance, "restored");
        AssertClose(Matrix<double>(reference, "covariance"), pca.GetCovariance(), tolerance, "covariance");
        var ops = MathHelper.GetNumericOperations<T>();
        AssertClose(new[] { Number(reference, "noise") }, new Vector<double>(new[] { ops.ToDouble(pca.NoiseVariance) }), tolerance, "noise");

        if (Has(reference, "precision"))
        {
            AssertClose(Matrix<double>(reference, "precision"), pca.GetPrecision(), tolerance, "precision");
            AssertClose(Numbers(reference, "scores"), pca.ScoreSamples(data), tolerance, "score of each row");
            AssertClose(new[] { Number(reference, "score") }, new Vector<double>(new[] { ops.ToDouble(pca.Score(data)) }), tolerance, "score");
        }
        else if (typeof(T) == typeof(double))
        {
            Assert.Throws<InvalidOperationException>(() => pca.GetPrecision());
            Assert.Throws<InvalidOperationException>(() => pca.ScoreSamples(data));
            Assert.Throws<InvalidOperationException>(() => pca.Score(data));
        }
    }

    /// <summary>
    /// A component without variance (centered rows have at most one dimension fewer than there are rows) can point in any
    /// direction orthogonal to the others, and which one depends on the linear algebra library and the processor. Those must
    /// complete an orthonormal set; the others must match scikit-learn's.
    /// </summary>
    private static void AssertComponents<T>(Matrix<double> expected, double[] singular, Matrix<T>? actual, double tolerance)
    {
        var components = Require(actual);
        var ops = MathHelper.GetNumericOperations<T>();
        Assert.Equal((expected.Rows, expected.Columns), (components.Rows, components.Columns));
        for (int i = 0; i < expected.Rows; i++)
        {
            if (singular[i] > 1e-12 * singular[0])
            {
                for (int j = 0; j < expected.Columns; j++)
                {
                    double got = ops.ToDouble(components[i, j]);
                    Assert.True(Math.Abs(expected[i, j] - got) <= tolerance,
                        $"components[{i}, {j}]: scikit-learn {expected[i, j]:R}, got {got:R}.");
                }

                continue;
            }

            for (int other = 0; other < expected.Rows; other++)
            {
                double product = Enumerable.Range(0, expected.Columns)
                    .Sum(j => ops.ToDouble(components[i, j]) * ops.ToDouble(components[other, j]));
                Assert.True(Math.Abs(product - (other == i ? 1.0 : 0.0)) <= tolerance,
                    $"components {i} and {other} have the inner product {product:R}.");
            }
        }
    }

    /// <summary>With every component kept the covariance is the sample covariance, whitened or not.</summary>
    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Covariance_OfAllComponents_IsTheSampleCovariance(bool whiten)
    {
        await Task.Yield();
        var data = Matrix<double>(Case("pca", "tall-auto"), "data");
        int n = data.Rows, p = data.Columns;
        var mean = Enumerable.Range(0, p).Select(j => Enumerable.Range(0, n).Average(i => data[i, j])).ToArray();
        var expected = new Matrix<double>(p, p);
        for (int a = 0; a < p; a++)
        {
            for (int b = 0; b < p; b++)
            {
                expected[a, b] = Enumerable.Range(0, n).Sum(i => (data[i, a] - mean[a]) * (data[i, b] - mean[b])) / (n - 1);
            }
        }

        var pca = new PCA<double>(whiten: whiten);
        pca.Fit(data);
        AssertClose(expected, pca.GetCovariance(), 1e-10, "covariance");
    }

    [Theory(Timeout = 120000)]
    [InlineData(700, 90)]
    [InlineData(90, 700)]
    public async Task Randomized_FindsTheLeadingComponents(int rows, int columns)
    {
        await Task.Yield();
        var data = Decaying(rows, columns);
        var exact = new PCA<double>(nComponents: 4, solver: PCASolver.Full);
        exact.Fit(data);
        for (int seed = 0; seed < 5; seed++)
        {
            var randomized = new PCA<double>(nComponents: 4, solver: PCASolver.Randomized, seed: seed);
            var projected = randomized.FitTransform(data);
            AssertClose(Require(exact.Components), randomized.Components, 1e-7, "components");
            AssertClose(Require(exact.ExplainedVariance).ToArray(), randomized.ExplainedVariance, 1e-9, "variance");
            AssertClose(Require(exact.ExplainedVarianceRatio).ToArray(), randomized.ExplainedVarianceRatio, 1e-9, "ratio");
            AssertClose(exact.Transform(data), projected, 1e-7, "transformed");
            Assert.Equal(exact.NoiseVariance, randomized.NoiseVariance, 9);

            var again = new PCA<double>(nComponents: 4, solver: PCASolver.Randomized, seed: seed);
            Assert.Equal(projected.ToArray(), again.FitTransform(data).ToArray());
        }

        // 700 by 90 with 4 components is a shape for which Auto picks the randomized solver.
        var automatic = new PCA<double>(nComponents: 4, seed: 2);
        var stated = new PCA<double>(nComponents: 4, solver: PCASolver.Randomized, seed: 2);
        Assert.Equal(stated.FitTransform(data).ToArray(), automatic.FitTransform(data).ToArray());
    }

    /// <summary>
    /// The fitted state was not written by the pipeline: a loaded pipeline reported itself fitted and threw on Transform.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task SavedInAPipeline_TransformsTheSame(bool whiten)
    {
        await Task.Yield();
        var data = Matrix<double>(Case("pca", "tall-auto"), "data");
        var pca = new PCA<double>(nComponents: 3, whiten: whiten, solver: PCASolver.Randomized, seed: 5);
        var pipeline = new PreprocessingPipeline<double, Matrix<double>, Matrix<double>>().Add(pca);
        var expected = pipeline.FitTransform(data);

        var loaded = PreprocessingPipeline<double, Matrix<double>, Matrix<double>>.FromJson(pipeline.ToJson());
        Assert.Equal(expected.ToArray(), loaded.Transform(data).ToArray());
        Assert.Equal(pipeline.InverseTransform(expected).ToArray(), loaded.InverseTransform(expected).ToArray());

        var restored = Assert.IsType<PCA<double>>(loaded.Steps[0].Transformer);
        Assert.Equal((3, whiten, PCASolver.Randomized, 5), (restored.NComponents, restored.Whiten, restored.Solver, restored.Seed));
        Assert.Equal(3, restored.NComponentsOut);
        Assert.Equal(pca.NoiseVariance, restored.NoiseVariance);
        Assert.Equal(pca.ScoreSamples(data).ToArray(), restored.ScoreSamples(data).ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task BuiltSavedAndLoaded_PredictsTheSame()
    {
        await Task.Yield();
        var data = Matrix<double>(Case("pca", "tall-auto"), "data");
        var built = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigurePreprocessing(new PCA<double>(nComponents: 2))
            .ConfigureModel(new KMeans<double>(new KMeansOptions<double> { NumClusters = 3, Seed = 1 }))
            .Build(data);
        var expected = built.Predict(data).ToArray();

        string path = Path.GetTempFileName();
        try
        {
            built.SaveModel(path);
            var loaded = AiModelResult<double, Matrix<double>, Vector<double>>.LoadModel(path, _ => new KMeans<double>());
            Assert.Equal(expected, loaded.Predict(data).ToArray());
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task InvalidArgumentsAndData_AreRejected()
    {
        await Task.Yield();
        Assert.Throws<ArgumentException>(() => new PCA<double>(nComponents: 0));
        Assert.Throws<ArgumentException>(() => new PCA<double>(varianceRatio: 0));
        Assert.Throws<ArgumentException>(() => new PCA<double>(varianceRatio: double.NaN));
        Assert.Throws<ArgumentException>(() => new PCA<double>(nComponents: 1, varianceRatio: 0.5));
        Assert.Throws<ArgumentException>(() => new PCA<double>(varianceRatio: 0.5, solver: PCASolver.Randomized));

        var data = new Matrix<double>(new double[,] { { 1, 2, 0 }, { 3, 5, 1 }, { 4, 4, 2 }, { 9, 1, 5 } });
        var broken = new Matrix<double>(new double[,] { { 1, 2, 0 }, { 3, double.NaN, 1 } });
        Assert.Throws<ArgumentException>(() => new PCA<double>(nComponents: 4).Fit(data));
        Assert.Throws<ArgumentException>(() => new PCA<double>().Fit(new Matrix<double>(1, 3)));
        Assert.Throws<ArgumentException>(() => new PCA<double>().Fit(broken));

        var pca = new PCA<double>(nComponents: 2);
        Assert.Throws<InvalidOperationException>(() => pca.GetCovariance());
        Assert.Throws<InvalidOperationException>(() => pca.Score(data));
        pca.Fit(data);
        Assert.Throws<ArgumentException>(() => pca.Transform(broken));
        Assert.Throws<ArgumentException>(() => pca.Transform(new Matrix<double>(2, 2)));
        Assert.Throws<ArgumentException>(() => pca.InverseTransform(new Matrix<double>(2, 3)));
    }

    [Theory]
    [InlineData(PCASolver.CovarianceEigen)]
    [InlineData(PCASolver.Full)]
    [InlineData(PCASolver.Randomized)]
    public void AnElementTypeWithoutFractions_IsRefused(PCASolver solver)
        => Assert.Throws<NotSupportedException>(() => new PCA<int>(nComponents: 1, solver: solver)
            .Fit(new Matrix<int>(new[,] { { -1, -1 }, { 0, 0 }, { 1, 1 } })));

    private static V Require<V>(V? value) where V : class
        => value ?? throw new InvalidOperationException("The model has not been fitted.");

    /// <summary>Data whose component variances fall by a factor of four each, so the leading ones are well separated.</summary>
    private static Matrix<double> Decaying(int rows, int columns)
    {
        const int rank = 12;
        var random = RandomHelper.CreateSeededRandom(7);
        var left = new double[rows, rank];
        var right = new double[rank, columns];
        for (int r = 0; r < rank; r++)
        {
            for (int i = 0; i < rows; i++) left[i, r] = (random.NextDouble() - 0.5) * Math.Pow(0.5, r);
            for (int j = 0; j < columns; j++) right[r, j] = random.NextDouble() - 0.5;
        }

        var data = new Matrix<double>(rows, columns);
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < columns; j++)
            {
                double value = 3.0;
                for (int r = 0; r < rank; r++) value += 20.0 * left[i, r] * right[r, j];
                data[i, j] = value;
            }
        }

        return data;
    }
}
