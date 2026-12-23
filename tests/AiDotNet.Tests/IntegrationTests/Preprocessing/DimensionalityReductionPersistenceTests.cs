using System.Threading.Tasks;
using AiDotNet.Preprocessing;
using AiDotNet.Preprocessing.DimensionalityReduction;
using AiDotNet.Preprocessing.FeatureGeneration;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Preprocessing;

/// <summary>
/// Every dimensionality reducer keeps its fitted state in a saved pipeline. Before TransformerBase wrote all fields, a
/// loaded reducer reported itself fitted and threw "has not been fitted" on Transform.
/// </summary>
public class DimensionalityReductionPersistenceTests
{
    private static Type[] ReducerTypes => typeof(PCA<>).Assembly.GetTypes()
        .Where(type => type.Namespace == typeof(PCA<>).Namespace && type.IsPublic && !type.IsAbstract
            && type.BaseType is { IsGenericType: true } parent
            && parent.GetGenericTypeDefinition() == typeof(TransformerBase<,,>))
        .ToArray();

    /// <summary>Read from the assembly, so a new reducer without a case here fails instead of being missed.</summary>
    public static IEnumerable<object[]> Reducers
        => ReducerTypes.Select(type => new object[] { type.Name.Split('`')[0] }).OrderBy(row => (string)row[0]).ToArray();

    private static TransformerBase<double, Matrix<double>, Matrix<double>> Create(string name) => name switch
    {
        nameof(DictionaryLearning<double>) => new DictionaryLearning<double>(nComponents: 2, maxIter: 20, randomState: 1),
        nameof(DiffusionMaps<double>) => new DiffusionMaps<double>(randomState: 1),
        nameof(FactorAnalysis<double>) => new FactorAnalysis<double>(maxIter: 50, randomState: 1),
        nameof(FastICA<double>) => new FastICA<double>(randomState: 1),
        nameof(HessianLLE<double>) => new HessianLLE<double>(randomState: 1),
        nameof(IncrementalPCA<double>) => new IncrementalPCA<double>(batchSize: 20, whiten: true),
        nameof(Isomap<double>) => new Isomap<double>(nNeighbors: 12),
        nameof(KernelPCA<double>) => new KernelPCA<double>(gamma: 0.1, fitInverseTransform: true),
        nameof(LTSA<double>) => new LTSA<double>(nNeighbors: 8, randomState: 1),
        nameof(LaplacianEigenmaps<double>) => new LaplacianEigenmaps<double>(nNeighbors: 8, randomState: 1),
        nameof(LargeVis<double>) => new LargeVis<double>(nNeighbors: 8, nIter: 10, randomState: 1),
        nameof(LatentDirichletAllocation<double>) => new LatentDirichletAllocation<double>(nComponents: 3, randomState: 1),
        nameof(LocallyLinearEmbedding<double>) => new LocallyLinearEmbedding<double>(nNeighbors: 8),
        nameof(MDS<double>) => new MDS<double>(randomState: 1),
        nameof(MiniBatchSparsePCA<double>) => new MiniBatchSparsePCA<double>(alpha: 0.1, nIter: 10, randomState: 1),
        nameof(ModifiedLLE<double>) => new ModifiedLLE<double>(nNeighbors: 8, randomState: 1),
        nameof(NCA<double>) => new NCA<double>(maxIter: 5, randomState: 1),
        nameof(NMF<double>) => new NMF<double>(maxIterations: 50, randomState: 1),
        nameof(PCA<double>) => new PCA<double>(nComponents: 2, whiten: true),
        nameof(PHATE<double>) => new PHATE<double>(randomState: 1),
        nameof(PaCMAP<double>) => new PaCMAP<double>(nNeighbors: 5, nIter: 20, randomState: 1),
        nameof(ProbabilisticPCA<double>) => new ProbabilisticPCA<double>(randomState: 1),
        nameof(RandomProjection<double>) => new RandomProjection<double>(nComponents: 3, randomState: 1),
        nameof(RandomizedPCA<double>) => new RandomizedPCA<double>(randomState: 1),
        nameof(SparsePCA<double>) => new SparsePCA<double>(alpha: 0.1, maxIter: 10, randomState: 1),
        nameof(SpectralEmbedding<double>) => new SpectralEmbedding<double>(randomState: 1),
        nameof(TSNE<double>) => new TSNE<double>(perplexity: 5, nIter: 30, randomState: 1),
        nameof(TriMAP<double>) => new TriMAP<double>(nInliers: 5, nOutliers: 3, nIter: 20, randomState: 1),
        nameof(TruncatedSVD<double>) => new TruncatedSVD<double>(randomState: 1),
        nameof(UMAP<double>) => new UMAP<double>(nNeighbors: 8, nEpochs: 20, randomState: 1),
        _ => throw new InvalidOperationException($"Add a case for the reducer {name}."),
    };

    [Theory(Timeout = 300000)]
    [MemberData(nameof(Reducers))]
    public async Task SavedReducer_TransformsTheSame(string name)
    {
        await Task.Yield();
        var data = Data();
        var pipeline = new PreprocessingPipeline<double, Matrix<double>, Matrix<double>>().Add(Create(name));
        pipeline.Fit(data);
        var expected = pipeline.Transform(data);

        var loaded = PreprocessingPipeline<double, Matrix<double>, Matrix<double>>.FromJson(pipeline.ToJson());
        Assert.Equal(expected.ToArray(), loaded.Transform(data).ToArray());
        Assert.Equal(pipeline.GetFeatureNamesOut(), loaded.GetFeatureNamesOut());
        Assert.Equal(pipeline.SupportsInverseTransform, loaded.SupportsInverseTransform);
        if (pipeline.SupportsInverseTransform)
        {
            Assert.Equal(pipeline.InverseTransform(expected).ToArray(), loaded.InverseTransform(expected).ToArray());
        }

        // The settings are restored too: fitting the loaded reducer again gives the same result.
        loaded.Fit(data);
        Assert.Equal(expected.ToArray(), loaded.Transform(data).ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task SavingAFunctionThatCannotBeRestored_SaysSo()
    {
        await Task.Yield();
        var pipeline = new PreprocessingPipeline<double, Matrix<double>, Matrix<double>>()
            .Add(new FunctionTransformer<double>(matrix => matrix));
        pipeline.Fit(Data());
        var error = Assert.Throws<JsonSerializationException>(() => pipeline.ToJson());
        Assert.Contains("cannot be saved", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Positive rows (NMF and topic models need that) near a curved two-dimensional surface.</summary>
    private static Matrix<double> Data()
    {
        var random = RandomHelper.CreateSeededRandom(3);
        var data = new Matrix<double>(40, 5);
        for (int i = 0; i < data.Rows; i++)
        {
            double a = random.NextDouble() * 3, b = random.NextDouble() * 2;
            var row = new[] { a, b, 1 + Math.Sin(a), a * b / 3, 2 + Math.Cos(b) };
            for (int j = 0; j < data.Columns; j++) data[i, j] = row[j] + 0.05 * random.NextDouble();
        }

        return data;
    }
}
