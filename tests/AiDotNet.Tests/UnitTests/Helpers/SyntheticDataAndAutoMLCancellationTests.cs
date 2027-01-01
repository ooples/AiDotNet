using System.Diagnostics;
using AiDotNet.AutoML;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.SyntheticData;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Helpers;

/// <summary>
/// Verifies cooperative <see cref="BuildCancellation"/> cancellation across SyntheticData generators
/// and AutoML <see cref="NeuralArchitectureSearch{T}"/> loops completes promptly (&lt;2s).
/// </summary>
public class SyntheticDataAndAutoMLCancellationTests
{
    private static (Matrix<double> Data, List<ColumnMetadata> Columns) CreateSyntheticTable(int rows = 32, int cols = 3)
    {
        var random = new Random(42);
        var data = new Matrix<double>(rows, cols);
        for (int r = 0; r < rows; r++)
        {
            data[r, 0] = random.NextDouble() * 10.0;
            data[r, 1] = random.NextDouble() * 5.0 - 2.5;
            data[r, 2] = r % 3;
        }

        var columns = new List<ColumnMetadata>
        {
            new("num0", ColumnDataType.Continuous),
            new("num1", ColumnDataType.Continuous),
            new("cat0", ColumnDataType.Categorical, new[] { "0", "1", "2" })
        };

        return (data, columns);
    }

    private static NeuralNetworkArchitecture<double> CreateArch(int features = 3)
        => new(inputFeatures: features, outputSize: features);

    [Fact]
    public void CTGANGenerator_Fit_CancelsPromptlyUnderBuildCancellation()
    {
        var (data, columns) = CreateSyntheticTable();
        var options = new CTGANOptions<double>
        {
            EmbeddingDimension = 8,
            GeneratorDimensions = new[] { 16 },
            DiscriminatorDimensions = new[] { 16 },
            BatchSize = 8,
            Epochs = 500,
            Seed = 7
        };
        var generator = new CTGANGenerator<double>(CreateArch(), options);

        using var cts = new CancellationTokenSource();
        cts.Cancel();

        var sw = Stopwatch.StartNew();
        using (BuildCancellation.Enter(cts.Token))
        {
            Assert.Throws<OperationCanceledException>(() => generator.Fit(data, columns, epochs: 500));
        }
        sw.Stop();

        Assert.True(sw.Elapsed < TimeSpan.FromSeconds(2), $"Expected cancellation <2s, took {sw.Elapsed}");
    }

    [Fact]
    public async Task CTGANGenerator_FitAsync_CancelsPromptlyMidTraining()
    {
        var (data, columns) = CreateSyntheticTable();
        var options = new CTGANOptions<double>
        {
            EmbeddingDimension = 8,
            GeneratorDimensions = new[] { 16 },
            DiscriminatorDimensions = new[] { 16 },
            BatchSize = 8,
            Epochs = 5000,
            Seed = 7
        };
        var generator = new CTGANGenerator<double>(CreateArch(), options);

        using var cts = new CancellationTokenSource(TimeSpan.FromMilliseconds(50));
        var sw = Stopwatch.StartNew();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() =>
            generator.FitAsync(data, columns, epochs: 5000, ct: cts.Token));
        sw.Stop();

        Assert.True(sw.Elapsed < TimeSpan.FromSeconds(2), $"Expected cancellation <2s, took {sw.Elapsed}");
    }

    [Fact]
    public async Task TVAEGenerator_FitAsync_CancelsPromptlyMidTraining()
    {
        var (data, columns) = CreateSyntheticTable();
        var options = new TVAEOptions<double>
        {
            EncoderDimensions = new[] { 16 },
            DecoderDimensions = new[] { 16 },
            BatchSize = 8,
            Epochs = 5000,
            Seed = 7
        };
        var generator = new TVAEGenerator<double>(CreateArch(), options);

        using var cts = new CancellationTokenSource(TimeSpan.FromMilliseconds(50));
        var sw = Stopwatch.StartNew();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() =>
            generator.FitAsync(data, columns, epochs: 5000, ct: cts.Token));
        sw.Stop();

        Assert.True(sw.Elapsed < TimeSpan.FromSeconds(2), $"Expected cancellation <2s, took {sw.Elapsed}");
    }

    [Fact]
    public async Task CopulaGANGenerator_FitAsync_CancelsPromptlyMidTraining()
    {
        var (data, columns) = CreateSyntheticTable();
        var options = new CopulaGANOptions<double>
        {
            EmbeddingDimension = 8,
            GeneratorDimensions = new[] { 16 },
            DiscriminatorDimensions = new[] { 16 },
            BatchSize = 8,
            Epochs = 5000,
            Seed = 7
        };
        var generator = new CopulaGANGenerator<double>(CreateArch(), options);

        using var cts = new CancellationTokenSource(TimeSpan.FromMilliseconds(50));
        var sw = Stopwatch.StartNew();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() =>
            generator.FitAsync(data, columns, epochs: 5000, ct: cts.Token));
        sw.Stop();

        Assert.True(sw.Elapsed < TimeSpan.FromSeconds(2), $"Expected cancellation <2s, took {sw.Elapsed}");
    }

    [Fact]
    public async Task TabDDPMGenerator_FitAsync_CancelsPromptlyMidTraining()
    {
        var (data, columns) = CreateSyntheticTable();
        var options = new TabDDPMOptions<double>
        {
            NumTimesteps = 10,
            MLPDimensions = new[] { 16 },
            BatchSize = 8,
            Epochs = 5000,
            Seed = 7
        };
        var generator = new TabDDPMGenerator<double>(CreateArch(), options);

        using var cts = new CancellationTokenSource(TimeSpan.FromMilliseconds(50));
        var sw = Stopwatch.StartNew();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() =>
            generator.FitAsync(data, columns, epochs: 5000, ct: cts.Token));
        sw.Stop();

        Assert.True(sw.Elapsed < TimeSpan.FromSeconds(2), $"Expected cancellation <2s, took {sw.Elapsed}");
    }

    [Fact]
    public async Task FinDiffGenerator_FitAsync_CancelsPromptlyMidTraining()
    {
        var (data, columns) = CreateSyntheticTable();
        var options = new FinDiffOptions<double>
        {
            NumTimesteps = 10,
            BatchSize = 8,
            Epochs = 5000,
            Seed = 7
        };
        var generator = new FinDiffGenerator<double>(CreateArch(), options);

        using var cts = new CancellationTokenSource(TimeSpan.FromMilliseconds(50));
        var sw = Stopwatch.StartNew();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() =>
            generator.FitAsync(data, columns, epochs: 5000, ct: cts.Token));
        sw.Stop();

        Assert.True(sw.Elapsed < TimeSpan.FromSeconds(2), $"Expected cancellation <2s, took {sw.Elapsed}");
    }

    [Fact]
    public async Task TabFlowGenerator_FitAsync_CancelsPromptlyMidTraining()
    {
        var (data, columns) = CreateSyntheticTable();
        var options = new TabFlowOptions<double>
        {
            BatchSize = 8,
            Epochs = 5000,
            Seed = 7
        };
        var generator = new TabFlowGenerator<double>(CreateArch(), options);

        using var cts = new CancellationTokenSource(TimeSpan.FromMilliseconds(50));
        var sw = Stopwatch.StartNew();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() =>
            generator.FitAsync(data, columns, epochs: 5000, ct: cts.Token));
        sw.Stop();

        Assert.True(sw.Elapsed < TimeSpan.FromSeconds(2), $"Expected cancellation <2s, took {sw.Elapsed}");
    }

    [Fact]
    public void AIMGenerator_Fit_CancelsPromptlyUnderBuildCancellation()
    {
        var (data, columns) = CreateSyntheticTable();
        var options = new AIMOptions<double>
        {
            NumIterations = 5000,
            AllowNonPrivateTraining = true,
            Seed = 7
        };
        var generator = new AIMGenerator<double>(options);

        using var cts = new CancellationTokenSource();
        cts.Cancel();

        var sw = Stopwatch.StartNew();
        using (BuildCancellation.Enter(cts.Token))
        {
            Assert.Throws<OperationCanceledException>(() => generator.Fit(data, columns));
        }
        sw.Stop();

        Assert.True(sw.Elapsed < TimeSpan.FromSeconds(2), $"Expected cancellation <2s, took {sw.Elapsed}");
    }

    [Fact]
    public void BayesianNetworkSynthGenerator_Fit_CancelsPromptlyUnderBuildCancellation()
    {
        var (data, columns) = CreateSyntheticTable();
        var options = new BayesianNetworkSynthOptions<double>
        {
            MaxIterations = 5000,
            AllowNonPrivateTraining = true,
            Seed = 7
        };
        var generator = new BayesianNetworkSynthGenerator<double>(options);

        using var cts = new CancellationTokenSource();
        cts.Cancel();

        var sw = Stopwatch.StartNew();
        using (BuildCancellation.Enter(cts.Token))
        {
            Assert.Throws<OperationCanceledException>(() => generator.Fit(data, columns));
        }
        sw.Stop();

        Assert.True(sw.Elapsed < TimeSpan.FromSeconds(2), $"Expected cancellation <2s, took {sw.Elapsed}");
    }

    [Theory]
    [InlineData(NeuralArchitectureSearchStrategy.GradientBased)]
    [InlineData(NeuralArchitectureSearchStrategy.RandomSearch)]
    public async Task NeuralArchitectureSearch_SearchAsync_CancelsPromptly(NeuralArchitectureSearchStrategy strategy)
    {
        var trainData = new Tensor<double>(new[] { 4, 4 });
        var trainLabels = new Tensor<double>(new[] { 4, 4 });
        var valData = new Tensor<double>(new[] { 4, 4 });
        var valLabels = new Tensor<double>(new[] { 4, 4 });

        var nas = new NeuralArchitectureSearch<double>(strategy, maxEpochs: 5000);

        using var cts = new CancellationTokenSource();
        cts.Cancel();

        var sw = Stopwatch.StartNew();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() =>
            nas.SearchAsync(trainData, trainLabels, valData, valLabels, cts.Token));
        sw.Stop();

        Assert.Equal(AutoMLStatus.Cancelled, nas.Status);
        Assert.True(sw.Elapsed < TimeSpan.FromSeconds(2), $"Expected cancellation <2s, took {sw.Elapsed}");
    }
}
