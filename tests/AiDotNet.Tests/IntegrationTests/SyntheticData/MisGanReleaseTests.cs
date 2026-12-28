using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.SyntheticData;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.SyntheticData;

/// <summary>MisGAN against the authors' code (github.com/steveli/misgan, src-torch1.6).</summary>
[Collection("FusedOptimizerGlobalState")]
public class MisGanReleaseTests
{
    private static MisGANGenerator<double> Create(int width, MisGANOptions<double> options)
        => new(new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            inputSize: width, outputSize: width) { RandomSeed = 5 }, options);

    private static MisGANOptions<double> Small(int criticSteps = 5) => new()
    {
        Seed = 5, EmbeddingDimension = 6, HiddenDimensions = [8, 16], BatchSize = 8, VGMModes = 2, DiscriminatorSteps = criticSteps,
    };

    private static List<DenseLayer<double>> Network(MisGANGenerator<double> model, string field)
        => (List<DenseLayer<double>>)(typeof(MisGANGenerator<double>).GetField(field, BindingFlags.Instance | BindingFlags.NonPublic)
            ?.GetValue(model) ?? throw new InvalidOperationException(field));

    private static double[] Weights(IEnumerable<AiDotNet.Interfaces.ILayer<double>> layers)
        => layers.SelectMany(layer => layer.GetParameters().ToArray()).ToArray();

    private static (Matrix<double> Data, List<ColumnMetadata> Columns) Table(int rows, double missing)
    {
        var random = new Random(3);
        var data = new Matrix<double>(rows, 2);
        for (int i = 0; i < rows; i++)
        {
            data[i, 0] = Math.Sin(0.4 * i);
            data[i, 1] = random.NextDouble() < missing ? double.NaN : 5 + Math.Cos(0.3 * i);
        }
        return (data, [new("a", ColumnDataType.Continuous, columnIndex: 0), new("b", ColumnDataType.Continuous, columnIndex: 1)]);
    }

    [Fact]
    public void Networks_HaveTheReleasesSizes_BeforeTheFirstInput()
    {
        const int width = 7;
        var model = Create(width, new MisGANOptions<double> { Seed = 5 });
        static int[] Shapes(IEnumerable<AiDotNet.Interfaces.ILayer<double>> layers) => layers.Select(layer => layer.GetParameters().Length).ToArray();
        int[] generator = [129 * 256, 257 * 512, 513 * width];
        int[] critic = [(width + 1) * 512, 513 * 256, 257 * 128, 129];
        Assert.Equal(generator, Shapes(model.Layers));
        Assert.Equal(generator, Shapes(Network(model, "_maskGenLayers")));
        Assert.Equal(critic, Shapes(Network(model, "_dataDiscLayers")));
        Assert.Equal(critic, Shapes(Network(model, "_maskDiscLayers")));
    }

    [Fact(Timeout = 120000)]
    public async Task Generators_StepOnceAfterFiveCriticSteps()
    {
        await Task.Yield();
        // Four full batches of eight, of which the dropped rest is no fifth.
        var (data, columns) = Table(39, 0.3);
        var sized = Create(6, Small());
        sized.Fit(data, columns, epochs: 2);
        int width = Network(sized, "_dataDiscLayers")[0].GetInputShape()[^1];
        var model = Create(width, Small());
        var given = model.GetParameters();
        (double[] DataGen, double[] MaskGen, double[] DataCritic, double[] MaskCritic) State(MisGANGenerator<double> m)
            => (Weights(m.Layers), Weights(Network(m, "_maskGenLayers")), Weights(Network(m, "_dataDiscLayers")), Weights(Network(m, "_maskDiscLayers")));

        // A model that is not fitted yet trains on from weights that fit the table.
        var fresh = Create(width, Small());
        fresh.SetParameters(given);
        var epochs = new List<(double[] DataGen, double[] MaskGen, double[] DataCritic, double[] MaskCritic)>();
        fresh.FitWithProgress(() => fresh.Fit(data, columns, epochs: 2), (_, _) =>
        {
            epochs.Add(State(fresh));
            return true;
        });

        var start = State(model);
        var four = epochs[0];
        Assert.Equal(start.DataGen, four.DataGen);
        Assert.Equal(start.MaskGen, four.MaskGen);
        Assert.NotEqual(start.DataCritic, four.DataCritic);
        Assert.NotEqual(start.MaskCritic, four.MaskCritic);

        var eight = epochs[1];
        Assert.NotEqual(start.DataGen, eight.DataGen);
        Assert.NotEqual(start.MaskGen, eight.MaskGen);
        // The critics keep to the gradient penalty instead of a clip at 0.01.
        Assert.Contains(eight.DataCritic, weight => Math.Abs(weight) > 0.05);
    }

    [Fact(Timeout = 240000)]
    public async Task GradientPenaltyWeight_ChangesTheCritics()
    {
        await Task.Yield();
        var (data, columns) = Table(32, 0.3);
        double[] Critic(double penalty)
        {
            var options = Small();
            options.GradientPenaltyWeight = penalty;
            var model = Create(6, options);
            model.Fit(data, columns, epochs: 2);
            return Weights(Network(model, "_dataDiscLayers"));
        }

        Assert.NotEqual(Critic(10), Critic(0));
    }

    [Fact(Timeout = 120000)]
    public async Task RefusedTable_LeavesTheFittedModelAsItWas()
    {
        await Task.Yield();
        var (data, columns) = Table(40, 0.2);
        var model = Create(6, Small());
        model.Fit(data, columns, epochs: 1);
        Assert.ThrowsAny<Exception>(() => model.Fit(data, [.. columns, new("not in the data", ColumnDataType.Continuous, columnIndex: 2)], epochs: 1));
        var made = model.Generate(5);
        Assert.Equal((5, 2), (made.Rows, made.Columns));
    }

    /// <summary>
    /// The generators step once after five critic batches, so a fit with fewer batches would make rows from random weights.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task FitTooShortForAGeneratorStep_IsRefused_AndChangesNothing()
    {
        await Task.Yield();
        var (data, columns) = Table(40, 0.2);
        var unfitted = Create(6, new MisGANOptions<double> { Seed = 5 });
        var error = Assert.Throws<ArgumentException>(() => unfitted.Fit(data, columns, epochs: 3));
        Assert.Contains("DiscriminatorSteps", error.Message, StringComparison.Ordinal);
        Assert.False(unfitted.IsFitted);
        Assert.Throws<InvalidOperationException>(() => unfitted.Generate(5));

        var fitted = Create(6, Small());
        fitted.Fit(data, columns, epochs: 1);
        var weights = fitted.GetParameters().ToArray();
        var (four, _) = Table(32, 0.2);
        Assert.Throws<ArgumentException>(() => fitted.Fit(four, columns, epochs: 1));
        Assert.True(fitted.IsFitted);
        Assert.Equal(weights, fitted.GetParameters().ToArray());
    }

    /// <summary>A cancelled fit leaves half-trained weights; the next one must not go on from them.</summary>
    [Fact(Timeout = 120000)]
    public async Task FitAfterACancelledOne_StartsOver()
    {
        await Task.Yield();
        var (data, columns) = Table(40, 0.2);
        var model = Create(6, Small());
        using var stop = new System.Threading.CancellationTokenSource();
        using (AiDotNet.Helpers.BuildCancellation.Enter(stop.Token))
            Assert.ThrowsAny<OperationCanceledException>(() => model.FitWithProgress(() => model.Fit(data, columns, epochs: 3), (_, _) =>
            {
                stop.Cancel();
                return true;
            }));
        Assert.False(model.IsFitted);
        // A copy and a loaded model have the half-trained weights too.
        var loaded = Create(6, Small());
        using (AiDotNet.Helpers.ModelPersistenceGuard.InternalOperation())
            loaded.Deserialize(model.Serialize());
        foreach (var next in new[] { (MisGANGenerator<double>)model.Clone(), loaded, model })
        {
            var halfTrained = Network(next, "_dataDiscLayers")[0];
            next.Fit(data, columns, epochs: 1);
            Assert.True(next.IsFitted);
            Assert.NotSame(halfTrained, Network(next, "_dataDiscLayers")[0]);
        }
    }

    [Fact(Timeout = 240000)]
    public async Task FittedModel_FindsTheScaleOfAColumnWithGaps()
    {
        await Task.Yield();
        var (data, columns) = Table(400, 0.4);
        var options = Small();
        options.LearningRate = 1e-3;
        options.HiddenDimensions = [32, 32];
        options.BatchSize = 32;
        var model = Create(6, options);
        model.Fit(data, columns, epochs: 300);

        var made = model.Generate(400);
        double[] a = made.GetColumn(0).ToArray(), b = made.GetColumn(1).ToArray();
        Assert.All(a.Concat(b), value => Assert.False(double.IsNaN(value)));
        Assert.InRange(a.Average(), -0.5, 0.5);
        Assert.InRange(b.Average(), 4.5, 5.5);
    }
}
