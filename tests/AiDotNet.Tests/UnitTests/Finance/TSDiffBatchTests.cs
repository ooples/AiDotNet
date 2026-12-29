using System;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Builder = AiDotNet.AiModelBuilder<double, AiDotNet.Tensors.LinearAlgebra.Tensor<double>, AiDotNet.Tensors.LinearAlgebra.Tensor<double>>;
using Result = AiDotNet.Models.Results.AiModelResult<double, AiDotNet.Tensors.LinearAlgebra.Tensor<double>, AiDotNet.Tensors.LinearAlgebra.Tensor<double>>;

namespace AiDotNet.Tests.UnitTests.Finance;

public sealed class TSDiffBatchTests
{
    private static Builder Recipe(int hiddenWidth)
    {
        string path = Path.GetTempFileName();
        try
        {
            File.WriteAllText(path, $"""
                model:
                  type: TSDiff
                  inputHeight: 12
                  inputWidth: 1
                  outputSize: 1
                  options:
                    sequenceLength: 12
                    forecastHorizon: 1
                    hiddenDimension: {hiddenWidth}
                    numResidualBlocks: 2
                    numDiffusionSteps: 20
                    betaEnd: 0.3
                    numSamples: 20
                    trainingBatchSize: 4
                    dropoutRate: 0
                    seed: 401
                """);
            return new Builder(path);
        }
        finally
        {
            File.Delete(path);
        }
    }

    private static double Series(int row, int i) =>
        (row % 2 == 0 ? 1.0 : 10.0) * Math.Sin((row + i) * 0.3) + row;

    private static Tensor<double> Windows(params int[] indices) =>
        new([indices.Length, 12, 1], new Vector<double>(indices.SelectMany(row =>
            Enumerable.Range(0, 12).Select(i => Series(row, i))).ToArray()));

    private static Tensor<double> Targets(params int[] indices) =>
        new([indices.Length, 1], new Vector<double>(indices.Select(row => Series(row, 12)).ToArray()));

    [Theory]
    [InlineData(32)] // The projection was trained on 141 columns and scored on 161.
    [InlineData(8)]  // A capped conditioner hid the mismatch but still mixed series.
    public async Task ValidationScoresEachWindowAgainstItsOwnTarget(int hiddenWidth)
    {
        var builder = Recipe(hiddenWidth);
        int epochs = 0;
        builder.ConfigureTrainingCallback(progress =>
        {
            Assert.True(!double.IsNaN(progress.Loss) && !double.IsInfinity(progress.Loss));
            return ++epochs < 2;
        });
        var training = Enumerable.Range(0, 84).ToArray();
        using var result = await builder.BuildAsync(Windows(training), Targets(training), CancellationToken.None);
        Assert.InRange(epochs, 1, 2);

        var first = result.Predict(Windows(84)).ToArray();
        var second = result.Predict(Windows(85)).ToArray();
        var expected = first.Concat(second).ToArray();
        Assert.All(expected, value => Assert.True(!double.IsNaN(value) && !double.IsInfinity(value)));
        Assert.NotEqual(first[0], second[0]);
        var pair = Windows(84, 85);
        Assert.Equal(expected, result.Predict(pair).ToArray());
        using var clone = Assert.IsType<Result>(result.Clone());
        Assert.Equal(expected, clone.Predict(pair).ToArray());
        using var restored = new Builder().DeserializeModel(result.Serialize());
        Assert.Equal(expected, restored.Predict(pair).ToArray());

        // Inspect the objective used internally to rank the facade's candidate fit.
        // It predicts denoising residuals, a different quantity from public point forecasts.
        var scoring = Assert.IsAssignableFrom<ITrainingObjectiveProvider<double>>(result.Model);
        double a = scoring.EvaluateTrainingObjective(Windows(84), Targets(84));
        double b = scoring.EvaluateTrainingObjective(Windows(85), Targets(85));
        Assert.True(!double.IsNaN(a) && !double.IsInfinity(a) && !double.IsNaN(b) && !double.IsInfinity(b));
        Assert.NotEqual(a, b);
        Assert.Equal((a + b) / 2, scoring.EvaluateTrainingObjective(pair, Targets(84, 85)));
        Assert.Equal((a + b) / 2, scoring.EvaluateTrainingObjective(Windows(85, 84), Targets(85, 84)));
        Assert.Equal((a + b) / 2, scoring.EvaluateTrainingObjective(pair.Reshape([2, 12]), Targets(84, 85).Reshape([2])));
        Assert.NotEqual((a + b) / 2, scoring.EvaluateTrainingObjective(pair, Targets(84, 86)));
        Assert.Throws<ArgumentException>(() => scoring.EvaluateTrainingObjective(pair, Targets(84)));
    }
}
