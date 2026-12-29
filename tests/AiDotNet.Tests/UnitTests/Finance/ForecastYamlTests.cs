using System;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using YamlDotNet.Core;
using Builder = AiDotNet.AiModelBuilder<double, AiDotNet.Tensors.LinearAlgebra.Tensor<double>, AiDotNet.Tensors.LinearAlgebra.Tensor<double>>;
using Result = AiDotNet.Models.Results.AiModelResult<double, AiDotNet.Tensors.LinearAlgebra.Tensor<double>, AiDotNet.Tensors.LinearAlgebra.Tensor<double>>;

namespace AiDotNet.Tests.UnitTests.Finance;

public sealed class ForecastYamlTests
{
    private const string Recipe = """
        model:
          type: LagLlama
          inputHeight: 12
          inputWidth: 1
          outputSize: 1
          options:
            seed: 401
            contextLength: 12
            forecastHorizon: 1
            hiddenDimension: 32
            numLayers: 1
            numHeads: 4
            intermediateSize: 64
            lagIndices: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
            dropoutRate: 0
        optimizer:
          type: Adam
          options:
            initialLearningRate: 0.001
            useAdaptiveBetas: false
            maxIterations: 2
            batchSize: 1
            seed: 401
        """;

    private static Builder FromFile(string recipe)
    {
        string path = Path.GetTempFileName();
        try
        {
            File.WriteAllText(path, recipe);
            return new Builder(path);
        }
        finally
        {
            File.Delete(path);
        }
    }

    private static Tensor<double> Input(int count, int start) =>
        new(new[] { count, 12, 1 }, new Vector<double>(Enumerable.Range(0, count)
            .SelectMany(r => Enumerable.Range(start + r, 12).Select(i => Math.Sin(i * .3))).ToArray()));

    [Fact]
    public async Task DiffusionTsAcceptsOptimizedAttentionOnTheFittedResult()
    {
        var builder = FromFile("""
            model:
              type: DiffusionTS
              inputHeight: 12
              inputWidth: 1
              outputSize: 1
              options:
                sequenceLength: 12
                forecastHorizon: 1
                hiddenDimension: 32
                numHeads: 4
                numEncoderLayers: 1
                numDecoderLayers: 1
                mlpHiddenTimes: 2
                numDiffusionSteps: 20
                numSamples: 10
                numFeatures: 1
                seed: 401
            """);
        builder.ConfigureTrainingCallback(progress => progress.Epoch < 1);
        var labels = new Tensor<double>(new[] { 16, 1 },
            new Vector<double>(Enumerable.Range(12, 16).Select(i => Math.Sin(i * .3)).ToArray()));
        using var result = await builder.BuildAsync(Input(16, 0), labels, CancellationToken.None);
        var values = result.Predict(Input(3, 17)).ToArray();
        Assert.Equal(3, values.Length);
        Assert.All(values, value => Assert.True(!double.IsNaN(value) && !double.IsInfinity(value)));
        using var clone = (Result)result.Clone();
        Assert.Equal(values, clone.Predict(Input(3, 17)).ToArray());
        var shifted = result.Predict(Input(3, 18)).ToArray();
        Assert.NotEqual(values, shifted);
        Assert.Equal(values[1], shifted[0], 10);
        Assert.Equal(values[2], shifted[1], 10);
    }

    [Fact]
    public async Task MatrixSeriesUsesTheSuppliedHistoryAfterTrainingAndCloning()
    {
        var path = Path.GetTempFileName();
        try
        {
            File.WriteAllText(path, """
                model:
                  type: DLinearModel
                  options:
                    lookbackWindow: 12
                    forecastHorizon: 1
                    movingAverageKernel: 5
                    epochs: 2
                    batchSize: 8
                    seed: 401
                """);
            var builder = new AiModelBuilder<double, Matrix<double>, Vector<double>>(path);
            var x = new Matrix<double>(48, 1);
            for (int i = 0; i < x.Rows; i++) x[i, 0] = i;
            var values = Enumerable.Range(0, x.Rows).Select(i => Math.Sin(i * .3) + .1 * i).ToArray();
            using var result = await builder.BuildAsync(x, new Vector<double>(values), CancellationToken.None);
            var history = new Vector<double>(values.Skip(36).ToArray());
            var forecast = result.Forecast(history, 3).ToArray();
            Assert.Equal(3, forecast.Length);
            Assert.All(forecast, y => Assert.True(!double.IsNaN(y) && !double.IsInfinity(y)));
            Assert.NotEqual(forecast, result.Forecast(new Vector<double>(values.Take(12).ToArray()), 3).ToArray());
            using var copy = (AiDotNet.Models.Results.AiModelResult<double, Matrix<double>, Vector<double>>)result.Clone();
            Assert.Equal(forecast, copy.Forecast(history, 3).ToArray());
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Theory]
    [InlineData("NLinearModel", "batchSize: 8")]
    [InlineData("TiDEModel", "hiddenSize: 16")]
    [InlineData("NHiTSModel", "hiddenLayerSize: 16")]
    [InlineData("NBEATSModel", "hiddenLayerSize: 16")]
    [InlineData("DeepARModel", "hiddenSize: 16")]
    [InlineData("TemporalFusionTransformer", "hiddenSize: 16")]
    [InlineData("InformerModel", "embeddingDim: 16")]
    [InlineData("AutoformerModel", "embeddingDim: 16")]
    public async Task MatrixResultRestoresCustomTopologyWithoutOriginalBuilder(string type, string setting)
    {
        var path = Path.GetTempFileName();
        try
        {
            File.WriteAllText(path, $"""
                model:
                  type: {type}
                  options:
                    lookbackWindow: 11
                    forecastHorizon: 1
                    epochs: 1
                    seed: 401
                    {setting}
                """);
            var builder = new AiModelBuilder<double, Matrix<double>, Vector<double>>(path);
            var x = new Matrix<double>(48, 1);
            for (int i = 0; i < x.Rows; i++) x[i, 0] = i;
            var values = Enumerable.Range(0, x.Rows).Select(i => Math.Sin(i * .3) + .1 * i).ToArray();
            using var result = await builder.BuildAsync(x, new Vector<double>(values), CancellationToken.None);
            var history = new Vector<double>(values.Skip(37).ToArray());
            var expected = result.Forecast(history, 1).ToArray();
            Assert.Single(expected);
            Assert.True(!double.IsNaN(expected[0]) && !double.IsInfinity(expected[0]));
            var fresh = new AiModelBuilder<double, Matrix<double>, Vector<double>>();
            using var restored = fresh.DeserializeModel(result.Serialize());
            Assert.Equal(expected, restored.Forecast(history, 1).ToArray());
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void MambaSelectionNormalizationSurvivesCloningAndRejectsNegativeEpsilon()
    {
        const string config = """
            model:
              type: Mamba
              inputHeight: 12
              inputWidth: 1
              outputSize: 1
              options:
                seed: 401
                contextLength: 12
                forecastHorizon: 1
                modelDimension: 32
                stateDimension: 16
                numLayers: 2
                numFeatures: 1
                dropoutRate: 0
                selectionNormEpsilon: 0.000001
            """;
        using var result = FromFile(config).BuildForInference();
        var input = Input(1, 3);
        var prediction = result.Predict(input).ToArray();
        Assert.Single(prediction);
        Assert.True(!double.IsNaN(prediction[0]) && !double.IsInfinity(prediction[0]));
        using var clone = (Result)result.Clone();
        Assert.Equal(prediction, clone.Predict(input).ToArray());
        Assert.ThrowsAny<ArgumentException>(() => FromFile(config.Replace("0.000001", "-1")));
    }

    [Fact]
    public async Task BuilderTrainsFromFileAndClonePreservesForecast()
    {
        var labels = new Tensor<double>(new[] { 8, 1 },
            new Vector<double>(Enumerable.Range(12, 8).Select(i => Math.Sin(i * .3)).ToArray()));
        using var result = await FromFile(Recipe).BuildAsync(Input(8, 0), labels, CancellationToken.None);
        var prediction = result.Predict(Input(1, 9)).ToArray();
        Assert.Single(prediction);
        Assert.True(!double.IsNaN(prediction[0]) && !double.IsInfinity(prediction[0]));
        using var clone = (Result)result.Clone();
        Assert.Equal(prediction, clone.Predict(Input(1, 9)).ToArray());
        Assert.NotEqual(prediction[0], clone.Predict(Input(1, 14)).ToArray()[0]);
    }

    [Fact]
    public void SnapshotRequiresBytesAndAnExplicitArchitecture()
    {
        var builder = new Builder();
        // Exercise the runtime guard even when the caller has no nullable annotations.
        Func<byte[], Result> restore = builder.RestoreModelSnapshot;
        var error = Assert.Throws<System.Reflection.TargetInvocationException>(() => restore.DynamicInvoke(new object?[] { null }));
        Assert.IsType<ArgumentNullException>(error.InnerException);
        Assert.Throws<ArgumentException>(() => builder.RestoreModelSnapshot(Array.Empty<byte>()));
        Assert.Throws<InvalidOperationException>(() => builder.RestoreModelSnapshot(new byte[] { 1 }));
    }

    [Theory]
    [InlineData("LagLlama", "MissingForecast")]
    [InlineData("inputHeight: 12", "inputHeight: 0")]
    [InlineData("type: Adam", "type: MissingOptimizer")]
    public void InvalidSelectionIsRejectedBeforeFitting(string original, string replacement)
    {
        Assert.Throws<ArgumentException>(() => FromFile(Recipe.Replace(original, replacement)));
    }

    [Theory]
    [InlineData("numHeads")]
    [InlineData("initialLearningRate")]
    public void MisspelledOptionsAreRejected(string option)
    {
        Assert.Throws<YamlException>(() => FromFile(Recipe.Replace(option, option + "Typo")));
    }
}
