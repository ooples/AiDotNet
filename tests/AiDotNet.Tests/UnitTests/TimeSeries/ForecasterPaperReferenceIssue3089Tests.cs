using System;
using System.Linq;
using System.Reflection;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Transformers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using AiDotNet.TimeSeries.TFT;
using Xunit;

namespace AiDotNet.Tests.UnitTests.TimeSeries;

/// <summary>
/// Issue #3089. PatchTST (Nie et al. 2023, Sec. 3.1; PatchTST_backbone in yuqinie98/PatchTST) adds a learnable position
/// encoding W_pos to the linear patch embedding and maps the flattened [N, d_model] encoding to the horizon with one
/// Linear(N * d_model, H). The TFT's variable selection (Lim et al. 2021, Eqs. 6-8) is a softmax over the input
/// variables, so with one variable its weight is exactly 1 and the selection network cannot move the forecast.
/// </summary>
public class ForecasterPaperReferenceIssue3089Tests
{
    private static PatchTST<double> CreatePatchTst()
    {
        var arch = new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            NetworkComplexity.Simple, inputSize: 1, outputSize: 2);
        return new PatchTST<double>(arch, options: new PatchTSTOptions<double>
        {
            SequenceLength = 8, PredictionHorizon = 2, NumFeatures = 1, PatchSize = 4, Stride = 2,
            NumLayers = 1, NumHeads = 2, ModelDimension = 4, FeedForwardDimension = 6, Dropout = 0,
        });
    }

    private static Tensor<double> Series() => new(new[] { 3, 8, 1 },
        new Vector<double>(Enumerable.Range(0, 24).Select(i => Math.Sin(0.3 + (0.75 * i))).ToArray()));

    [Fact]
    public void PatchTST_HeadIsTheFlattenHead()
    {
        var model = CreatePatchTst();
        model.SetTrainingMode(false);
        model.Predict(Series());

        // N = (8 - 4) / 2 + 2 = 4 patches with the padded one: Linear(4 * 4, 2) has 4 * 4 * 2 + 2 = 34 parameters (a
        // per-patch head would have 10).
        Assert.Equal(34, model.Layers[^1].ParameterCount);
    }

    [Fact]
    public void PatchTST_HeadIsSizedForEveryPatchAtConstruction()
    {
        // The construction-time shape walk used to drop the patch axis at the patch embedding, so the head exposed
        // Linear(4, 2) = 10 parameters until the first forecast widened it with randomly drawn rows.
        var model = CreatePatchTst();
        Assert.Equal(34, model.Layers[^1].ParameterCount);
        long total = model.ParameterCount;
        var parameters = model.GetParameters().ToArray();
        model.SetTrainingMode(false);
        model.Predict(Series());
        Assert.Equal(total, model.ParameterCount);
        Assert.Equal(parameters, model.GetParameters().ToArray());
    }

    [Fact]
    public void PatchTST_ChannelMixing_PatchesEveryChannelIntoOneTokenAndForecastsThemTogether()
    {
        // Nie et al. 2023, Section 4.2 (channel-independence versus channel-mixing): with ChannelIndependent = false a
        // patch token is the patchSize x numFeatures block of the window and the flatten head forecasts every channel.
        // The default stack used to refuse this setting, so the option had no valid value but its default.
        var arch = new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            NetworkComplexity.Simple, inputSize: 3, outputSize: 2);
        var model = new PatchTST<double>(arch, options: new PatchTSTOptions<double>
        {
            SequenceLength = 8, PredictionHorizon = 2, NumFeatures = 3, PatchSize = 4, Stride = 2,
            NumLayers = 1, NumHeads = 2, ModelDimension = 4, FeedForwardDimension = 6, Dropout = 0,
            ChannelIndependent = false,
        });
        model.SetTrainingMode(false);

        // W_P maps a 4 x 3 = 12-value token to 4: 12 * 4 + 4 = 52 parameters. The head maps the 4 x 4 flattened
        // encoding to 2 x 3 forecasts: 16 * 6 + 6 = 102.
        Assert.Equal(52, model.Layers[0].ParameterCount);
        Assert.Equal(102, model.Layers[^1].ParameterCount);

        var window = new Tensor<double>(new[] { 1, 8, 3 },
            new Vector<double>(Enumerable.Range(0, 24).Select(i => Math.Sin(0.3 + (0.75 * i))).ToArray()));
        var forecast = model.Predict(window);
        Assert.Equal(new[] { 1, 2, 3 }, forecast.Shape.ToArray());

        // Channel mixing lets one channel's history move another channel's forecast, which channel independence cannot.
        // The change alternates in sign so instance normalization (RevIN), which removes a channel's level, keeps it.
        var changed = new Tensor<double>(new[] { 1, 8, 3 }, new Vector<double>(window.ToArray()));
        for (int t = 0; t < 8; t++) changed[0, t, 2] += t % 2 == 0 ? 1.0 : -1.0;
        var moved = model.Predict(changed);
        Assert.True(Math.Abs(moved[0, 0, 0] - forecast[0, 0, 0]) > 1e-9);
    }

    private static PatchTST<double> CreateChannelMixingPatchTst(bool instanceNormalization) =>
        new(new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            NetworkComplexity.Simple, inputSize: 3, outputSize: 2), options: new PatchTSTOptions<double>
        {
            SequenceLength = 8, PredictionHorizon = 2, NumFeatures = 3, PatchSize = 4, Stride = 2,
            NumLayers = 1, NumHeads = 2, ModelDimension = 4, FeedForwardDimension = 6, Dropout = 0,
            ChannelIndependent = false, InputScaling = instanceNormalization ? ForecastInputScaling.StandardDeviation : ForecastInputScaling.None,
        });

    [Fact]
    public void PatchTST_RejectsAWindowOfAnotherLayoutWithTheSameElementCount()
    {
        // [1, 4, 6] has the 24 values of an [1, 8, 3] window; it used to be read as one and forecast from misread data.
        var model = CreateChannelMixingPatchTst(instanceNormalization: false);
        model.SetTrainingMode(false);
        var wrong = new Tensor<double>(new[] { 1, 4, 6 }, new Vector<double>(Enumerable.Range(0, 24).Select(i => 0.1 * i).ToArray()));
        Assert.ThrowsAny<ArgumentException>(() => model.Predict(wrong));
        Assert.ThrowsAny<ArgumentException>(() => model.Forecast(wrong));
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void PatchTST_ForecastGradientReachesTheInputWindow(bool channelIndependent, bool instanceNormalization)
    {
        // Patching, channel extraction and RevIN copied values off the tape, so no gradient reached the window.
        var model = channelIndependent
            ? new PatchTST<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
                NetworkComplexity.Simple, inputSize: 3, outputSize: 2), options: new PatchTSTOptions<double>
            {
                SequenceLength = 8, PredictionHorizon = 2, NumFeatures = 3, PatchSize = 4, Stride = 2,
                NumLayers = 1, NumHeads = 2, ModelDimension = 4, FeedForwardDimension = 6, Dropout = 0,
                InputScaling = instanceNormalization ? ForecastInputScaling.StandardDeviation : ForecastInputScaling.None,
            })
            : CreateChannelMixingPatchTst(instanceNormalization);
        model.SetTrainingMode(false);
        var window = new Tensor<double>(new[] { 1, 8, 3 },
            new Vector<double>(Enumerable.Range(0, 24).Select(i => Math.Sin(0.3 + (0.75 * i))).ToArray()));

        using var tape = new AiDotNet.Tensors.Engines.Autodiff.GradientTape<double>();
        var forecast = model.PredictWithGradients(window);
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        var loss = engine.ReduceSum(engine.TensorMultiply(forecast, forecast), Enumerable.Range(0, forecast.Rank).ToArray(), keepDims: false);
        var gradients = tape.ComputeGradients(loss, sources: new[] { window });

        Assert.True(gradients.TryGetValue(window, out var gradient) && gradient is not null, "no gradient reached the input window");
        Assert.Contains(gradient!.ToArray(), g => Math.Abs(g) > 1e-12);
    }

    [Fact]
    public void PatchTST_PositionEncodingReachesTheForecast()
    {
        var model = CreatePatchTst();
        model.SetTrainingMode(false);
        var x = Series();
        var before = model.Predict(x).ToArray();

        var field = typeof(PatchTST<double>).GetField("_positionEncoding", BindingFlags.NonPublic | BindingFlags.Instance)
            ?? throw new MissingFieldException("_positionEncoding");
        var position = Assert.IsType<Tensor<double>>(field.GetValue(model));
        Assert.Equal(new[] { 1, 4, 4 }, position.Shape.ToArray());
        field.SetValue(model, new Tensor<double>(
            Enumerable.Range(0, position.Length).Select(i => 0.5 * Math.Cos(i)).ToArray(), position.Shape.ToArray()));
        var after = model.Predict(x).ToArray();

        Assert.True(before.Zip(after, (a, b) => Math.Abs(a - b)).Max() > 1e-6);
    }

    [Fact]
    public void TFT_SelectionWeightOfTheSingleVariableIsOne()
    {
        var model = new TemporalFusionTransformer<double>(new TemporalFusionTransformerOptions<double>
        {
            LookbackWindow = 6, ForecastHorizon = 2, HiddenSize = 4, NumAttentionHeads = 2, NumLayers = 1,
            DropoutRate = 0, UseVariableSelection = true,
        });
        var flags = BindingFlags.NonPublic | BindingFlags.Instance;
        var forward = model.GetType().GetMethod("ForwardBatch", flags) ?? throw new MissingMethodException("ForwardBatch");
        var x = new Tensor<double>(new[] { 2, 6 },
            new Vector<double>(Enumerable.Range(0, 12).Select(i => Math.Sin(0.3 + (0.75 * i))).ToArray()));
        var before = ((Tensor<double>)(forward.Invoke(model, new object[] { x, 2, 6 }) ?? throw new InvalidOperationException())).ToArray();

        object select = model.GetType().GetField("_vsnSelectGrn", flags)?.GetValue(model)
            ?? throw new MissingFieldException("_vsnSelectGrn");
        var countProperty = select.GetType().GetProperty("ParameterCount") ?? throw new MissingMemberException("ParameterCount");
        int n = Convert.ToInt32(countProperty.GetValue(select));
        var setParameters = select.GetType().GetMethod("SetParameters") ?? throw new MissingMethodException("SetParameters");
        setParameters.Invoke(select, new object[] { new Vector<double>(Enumerable.Range(0, n).Select(i => 0.2 * Math.Sin(i)).ToArray()) });
        var after = ((Tensor<double>)(forward.Invoke(model, new object[] { x, 2, 6 }) ?? throw new InvalidOperationException())).ToArray();

        // The forecast moved by 0.37 at HiddenSize 4 when the selection was a softmax over hidden units.
        Assert.True(before.Zip(after, (a, b) => Math.Abs(a - b)).Max() < 1e-12);
    }

    [Fact]
    public void TFT_AttentionIsCausal()
    {
        // Lim et al. 2021, Sec. 4.5: position i attends only to j <= i, so changing the last position leaves every
        // earlier output unchanged.
        var attention = new InterpretableMultiHeadAttention<double>(4, 2, seed: 7);
        var data = Enumerable.Range(0, 2 * 5 * 4).Select(i => Math.Sin(0.3 + (0.75 * i))).ToArray();
        var a = attention.Forward(new Tensor<double>(new[] { 10, 4 }, new Vector<double>(data)), 2, 5).ToArray();
        var changed = (double[])data.Clone();
        for (int f = 0; f < 4; f++) { changed[(4 * 4) + f] += 1.0; changed[(9 * 4) + f] -= 1.0; }
        var b = attention.Forward(new Tensor<double>(new[] { 10, 4 }, new Vector<double>(changed)), 2, 5).ToArray();

        for (int batch = 0; batch < 2; batch++)
        {
            for (int row = 0; row < 4; row++)
                for (int f = 0; f < 4; f++)
                    Assert.Equal(a[(((batch * 5) + row) * 4) + f], b[(((batch * 5) + row) * 4) + f], 12);
            Assert.True(Enumerable.Range(0, 4).Any(f => Math.Abs(a[(((batch * 5) + 4) * 4) + f] - b[(((batch * 5) + 4) * 4) + f]) > 1e-9));
        }
    }
}
