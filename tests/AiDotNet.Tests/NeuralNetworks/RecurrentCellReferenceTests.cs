using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using AiDotNet.Enums;
using AiDotNet.Finance.Base;
using AiDotNet.Finance.Forecasting.Neural;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.NeuralNetworks;

/// <summary>
/// Models with a recurrent cell inside against PyTorch with the same weights: <see cref="LSTNet{T}"/>,
/// <see cref="DeepFactor{T}"/>, <see cref="DeepState{T}"/> and <see cref="MessagePassingLayer{T}"/>
/// (tools/reference-data/recurrent_cells_reference.py).
/// </summary>
public class RecurrentCellReferenceTests
{
    private static readonly Lazy<JObject> Fixture = new(() =>
    {
        string relative = Path.Combine("NeuralNetworks", "ReferenceData", "recurrent_cells_reference.json");
        string path = Path.Combine(AppContext.BaseDirectory, relative);
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (!File.Exists(path))
        {
            dir = dir?.Parent ?? throw new FileNotFoundException(relative);
            path = Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative);
        }

        return JObject.Parse(File.ReadAllText(path));
    });

    private static JToken Get(JToken parent, string name) => parent[name] ?? throw new InvalidDataException($"The fixture has no '{name}'.");

    private static double[] Values(JToken token) => token.Select(value => (double)value).ToArray();

    private static Tensor<double> Read(JToken parent, string name, params int[] shape) => new(Values(Get(parent, name)), shape);

    private static void Same(double[] expected, IReadOnlyList<double> actual, string what)
    {
        Assert.Equal(expected.Length, actual.Count);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) < 1e-10, $"{what}[{i}]: expected {expected[i]:R}, got {actual[i]:R}");
    }

    private static NeuralNetworkArchitecture<double> Series(int steps, int features, List<ILayer<double>>? layers = null) =>
        new(InputType.TwoDimensional, NeuralNetworkTaskType.Regression, inputHeight: steps, inputWidth: features, layers: layers);

    private static List<ILayer<double>> Weighted(NeuralNetworkBase<double> model)
        => model.LayersReadOnly.Where(layer => layer.ParameterCount > 0).ToList();

    private static void Load(NeuralNetworkBase<double> model, Tensor<double> input, JToken reference)
    {
        _ = model.Predict(input);
        var weights = Get(reference, "weights");
        var layers = Weighted(model);
        Assert.Equal(weights.Count(), layers.Count);
        for (int i = 0; i < layers.Count; i++)
        {
            var values = Values(weights.ElementAt(i));
            Assert.Equal(values.Length, layers[i].ParameterCount);
            layers[i].SetParameters(new Vector<double>(values));
        }
    }

    // ---------- LSTNet ----------

    private static LSTNetOptions<double> LstNetOptions() => new()
    {
        LookbackWindow = 13, ForecastHorizon = 1, ConvolutionKernelSize = 3, ConvolutionFilters = 5, HiddenRecurrentSize = 4,
        HiddenSkipSize = 2, SkipPeriod = 4, AutoregressiveWindow = 6, DropoutRate = 0, Seed = 3,
    };

    private static List<ILayer<double>> LstNetLayers(double dropout = 0) => LayerHelper<double>.CreateDefaultLSTNetLayers(
        lookbackWindow: 13, forecastHorizon: 1, numFeatures: 3, convolutionFilters: 5, convolutionKernelSize: 3,
        hiddenRecurrentSize: 4, hiddenSkipSize: 2, skipPeriod: 4, dropout: dropout).ToList();

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void LSTNet_PredictsAndTrainsAsTheOfficialCode(bool customLayers)
    {
        var reference = Get(Fixture.Value, "lstnet");
        var input = Read(reference, "input", 2, 13, 3);
        var target = Read(reference, "target", 2, 1, 3);
        var model = new LSTNet<double>(Series(13, 3, customLayers ? LstNetLayers() : null), LstNetOptions(),
            new GradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(null,
                new GradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>
                {
                    InitialLearningRate = (double)Get(Fixture.Value, "learning_rate"), EnableGradientClipping = false,
                }));
        Load(model, input, reference);
        Same(Values(Get(reference, "prediction")), model.Predict(input).ToArray(), "prediction");

        model.Train(input, target);
        Same(new[] { (double)Get(reference, "loss") }, new[] { model.GetLastLoss() }, "loss");
        var layers = Weighted(model);
        for (int i = 0; i < layers.Count; i++)
            Same(Values(Get(reference, "updated").ElementAt(i)), layers[i].GetParameters().ToArray(), $"layer {i}");
    }

    [Fact]
    public void LSTNet_RunsItsCustomLayers()
    {
        // Other widths than the options name: the layers that were given decide.
        var layers = new List<ILayer<double>>
        {
            new Conv1DLayer<double>(3, 7, 3, padding: 0, activation: new AiDotNet.ActivationFunctions.TanhActivation<double>()),
            new GRULayer<double>(6, returnSequences: false, recurrentBias: true),
            new GRULayer<double>(3, returnSequences: false, recurrentBias: true),
            new DenseLayer<double>(1, (IActivationFunction<double>?)null),
            new DenseLayer<double>(3, (IActivationFunction<double>?)null),
        };
        var model = new LSTNet<double>(Series(13, 3, layers), LstNetOptions());
        var input = Read(Get(Fixture.Value, "lstnet"), "input", 2, 13, 3);
        var before = model.Predict(input).ToArray();
        Assert.Equal(new[] { 7 * 9 + 7, 3 * 6 * (7 + 6 + 1) + 6, 3 * 3 * (7 + 3 + 1) + 3, 7, 3 * (6 + (4 * 3)) + 3 },
            layers.Select(layer => (int)layer.ParameterCount).ToArray());

        // Each layer reaches the forecast.
        foreach (var layer in layers)
        {
            var kept = layer.GetParameters();
            layer.SetParameters(new Vector<double>(kept.ToArray().Select(value => 0.5 * value + 0.1).ToArray()));
            Assert.NotEqual(before, model.Predict(input).ToArray());
            layer.SetParameters(kept);
        }

        Same(before, model.Predict(input).ToArray(), "restored");
        Same(before, model.Clone().Predict(input).ToArray(), "clone");
        var loaded = new LSTNet<double>(Series(13, 3), LstNetOptions());
        loaded.Deserialize(model.Serialize());
        Same(before, loaded.Predict(input).ToArray(), "loaded");
    }

    [Fact]
    public void LSTNet_RefusesCustomLayersThatDoNotFit()
    {
        // Dropout layers although DropoutRate is 0, and a layer too few.
        foreach (var layers in new[] { LstNetLayers(dropout: 0.2), LstNetLayers().Take(4).ToList() })
        {
            var error = Assert.Throws<ArgumentException>(() => new LSTNet<double>(Series(13, 3, layers), LstNetOptions()));
            Assert.Contains("exactly 5 layers", error.Message);
            Assert.Contains("skip recurrent", error.Message);
        }
    }

    // ---------- DeepFactor and DeepState ----------

    private static DeepFactorOptions<double> FactorOptions(RecurrentCellType cell) => new()
    {
        LookbackWindow = 7, ForecastHorizon = 4, NumFactors = 2, FactorHiddenDimension = 5, LocalHiddenDimension = 3,
        DropoutRate = 0, CellType = cell, Seed = 3,
    };

    private static DeepStateOptions<double> StateOptions(RecurrentCellType cell) => new()
    {
        LookbackWindow = 8, ForecastHorizon = 3, HiddenDimension = 4, SeasonalPeriods = new[] { 4 }, DropoutRate = 0,
        CellType = cell, Seed = 3,
    };

    [Theory]
    [InlineData(RecurrentCellType.Lstm, "deepfactor_lstm")]
    [InlineData(RecurrentCellType.Gru, "deepfactor_gru")]
    public void DeepFactor_ForecastsAsTorch(RecurrentCellType cell, string name)
    {
        var reference = Get(Fixture.Value, name);
        var input = Read(reference, "input", 2, 7, 1);
        var model = new DeepFactor<double>(Series(7, 1), FactorOptions(cell));
        Load(model, input, reference);
        Same(Values(Get(reference, "prediction")), model.Predict(input).ToArray(), name);
    }

    [Theory]
    [InlineData(RecurrentCellType.Lstm, "deepstate_lstm")]
    [InlineData(RecurrentCellType.Gru, "deepstate_gru")]
    public void DeepState_EmitsTheStateSpaceOfTorch(RecurrentCellType cell, string name)
    {
        var reference = Get(Fixture.Value, name);
        var model = new DeepState<double>(Series(8, 1), StateOptions(cell));
        Load(model, Read(reference, "input", 2, 8, 1), reference);
        model.SetTrainingMode(false);
        var method = typeof(DeepState<double>).GetMethod("StepParameters", BindingFlags.NonPublic | BindingFlags.Instance)
            ?? throw new MissingMethodException("StepParameters");
        var parameters = method.Invoke(model, new object[] { Read(reference, "input", 2, 8) })
            ?? throw new InvalidOperationException("StepParameters returned null.");
        var tensors = parameters.GetType().GetProperties().Select(property => property.GetValue(parameters)).OfType<Tensor<double>>().ToList();
        var expected = Get(reference, "outputs");
        Assert.Equal(expected.Count(), tensors.Count);
        for (int i = 0; i < tensors.Count; i++)
            Same(Values(expected.ElementAt(i)), tensors[i].ToArray(), $"{name} output {i}");
    }

    private static FinancialModelBase<double> Forecaster(bool factor, RecurrentCellType? cell = null, List<ILayer<double>>? layers = null)
    {
        if (factor)
        {
            var options = FactorOptions(RecurrentCellType.Lstm);
            if (cell is { } chosen) options.CellType = chosen;
            return new DeepFactor<double>(Series(7, 1, layers), options);
        }

        var state = StateOptions(RecurrentCellType.Lstm);
        if (cell is { } other) state.CellType = other;
        return new DeepState<double>(Series(7, 1, layers), state);
    }

    private static readonly Tensor<double> History = new(Enumerable.Range(0, 7).Select(i => Math.Sin(0.7 * i) + 1.5).ToArray(), new[] { 1, 7, 1 });

    [Fact]
    public void TheForecasters_RunAnLstmUnlessToldOtherwise()
    {
        Assert.Equal(RecurrentCellType.Lstm, new DeepFactorOptions<double>().CellType);
        Assert.Equal(RecurrentCellType.Lstm, new DeepStateOptions<double>().CellType);
        Assert.Equal(RecurrentCellType.Gru, new DeepFactorOptions<double>(FactorOptions(RecurrentCellType.Gru)).CellType);
        Assert.Equal(RecurrentCellType.Gru, new DeepStateOptions<double>(StateOptions(RecurrentCellType.Gru)).CellType);
        Assert.Equal(2, LayerHelper<double>.CreateDefaultDeepFactorLayers().OfType<LSTMLayer<double>>().Count());
        Assert.Equal(2, LayerHelper<double>.CreateDefaultDeepStateLayers().OfType<LSTMLayer<double>>().Count());
        foreach (bool factor in new[] { true, false })
        {
            Assert.Equal(2, Forecaster(factor).LayersReadOnly.OfType<LSTMLayer<double>>().Count());
            Assert.Equal(2, Forecaster(factor, RecurrentCellType.Gru).LayersReadOnly.OfType<GRULayer<double>>().Count());
            Assert.Throws<ArgumentException>(() => Forecaster(factor, (RecurrentCellType)7));
        }
    }

    /// <summary>A model saved before <c>CellType</c> existed holds GRUs, of whichever form its release had, and the loading
    /// model is built with the new default.</summary>
    [Theory]
    [InlineData(true, true)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(false, false)]
    public void AForecasterSavedWithAnotherCell_ForecastsAsItDid(bool factor, bool resetAfter)
    {
        var layers = Forecaster(factor, RecurrentCellType.Gru).LayersReadOnly.Select(layer => layer switch
        {
            GRULayer<double> gru => new GRULayer<double>(factor ? 5 : 4,
                returnSequences: gru.GetMetadata()["ReturnSequences"] == bool.TrueString, resetAfter: resetAfter),
            DenseLayer<double> dense => dense,
            _ => throw new InvalidOperationException(layer.GetType().Name),
        }).ToList();
        var saved = Forecaster(factor, layers: layers);
        var forecast = saved.Predict(History).ToArray();

        var loaded = Forecaster(factor);
        Assert.NotEqual(forecast, loaded.Predict(History).ToArray());
        loaded.Deserialize(saved.Serialize());
        Same(forecast, loaded.Predict(History).ToArray(), "loaded");
        Same(forecast, loaded.Clone().Predict(History).ToArray(), "clone");
        Assert.Equal(2, loaded.LayersReadOnly.OfType<GRULayer<double>>().Count());

        // The part of loading that every file goes through, before saved options are applied: a file without the setting
        // ends here, and the model must name the cell its layers have.
        var withoutSetting = Forecaster(factor);
        var load = typeof(NeuralNetworkBase<double>).GetMethod("DeserializeInternalUnchecked", BindingFlags.NonPublic | BindingFlags.Instance)
            ?? throw new MissingMethodException("DeserializeInternalUnchecked");
        using var file = new MemoryStream(saved.Serialize());
        load.Invoke(withoutSetting, new object[] { file });
        Assert.Equal(nameof(RecurrentCellType.Gru), withoutSetting.GetModelMetadata().AdditionalInfo["CellType"]);
        Same(forecast, withoutSetting.Predict(History).ToArray(), "without the setting");
    }

    // ---------- Message passing ----------

    private static readonly Dictionary<string, int[]> Shapes = new()
    {
        ["message_passing"] = new[] { 2, 4, 4 },
        ["message_passing_padded"] = new[] { 2, 4, 3 },
    };

    private static MessagePassingLayer<double> Messages(string name, bool candidateState = true)
    {
        var reference = Get(Fixture.Value, name);
        int inputs = Shapes[name][2];
        var layer = candidateState
            ? new MessagePassingLayer<double>(inputs, 4, messageFeatures: 5)
            : new MessagePassingLayer<double>(inputs, 4, 5, false, 0, null, candidateState: false);
        var current = layer.GetParameterTensors();
        Assert.Equal(candidateState ? 13 : 10, current.Count);
        layer.SetParameterTensors(current.Select((tensor, i) =>
            new Tensor<double>(Values(Get(reference, "weights").ElementAt(i)), tensor.Shape.ToArray())).ToList());
        layer.SetAdjacencyMatrix(Read(reference, "adjacency", 4, 4));
        return layer;
    }

    [Theory]
    [InlineData("message_passing")]
    [InlineData("message_passing_padded")]
    public void MessagePassing_UpdatesItsNodesWithAGru(string name)
    {
        var reference = Get(Fixture.Value, name);
        var layer = Messages(name);
        var input = Read(reference, "input", Shapes[name]);
        var engine = AiDotNetEngine.Current;
        var parameters = layer.GetParameterTensors();
        using var tape = new GradientTape<double>();
        var output = layer.Forward(input);
        Same(Values(Get(reference, "output")), output.ToArray(), name);
        var loss = engine.ReduceSum(engine.TensorMultiply(output, Read(reference, "projection", 2, 4, 4)), new[] { 0, 1, 2 }, keepDims: false);
        var gradients = tape.ComputeGradients(loss, parameters.ToArray());
        for (int i = 0; i < parameters.Count; i++)
            Same(Values(Get(reference, "gradients").ElementAt(i)), gradients[parameters[i]].ToArray(), $"{name} gradient {i}");
    }

    [Theory]
    [InlineData("message_passing")]
    [InlineData("message_passing_padded")]
    public void AMessagePassingLayer_KeepsItsUpdateWhenSaved(string name)
    {
        var input = Read(Get(Fixture.Value, name), "input", Shapes[name]);
        foreach (bool candidateState in new[] { true, false })
        {
            var layer = Messages(name, candidateState);
            var expected = Values(Get(Get(Fixture.Value, name), candidateState ? "output" : "output_without_candidate"));
            Same(expected, layer.Forward(input).ToArray(), name);
            var clone = (MessagePassingLayer<double>)layer.Clone();
            clone.SetAdjacencyMatrix(Read(Get(Fixture.Value, name), "adjacency", 4, 4));
            Same(expected, clone.Forward(input).ToArray(), "clone");

            var metadata = layer.GetMetadata();
            // A file of an earlier release doesn't name the update.
            if (!candidateState) Assert.True(metadata.Remove(metadata.Keys.Single(key => key.Equals("candidateState", StringComparison.OrdinalIgnoreCase))));
            var loaded = (MessagePassingLayer<double>)DeserializationHelper.CreateLayerFromType<double>(
                "MessagePassingLayer`1", new[] { Shapes[name][2] }, new[] { 4 }, metadata.ToDictionary(pair => pair.Key, pair => (object)pair.Value));
            loaded.SetParameters(layer.GetParameters());
            loaded.SetAdjacencyMatrix(Read(Get(Fixture.Value, name), "adjacency", 4, 4));
            Same(expected, loaded.Forward(input).ToArray(), "loaded");
        }
    }

    [Fact]
    public void AMessagePassingLayerWithEdgeFeatures_NeedsThemInItsShape()
    {
        var layer = new MessagePassingLayer<double>(3, 4, messageFeatures: 5, useEdgeFeatures: true, edgeFeatureDim: 2);
        var input = Read(Get(Fixture.Value, "message_passing_padded"), "input", 2, 4, 3);
        layer.SetAdjacencyMatrix(Read(Get(Fixture.Value, "message_passing_padded"), "adjacency", 4, 4));
        Assert.Contains("SetEdgeFeatures", Assert.Throws<InvalidOperationException>(() => layer.Forward(input)).Message);
        layer.SetEdgeFeatures(new Tensor<double>(new[] { 2, 9, 2 }));
        Assert.Contains("[2, 16, 2]", Assert.Throws<InvalidOperationException>(() => layer.Forward(input)).Message);

        layer.SetEdgeFeatures(new Tensor<double>(new[] { 2, 16, 2 }));
        var without = layer.Forward(input).ToArray();
        layer.SetEdgeFeatures(new Tensor<double>(Enumerable.Range(1, 64).Select(i => 0.1 * i).ToArray(), new[] { 2, 16, 2 }));
        Assert.NotEqual(without, layer.Forward(input).ToArray());
    }

    [Fact]
    public void SetParameterTensors_ReachesTheParameterVector_AndRefusesOtherShapes()
    {
        var layer = Messages("message_passing");
        var weights = layer.GetParameterTensors().SelectMany(tensor => tensor.ToArray()).ToArray();
        Assert.Equal(weights.OrderBy(value => value), layer.GetParameters().ToArray().OrderBy(value => value));
        var wrong = layer.GetParameterTensors();
        wrong[0] = new Tensor<double>(new[] { 1, 1 });
        Assert.Throws<ArgumentException>(() => layer.SetParameterTensors(wrong));
        Assert.Throws<ArgumentException>(() => layer.SetParameterTensors(wrong.Take(10).ToList()));
    }
}
