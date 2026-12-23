using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.NeuralNetworks;

/// <summary>
/// CausalVAE against the authors' model for the pendulum images, from scripts/reference-fixtures/causal_vae_images.py.
/// </summary>
public class CausalVAEReferenceTests
{
    private const int Rows = 3;
    private const int Concepts = 4;
    private const int ConceptSize = 4;

    // The authors' numbers for the pendulum's labels.
    private static readonly double[] Centres = { 0, 100, 6.5, 10 };
    private static readonly double[] Scales = { 44, 40, 3.5, 5 };

    private sealed class Reference
    {
        public double[] Images { get; set; } = Array.Empty<double>();
        public double[] Labels { get; set; } = Array.Empty<double>();

        /// <summary>The graph matrix, the attention matrix, and the weights and biases in the order of the layers.</summary>
        public double[][] Start { get; set; } = Array.Empty<double[]>();
        public double[] Drawn { get; set; } = Array.Empty<double>();
        public Change[] Changed { get; set; } = Array.Empty<Change>();
        public double Loss { get; set; }
        public double[] Noise { get; set; } = Array.Empty<double>();
        public double[][] Gradients { get; set; } = Array.Empty<double[]>();
        public double[] StepLosses { get; set; } = Array.Empty<double>();
        public double[][] End { get; set; } = Array.Empty<double[]>();
    }

    private sealed class Change
    {
        public int Concept { get; set; }

        /// <summary>The value in standardized units.</summary>
        public double Value { get; set; }
        public double[] Images { get; set; } = Array.Empty<double>();
    }

    private static Reference Read()
        => JObject.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "IntegrationTests", "NeuralNetworks",
            "ReferenceData", "causal_vae_images_reference.json"))).ToObject<Reference>()
            ?? throw new InvalidDataException("The fixture is empty.");

    private static CausalVAEOptions SmallOptions() => new()
    {
        EncoderUnits = new[] { 7, 6 },
        DecoderUnits = new[] { 6, 6, 5 },
        MaskUnits = 8,
        LabelCentres = Centres,
        LabelScales = Scales,
        Seed = 3,
    };

    private static CausalVAE<double> Model(CausalVAEOptions options,
        IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>? optimizer = null) => new(
        new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.Regression,
            inputDepth: 4, inputHeight: 6, inputWidth: 6, outputSize: Concepts),
        Concepts, options, optimizer);

    private static CausalVAE<double> Model(Reference reference, CausalVAEOptions options)
    {
        var model = Model(options);
        model.SetParameters(new Vector<double>(LayersFirst(reference.Start)));
        return model;
    }

    /// <summary>A network's parameters are those of its layers, then the tensors of its own.</summary>
    private static double[] LayersFirst(double[][] parts)
        => parts.Skip(2).Concat(parts.Take(2)).SelectMany(part => part).ToArray();

    private static Tensor<double> Images(Reference reference) => new(reference.Images, new[] { Rows, 4, 6, 6 });

    private static Tensor<double> Labels(Reference reference) => new(reference.Labels, new[] { Rows, Concepts });

    private static void AssertClose(double[] expected, double[] actual, double tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int k = 0; k < expected.Length; k++) Assert.InRange(actual[k] - expected[k], -tolerance, tolerance);
    }

    [Fact(Timeout = 120000)]
    public async Task Loss_AndItsGradients_AreThoseOfTheAuthors()
    {
        await Task.Yield();
        var reference = Read();
        var model = Model(reference, SmallOptions());
        var labels = Labels(reference);
        var priors = new Tensor<double>(
            reference.Labels.Select((label, k) => (label - Centres[k % Concepts]) / Scales[k % Concepts]).ToArray(),
            new[] { Rows, Concepts });
        using var tape = new GradientTape<double>();
        var loss = model.Loss(new Tensor<double>(reference.Images, new[] { Rows, 4 * 6 * 6 }), labels, priors,
            new Tensor<double>(reference.Noise, new[] { Concepts, Rows, ConceptSize }));
        Assert.Equal(reference.Loss, loss.ToArray()[0], 8);

        var parameters = model.CollectModelTrainableTensors().ToArray();
        var gradients = tape.ComputeGradients(loss, parameters);
        var actual = parameters.SelectMany(p => gradients[p].ToArray()).ToArray();
        AssertClose(LayersFirst(reference.Gradients), actual, 1e-8 * reference.Gradients.Max(part => part.Max(Math.Abs)));
    }

    [Fact(Timeout = 120000)]
    public async Task TwoTrainingSteps_GiveTheParametersOfTheAuthors()
    {
        await Task.Yield();
        var reference = Read();
        var options = SmallOptions();
        options.LatentVariance = 0;
        var model = Model(reference, options);
        foreach (double expected in reference.StepLosses)
        {
            model.Train(Images(reference), Labels(reference));
            Assert.Equal(expected, model.GetLastLoss(), 6);
        }

        AssertClose(LayersFirst(reference.End), model.GetParameters().ToArray(), 1e-7);
    }

    [Fact(Timeout = 120000)]
    public async Task MaxGradNorm_LimitsTheGradients()
    {
        await Task.Yield();
        var reference = Read();
        var optimizer = new GradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new GradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                InitialLearningRate = 1,
                EnableGradientClipping = false,
            });
        var options = SmallOptions();
        options.MaxGradNorm = 0.01;
        var model = Model(options, optimizer);
        var before = model.GetParameters().ToArray();
        model.Train(Images(reference), Labels(reference));
        double moved = Math.Sqrt(model.GetParameters().ToArray().Zip(before, (a, b) => (a - b) * (a - b)).Sum());
        Assert.Equal(0.01, moved, 6);
    }

    [Fact(Timeout = 120000)]
    public async Task Images_AndInterventions_AreThoseOfTheAuthors()
    {
        await Task.Yield();
        var reference = Read();
        var model = Model(reference, SmallOptions());
        var images = Images(reference);
        var drawn = model.Reconstruct(images);
        Assert.Equal(new[] { Rows, 4, 6, 6 }, drawn.Shape.ToArray());
        AssertClose(reference.Drawn, drawn.ToArray(), 1e-10);
        foreach (var change in reference.Changed)
        {
            double value = Centres[change.Concept] + (change.Value * Scales[change.Concept]);
            AssertClose(change.Images, model.Intervene(images, change.Concept, value).ToArray(), 1e-10);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task Prediction_IsTheMeanOfTheFeatures_InTheUnitsOfTheLabels()
    {
        await Task.Yield();
        var reference = Read();
        var model = Model(reference, SmallOptions());
        var images = Images(reference);
        var features = model.EncodeConcepts(images);
        var predicted = model.Predict(images);
        Assert.Equal(new[] { Rows, Concepts, ConceptSize }, features.Shape.ToArray());
        Assert.Equal(new[] { Rows, Concepts }, predicted.Shape.ToArray());
        for (int i = 0; i < Rows; i++)
        {
            for (int k = 0; k < Concepts; k++)
            {
                double mean = Enumerable.Range(0, ConceptSize).Average(f => features[i, k, f]);
                Assert.Equal(Centres[k] + (Scales[k] * mean), predicted[i, k], 9);
            }
        }

        // One image without a batch axis gives one row without a batch axis.
        var one = model.Predict(new Tensor<double>(reference.Images.Take(144).ToArray(), new[] { 4, 6, 6 }));
        Assert.Equal(new[] { Concepts }, one.Shape.ToArray());
        for (int k = 0; k < Concepts; k++) Assert.Equal(predicted[0, k], one[k], 9);
    }

    [Fact(Timeout = 120000)]
    public async Task UnsetLabelUnits_AreTheMeanAndSpreadOfAllLabelsSeen()
    {
        await Task.Yield();
        var reference = Read();
        var options = SmallOptions();
        options.LabelCentres = null;
        options.LabelScales = null;
        var model = Model(options);
        var images = Images(reference);
        model.Train(new Tensor<double>(reference.Images.Take(144).ToArray(), new[] { 1, 4, 6, 6 }),
            new Tensor<double>(reference.Labels.Take(4).ToArray(), new[] { 1, 4 }));
        model.Train(new Tensor<double>(reference.Images.Skip(144).ToArray(), new[] { 2, 4, 6, 6 }),
            new Tensor<double>(reference.Labels.Skip(4).ToArray(), new[] { 2, 4 }));
        var features = model.EncodeConcepts(images);
        var predicted = model.Predict(images);
        for (int k = 0; k < Concepts; k++)
        {
            var labels = Enumerable.Range(0, Rows).Select(i => reference.Labels[(i * Concepts) + k]).ToArray();
            double mean = labels.Average(), scale = Math.Sqrt(labels.Average(label => (label - mean) * (label - mean)));
            double feature = Enumerable.Range(0, ConceptSize).Average(f => features[0, k, f]);
            Assert.Equal(mean + (scale * feature), predicted[0, k], 9);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task SettingsThatMakeNoSense_Throw()
    {
        await Task.Yield();
        foreach (var spoil in new Action<CausalVAEOptions>[]
                 {
                     o => o.ConceptSize = 0,
                     o => o.MaskUnits = 0,
                     o => o.EncoderUnits = new[] { 5, 0 },
                     o => o.DecoderUnits = new[] { -1 },
                     o => o.LatentPriorWeight = -1,
                     o => o.ConceptPriorWeight = double.NaN,
                     o => o.LatentVariance = -0.1,
                     o => o.CyclePenalty = -1,
                     o => o.SquaredCyclePenalty = double.PositiveInfinity,
                     o => o.LabelCentres = new double[3],
                     o => o.LabelScales = new double[] { 1, 1, 0, 1 },
                     o => o.InitialGraph = new double[3, 4],
                     o => o.InitialGraph = new double[4, 4] { { 0, double.NaN, 0, 0 }, { 0, 0, 0, 0 }, { 0, 0, 0, 0 }, { 0, 0, 0, 0 } },
                 })
        {
            var options = SmallOptions();
            spoil(options);
            Assert.Throws<ArgumentException>(() => Model(options));
        }

        var model = Model(SmallOptions());
        var images = Images(Read());
        Assert.Throws<ArgumentOutOfRangeException>(() => model.Intervene(images, 4, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => model.Intervene(images, 0, double.NaN));
        Assert.Throws<ArgumentException>(() => model.Predict(new Tensor<double>(new[] { 2, 4, 6, 5 })));
        Assert.Throws<ArgumentException>(() => model.Train(images, new Tensor<double>(new[] { Rows, 3 })));
    }
}
