using System;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// TEST's text-prototype-aligned contrast (Sun et al. 2023, Eqs. 2 and 3) and the options that configure it.
/// </summary>
[Collection("FusedOptimizerGlobalState")]
public class TextPrototypeAlignmentTests
{
    private static TEST<double> Model(double weight = 0.1, int prototypes = 5, int textWidth = 6)
        => new(new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
                NetworkComplexity.Simple, inputSize: 16, outputSize: 2),
            new TESTOptions<double>
            {
                ContextLength = 16, ForecastHorizon = 2, PatchLength = 4, HiddenDimension = 8, NumLayers = 1, NumHeads = 2,
                DropoutRate = 0, Seed = 3, AlignmentWeight = weight, NumPrototypes = prototypes, TextEmbeddingDimension = textWidth,
            });

    private static Tensor<double> Wave(int rows, int columns, double phase)
        => new(Enumerable.Range(0, rows * columns).Select(i => Math.Sin(0.7 * i + phase) + 0.3 * Math.Cos(1.9 * i * phase)).ToArray(),
            new[] { rows, columns });

    // The model reads [batch, steps, features].
    private static Tensor<double> Windows(int batch, double phase) => new(Wave(batch, 16, phase).ToArray(), new[] { batch, 16, 1 });

    [Fact]
    public void Loss_IsEquationThreeOnTheFeatureMatrixOfThePrototypeAxes()
    {
        const int n = 4, width = 3, p = 2;
        var e = Wave(n, width, 0.4);
        var view = Wave(n, width, 1.1);
        var tp = Wave(p, width, 2.3);

        double Cosine(Func<int, double> a, Func<int, double> b, int length)
        {
            double ab = 0, aa = 0, bb = 0;
            for (int i = 0; i < length; i++) { ab += a(i) * b(i); aa += a(i) * a(i); bb += b(i) * b(i); }
            return ab / Math.Sqrt(aa * bb);
        }
        double Coordinate(Tensor<double> x, int row, int prototype)
            => Enumerable.Range(0, width).Sum(d => x[row * width + d] * tp[prototype * width + d]);
        double expected = 0;
        for (int i = 0; i < p; i++)
        {
            int feature = i;
            double Similarity(int j, bool positive) => Cosine(r => Coordinate(e, r, feature),
                r => positive ? Coordinate(view, r, j) : Coordinate(e, (r + 1) % n, j), n);
            double spread = Enumerable.Range(0, p).Sum(j => Math.Exp(Similarity(j, true)) + Math.Exp(Similarity(j, false)));
            expected -= Similarity(i, true) - Math.Log(spread); // Eq. 2 after its arrow, which replaces the plain difference
            for (int r = 0; r < n; r++)
            {
                int row = r;
                expected -= Cosine(d => e[row * width + d], d => tp[feature * width + d], width) / n;
            }
        }

        double actual = TEST<double>.TextPrototypeLoss(new CpuEngine(), e, view, tp)[0];
        Assert.Equal(expected / p, actual, 9);
    }

    [Fact]
    public void Options_SizeThePrototypeBankAndTheTextSpace()
    {
        using var model = Model(prototypes: 7, textWidth: 10);
        model.Predict(Windows(1, 0.2));
        var bank = Assert.Single(model.Layers.OfType<PrototypeAlignmentLayer<double>>());
        Assert.Equal(new[] { 7, 10 }, bank.GetTrainableParameters()[0].Shape.ToArray());
    }

    // Lazily sized layers draw their weights on the first forward, so every run starts from the first one's weights.
    private static void StartFrom(TEST<double> model, ref Vector<double>? initial)
    {
        model.Predict(Windows(1, 0.2));
        if (initial is null) initial = model.GetParameters();
        else model.SetParameters(initial);
    }

    [Fact]
    public void AlignmentWeight_EntersTheTrainingLossLinearly()
    {
        // One step from the same weights and the same seeded view: the loss is the forecast loss plus weight times Eq. 3.
        Vector<double>? initial = null;
        double Loss(double weight)
        {
            using var model = Model(weight);
            StartFrom(model, ref initial);
            model.Train(Windows(2, 0.2), Wave(2, 2, 0.9));
            return model.GetLastLoss();
        }

        double forecast = Loss(0), one = Loss(1), three = Loss(3);
        Assert.True(Math.Abs(one - forecast) > 1e-6, "the alignment loss does not reach the training loss.");
        Assert.Equal(3 * (one - forecast), three - forecast, 8);
        Assert.Throws<ArgumentOutOfRangeException>(() => Model(-0.1));
    }

    [Fact]
    public void GradientAccumulation_TrainsTheAlignmentToo()
    {
        Vector<double>? initial = null;
        double Loss(double weight)
        {
            using var model = Model(weight);
            StartFrom(model, ref initial);
            model.TrainWithGradientAccumulation(Windows(4, 0.2), Wave(4, 2, 0.9), batchSize: 2);
            return model.GetLastLoss();
        }

        double forecast = Loss(0), one = Loss(1), three = Loss(3);
        Assert.True(Math.Abs(one - forecast) > 1e-6, "accumulation trains the forecast loss alone.");
        Assert.Equal(3 * (one - forecast), three - forecast, 8);
    }

    [Fact]
    public void ArchitectureSeed_FixesTheAugmentedViews()
    {
        Vector<double>? initial = null;
        double Loss()
        {
            var architecture = new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
                NetworkComplexity.Simple, inputSize: 16, outputSize: 2) { RandomSeed = 11 };
            using var model = new TEST<double>(architecture, new TESTOptions<double>
            {
                ContextLength = 16, ForecastHorizon = 2, PatchLength = 4, HiddenDimension = 8, NumLayers = 1, NumHeads = 2,
                DropoutRate = 0, AlignmentWeight = 1, NumPrototypes = 5, TextEmbeddingDimension = 6,
            });
            StartFrom(model, ref initial);
            model.Train(Windows(2, 0.2), Wave(2, 2, 0.9));
            return model.GetLastLoss();
        }

        Assert.Equal(Loss(), Loss(), 12);
    }

    [Fact]
    public void Options_OfferOnlyWhatTheModelReads_AndCheckIt()
    {
        var names = typeof(TESTOptions<double>).GetProperties().Select(p => p.Name).OrderBy(n => n, StringComparer.Ordinal);
        Assert.Equal(new[]
        {
            "AlignmentWeight", "ContextLength", "DropoutRate", "ForecastHorizon", "HiddenDimension", "NumHeads", "NumLayers",
            "NumPrototypes", "PatchLength", "Seed", "TextEmbeddingDimension",
        }, names);

        var options = new TESTOptions<double>();
        Assert.Equal(0.1, options.DropoutRate);
        options.Validate();
        var copy = new TESTOptions<double>(new TESTOptions<double> { DropoutRate = 0.25, Seed = 9, NumLayers = 2 });
        Assert.Equal((0.25, (int?)9, 2), (copy.DropoutRate, copy.Seed, copy.NumLayers));

        foreach (double rate in new[] { -0.1, 1.0, double.NaN })
            Assert.Throws<ArgumentOutOfRangeException>(() => new TESTOptions<double> { DropoutRate = rate }.Validate());
        Assert.Throws<ArgumentOutOfRangeException>(() => new TESTOptions<double> { PatchLength = 0 }.Validate());
    }

    [Fact]
    public void CompiledTraining_AlignsEachStepsOwnWindow()
    {
        Vector<double>? initial = null;
        (double[] Losses, double[] Parameters, int Fused, string Miss) Train(bool compile)
        {
            var original = TensorCodecOptions.Current;
            try
            {
                TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compile });
                CompiledTapeTrainingStep<double>.Invalidate();
                using var model = Model(0.5);
                StartFrom(model, ref initial);
                var losses = new double[3];
                for (int step = 0; step < losses.Length; step++)
                {
                    model.Train(Windows(2, 0.2 + 1.3 * step), Wave(2, 2, 0.9 + step));
                    losses[step] = model.GetLastLoss();
                }
                return (losses, model.GetParameters().ToArray(), model.CustomFusedStepCount, model.LastObjectiveMissReason ?? "none recorded");
            }
            finally
            {
                TensorCodecOptions.SetCurrent(original);
                CompiledTapeTrainingStep<double>.Invalidate();
            }
        }

        var eager = Train(compile: false);
        var compiled = Train(compile: true);
        Assert.Equal(0, eager.Fused);
        Assert.True(compiled.Fused == 3, $"{compiled.Fused} of 3 steps ran on a compiled plan; last miss: {compiled.Miss}");
        for (int step = 0; step < 3; step++) Assert.Equal(eager.Losses[step], compiled.Losses[step], 7);
        for (int i = 0; i < eager.Parameters.Length; i++) Assert.Equal(eager.Parameters[i], compiled.Parameters[i], 7);
    }
}
