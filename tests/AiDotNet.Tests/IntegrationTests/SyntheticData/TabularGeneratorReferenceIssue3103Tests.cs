using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.SyntheticData;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.SyntheticData;

/// <summary>
/// Issue #3103, against ctgan 0.13.0: the generator's dense Residual stack, the log-frequency conditions used for
/// sampling, and the TVAE loss (per-column sigma, loss factor, batch mean). Loss references are ctgan
/// <c>tvae._loss_function</c> in float64 torch on the same tensors.
/// </summary>
public class TabularGeneratorReferenceIssue3103Tests
{
    private const double G = 0.7548776662466927;
    private const BindingFlags Private = BindingFlags.NonPublic | BindingFlags.Instance;

    private static double[] Sines(int n, double amp, double phase)
        => Enumerable.Range(0, n).Select(i => amp * Math.Sin(phase + G * i)).ToArray();

    private static object Field(object owner, string name)
    {
        for (var type = owner.GetType(); type is not null; type = type.BaseType)
        {
            var field = type.GetField(name, Private);
            if (field is not null) return field.GetValue(owner) ?? throw new InvalidOperationException($"{name} is null");
        }

        throw new InvalidOperationException($"{name} not found");
    }

    private static (Matrix<double> Data, List<ColumnMetadata> Columns) TwoCategoricalColumns()
    {
        var m = new Matrix<double>(20, 2);
        for (int i = 0; i < 20; i++) { m[i, 0] = i % 3; m[i, 1] = (i / 3) % 2; }
        var cols = new List<ColumnMetadata>
        {
            new("a", ColumnDataType.Categorical, new[] { "p", "q", "r" }, 0),
            new("b", ColumnDataType.Categorical, new[] { "x", "y" }, 1),
        };
        return (m, cols);
    }

    private static NeuralNetworkArchitecture<double> Architecture() =>
        new(InputType.OneDimensional, NeuralNetworkTaskType.Generative, NetworkComplexity.Simple, inputSize: 2, outputSize: 2);

    private static int[] DenseInputWidths(IEnumerable<ILayer<double>> layers)
        => layers.Select(layer => ((Tensor<double>)Field(layer, "_weights")).Shape[0]).ToArray();

    public static IEnumerable<object[]> Generators()
    {
        yield return new object[] { "CTGAN" };
        yield return new object[] { "CopulaGAN" };
        yield return new object[] { "DPCTGAN" };
        yield return new object[] { "CTABGANPlus" };
    }

    [Theory]
    [MemberData(nameof(Generators))]
    public void Generator_IsCtganDenseResidualStack(string kind)
    {
        // ctgan Generator(d, (6, 5), out): Residual(d, 6), Residual(d + 6, 5), Linear(d + 11, out): every stage reads
        // the input and all earlier stage outputs.
        var (m, cols) = TwoCategoricalColumns();
        var arch = Architecture();
        var hidden = new[] { 6, 5 };
        var disc = new[] { 7 };
        NeuralNetworkBase<double> g = kind switch
        {
            "CTGAN" => Fit(new CTGANGenerator<double>(arch, new CTGANOptions<double>
                { Seed = 1, EmbeddingDimension = 3, GeneratorDimensions = hidden, DiscriminatorDimensions = disc, PacSize = 2, BatchSize = 10 }), m, cols),
            "CopulaGAN" => Fit(new CopulaGANGenerator<double>(arch, new CopulaGANOptions<double>
                { Seed = 1, EmbeddingDimension = 3, GeneratorDimensions = hidden, DiscriminatorDimensions = disc, PacSize = 2, BatchSize = 10 }), m, cols),
            "DPCTGAN" => Fit(new DPCTGANGenerator<double>(arch, new DPCTGANOptions<double>
                { AllowNonPrivateTraining = true, Seed = 1, EmbeddingDimension = 3, GeneratorDimensions = hidden, DiscriminatorDimensions = disc, PacSize = 2, BatchSize = 10 }), m, cols),
            _ => Fit(new CTABGANPlusGenerator<double>(arch, new CTABGANPlusOptions<double>
                { Seed = 1, EmbeddingDimension = 3, GeneratorDimensions = hidden, DiscriminatorDimensions = disc, PacSize = 2, BatchSize = 10 }), m, cols),
        };

        var widths = DenseInputWidths(g.Layers);
        Assert.Equal(3, widths.Length);
        Assert.Equal(new[] { widths[0], widths[0] + 6, widths[0] + 11 }, widths);
        if (kind == "CTGAN") Assert.Equal(new[] { 8, 14, 19 }, widths);
    }

    private static NeuralNetworkBase<double> Fit<TGen>(TGen generator, Matrix<double> m, List<ColumnMetadata> cols)
        where TGen : NeuralNetworkBase<double>, ISyntheticTabularGenerator<double>
    {
        generator.Fit(m, cols, 1);
        return generator;
    }

    [Fact]
    public void SampleRandomConditionVector_DrawsTheLogFrequencyConditions()
    {
        // ctgan DataSampler.sample_original_condvec: the flattened log(count + 1) table, renormalized.
        var m = new Matrix<double>(100, 2);
        int[] counts = { 60, 30, 9, 1 };
        int r = 0;
        for (int c = 0; c < 4; c++)
            for (int j = 0; j < counts[c]; j++, r++) { m[r, 0] = c; m[r, 1] = r % 2; }
        var s = new CTGANDataSampler<double>(new Random(12));
        s.Fit(m, new List<ColumnMetadata>
        {
            new("a", ColumnDataType.Categorical, new[] { "w", "x", "y", "z" }, 0),
            new("b", ColumnDataType.Categorical, new[] { "u", "v" }, 1),
        });

        const int draws = 40000;
        var hits = new int[6];
        for (int i = 0; i < draws; i++)
        {
            var v = s.SampleRandomConditionVector();
            for (int j = 0; j < 6; j++) if (v[j] == 1.0) hits[j]++;
        }

        double[] expected = { 0.19500201415181662, 0.16289344883142792, 0.10922464315992378, 0.032879893856831745, 0.25, 0.25 };
        for (int j = 0; j < 6; j++)
            Assert.InRange(hits[j] / (double)draws, expected[j] - 0.01, expected[j] + 0.01);
    }

    private static double Elbo(TVAEGenerator<double> g, Tensor<double> raw, Tensor<double> target, Tensor<double> mu, Tensor<double> logVar)
    {
        var sigma = (Tensor<double>)Field(g, "_sigma");
        sigma.Fill(0.1);   // ctgan's initial sigma, which the reference uses
        var method = typeof(TVAEGenerator<double>).GetMethod("ComputeElboLossTape", Private)
            ?? throw new InvalidOperationException("ComputeElboLossTape not found");
        var loss = (Tensor<double>)(method.Invoke(g, new object[] { raw, target, mu, logVar })
            ?? throw new InvalidOperationException("no loss"));
        return loss.ToArray().Single();
    }

    [Fact]
    public void TvaeLoss_MatchesCtgan_WithSigmaOnTheContinuousValue()
    {
        // A bimodal continuous column (two VGM modes) and a 3-category column: transformed width 1 + 2 + 3 = 6.
        var m = new Matrix<double>(40, 2);
        for (int i = 0; i < 40; i++)
        {
            m[i, 0] = (i % 2 == 0 ? -5.0 : 5.0) + 0.3 * Math.Sin(G * i);
            m[i, 1] = i % 3;
        }
        var cols = new List<ColumnMetadata>
        {
            new("v", ColumnDataType.Continuous, null, 0),
            new("c", ColumnDataType.Categorical, new[] { "p", "q", "r" }, 1),
        };
        var g = new TVAEGenerator<double>(Architecture(), new TVAEOptions<double>
        {
            Seed = 1, LatentDimension = 3, EncoderDimensions = new[] { 4 }, DecoderDimensions = new[] { 4 },
            BatchSize = 10, LossWeight = 2, VGMModes = 2,
        });
        g.Fit(m, cols, 1);
        Assert.Equal(6, ((Tensor<double>)Field(g, "_sigma")).Length);

        double loss = Elbo(g,
            new Tensor<double>(Sines(6, 1.2, 0.1), new[] { 6 }),
            new Tensor<double>(new[] { 0.3, 0, 1, 0, 0, 1 }, new[] { 6 }),
            new Tensor<double>(Sines(3, 0.8, 0.4), new[] { 3 }),
            new Tensor<double>(Sines(3, 0.5, 1.3), new[] { 3 }));

        Assert.Equal(4.782791485388964, loss, 9);
    }

    [Fact]
    public void TvaeLossWeight_DefaultsToCtgansLossFactor()
        => Assert.Equal(2.0, new TVAEOptions<double>().LossWeight);

    [Fact]
    public void TvaeLoss_MatchesCtgan_OnABatch()
    {
        // Default options: LossWeight is ctgan's loss_factor 2.
        var (m, cols) = TwoCategoricalColumns();
        var g = new TVAEGenerator<double>(Architecture(), new TVAEOptions<double>
        {
            Seed = 1, LatentDimension = 3, EncoderDimensions = new[] { 4 }, DecoderDimensions = new[] { 4 },
            BatchSize = 10,
        });
        g.Fit(m, cols, 1);

        var raw = Sines(5, 1.1, 0.2).Concat(Sines(5, 0.9, 2.2)).ToArray();
        var mu = Sines(3, 0.8, 0.4).Concat(Sines(3, 0.6, 2.0)).ToArray();
        var logVar = Sines(3, 0.5, 1.3).Concat(Sines(3, 0.4, 0.2)).ToArray();
        double loss = Elbo(g,
            new Tensor<double>(raw, new[] { 2, 5 }),
            new Tensor<double>(new double[] { 0, 1, 0, 1, 0, 0, 0, 1, 0, 1 }, new[] { 2, 5 }),
            new Tensor<double>(mu, new[] { 2, 3 }),
            new Tensor<double>(logVar, new[] { 2, 3 }));

        Assert.Equal(4.371020582387173, loss, 9);
    }

    [Fact]
    public void TvaeSigma_IsTrainedAndKeptInCtgansRange()
    {
        var m = new Matrix<double>(40, 1);
        for (int i = 0; i < 40; i++) m[i, 0] = (i % 2 == 0 ? -5.0 : 5.0) + 0.3 * Math.Sin(G * i);
        var g = new TVAEGenerator<double>(Architecture(), new TVAEOptions<double>
        {
            Seed = 3, LatentDimension = 3, EncoderDimensions = new[] { 4 }, DecoderDimensions = new[] { 4 },
            BatchSize = 8, LossWeight = 2, VGMModes = 2,
        });
        g.Fit(m, new List<ColumnMetadata> { new("v", ColumnDataType.Continuous, null, 0) }, 3);

        var sigma = ((Tensor<double>)Field(g, "_sigma")).ToArray();
        Assert.All(sigma, s => Assert.InRange(s, 0.01, 1.0));
        Assert.NotEqual(0.1, sigma[0]);   // the continuous value's sigma received gradient steps

        var generated = g.Generate(16);
        Assert.Equal(16, generated.Rows);
        for (int i = 0; i < generated.Rows; i++) Assert.False(double.IsNaN(generated[i, 0]));
    }
}
