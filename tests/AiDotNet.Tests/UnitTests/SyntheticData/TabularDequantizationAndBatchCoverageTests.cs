using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.SyntheticData;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.SyntheticData;

/// <summary>
/// Verifies continuous within-bin dequantization in <see cref="TabLLMGenGenerator{T}"/> and
/// <see cref="REaLTabFormerGenerator{T}"/> and full-epoch trailing-batch coverage in
/// <see cref="GOGGLEGenerator{T}"/>.
/// </summary>
public class TabularDequantizationAndBatchCoverageTests
{
    private static (Matrix<double> Data, List<ColumnMetadata> Columns) CreateContinuousTable(int rows, int seed = 123)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        var data = new Matrix<double>(rows, 2);
        for (int r = 0; r < rows; r++)
        {
            data[r, 0] = rng.NextDouble() * 100.0;
            data[r, 1] = -50.0 + rng.NextDouble() * 200.0;
        }

        var columns = new List<ColumnMetadata>
        {
            new("x0", ColumnDataType.Continuous),
            new("x1", ColumnDataType.Continuous),
        };
        return (data, columns);
    }

    [Fact]
    public void TabLLMGenGenerator_ContinuousColumns_DequantizeUniformlyWithinBins_AndStayDeterministic()
    {
        var (data, columns) = CreateContinuousTable(rows: 40);
        const int numBins = 5;

        TabLLMGenGenerator<double> CreateGenerator()
        {
            var arch = new NeuralNetworkArchitecture<double>(
                inputType: InputType.OneDimensional,
                taskType: NeuralNetworkTaskType.Regression,
                inputSize: 16,
                outputSize: 16);
            var options = new TabLLMGenOptions<double>
            {
                Seed = 42,
                NumBins = numBins,
                EmbeddingDimension = 16,
                FeedForwardDimension = 32,
                NumLayers = 1,
                NumHeads = 2,
                BatchSize = 16,
                Epochs = 2,
            };
            return new TabLLMGenGenerator<double>(arch, options);
        }

        var gen1 = CreateGenerator();
        gen1.Fit(data, columns, epochs: 2);
        var synth1 = gen1.Generate(60);

        var gen2 = CreateGenerator();
        gen2.Fit(data, columns, epochs: 2);
        var synth2 = gen2.Generate(60);

        Assert.Equal(60, synth1.Rows);
        Assert.Equal(2, synth1.Columns);
        Assert.Equal(60, synth2.Rows);
        Assert.Equal(2, synth2.Columns);

        // Seeded runs must remain bit-for-bit deterministic.
        for (int r = 0; r < synth1.Rows; r++)
        {
            for (int c = 0; c < synth1.Columns; c++)
            {
                Assert.Equal(synth1[r, c], synth2[r, c]);
            }
        }

        // Uniform within-bin dequantization must produce strictly more distinct values than NumBins
        // (point-mass bin centres can produce at most NumBins distinct values).
        for (int c = 0; c < synth1.Columns; c++)
        {
            double minVal = Enumerable.Range(0, data.Rows).Min(r => data[r, c]);
            double maxVal = Enumerable.Range(0, data.Rows).Max(r => data[r, c]);
            var distinct = new HashSet<double>();

            for (int r = 0; r < synth1.Rows; r++)
            {
                double v = synth1[r, c];
                Assert.False(double.IsNaN(v) || double.IsInfinity(v));
                Assert.InRange(v, minVal - 1e-5, maxVal + 1e-5);
                distinct.Add(v);
            }

            Assert.True(distinct.Count > numBins,
                $"Column {c} produced only {distinct.Count} distinct values (NumBins={numBins}); expected continuous within-bin dequantization.");
        }
    }

    [Fact]
    public void REaLTabFormerGenerator_ContinuousColumns_DequantizeUniformlyWithinBins_AndStayDeterministic()
    {
        var (data, columns) = CreateContinuousTable(rows: 40);
        const int numBins = 5;

        REaLTabFormerGenerator<double> CreateGenerator()
        {
            var arch = new NeuralNetworkArchitecture<double>(
                inputType: InputType.OneDimensional,
                taskType: NeuralNetworkTaskType.Generative,
                inputSize: 16,
                outputSize: 16);
            var options = new REaLTabFormerOptions<double>
            {
                Seed = 42,
                NumBins = numBins,
                EmbeddingDimension = 16,
                FeedForwardDimension = 32,
                NumLayers = 1,
                NumHeads = 2,
                BatchSize = 16,
                Epochs = 2,
            };
            return new REaLTabFormerGenerator<double>(arch, options);
        }

        var gen1 = CreateGenerator();
        gen1.Fit(data, columns, epochs: 2);
        var synth1 = gen1.Generate(60);

        var gen2 = CreateGenerator();
        gen2.Fit(data, columns, epochs: 2);
        var synth2 = gen2.Generate(60);

        Assert.Equal(60, synth1.Rows);
        Assert.Equal(2, synth1.Columns);
        Assert.Equal(60, synth2.Rows);
        Assert.Equal(2, synth2.Columns);

        // Seeded runs must remain bit-for-bit deterministic.
        for (int r = 0; r < synth1.Rows; r++)
        {
            for (int c = 0; c < synth1.Columns; c++)
            {
                Assert.Equal(synth1[r, c], synth2[r, c]);
            }
        }

        // Uniform within-bin dequantization must produce strictly more distinct values than NumBins.
        for (int c = 0; c < synth1.Columns; c++)
        {
            double minVal = Enumerable.Range(0, data.Rows).Min(r => data[r, c]);
            double maxVal = Enumerable.Range(0, data.Rows).Max(r => data[r, c]);
            var distinct = new HashSet<double>();

            for (int r = 0; r < synth1.Rows; r++)
            {
                double v = synth1[r, c];
                Assert.False(double.IsNaN(v) || double.IsInfinity(v));
                Assert.InRange(v, minVal - 1e-5, maxVal + 1e-5);
                distinct.Add(v);
            }

            Assert.True(distinct.Count > numBins,
                $"Column {c} produced only {distinct.Count} distinct values (NumBins={numBins}); expected continuous within-bin dequantization.");
        }
    }

    [Fact]
    public void GOGGLEGenerator_Fit_ProcessesTrailingPartialBatchWithoutDroppingRows()
    {
        // 15 rows -> 3 held out (20%), 12 training rows. With BatchSize = 20 (> 12),
        // floor(12 / 20) would be 0 batches if trailing rows were dropped; instead,
        // the partial batch of 12 rows must be trained and update parameters.
        var (data, columns) = CreateContinuousTable(rows: 15);
        var arch = new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            inputSize: 2,
            outputSize: 2);
        var options = new GOGGLEOptions<double>
        {
            Seed = 42,
            BatchSize = 20,
            Epochs = 2,
            HiddenDimension = 8,
            LatentDimension = 4,
            NumGNNLayers = 1,
        };

        var gen = new GOGGLEGenerator<double>(arch, options);
        var before = gen.GetParameters().ToArray();

        gen.Fit(data, columns, epochs: 2);

        Assert.True(gen.IsFitted);
        var after = gen.GetParameters().ToArray();
        Assert.Equal(before.Length, after.Length);
        Assert.Contains(Enumerable.Range(0, before.Length), i => before[i] != after[i]);

        var synth = gen.Generate(10);
        Assert.Equal(10, synth.Rows);
        Assert.Equal(2, synth.Columns);
        for (int r = 0; r < synth.Rows; r++)
        {
            for (int c = 0; c < synth.Columns; c++)
            {
                Assert.False(double.IsNaN(synth[r, c]) || double.IsInfinity(synth[r, c]));
            }
        }
    }
}
