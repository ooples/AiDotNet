using System;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Neural;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// Issue #2978, bugs 1 and 2: the Finance TCN and WaveNet convolve causally along time (Bai et al. 2018; van den Oord et
/// al. 2016), so the forecast made at the last step depends on earlier steps; LSTNet (Lai et al. 2018) keeps the batch
/// axis, convolves with its configured kernel and trains on a [batch, horizon] target.
/// </summary>
public class TemporalConvolutionForecasterTests
{
    private static double[] Sine(int length) =>
        Enumerable.Range(0, length).Select(i => Math.Sin(2 * Math.PI * i / 12) + 2).ToArray();

    /// <summary>The window divided by 10, which brings the sines and bumps here into [-1, 1].</summary>
    internal static Tensor<double> Scaled(Tensor<double> window) =>
        new(window.ToArray().Select(v => v / 10).ToArray(), window.Shape.ToArray());

    internal static NeuralNetworkArchitecture<double> Univariate(int horizon) =>
        new(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: horizon);

    internal static double MaxChange(Func<Tensor<double>, Tensor<double>> predict, int length, int bumpedStep)
    {
        var baseline = predict(new Tensor<double>(Sine(length), new[] { 1, length, 1 })).ToArray();
        var bumped = Sine(length);
        bumped[bumpedStep] += 5;
        var changed = predict(new Tensor<double>(bumped, new[] { 1, length, 1 })).ToArray();
        return changed.Zip(baseline, (a, b) => Math.Abs(a - b)).Max();
    }

    [Theory]
    [InlineData(0)]
    [InlineData(48)]
    [InlineData(94)]
    public void TCN_ForecastDependsOnEarlierSteps(int bumpedStep)
    {
        // Receptive field 1 + 2(k - 1)(2^n - 1) = 1021 for k = 3, n = 8, so every step of the 96-step window reaches the
        // last step. Before the fix the blocks were per-step dense layers and these changes were exactly 0.
        var model = new TCN<double>(Univariate(24), new TCNOptions<double> { Seed = 42 });

        Assert.True(MaxChange(x => model.Predict(x), 96, bumpedStep) > 1e-9,
            $"Changing step {bumpedStep} did not change the TCN forecast: the convolution does not see it.");
    }

    [Fact]
    public void TCN_IsCausal_ForecastIgnoresNothingButFutureSteps()
    {
        // With 1 layer and kernel 2 the receptive field is 1 + 2(2 - 1)(2 - 1) = 3 steps: step L - 4 is outside it.
        var model = new TCN<double>(Univariate(24),
            new TCNOptions<double> { Seed = 42, NumLayers = 1, KernelSize = 2, DropoutRate = 0 });

        Assert.Equal(0.0, MaxChange(x => model.Predict(x), 96, 92));
        Assert.True(MaxChange(x => model.Predict(x), 96, 93) > 1e-9);
    }

    private static LSTNet<double> SmallLstNet(int kernel, int skipSize = 5) => new(Univariate(24),
        new LSTNetOptions<double>
        {
            Seed = 42,
            ConvolutionKernelSize = kernel,
            HiddenSkipSize = skipSize,
            ConvolutionFilters = 16,
            HiddenRecurrentSize = 16,
        });

    private static Tensor<double> LstNetWindows(int batch) =>
        new(Enumerable.Range(0, batch * 168).Select(i => Math.Sin(i * 0.3)).ToArray(), new[] { batch, 168, 1 });

    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    public void LSTNet_ForecastHasOneRowPerWindow(int batch)
    {
        // Before the fix every batch returned [HiddenSkipSize, 24].
        var forecast = SmallLstNet(6, skipSize: 7).Predict(LstNetWindows(batch));

        Assert.Equal(new[] { batch, 24 }, forecast.Shape.ToArray());
    }

    [Fact]
    public void LSTNet_RowsAreBatchIndependent()
    {
        var model = SmallLstNet(6);
        var both = model.Predict(LstNetWindows(2)).ToArray();
        var first = model.Predict(new Tensor<double>(LstNetWindows(2).ToArray().Take(168).ToArray(), new[] { 1, 168, 1 })).ToArray();

        for (int h = 0; h < 24; h++)
            Assert.Equal(first[h], both[h], 10);
    }

    [Fact]
    public void LSTNet_KernelSizeChangesTheConvolution()
    {
        var wide = SmallLstNet(6);
        var narrow = SmallLstNet(2);
        var x = LstNetWindows(1);
        var wideForecast = wide.Predict(x).ToArray();
        var narrowForecast = narrow.Predict(x).ToArray();

        // Conv1D weights are filters x features x kernel: 16 x 1 x 6 vs 16 x 1 x 2.
        Assert.Equal(16L * 4, wide.GetParameterCount() - narrow.GetParameterCount());
        Assert.NotEqual(wideForecast, narrowForecast);
    }

    [Fact]
    public void LSTNet_TrainsOnABatchOfWindows()
    {
        // Before the fix Train threw "The number of values does not match the specified shape".
        var model = SmallLstNet(6);
        var y = new Tensor<double>(Enumerable.Range(0, 8 * 24).Select(i => Math.Sin(i * 0.3)).ToArray(), new[] { 8, 24 });

        model.Train(LstNetWindows(8), y);

        Assert.Equal(new[] { 8, 24 }, model.Predict(LstNetWindows(8)).Shape.ToArray());
    }
}

/// <summary>WaveNet forecasting uses a stack of dilated causal convolutions (van den Oord et al. 2016).</summary>
public class WaveNetPaperTests
{
    [Theory]
    [InlineData(0)]
    [InlineData(64)]
    [InlineData(126)]
    public void WaveNet_ForecastDependsOnEarlierSteps(int bumpedStep)
    {
        // Receptive field NumStacks (k - 1)(2^D - 1) + 1 = 128 for the defaults, the whole default window. The class scores
        // of the first forecast step are compared, not sampled values, and without window scaling, so the change can
        // only come through the convolutions.
        var model = new WaveNet<double>(TemporalConvolutionForecasterTests.Univariate(24),
            new WaveNetOptions<double> { Seed = 42, MuLawScaling = MuLawScaling.None });

        Tensor<double> NextValueScores(Tensor<double> window)
        {
            var scores = model.GetNamedLayerActivations(TemporalConvolutionForecasterTests.Scaled(window))["ClassLogits"];               // [1, 129, 256]
            Assert.Equal(new[] { 1, 129, 256 }, scores.Shape.ToArray());
            return new Tensor<double>(scores.ToArray().Skip(128 * 256).ToArray(), new[] { 256 });
        }

        Assert.True(TemporalConvolutionForecasterTests.MaxChange(NextValueScores, 128, bumpedStep) > 1e-9,
            $"Changing step {bumpedStep} did not change the WaveNet forecast: the convolution does not see it.");
    }
}
