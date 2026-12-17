using System.Reflection;
using AiDotNet.Models.Options;
using AiDotNet.NeuralRadianceFields.Models;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralRadianceFields;

/// <summary>
/// Regression tests for issue #2942: importance samples must land in the interval that carries each coarse
/// weight, and rendering must be deterministic in inference mode.
/// </summary>
public class NeRFHierarchicalSamplingTests
{
    private static double[] SampleImportance(NeRF<double> nerf, double[] ts, double[] weights, double far, int count, bool stratified)
    {
        var method = typeof(NeRF<double>).GetMethod("SampleImportance", BindingFlags.NonPublic | BindingFlags.Instance);
        Assert.NotNull(method);
        var result = method?.Invoke(nerf, new object[] { ts, weights, new[] { far }, 1, ts.Length, count, stratified });
        return Assert.IsType<double[]>(result);
    }

    private static readonly double[] CoarseTs = Enumerable.Range(0, 10).Select(i => 0.05 + 0.1 * i).ToArray();

    [Theory(Timeout = 60000)]
    [InlineData(true)]
    [InlineData(false)]
    public async Task FineSamples_LandInTheIntervalCarryingTheWeight(bool stratified)
    {
        await Task.Yield();
        var nerf = new NeRF<double>(null, new NeRFOptions { Seed = 1, HiddenDim = 16, NumLayers = 2 });

        // All weight on sample 5: its interval in the renderer's quadrature is [t_5, t_6] = [0.55, 0.65].
        var w = new double[10];
        w[5] = 1.0;
        var fine = SampleImportance(nerf, CoarseTs, w, 1.0, 2000, stratified);
        Assert.True(fine.Min() >= 0.55 - 1e-12, $"min {fine.Min()}");
        Assert.True(fine.Max() <= 0.65 + 1e-12, $"max {fine.Max()}");

        // All weight on sample 0: [0.05, 0.15], not a single collapsed point at t_0.
        w = new double[10];
        w[0] = 1.0;
        fine = SampleImportance(nerf, CoarseTs, w, 1.0, 2000, stratified);
        Assert.True(fine.Min() >= 0.05 - 1e-12 && fine.Max() <= 0.15 + 1e-12);
        Assert.True(fine.Distinct().Count() > 100);

        // All weight on the last sample: its interval ends at the far bound.
        w = new double[10];
        w[9] = 1.0;
        fine = SampleImportance(nerf, CoarseTs, w, 1.0, 2000, stratified);
        Assert.True(fine.Min() >= 0.95 - 1e-12 && fine.Max() <= 1.0 + 1e-12);

        // 0.25 on sample 3 and 0.75 on sample 7: 25% in [0.35, 0.45], 75% in [0.75, 0.85].
        w = new double[10];
        w[3] = 0.25;
        w[7] = 0.75;
        fine = SampleImportance(nerf, CoarseTs, w, 1.0, 2000, stratified);
        int low = fine.Count(t => t >= 0.35 - 1e-12 && t <= 0.45 + 1e-12);
        int high = fine.Count(t => t >= 0.75 - 1e-12 && t <= 0.85 + 1e-12);
        Assert.Equal(2000, low + high);
        Assert.InRange(low, 490, 510);
    }

    [Fact(Timeout = 60000)]
    public async Task RenderRays_IsDeterministicInInferenceMode()
    {
        await Task.Yield();
        var nerf = new NeRF<double>(null, new NeRFOptions { Seed = 1, HiddenDim = 16, NumLayers = 2 });
        nerf.SetTrainingMode(false);

        var origins = new Tensor<double>(new[] { 2, 3 });
        var directions = new Tensor<double>(new[] { 2, 3 });
        origins[0] = 0.1; origins[1] = -0.2; origins[2] = 0.0;
        origins[3] = -0.3; origins[4] = 0.2; origins[5] = 0.1;
        directions[2] = 1.0;
        directions[3] = 0.6; directions[5] = 0.8;

        var a = nerf.RenderRays(origins, directions, 16, 0.1, 3.0);
        var b = nerf.RenderRays(origins, directions, 16, 0.1, 3.0);
        Assert.Equal(a.Length, b.Length);
        for (int i = 0; i < a.Length; i++)
        {
            Assert.Equal(a[i], b[i]);
        }
    }
}
