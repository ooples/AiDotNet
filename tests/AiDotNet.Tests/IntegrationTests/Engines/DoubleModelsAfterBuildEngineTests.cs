using System;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.IntegrationTests.Engines;

/// <summary>
/// A model trained in <c>double</c> after another model's <c>BuildAsync</c> in the same process must train. Builds used
/// to auto-detect and install a GPU engine process-wide even with no GPU configuration, and an ARIMA model trained in
/// <c>double</c> afterwards failed inside that engine. A build with no GPU configuration must leave the engine alone;
/// a double model on an explicitly chosen GPU engine must still train (its double work runs on the device's double
/// path or on the CPU, never through the float kernels).
/// </summary>
[Collection(AiDotNet.Tests.Fixtures.EngineCurrentGlobalStateCollection.Name)]
public class DoubleModelsAfterBuildEngineTests
{
    private readonly ITestOutputHelper _output;

    public DoubleModelsAfterBuildEngineTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static (Matrix<double> X, Vector<double> Y) TrendSeries(int n)
    {
        var x = new Matrix<double>(n, 1);
        var y = new Vector<double>(n);
        for (int t = 0; t < n; t++)
        {
            x[t, 0] = t;
            y[t] = 10.0 + 0.5 * t + 3.0 * Math.Sin(t / 3.0);
        }

        return (x, y);
    }

    private static void AssertFinite(Vector<double> values, string what)
    {
        for (int i = 0; i < values.Length; i++)
        {
            Assert.False(double.IsNaN(values[i]) || double.IsInfinity(values[i]), $"{what}[{i}] = {values[i]}");
        }
    }

    private static void TrainDoubleArima()
    {
        var (x, y) = TrendSeries(120);

        var arima = new ARIMAModel<double>(new ARIMAOptions<double> { P = 1, D = 1, Q = 1 });
        arima.Train(x, y);
        AssertFinite(arima.Predict(x), "ARIMA(1,1,1) prediction");
    }

    [Fact(Timeout = 120000)]
    public async Task Build_without_gpu_configuration_keeps_the_engine_and_a_later_double_arima_trains()
    {
        var before = AiDotNetEngine.Current;
        var (x, y) = TrendSeries(64);

        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureDataLoader(DataLoaders.FromMatrixVector(x, y))
            .ConfigureModel(new RidgeRegression<double>())
            .BuildAsync();

        Assert.NotNull(result.Model);
        Assert.Same(before, AiDotNetEngine.Current);

        TrainDoubleArima();
        Assert.Same(before, AiDotNetEngine.Current);
    }

    [SkippableTheory]
    [InlineData(GpuBackendType.Cuda)]
    [InlineData(GpuBackendType.OpenCl)]
    [InlineData(GpuBackendType.Hip)]
    [InlineData(GpuBackendType.Vulkan)]
    public void Double_models_and_reductions_work_on_an_explicitly_chosen_gpu_engine(GpuBackendType backend)
    {
        var saved = AiDotNetEngine.Current;
        var savedOrder = GpuBackendOptions.BackendOrder;
        try
        {
            GpuBackendOptions.BackendOrder = new[] { backend };
            // Scoped to the try block: disposed after each case, including when Skip.IfNot or an assertion throws.
            using var gpu = new DirectGpuTensorEngine();
            Skip.IfNot(gpu.IsGpuAvailable, $"No {backend} device.");
            _output.WriteLine($"{backend}: {gpu.Name}");
            AiDotNetEngine.Current = gpu;

            TrainDoubleArima();

            // The double reductions, below and above the length at which a device with fp64 takes them.
            var cpu = new CpuEngine();
            IEngine engine = gpu;
            foreach (int length in new[] { 1000, (1 << 20) + 3 })
            {
                var a = new Vector<double>(length);
                var b = new Vector<double>(length);
                for (int i = 0; i < length; i++)
                {
                    a[i] = 1.0 + 1e-7 * Math.Sin(i);
                    b[i] = Math.Cos(i * 0.001);
                }

                AssertClose(cpu.Sum(a), engine.Sum(a), $"{backend} Sum[{length}]");
                AssertClose(cpu.Mean(a), engine.Mean(a), $"{backend} Mean[{length}]");
                AssertClose(cpu.DotProduct(a, b), engine.DotProduct(a, b), $"{backend} DotProduct[{length}]");
                AssertClose(cpu.Norm(a), engine.Norm(a), $"{backend} Norm[{length}]");
                AssertClose(cpu.StdDev(b), engine.StdDev(b), $"{backend} StdDev[{length}]");
                AssertClose(cpu.Product(a), engine.Product(a), $"{backend} Product[{length}]");
                AssertClose(cpu.CosineSimilarity(a, b), engine.CosineSimilarity(a, b), $"{backend} CosineSimilarity[{length}]");
            }
        }
        finally
        {
            AiDotNetEngine.Current = saved;
            GpuBackendOptions.BackendOrder = savedOrder;
        }
    }

    private static void AssertClose(double expected, double actual, string what)
    {
        double tolerance = 1e-9 * Math.Max(1.0, Math.Abs(expected));
        Assert.True(Math.Abs(expected - actual) <= tolerance, $"{what}: expected {expected}, got {actual}");
    }
}
