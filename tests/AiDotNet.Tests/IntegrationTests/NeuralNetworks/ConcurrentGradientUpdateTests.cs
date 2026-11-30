using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.NeuralNetworks;

public class ConcurrentGradientUpdateTests
{
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task ConcurrentSgdUpdatesRetainBothContributions(bool sameCoordinate)
    {
        using var cpu = AiDotNetEngine.UseInCurrentContext(new CpuEngine());
        using var model = new SnapshotProbe();
        var initial = model.GetParameters();
        var first = new Vector<float>(initial.Length);
        var second = new Vector<float>(initial.Length);
        first[0] = 1;
        second[sameCoordinate ? 0 : 1] = 2;
        await ApplyTogether(model, first, second, 1f);

        var expected = initial.ToArray();
        expected[0] -= 1;
        expected[sameCoordinate ? 0 : 1] -= 2;
        Assert.Equal(expected, model.GetParameters().ToArray());
    }

    [Fact]
    public async Task ConcurrentReplicaGradientsOnIrisMatchSerialPublication()
    {
        using var cpu = AiDotNetEngine.UseInCurrentContext(new CpuEngine());
        using var shared = new SnapshotProbe();
        using var serial = new SnapshotProbe();
        using var first = new SnapshotProbe();
        using var second = new SnapshotProbe();
        var initial = shared.GetParameters();
        serial.SetParameters(initial);
        first.SetParameters(initial);
        second.SetParameters(initial);

        // Iris sepal and petal measurements (cm), with setosa labelled 0 and versicolor labelled 1.
        var setosa = Input(5.1f, 3.5f, 1.4f, 0.2f);
        var versicolor = Input(7.0f, 3.2f, 4.7f, 1.4f);
        var left = first.ComputeGradients(setosa, Target(0));
        var right = second.ComputeGradients(versicolor, Target(1));
        Assert.Contains(left.ToArray(), value => value != 0);
        Assert.Contains(right.ToArray(), value => value != 0);

        const float rate = 1f / 512;
        serial.ApplyGradients(left, rate);
        serial.ApplyGradients(right, rate);
        await ApplyTogether(shared, left, right, rate);

        // The two serial orders can round the two FP32 subtractions differently.
        var expected = serial.GetParameters();
        var actual = shared.GetParameters();
        for (int i = 0; i < expected.Length; i++)
            Assert.InRange(Math.Abs(expected[i] - actual[i]), 0f, 1e-6f);
        Assert.Equal(serial.Predict(setosa).GetFlat(0), shared.Predict(setosa).GetFlat(0), 5);
    }

    private static Tensor<float> Input(params float[] data) =>
        new Tensor<float>(new[] { 1, data.Length }, new Vector<float>(data));

    private static Tensor<float> Target(float value) => Input(value);

    private static async Task ApplyTogether(SnapshotProbe model, Vector<float> first, Vector<float> second, float rate)
    {
        using var start = new Barrier(2);
        using var snapshots = new CountdownEvent(2);
        // Before the fix the two workers can snapshot the same weights prior to either publication.
        // When publication is serialized, the first proceeds at the bounded timeout.
        model.AfterSnapshot = () =>
        {
            snapshots.Signal();
            snapshots.Wait(TimeSpan.FromSeconds(1));
        };
        Task Run(Vector<float> gradient) => Task.Factory.StartNew(() =>
        {
            if (!start.SignalAndWait(TimeSpan.FromSeconds(10))) throw new TimeoutException("SGD worker did not start");
            model.ApplyGradients(gradient, rate);
        }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
        try
        {
            await Task.WhenAll(Run(first), Run(second));
        }
        finally
        {
            model.AfterSnapshot = null;
        }
    }

    private sealed class SnapshotProbe : NeuralNetwork<float>
    {
        public Action? AfterSnapshot { get; set; }
        private readonly object _writeLock = new();

        public SnapshotProbe() : base(new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
            inputSize: 4, outputSize: 1, layers: new List<ILayer<float>> { new DenseLayer<float>(1) }))
        {
            Predict(Input(1, 1, 1, 1));
            var weights = GetParameters();
            for (int i = 0; i < weights.Length; i++) weights[i] = 0.125f;
            SetParameters(weights);
        }

        public override Vector<float> GetParameters()
        {
            var snapshot = base.GetParameters();
            AfterSnapshot?.Invoke();
            return snapshot;
        }

        public override void SetParameters(Vector<float> parameters)
        {
            // Isolate lost updates from any simultaneous writes inside the layer itself.
            lock (_writeLock) base.SetParameters(parameters);
        }
    }
}
