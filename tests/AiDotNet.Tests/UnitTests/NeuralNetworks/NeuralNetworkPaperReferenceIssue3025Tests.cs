using System.Reflection;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// Issue #3025. Expected values come from the references the issue cites: the Numenta spatial pooler's global
/// inhibition (k-winners, as htm.core's inhibitColumnsGlobal_; numpy), geoopt 0.5.1's <c>mobius_matvec</c> /
/// <c>mobius_add</c> / <c>expmap0</c> for Ganea et al. 2018, and a numpy state-vector simulation of the quantum
/// network's circuits.
/// </summary>
public class NeuralNetworkPaperReferenceIssue3025Tests
{
    private const double G = 0.7548776662466927;
    private const BindingFlags Private = BindingFlags.NonPublic | BindingFlags.Instance;

    private static Tensor<double> Bits()
    {
        var bits = new Tensor<double>(new[] { 16 });
        for (int i = 0; i < 16; i++) bits[i] = Math.Sin(0.3 + G * i) > 0 ? 1.0 : 0.0;
        return bits;
    }

    private static int[] Active(Tensor<double> sdr)
        => Enumerable.Range(0, sdr.Length).Where(c => sdr[c] != 0.0).ToArray();

    [Fact]
    public void SpatialPooler_GlobalInhibition_ActivatesTheKColumnsWithLargestOverlap()
    {
        var layer = new SpatialPoolerLayer<double>(32, sparsityThreshold: 0.125);
        layer.Forward(Bits());

        var connections = (Tensor<double>)(typeof(SpatialPoolerLayer<double>).GetField("Connections", Private)?.GetValue(layer)
            ?? throw new InvalidOperationException("Connections not found"));
        Assert.Equal(new[] { 16, 32 }, connections.Shape.ToArray());
        for (int i = 0; i < 16; i++)
            for (int c = 0; c < 32; c++)
                connections[i, c] = 0.5 + 0.5 * Math.Sin(0.4 + G * (32 * i + c));

        var sdr = layer.Forward(Bits());

        // numpy: overlap = bits @ P, winners = the round(0.125 * 32) = 4 largest (the 4th and 5th differ by 0.0213).
        // The old min-max threshold activated 8 columns.
        Assert.Equal(new[] { 4, 13, 21, 29 }, Active(sdr));
    }

    [Fact]
    public void HtmNetwork_SpatialPooler_HasTheTargetDensity()
    {
        var arch = new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            NetworkComplexity.Simple, inputSize: 16, outputSize: 3);
        var net = new HTMNetwork<double>(arch, options: new HTMNetworkOptions { ColumnCount = 32, CellsPerColumn = 4, SparsityThreshold = 0.125 });

        var sdr = net.Layers[0].Forward(Bits());

        Assert.Equal(4, Active(sdr).Length);
    }

    /// <summary>
    /// A network of only a spatial pooler has nothing for the tape to train; each step is the pooler's Hebbian rule on
    /// that step's input. Train used to skip the forward, so it learned from whichever input was predicted last, or from
    /// none.
    /// </summary>
    [Fact]
    public void SpatialPoolerOnlyNetwork_LearnsFromEachTrainingInput()
    {
        const int inputs = 16, columns = 8;
        var layer = new SpatialPoolerLayer<double>(columns, sparsityThreshold: 0.25);
        var net = new NeuralNetwork<double>(new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, NetworkComplexity.Simple,
            inputSize: inputs, outputSize: columns, layers: new List<AiDotNet.Interfaces.ILayer<double>> { layer }));
        var connectionsField = typeof(SpatialPoolerLayer<double>).GetField("Connections", Private)
            ?? throw new InvalidOperationException("Connections not found");
        double[] Connections() => ((Tensor<double>)(connectionsField.GetValue(layer)
            ?? throw new InvalidOperationException("Connections is null"))).ToArray();
        var target = new Tensor<double>(new[] { columns });

        Tensor<double> Input(int phase)
        {
            var x = new Tensor<double>(new[] { inputs });
            for (int i = 0; i < inputs; i++) x[i] = Math.Sin(phase + G * i) > 0 ? 1.0 : 0.0;
            return x;
        }

        // The first step also has to size the pooler from its input.
        net.Train(Input(0), target);
        Assert.Equal(inputs * columns, Connections().Length);

        for (int step = 1; step <= 2; step++)
        {
            var x = Input(step);
            var active = net.Predict(x).ToArray();
            Assert.Equal(2, active.Count(a => a == 1.0));
            var before = Connections();
            // Leaves another input's activations in the layer: the step must learn from its own.
            net.Predict(Input(step + 5));

            net.Train(x, target);

            // Cui, Ahmad and Hawkins 2017: active columns move toward the input, inactive ones are boosted, then clamped.
            var after = Connections();
            Assert.NotEqual(before, after);
            for (int i = 0; i < inputs; i++)
            {
                for (int c = 0; c < columns; c++)
                {
                    double old = before[i * columns + c];
                    double moved = active[c] == 1.0 ? old + 0.01 * (x[i] - old) : old + 0.005 * x[i];
                    Assert.Equal(Math.Min(1.0, Math.Max(0.0, moved)), after[i * columns + c], 12);
                }
            }
            Assert.Equal(layer.Forward(x).ToArray(), net.Predict(x).ToArray());
        }
    }

    public static IEnumerable<object[]> HyperbolicCases()
    {
        // geoopt: y = proj(mobius_add(mobius_matvec(W, expmap0(x / sqrt(6), k = -c), k = -c), b, k = -c)), [2, 3].
        yield return new object[] { 1.0, false, new[] { 0.222577478617525, -0.0714487922112696, -0.196555653812496, -0.118287331349119, 0.268813230963843, 0.0203848954236626 } };
        yield return new object[] { 0.5, false, new[] { 0.226173855417544, -0.0726032521336929, -0.199731573486285, -0.120058128253725, 0.272837445830125, 0.0206900634353612 } };
        yield return new object[] { 1.0, true, new[] { 0.405637336752014, 0.0657829148183268, -0.172112304776269, 0.0468817430936595, 0.427848605455415, 0.0579523001445815 } };
        yield return new object[] { 0.5, true, new[] { 0.416759925873571, 0.0776543635339074, -0.167272157966068, 0.0607429243944305, 0.43497788620798, 0.0603367806536006 } };
    }

    [Theory]
    [MemberData(nameof(HyperbolicCases))]
    public void HyperbolicLinearLayer_MatchesGeooptMobiusMatvecAndMobiusAdd(double c, bool useBias, double[] expected)
    {
        var layer = new HyperbolicLinearLayer<double>(6, 3, curvature: -c);
        var parameters = new Vector<double>(21);
        for (int k = 0; k < 18; k++) parameters[k] = 0.2 * Math.Sin(0.4 + G * k);
        for (int k = 18; k < 21; k++) parameters[k] = useBias ? 0.2 * Math.Sin(0.4 + G * k) : 0.0;
        Assert.Equal(21, layer.ParameterCount);
        layer.SetParameters(parameters);

        var x = new Tensor<double>(new[] { 2, 6 });
        for (int i = 0; i < 12; i++) x[i / 6, i % 6] = Math.Sin(0.3 + G * i);

        var y = layer.Forward(x);

        Assert.Equal(new[] { 2, 3 }, y.Shape.ToArray());
        for (int i = 0; i < 6; i++)
        {
            // The layer's 1e-7 norm epsilons give ~1e-7 relative error.
            Assert.Equal(expected[i], y[i / 3, i % 3], 5);
        }
    }

    [Fact]
    public void QuantumNeuralNetwork_PredictReturnsTheReadoutOfTheBornDistributions()
    {
        var arch = new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            NetworkComplexity.Simple, inputSize: 4, outputSize: 3);
        var net = new QuantumNeuralNetwork<double>(arch, 2, options: new QuantumNeuralNetworkOptions { NumLayers = 2 });
        var x = new Tensor<double>(new[] { 4 });
        for (int i = 0; i < 4; i++) x[i] = Math.Sin(0.3 + G * i);
        net.Predict(x); // materializes the lazily sized dense layers

        // Default stack: Input, Quantum, Dense(32, ReLU), Quantum, Dense(3), Activation. No MeasurementLayer: the
        // quantum layers already return |U psi|^2.
        Assert.DoesNotContain(net.Layers, l => l is MeasurementLayer<double>);
        var quantum = net.Layers.OfType<QuantumLayer<double>>().ToList();
        var dense = net.Layers.OfType<DenseLayer<double>>().ToList();
        Assert.Equal(2, quantum.Count);
        Assert.Equal(2, dense.Count);

        // U = RX_0(0.7) RX_1(1.9) CNOT(0 -> 1) RY_0(0.4), qubit 0 the most significant (numpy kron order).
        double[] re = { 0.48011272609876943, 0, -0.38191493884756544, 0, 0, 0.48011272609876943, 0, -0.38191493884756544, 0, -0.16480225128081971, 0, 0.59093778712289602, -0.16480225128081971, 0, 0.59093778712289602, 0 };
        double[] im = { 0, -0.78849535374395441, 0, -0.043678677260930603, -0.78849535374395441, 0, -0.043678677260930603, 0, -0.34728527946772769, 0, -0.7092430361928771, 0, 0, -0.34728527946772769, 0, -0.7092430361928771 };
        foreach (var layer in quantum)
        {
            var real = (Tensor<double>)(typeof(QuantumLayer<double>).GetField("_circuitReal", Private)?.GetValue(layer)
                ?? throw new InvalidOperationException("_circuitReal not found"));
            var imag = (Tensor<double>)(typeof(QuantumLayer<double>).GetField("_circuitImag", Private)?.GetValue(layer)
                ?? throw new InvalidOperationException("_circuitImag not found"));
            for (int k = 0; k < 16; k++)
            {
                real[k / 4, k % 4] = re[k];
                imag[k / 4, k % 4] = im[k];
            }
        }

        foreach (var layer in dense)
        {
            var p = new Vector<double>(checked((int)layer.ParameterCount));
            for (int k = 0; k < p.Length; k++) p[k] = 0.2 * Math.Sin(1.3 + G * k);
            layer.SetParameters(p);
        }

        Assert.Equal(160, dense[0].ParameterCount);
        Assert.Equal(15, dense[1].ParameterCount);

        var y = net.Predict(x);

        // numpy state vector: p1 = |U x/|x||^2, h = relu(p1 W1 + b1), p2 = |U normalize(h[:4])|^2, y = p2 W2 + b2.
        // Squaring the probabilities again in a MeasurementLayer, and squaring the readout in Predict, gave three
        // non-negative values.
        Assert.Equal(3, y.Length);
        Assert.Equal(-0.1052814144246163, y[0], 9);
        Assert.Equal(-0.14972400568125882, y[1], 9);
        Assert.Equal(-0.11282315318655056, y[2], 9);
    }

    [Fact]
    public void OctonionNeuralNetwork_PredictsABatchRowByRow()
    {
        var net = new OctonionNeuralNetwork<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.Regression, NetworkComplexity.Simple, inputSize: 16, outputSize: 8));
        AssertBatchMatchesRows(net, 16, 8);
    }

    [Fact]
    public void HyperbolicNeuralNetwork_PredictsABatchRowByRow()
    {
        var net = new HyperbolicNeuralNetwork<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.Regression, NetworkComplexity.Simple, inputSize: 6, outputSize: 3));
        AssertBatchMatchesRows(net, 6, 3);
    }

    private static void AssertBatchMatchesRows(NeuralNetworkBase<double> net, int inputs, int outputs)
    {
        var batch = new Tensor<double>(new[] { 2, inputs });
        for (int i = 0; i < 2 * inputs; i++) batch[i / inputs, i % inputs] = 0.3 * Math.Sin(0.3 + G * i);

        var y = net.Predict(batch);
        Assert.Equal(new[] { 2, outputs }, y.Shape.ToArray());

        for (int r = 0; r < 2; r++)
        {
            var row = new Tensor<double>(new[] { inputs });
            for (int j = 0; j < inputs; j++) row[j] = batch[r, j];
            var single = net.Predict(row);
            Assert.Equal(outputs, single.Length);
            for (int j = 0; j < outputs; j++) Assert.Equal(single[j], y[r, j], 12);
        }
    }
}
