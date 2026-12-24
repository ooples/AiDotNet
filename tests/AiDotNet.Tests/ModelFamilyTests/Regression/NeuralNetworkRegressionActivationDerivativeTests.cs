using System.Reflection;
using AiDotNet.ActivationFunctions;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

/// <summary>
/// Issue #3026: NeuralNetworkRegression back-propagated through each activation's derivative evaluated at the
/// activation's OUTPUT (tanh'(tanh(z)) instead of tanh'(z)). The expected weights come from PyTorch 2.x: the same
/// 2-4-1 network, the same starting weights, torch.optim.Adam(lr=0.001), MSE on the target standardized with the
/// population standard deviation, 20 full-batch steps (float64).
/// </summary>
public class NeuralNetworkRegressionActivationDerivativeTests
{
    private const double G = 0.7548776662466927;

    private static double S(double amp, double phase, int k) => amp * Math.Sin(phase + G * k);

    private static (Matrix<double> X, Vector<double> Y) Data()
    {
        const int n = 16;
        var raw = new double[n, 2];
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < 2; j++)
            {
                raw[i, j] = Math.Sin(0.3 + G * (2 * i + j));
            }
        }

        var x = new Matrix<double>(n, 2);
        for (int j = 0; j < 2; j++)
        {
            double mean = 0;
            for (int i = 0; i < n; i++) mean += raw[i, j];
            mean /= n;
            double variance = 0;
            for (int i = 0; i < n; i++) variance += (raw[i, j] - mean) * (raw[i, j] - mean);
            double sd = Math.Sqrt(variance / n);
            for (int i = 0; i < n; i++) x[i, j] = (raw[i, j] - mean) / sd;
        }

        var y = new Vector<double>(n);
        for (int i = 0; i < n; i++)
        {
            y[i] = 3 + 2 * Math.Tanh(x[i, 0] - x[i, 1]);
        }

        return (x, y);
    }

    private static NeuralNetworkRegression<double> Model(IActivationFunction<double> hidden)
    {
        var model = new NeuralNetworkRegression<double>(new NeuralNetworkRegressionOptions<double, Matrix<double>, Vector<double>>
        {
            Seed = 42,
            LayerSizes = new List<int> { 2, 4, 1 },
            Epochs = 20,
            BatchSize = 64,
            LearningRate = 0.001,
            HiddenActivationFunction = hidden,
        });

        var flags = BindingFlags.NonPublic | BindingFlags.Instance;
        var weights = (List<Matrix<double>>)(typeof(NeuralNetworkRegression<double>).GetField("_weights", flags)?.GetValue(model)
            ?? throw new InvalidOperationException("_weights not found"));
        var biases = (List<Vector<double>>)(typeof(NeuralNetworkRegression<double>).GetField("_biases", flags)?.GetValue(model)
            ?? throw new InvalidOperationException("_biases not found"));

        var w0 = new Matrix<double>(4, 2);
        for (int k = 0; k < 8; k++) w0[k / 2, k % 2] = S(0.5, 0.11, k);
        var b0 = new Vector<double>(4);
        for (int k = 0; k < 4; k++) b0[k] = S(0.2, 0.22, k);
        var w1 = new Matrix<double>(1, 4);
        for (int k = 0; k < 4; k++) w1[0, k] = S(0.5, 0.33, k);
        var b1 = new Vector<double>(1);
        b1[0] = 0.2 * Math.Sin(0.44);

        weights[0] = w0;
        weights[1] = w1;
        biases[0] = b0;
        biases[1] = b1;
        return model;
    }

    private static (Matrix<double> W0, Vector<double> B1) Trained(NeuralNetworkRegression<double> model)
    {
        var flags = BindingFlags.NonPublic | BindingFlags.Instance;
        var weights = (List<Matrix<double>>)(typeof(NeuralNetworkRegression<double>).GetField("_weights", flags)?.GetValue(model)
            ?? throw new InvalidOperationException("_weights not found"));
        var biases = (List<Vector<double>>)(typeof(NeuralNetworkRegression<double>).GetField("_biases", flags)?.GetValue(model)
            ?? throw new InvalidOperationException("_biases not found"));
        return (weights[0], biases[1]);
    }

    public static IEnumerable<object[]> Cases()
    {
        // torch: W0 (row-major) and b1 after 20 Adam steps.
        yield return new object[]
        {
            "tanh",
            new[] { 0.0747038348131175, 0.360665227927378, 0.51934332953275, 0.326976079266398, 0.0261010780648937, -0.358151245542962, -0.478737677920921, -0.408078861689398 },
            0.0653950026928261,
        };
        yield return new object[]
        {
            "sigmoid",
            new[] { 0.0747180440845386, 0.360651391018274, 0.519317017254351, 0.327003486511803, 0.0260027860724247, -0.358099545193027, -0.478725889597432, -0.408105399243232 },
            0.065293270572826,
        };
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void Train_HiddenActivationDerivativeAtPreActivation_MatchesTorchAdam(string activation, double[] expectedW0, double expectedB1)
    {
        IActivationFunction<double> hidden = activation == "tanh" ? new TanhActivation<double>() : new SigmoidActivation<double>();
        var model = Model(hidden);
        var (x, y) = Data();

        model.Train(x, y);

        var (w0, b1) = Trained(model);
        for (int k = 0; k < 8; k++)
        {
            Assert.Equal(expectedW0[k], w0[k / 2, k % 2], 9);
        }

        Assert.Equal(expectedB1, b1[0], 9);
    }

    [Fact]
    public void Predict_Batched_MatchesTorchForward()
    {
        var model = Model(new TanhActivation<double>());
        var (x, y) = Data();
        model.Train(x, y);

        var prediction = model.Predict(x);

        // torch: (tanh(X W0' + b0) W1' + b1) * sd(y) + mean(y) after the same 20 Adam steps, rows 0..2.
        Assert.Equal(3.1999300622594, prediction[0], 9);
        Assert.Equal(3.33092000525837, prediction[1], 9);
        Assert.Equal(3.30321822763735, prediction[2], 9);
    }
}
