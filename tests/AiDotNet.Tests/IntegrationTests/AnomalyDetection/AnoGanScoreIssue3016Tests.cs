using System;
using System.Reflection;
using System.Threading.Tasks;
using AiDotNet.AnomalyDetection.NeuralNetwork;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.AnomalyDetection;

/// <summary>
/// Issue #3016: AnoGAN's anomaly score is Schlegl et al. 2017's A(x) = (1 - λ) Σ|x - G(z_Γ)| + λ Σ|f(x) - f(G(z_Γ))|,
/// λ = 0.1, at the code z_Γ the latent search ends on, and the search descends that same L1 objective. The expected
/// values come from a float64 torch replica (autograd subgradients, the same 3 descent steps with lr 0.1 and the
/// 0.001·z regularization, the best of the restart codes) with weights w(k, 0.5) = 0.5·sin(0.7548776662466927k + 0.3).
/// </summary>
public class AnoGanScoreIssue3016Tests
{
    private static double W(int k, double a) => a * Math.Sin(0.7548776662466927 * k + 0.3);

    private static Tensor<double> Formula(int[] shape, int offset, double scale)
    {
        int count = 1;
        foreach (int d in shape) count *= d;
        var values = new double[count];
        for (int i = 0; i < count; i++) values[i] = W(offset + i, scale);
        return new Tensor<double>(shape, new Vector<double>(values));
    }

    [Fact(Timeout = 60000)]
    public async Task Score_IsTheL1ResidualAndDiscriminationLoss_AtTheFinalLatentCode()
    {
        await Task.Yield();
        var detector = new AnoGANDetector<double>(latentDim: 2, hiddenDim: 4, inferenceSteps: 3);
        Assert.Equal(0.1, detector.DiscriminationWeight);

        var weightsType = typeof(AnoGANDetector<double>).GetNestedType("Weights", BindingFlags.NonPublic)
            ?? throw new InvalidOperationException("Weights type not found.");
        if (weightsType.IsGenericTypeDefinition) weightsType = weightsType.MakeGenericType(typeof(double));
        var weights = Activator.CreateInstance(weightsType, nonPublic: true) ?? throw new InvalidOperationException();
        var layout = new (string Name, int[] Shape)[]
        {
            ("GenW1", new[] { 2, 4 }), ("GenB1", new[] { 4 }), ("GenW2", new[] { 4, 4 }), ("GenB2", new[] { 4 }),
            ("GenW3", new[] { 4, 3 }), ("GenB3", new[] { 3 }), ("DiscW1", new[] { 3, 4 }), ("DiscB1", new[] { 4 }),
            ("DiscW2", new[] { 4, 4 }), ("DiscB2", new[] { 4 }), ("DiscW3", new[] { 4, 1 }), ("DiscB3", new[] { 1 }),
        };
        for (int i = 0; i < layout.Length; i++)
        {
            var field = weightsType.GetField(layout[i].Name) ?? throw new InvalidOperationException(layout[i].Name);
            field.SetValue(weights, Formula(layout[i].Shape, 100 * i, 0.5));
        }

        var scoreBlock = typeof(AnoGANDetector<double>).GetMethod("ScoreBlock", BindingFlags.NonPublic | BindingFlags.Instance)
            ?? throw new InvalidOperationException("ScoreBlock not found.");
        var rows = Formula(new[] { 2, 3 }, 5000, 1.0);
        var restarts = Formula(new[] { 2, 2 }, 7000, 1.0);
        var scores = scoreBlock.Invoke(detector, new object[] { weights, rows, restarts }) as Tensor<double>
            ?? throw new InvalidOperationException("ScoreBlock returned no scores.");

        // torch: min over restarts of 0.9·|x - G(z_3)|.sum(1) + 0.1·|f(x) - f(G(z_3))|.sum(1).
        Assert.Equal(2.5798980460555554, scores[0], 10);
        Assert.Equal(1.155036710536525, scores[1], 10);
    }
}
