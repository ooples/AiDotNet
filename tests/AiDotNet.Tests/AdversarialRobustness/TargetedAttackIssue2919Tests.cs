#nullable disable
using AiDotNet.AdversarialRobustness.Attacks;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.AdversarialRobustness;

/// <summary>
/// Issue #2919: targeted FGSM and PGD must descend the loss against the one-hot TargetClass, so the target's
/// probability rises (reference: torch autograd on MSE(softmax(Wx), onehot(target)), step -eps * sign(grad)).
/// </summary>
public class TargetedAttackIssue2919Tests
{
    private static readonly double[] Weights = { 1.0, -2.0, 0.5, -0.5, 1.5, 2.0 };

    private static Vector<double> Input() => new(new[] { 0.4, 0.5, 0.6 });
    private static Vector<double> TrueLabel() => new(new[] { 1.0, 0.0 });

    [Fact]
    public void TargetedFgsm_MatchesTheTorchReference()
    {
        var model = new LinearSoftmaxModel(3, 2, Weights);
        Assert.Equal(0.885948, model.Predict(Input())[1], 5);

        var attack = new FGSMAttack<double, Vector<double>, Vector<double>>(
            new AdversarialAttackOptions<double> { Epsilon = 0.1, IsTargeted = true, TargetClass = 1 });
        var adversarial = attack.GenerateAdversarialExample(Input(), TrueLabel(), model);

        Assert.Equal(0.3, adversarial[0], 9);
        Assert.Equal(0.6, adversarial[1], 9);
        Assert.Equal(0.7, adversarial[2], 9);
        Assert.Equal(0.937027, model.Predict(adversarial)[1], 5);
    }

    [Fact]
    public void TargetedPgdLInfinity_RaisesTheTargetProbability()
    {
        var model = new LinearSoftmaxModel(3, 2, Weights);
        var attack = new PGDAttack<double, Vector<double>, Vector<double>>(new AdversarialAttackOptions<double>
        {
            Epsilon = 0.1, StepSize = 0.04, Iterations = 10, UseRandomStart = false, IsTargeted = true, TargetClass = 1,
        });

        var adversarial = attack.GenerateAdversarialExample(Input(), TrueLabel(), model);

        Assert.Equal(0.3, adversarial[0], 9);
        Assert.Equal(0.6, adversarial[1], 9);
        Assert.Equal(0.7, adversarial[2], 9);
        Assert.Equal(0.937027, model.Predict(adversarial)[1], 5);
    }

    [Fact]
    public void TargetedPgdL2_RaisesTheTargetProbabilityWithinTheBall()
    {
        var model = new LinearSoftmaxModel(3, 2, Weights);
        var attack = new PGDAttack<double, Vector<double>, Vector<double>>(new AdversarialAttackOptions<double>
        {
            Epsilon = 0.1, StepSize = 0.04, Iterations = 10, UseRandomStart = false, IsTargeted = true, TargetClass = 1,
            NormType = AdversarialNormType.L2,
        });

        var adversarial = attack.GenerateAdversarialExample(Input(), TrueLabel(), model);

        double norm = 0;
        for (int i = 0; i < 3; i++) norm += (adversarial[i] - Input()[i]) * (adversarial[i] - Input()[i]);
        Assert.True(Math.Sqrt(norm) <= 0.1 + 1e-9);
        // With two classes the target probability depends only on (W1 - W0) x, so the loss gradient is parallel to
        // W1 - W0 = (-1.5, 3.5, 1.5) and the attack ends on the ball's boundary along it.
        var direction = new[] { -1.5, 3.5, 1.5 };
        double length = Math.Sqrt(direction.Sum(d => d * d));
        for (int i = 0; i < 3; i++)
            Assert.Equal(Input()[i] + 0.1 * direction[i] / length, adversarial[i], 6);
        Assert.True(model.Predict(adversarial)[1] > model.Predict(Input())[1]);
    }

    [Fact]
    public void TargetClassOutsideTheOutput_Throws()
    {
        var model = new LinearSoftmaxModel(3, 2, Weights);
        var attack = new FGSMAttack<double, Vector<double>, Vector<double>>(
            new AdversarialAttackOptions<double> { Epsilon = 0.1, IsTargeted = true, TargetClass = 2 });

        Assert.Throws<ArgumentOutOfRangeException>(() => attack.GenerateAdversarialExample(Input(), TrueLabel(), model));
    }

    /// <summary>softmax(W x) with W given row by row (one row per class).</summary>
    private sealed class LinearSoftmaxModel : IFullModel<double, Vector<double>, Vector<double>>
    {
        private readonly int _inputSize;
        private readonly int _numClasses;
        private Vector<double> _weights;

        public LinearSoftmaxModel(int inputSize, int numClasses, double[] weights)
        {
            _inputSize = inputSize;
            _numClasses = numClasses;
            _weights = new Vector<double>(weights);
        }

        public ILossFunction<double> DefaultLossFunction => null;
        public long ParameterCount => _weights.Length;
        public bool SupportsParameterInitialization => ParameterCount > 0;

        public Vector<double> Predict(Vector<double> input)
        {
            var logits = new double[_numClasses];
            for (int c = 0; c < _numClasses; c++)
                for (int i = 0; i < _inputSize; i++)
                    logits[c] += input[i] * _weights[c * _inputSize + i];
            double max = logits.Max();
            var exp = logits.Select(l => Math.Exp(l - max)).ToArray();
            double sum = exp.Sum();
            return new Vector<double>(exp.Select(e => e / sum).ToArray());
        }

        public void Train(Vector<double> input, Vector<double> expectedOutput) { }
        public ModelMetadata<double> GetModelMetadata() => new();
        public byte[] Serialize() => Array.Empty<byte>();
        public void Deserialize(byte[] data) { }
        public void SaveModel(string filePath) { }
        public void LoadModel(string filePath) { }
        public void SaveState(Stream stream) { }
        public void LoadState(Stream stream) { }
        public Vector<double> GetParameters() => _weights;
        public void SetParameters(Vector<double> parameters) { _weights = parameters; }
        public IFullModel<double, Vector<double>, Vector<double>> WithParameters(Vector<double> parameters) =>
            new LinearSoftmaxModel(_inputSize, _numClasses, parameters.ToArray());
        public IEnumerable<int> GetActiveFeatureIndices() => Enumerable.Range(0, _inputSize);
        public void SetActiveFeatureIndices(IEnumerable<int> featureIndices) { }
        public bool IsFeatureUsed(int featureIndex) => true;
        public Dictionary<string, double> GetFeatureImportance() => new();
        public IFullModel<double, Vector<double>, Vector<double>> DeepCopy() =>
            new LinearSoftmaxModel(_inputSize, _numClasses, _weights.ToArray());
        public IFullModel<double, Vector<double>, Vector<double>> Clone() => DeepCopy();
        public Vector<double> ComputeGradients(Vector<double> input, Vector<double> target, ILossFunction<double> lossFunction = null) =>
            new(_weights.Length);
        public void ApplyGradients(Vector<double> gradients, double learningRate) { }
        public Vector<double> SanitizeParameters(Vector<double> parameters) => parameters;
        public void Dispose() { }
    }
}
