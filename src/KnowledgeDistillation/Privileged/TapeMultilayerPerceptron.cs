using AiDotNet.Models.Options;
using AiDotNet.Optimizers;
using AiDotNet.Training;

namespace AiDotNet.KnowledgeDistillation.Privileged;

/// <summary>
/// A small multilayer perceptron held as raw parameter tensors, run with engine ops so the gradient tape records it and
/// stepped by the library's Adam optimizer. Hidden layers use ReLU; the last layer is linear.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
internal sealed class TapeMultilayerPerceptron<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly List<Tensor<T>> _weights = new();
    private readonly List<Tensor<T>> _biases = new();
    private readonly List<Tensor<T>> _parameters = new();
    private readonly AdamOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;

    private static IEngine Engine => AiDotNetEngine.Current;

    /// <summary>Creates the network with He-uniform hidden weights, Glorot-uniform output weights and zero biases.</summary>
    /// <param name="inputSize">The input width.</param>
    /// <param name="hiddenWidths">The hidden layer widths; empty gives a single linear layer.</param>
    /// <param name="outputSize">The output width.</param>
    /// <param name="learningRate">The Adam learning rate.</param>
    /// <param name="random">The random source for initialization.</param>
    /// <param name="outputScale">A factor on the output layer's initial weights.</param>
    public TapeMultilayerPerceptron(int inputSize, IReadOnlyList<int> hiddenWidths, int outputSize, double learningRate,
        Random random, double outputScale = 1.0)
    {
        if (inputSize <= 0) throw new ArgumentOutOfRangeException(nameof(inputSize), inputSize, "Input size must be positive.");
        if (outputSize <= 0) throw new ArgumentOutOfRangeException(nameof(outputSize), outputSize, "Output size must be positive.");
        if (hiddenWidths is null) throw new ArgumentNullException(nameof(hiddenWidths));
        if (random is null) throw new ArgumentNullException(nameof(random));
        if (double.IsNaN(learningRate) || double.IsInfinity(learningRate) || learningRate <= 0.0)
            throw new ArgumentOutOfRangeException(nameof(learningRate), learningRate, "Learning rate must be positive and finite.");

        InputSize = inputSize;
        OutputSize = outputSize;
        int fanIn = inputSize;
        for (int layer = 0; layer <= hiddenWidths.Count; layer++)
        {
            bool last = layer == hiddenWidths.Count;
            int fanOut = last ? outputSize : hiddenWidths[layer];
            if (fanOut <= 0)
                throw new ArgumentOutOfRangeException(nameof(hiddenWidths), fanOut, "Hidden widths must be positive.");

            double limit = last
                ? outputScale * Math.Sqrt(6.0 / (fanIn + fanOut))
                : Math.Sqrt(6.0 / fanIn);
            // The engine may hand out its random tensor from an active scratch arena, which reuses the buffer once
            // the arena resets; the weight is kept in storage of its own.
            var initial = Engine.TensorRandomUniformRange(
                new[] { fanIn, fanOut }, NumOps.FromDouble(-limit), NumOps.FromDouble(limit), random.Next());
            var weight = new Tensor<T>(initial.ToArray(), new[] { fanIn, fanOut });
            var bias = new Tensor<T>(new[] { fanOut });
            _weights.Add(weight);
            _biases.Add(bias);
            _parameters.Add(weight);
            _parameters.Add(bias);
            fanIn = fanOut;
        }

        _optimizer = CreateOptimizer(learningRate);
    }

    /// <summary>Gets the input width.</summary>
    public int InputSize { get; }

    /// <summary>Gets the output width.</summary>
    public int OutputSize { get; }

    /// <summary>Gets the trainable tensors, weights and biases in layer order.</summary>
    public IReadOnlyList<Tensor<T>> Parameters => _parameters;

    /// <summary>Runs the network on <c>[rows, InputSize]</c> inputs, recording on any open tape.</summary>
    public Tensor<T> Forward(Tensor<T> input)
    {
        var h = input;
        for (int layer = 0; layer < _weights.Count; layer++)
        {
            bool last = layer == _weights.Count - 1;
            h = Engine.FusedLinear(h, _weights[layer], _biases[layer],
                last ? FusedActivationType.None : FusedActivationType.ReLU);
        }

        return h;
    }

    /// <summary>
    /// Takes one Adam step of <paramref name="parameters"/> on <paramref name="loss"/> through the shared training step
    /// (<see cref="TapeTrainingStepper{T}.EagerObjectiveStep(IReadOnlyList{Tensor{T}}, Func{Tensor{T}}, IGradientBasedOptimizer{T, Tensor{T}, Tensor{T}}, Action{IReadOnlyDictionary{Tensor{T}, Tensor{T}}}?, double, Action?, bool)"/>).
    /// </summary>
    /// <returns>The loss value before the step.</returns>
    /// <exception cref="InvalidOperationException">The objective was NaN or infinite. The step has already been applied
    /// (the objective is not read on the host while it is traced, so a compiled plan can replay it); callers that own
    /// the batch reject non-finite inputs before stepping.</exception>
    public static T Step(AdamOptimizer<T, Tensor<T>, Tensor<T>> optimizer, IReadOnlyList<Tensor<T>> parameters, Func<Tensor<T>> loss)
    {
        T value = TapeTrainingStepper<T>.EagerObjectiveStep(parameters, loss, optimizer);
        double numeric = MathHelper.GetNumericOperations<T>().ToDouble(value);
        if (double.IsNaN(numeric) || double.IsInfinity(numeric))
            throw new InvalidOperationException(
                $"The training objective is {numeric}; check the batch's inputs and targets for non-finite values.");
        return value;
    }

    /// <summary>Takes one Adam step of this network's own parameters on <paramref name="loss"/>.</summary>
    public T Step(Func<Tensor<T>> loss) => Step(_optimizer, _parameters, loss);

    /// <summary>Creates an Adam optimizer with this class's settings, for a step over several networks.</summary>
    public static AdamOptimizer<T, Tensor<T>, Tensor<T>> CreateOptimizer(double learningRate)
        => new(null, new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = learningRate,
            Beta1 = 0.9,
            Beta2 = 0.999,
            Epsilon = 1e-8,
            UseAdaptiveLearningRate = false,
            UseAMSGrad = false,
        });
}
