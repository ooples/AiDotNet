using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.CausalDiscovery.DeepLearning;

/// <summary>
/// The model of CausalVAE (Yang et al. 2021) with the variables of a table as its concepts: every variable is both an
/// observed value and the label of the concept of the same number. The layers and the loss are the authors'; the encoder and
/// the decoder have the width of the table instead of an image, and the reconstruction error is Gaussian.
/// </summary>
internal sealed class CausalVaeModel
{
    private const int ConceptSize = 4;
    private const int MaskUnits = 32;
    private const double NoiseVariance = 0.001;
    private const double PriorWeight = 0.3;
    private const double CycleWeight = 3;
    private const double CycleSquareWeight = 0.5;
    private const double Beta1 = 0.9;
    private const double Beta2 = 0.999;

    private readonly int _concepts;
    private readonly Tensor<double> _identity;
    private static IEngine Engine => AiDotNetEngine.Current;

    /// <param name="concepts">The number of variables.</param>
    /// <param name="hidden">The units of each of the two hidden layers of the encoder and of the decoders.</param>
    /// <param name="random">Draws the start values.</param>
    /// <param name="risingStart">Whether the networks of the observed concepts all start out rising.</param>
    public CausalVaeModel(int concepts, int hidden, Random random, bool risingStart = false)
    {
        _concepts = concepts;
        _identity = Engine.TensorEye<double>(concepts);
        int d = concepts;
        Parameters = new List<Tensor<double>> { new(new[] { d, d }), Fill(new[] { ConceptSize, ConceptSize }, Gaussian) };
        AddNetwork(1, d, hidden, hidden, d * ConceptSize);
        AddNetwork(d, ConceptSize, MaskUnits, ConceptSize);
        AddNetwork(d, 1, MaskUnits, 1);
        if (risingStart) StartRising(Parameters.Count - 4);
        AddNetwork(d, ConceptSize, hidden, hidden, d);

        void AddNetwork(int copies, params int[] sizes)
        {
            for (int layer = 1; layer < sizes.Length; layer++)
            {
                double bound = 1 / Math.Sqrt(sizes[layer - 1]);
                Parameters.Add(Fill(new[] { copies, sizes[layer - 1], sizes[layer] }, () => Uniform(bound)));
                Parameters.Add(Fill(new[] { copies, 1, sizes[layer] }, () => Uniform(bound)));
            }
        }

        double Uniform(double bound) => bound * ((2 * random.NextDouble()) - 1);

        double Gaussian() => random.NextGaussian();
    }

    /// <summary>
    /// The graph matrix [cause, effect], the attention matrix, and then the weights and biases of the layers of the encoder,
    /// the networks of the latent and of the observed concepts, and the decoders.
    /// </summary>
    public List<Tensor<double>> Parameters { get; }

    /// <summary>The graph matrix, [cause, effect].</summary>
    public double[] Graph => CausalTensorHelpers.ToDoubles(Parameters[0]);

    /// <summary>
    /// Changes the sign of the last weights of the networks of the observed concepts that fall at zero, so that all of them
    /// rise. The changed values are as likely a draw as the original ones. The authors leave the sign to chance, and then a run
    /// ends without any edge now and then.
    /// </summary>
    private void StartRising(int first)
    {
        Tensor<double> enter = Parameters[first], bias = Parameters[first + 1], leave = Parameters[first + 2];
        for (int concept = 0; concept < _concepts; concept++)
        {
            double slope = 0;
            for (int unit = 0; unit < MaskUnits; unit++)
                slope += enter[concept, 0, unit] * Math.Min(1, Math.Exp(bias[concept, 0, unit])) * leave[concept, unit, 0];
            if (slope >= 0) continue;
            for (int unit = 0; unit < MaskUnits; unit++) leave[concept, unit, 0] = -leave[concept, unit, 0];
        }
    }

    /// <summary>Trains on standardized rows.</summary>
    public void Train(double[] rows, int epochs, int batchSize, double learningRate, Random random)
    {
        int n = rows.Length / _concepts;
        var order = Enumerable.Range(0, n).ToArray();
        var first = Parameters.Select(p => new Tensor<double>(p.Shape.ToArray())).ToList();
        var second = Parameters.Select(p => new Tensor<double>(p.Shape.ToArray())).ToList();
        double power1 = 1, power2 = 1;
        for (int epoch = 0; epoch < epochs; epoch++)
        {
            for (int i = n - 1; i > 0; i--)
            {
                int other = random.Next(i + 1);
                (order[i], order[other]) = (order[other], order[i]);
            }

            for (int start = 0; start < n; start += batchSize)
            {
                int size = Math.Min(batchSize, n - start);
                var batch = new double[size * _concepts];
                for (int i = 0; i < size; i++) Array.Copy(rows, order[start + i] * _concepts, batch, i * _concepts, _concepts);
                var noise = Fill(new[] { size, _concepts, ConceptSize }, () => random.NextGaussian());
                var (_, gradients) = LossAndGradients(new Tensor<double>(batch, new[] { size, _concepts }), noise);
                power1 *= Beta1;
                power2 *= Beta2;
                for (int p = 0; p < Parameters.Count; p++)
                {
                    var gradient = gradients[p];
                    first[p] = Mix(first[p], gradient, Beta1);
                    second[p] = Mix(second[p], Engine.TensorSquare(gradient), Beta2);
                    var scale = Engine.TensorAddScalar(
                        Engine.TensorSqrt(Engine.TensorDivideScalar(second[p], 1 - power2)), 1e-8);
                    Parameters[p] = Engine.TensorSubtract(Parameters[p],
                        Engine.TensorMultiplyScalar(Engine.TensorDivide(first[p], scale), learningRate / (1 - power1)));
                }
            }
        }

        static Tensor<double> Mix(Tensor<double> average, Tensor<double> value, double share)
            => Engine.TensorAdd(Engine.TensorMultiplyScalar(average, share), Engine.TensorMultiplyScalar(value, 1 - share));
    }

    /// <summary>The loss of a batch [rows, variables] with the given standard normal noise, and its gradients.</summary>
    internal (double Loss, Tensor<double>[] Gradients) LossAndGradients(Tensor<double> batch, Tensor<double> noise)
    {
        int b = batch.Shape[0], d = _concepts, position = 0;
        using var tape = new GradientTape<double>();
        var graph = Parameters[position++];
        var attention = Parameters[position++];
        var causes = Engine.TensorTranspose(graph);

        // (I - A')^-1. With P its value, P + P (A' - A'_0) P has that value at A = A_0 and also its gradient.
        var difference = Engine.TensorSubtract(_identity, causes);
        var inverse = Inverse(difference);
        var solve = Engine.TensorAdd(inverse, Engine.TensorMatMul(Engine.TensorMatMul(inverse,
            Engine.TensorSubtract(causes, new Tensor<double>(CausalTensorHelpers.ToDoubles(causes), new[] { d, d }))), inverse));

        // The concepts are the first axis from here on: [concept, row, feature].
        var encoded = Network(Engine.Reshape(batch, new[] { 1, b, d }), 3);
        var exogenous = Engine.TensorPermute(Engine.Reshape(encoded, new[] { b, d, ConceptSize }), new[] { 1, 0, 2 });
        var endogenous = Combine(solve, exogenous, ConceptSize);
        var masked = Network(Combine(causes, endogenous, ConceptSize), 2);

        // Attention between the concepts of a row, normalized over the first of them.
        var left = Engine.TensorPermute(endogenous, new[] { 1, 0, 2 });
        var right = Engine.TensorPermute(exogenous, new[] { 1, 0, 2 });
        var projected = Engine.Reshape(
            Engine.TensorMatMul(Engine.Reshape(left, new[] { b * d, ConceptSize }), attention), new[] { b, d, ConceptSize });
        var similarity = Engine.TensorSigmoid(Engine.TensorBatchMatMul(projected, Engine.TensorPermute(right, new[] { 0, 2, 1 })));
        var shares = Engine.TensorPermute(
            Engine.Softmax(Engine.TensorPermute(similarity, new[] { 0, 2, 1 }), -1), new[] { 0, 2, 1 });
        var latent = Engine.TensorAdd(masked, Engine.TensorPermute(Engine.TensorBatchMatMul(shares, right), new[] { 1, 0, 2 }));

        var labels = Engine.Reshape(Engine.TensorTranspose(batch), new[] { d, b, 1 });
        var predicted = Network(Combine(causes, labels, 1), 2);
        var sample = Engine.TensorAdd(latent, Engine.TensorMultiplyScalar(
            Engine.TensorPermute(noise, new[] { 1, 0, 2 }), Math.Sqrt(NoiseVariance)));
        var decoded = Engine.TensorDivideScalar(Engine.ReduceSum(Network(sample, 3), new[] { 0 }, false), d);

        // The prior of each concept has the label as the mean of all its features. All variances are 1.
        var prior = Engine.TensorBroadcastTo(labels, new[] { d, b, ConceptSize });
        var loss = Engine.TensorMultiplyScalar(SumOfSquares(Engine.TensorSubtract(decoded, batch)), 0.5 / (b * d));
        loss = Add(SumOfSquares(exogenous), PriorWeight * 0.5 / b);
        loss = Add(SumOfSquares(Engine.TensorSubtract(endogenous, prior)), 0.5 / b);
        loss = Add(SumOfSquares(Engine.TensorSubtract(latent, prior)), 0.5 / b);
        loss = Add(SumOfSquares(Engine.TensorSubtract(predicted, labels)), 1.0 / (b * d));
        var cycles = Cycles(graph);
        loss = Add(cycles, CycleWeight);
        loss = Add(Engine.TensorMultiply(cycles, cycles), CycleSquareWeight);

        var gradients = tape.ComputeGradients(loss, Parameters.ToArray());
        return (CausalTensorHelpers.ToDoubles(loss)[0], Parameters.Select(p => gradients[p]).ToArray());

        Tensor<double> Add(Tensor<double> term, double weight)
            => Engine.TensorAdd(loss, Engine.TensorMultiplyScalar(term, weight));

        // Copies of a network with their own weights, applied to [copy, row, input], with ELU between the layers.
        Tensor<double> Network(Tensor<double> input, int layers)
        {
            for (int layer = 0; layer < layers; layer++)
            {
                if (layer > 0) input = Engine.ELU(input);
                input = Engine.TensorBatchMatMul(input, Parameters[position++]);
                input = Engine.TensorAdd(input, Engine.TensorBroadcastTo(Parameters[position++], input.Shape.ToArray()));
            }

            return input;
        }

        Tensor<double> Combine(Tensor<double> weights, Tensor<double> concepts, int features)
            => Engine.Reshape(Engine.TensorMatMul(weights, Engine.Reshape(concepts, new[] { d, b * features })),
                new[] { d, b, features });
    }

    private static Tensor<double> SumOfSquares(Tensor<double> values)
        => Engine.ReduceSum(Engine.TensorMultiply(values, values), Enumerable.Range(0, values.Shape.Length).ToArray(), false);

    /// <summary>tr((I + A o A / d)^d) - d, which is zero without cycles.</summary>
    private Tensor<double> Cycles(Tensor<double> graph)
    {
        int d = _concepts;
        var step = Engine.TensorAdd(_identity, Engine.TensorDivideScalar(Engine.TensorMultiply(graph, graph), d));
        Tensor<double>? power = null;
        for (int exponent = d; exponent > 0; exponent >>= 1)
        {
            if ((exponent & 1) == 1) power = power is null ? step : Engine.TensorMatMul(power, step);
            if (exponent > 1) step = Engine.TensorMatMul(step, step);
        }

        var trace = Engine.ReduceSum(Engine.TensorMultiply(power ?? _identity, _identity), new[] { 0, 1 }, false);
        return Engine.TensorAddScalar(trace, -d);
    }

    /// <summary>The inverse as a constant.</summary>
    private Tensor<double> Inverse(Tensor<double> matrix)
    {
        var (solution, info) = LinalgDispatch<double>.SolveEx(
            new Tensor<double>(CausalTensorHelpers.ToDoubles(matrix), new[] { _concepts, _concepts }), _identity);
        if (Engine.TensorCountNonzero(info) > 0)
            throw new InvalidOperationException("CausalVAE's graph matrix has no solution (I - A is singular). Use a smaller learning rate.");
        return new Tensor<double>(CausalTensorHelpers.ToDoubles(solution), new[] { _concepts, _concepts });
    }

    private static Tensor<double> Fill(int[] shape, Func<double> draw)
    {
        var values = new double[shape.Aggregate(1, (a, b) => a * b)];
        for (int k = 0; k < values.Length; k++) values[k] = draw();
        return new Tensor<double>(values, shape);
    }
}
