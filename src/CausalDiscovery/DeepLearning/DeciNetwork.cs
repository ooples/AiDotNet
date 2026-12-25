namespace AiDotNet.CausalDiscovery.DeepLearning;

/// <summary>
/// The structural equations of DECI (Geffner et al. 2022, Eq. 8), f_i(x) = l(u_i, sum_j G_ji z(u_j, x_j)), with Gaussian
/// noise of a learned variance for every variable. The networks l and z are shared by all variables, which their trainable
/// embeddings u tell apart.
/// </summary>
/// <remarks>
/// l and z have two hidden layers with layer normalization and residual connections (Appendix B.2). The parameters are
/// trained with Adam. A batch is divided into equal groups of samples, each with a graph of its own. Its rows are ordered by
/// group, variable and sample.
/// </remarks>
internal sealed class DeciNetwork
{
    private readonly int _variables;
    private readonly List<Parameter> _parameters = new();
    private readonly Parameter _embedding;
    private readonly Parameter _logDeviation;
    private readonly Perceptron _source;
    private readonly Perceptron _target;
    private int _steps;

    public DeciNetwork(int variables, int hidden, Random random)
    {
        _variables = variables;
        _embedding = Add(Normal(variables * variables, 1, random));
        _source = new Perceptron(this, 1, variables, hidden, random);
        _target = new Perceptron(this, variables, 1, hidden, random);
        _logDeviation = Add(new double[variables]);
    }

    /// <summary>Starts Adam afresh, as at the beginning of every inner optimization.</summary>
    public void ResetOptimizer()
    {
        _steps = 0;
        foreach (var parameter in _parameters)
        {
            Array.Clear(parameter.Mean, 0, parameter.Mean.Length);
            Array.Clear(parameter.Square, 0, parameter.Square.Length);
        }
    }

    /// <summary>
    /// The mean negative log-likelihood of a batch (without its constant), after which the parameters take one Adam step.
    /// </summary>
    /// <param name="batch">The samples, [groups x variables x samples of a group].</param>
    /// <param name="graphs">The graph of every group, [groups x variables x variables]: entry [g, i, j] is the edge i -> j of
    /// group g.</param>
    /// <param name="groups">The number of groups.</param>
    /// <param name="learningRate">The step size.</param>
    /// <param name="graphGradient">The gradient of the result with respect to <paramref name="graphs"/>.</param>
    public double Step(double[] batch, double[] graphs, int groups, double learningRate, out double[] graphGradient)
    {
        double loss = Gradients(batch, graphs, groups, out graphGradient);
        _steps++;
        double rate = learningRate * Math.Sqrt(1 - Math.Pow(0.999, _steps)) / (1 - Math.Pow(0.9, _steps));
        foreach (var parameter in _parameters) parameter.Step(rate);
        return loss;
    }

    /// <summary>
    /// The mean negative log-likelihood, sum_i log(sigma_i) + (x_i - f_i)^2 / (2 sigma_i^2), with the gradients of the
    /// parameters.
    /// </summary>
    internal double Gradients(double[] batch, double[] graphs, int groups, out double[] graphGradient)
    {
        int d = _variables, rows = batch.Length, samples = rows / (groups * d), block = samples * d;
        foreach (var parameter in _parameters) Array.Clear(parameter.Gradient, 0, parameter.Gradient.Length);

        var messages = _source.Forward(batch, samples);
        var received = new double[messages.Length];
        for (int g = 0; g < groups; g++)
        {
            for (int i = 0; i < d; i++)
            {
                for (int j = 0; j < d; j++)
                {
                    double edge = graphs[(((g * d) + i) * d) + j];
                    if (edge == 0) continue;
                    int from = ((g * d) + i) * block, to = ((g * d) + j) * block;
                    for (int k = 0; k < block; k++) received[to + k] += edge * messages[from + k];
                }
            }
        }

        var predicted = _target.Forward(received, samples);
        double loss = 0, share = 1.0 / (groups * samples);
        var toPredicted = new double[rows];
        for (int r = 0; r < rows; r++)
        {
            int variable = r / samples % d;
            double logDeviation = _logDeviation.Value[variable], precision = Math.Exp(-2 * logDeviation);
            double difference = predicted[r] - batch[r];
            loss += share * (logDeviation + (0.5 * precision * difference * difference));
            toPredicted[r] = share * precision * difference;
            _logDeviation.Gradient[variable] += share * (1 - (precision * difference * difference));
        }

        var toReceived = _target.Backward(toPredicted, samples);
        var toMessages = new double[messages.Length];
        graphGradient = new double[graphs.Length];
        for (int g = 0; g < groups; g++)
        {
            for (int i = 0; i < d; i++)
            {
                for (int j = 0; j < d; j++)
                {
                    if (i == j) continue;
                    int entry = (((g * d) + i) * d) + j, from = ((g * d) + i) * block, to = ((g * d) + j) * block;
                    double edge = graphs[entry], sum = 0;
                    for (int k = 0; k < block; k++)
                    {
                        sum += toReceived[to + k] * messages[from + k];
                        toMessages[from + k] += edge * toReceived[to + k];
                    }

                    graphGradient[entry] = sum;
                }
            }
        }

        _source.Backward(toMessages, samples);
        return loss;
    }

    /// <summary>The parameters with their gradients, for a check against finite differences.</summary>
    internal IEnumerable<(double[] Value, double[] Gradient)> Parameters => _parameters.Select(p => (p.Value, p.Gradient));

    private Parameter Add(double[] value)
    {
        var parameter = new Parameter(value);
        _parameters.Add(parameter);
        return parameter;
    }

    private static double[] Normal(int length, double deviation, Random random)
    {
        var values = new double[length];
        for (int i = 0; i < length; i++)
            values[i] = deviation * Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble());
        return values;
    }

    /// <summary>a·b, with either factor transposed; the shapes are those before the transposition.</summary>
    private static double[] Product(double[] a, int aColumns, double[] b, int bColumns, bool transposeA = false,
        bool transposeB = false)
    {
        var engine = AiDotNetEngine.Current;
        var left = new Tensor<double>(a, new[] { a.Length / aColumns, aColumns });
        var right = new Tensor<double>(b, new[] { b.Length / bColumns, bColumns });
        return engine.TensorMatMul(transposeA ? engine.TensorTranspose(left) : left,
            transposeB ? engine.TensorTranspose(right) : right).ToArray();
    }

    /// <summary>Trainable values with their gradient and the moments of Adam.</summary>
    private sealed class Parameter
    {
        public Parameter(double[] value)
        {
            Value = value;
            Gradient = new double[value.Length];
            Mean = new double[value.Length];
            Square = new double[value.Length];
        }

        public double[] Value { get; }

        public double[] Gradient { get; }

        public double[] Mean { get; }

        public double[] Square { get; }

        public void Accumulate(double[] gradient)
        {
            for (int i = 0; i < gradient.Length; i++) Gradient[i] += gradient[i];
        }

        public void Step(double rate)
        {
            for (int i = 0; i < Value.Length; i++)
            {
                Mean[i] = (0.9 * Mean[i]) + (0.1 * Gradient[i]);
                Square[i] = (0.999 * Square[i]) + (0.001 * Gradient[i] * Gradient[i]);
                Value[i] -= rate * Mean[i] / (Math.Sqrt(Square[i]) + 1e-8);
            }
        }
    }

    /// <summary>
    /// A network of the concatenation [input, u], with two hidden layers, the second of which adds to the first.
    /// </summary>
    private sealed class Perceptron
    {
        private readonly int _inputs;
        private readonly int _outputs;
        private readonly int _hidden;
        private readonly int _variables;
        private readonly Parameter _embedding;
        private readonly Parameter _inputWeight;
        private readonly Parameter _embeddingWeight;
        private readonly Activation _first;
        private readonly Parameter _hiddenWeight;
        private readonly Activation _second;
        private readonly Parameter _outputWeight;
        private readonly Parameter _outputBias;
        private double[] _input = Array.Empty<double>();
        private double[] _firstLayer = Array.Empty<double>();
        private double[] _sum = Array.Empty<double>();

        public Perceptron(DeciNetwork network, int inputs, int outputs, int hidden, Random random)
        {
            _inputs = inputs;
            _outputs = outputs;
            _hidden = hidden;
            _variables = network._variables;
            _embedding = network._embedding;
            double fan = Math.Sqrt(1.0 / (inputs + _variables));
            _inputWeight = network.Add(Normal(inputs * hidden, fan, random));
            _embeddingWeight = network.Add(Normal(_variables * hidden, fan, random));
            _first = new Activation(network, hidden);
            _hiddenWeight = network.Add(Normal(hidden * hidden, Math.Sqrt(1.0 / hidden), random));
            _second = new Activation(network, hidden);
            _outputWeight = network.Add(Normal(hidden * outputs, Math.Sqrt(1.0 / hidden), random));
            _outputBias = network.Add(new double[outputs]);
        }

        /// <param name="input">[rows x inputs].</param>
        /// <param name="samples">The consecutive rows that belong to the same variable.</param>
        public double[] Forward(double[] input, int samples)
        {
            _input = input;
            var values = Product(input, _inputs, _inputWeight.Value, _hidden);

            // The embedding's part of the first layer is the same for all samples of a variable.
            var offsets = Product(_embedding.Value, _variables, _embeddingWeight.Value, _hidden);
            for (int row = 0, e = 0; e < values.Length; row++)
            {
                int offset = row / samples % _variables * _hidden;
                for (int k = 0; k < _hidden; k++, e++) values[e] += offsets[offset + k];
            }

            _firstLayer = _first.Forward(values);
            _sum = _second.Forward(Product(_firstLayer, _hidden, _hiddenWeight.Value, _hidden));
            for (int e = 0; e < _sum.Length; e++) _sum[e] += _firstLayer[e];
            var output = Product(_sum, _hidden, _outputWeight.Value, _outputs);
            for (int e = 0; e < output.Length; e++) output[e] += _outputBias.Value[e % _outputs];
            return output;
        }

        /// <summary>Adds the gradients of the parameters and returns that of the last input.</summary>
        public double[] Backward(double[] toOutput, int samples)
        {
            _outputWeight.Accumulate(Product(_sum, _hidden, toOutput, _outputs, transposeA: true));
            for (int e = 0; e < toOutput.Length; e++) _outputBias.Gradient[e % _outputs] += toOutput[e];

            var toSum = Product(toOutput, _outputs, _outputWeight.Value, _outputs, transposeB: true);
            var toHidden = _second.Backward(toSum);
            _hiddenWeight.Accumulate(Product(_firstLayer, _hidden, toHidden, _hidden, transposeA: true));

            var toFirst = Product(toHidden, _hidden, _hiddenWeight.Value, _hidden, transposeB: true);
            for (int e = 0; e < toFirst.Length; e++) toFirst[e] += toSum[e];
            var toValues = _first.Backward(toFirst);
            _inputWeight.Accumulate(Product(_input, _inputs, toValues, _hidden, transposeA: true));

            var toOffsets = new double[_variables * _hidden];
            for (int row = 0, e = 0; e < toValues.Length; row++)
            {
                int offset = row / samples % _variables * _hidden;
                for (int k = 0; k < _hidden; k++, e++) toOffsets[offset + k] += toValues[e];
            }

            _embeddingWeight.Accumulate(Product(_embedding.Value, _variables, toOffsets, _hidden, transposeA: true));
            _embedding.Accumulate(Product(toOffsets, _hidden, _embeddingWeight.Value, _hidden, transposeB: true));
            return Product(toValues, _hidden, _inputWeight.Value, _hidden, transposeB: true);
        }
    }

    /// <summary>Layer normalization, whose shift takes the place of the layer's bias, and a leaky ReLU.</summary>
    private sealed class Activation
    {
        private const double LeakySlope = 0.01;

        private readonly int _width;
        private readonly Parameter _scale;
        private readonly Parameter _shift;
        private double[] _normalized = Array.Empty<double>();
        private double[] _deviations = Array.Empty<double>();
        private double[] _output = Array.Empty<double>();

        public Activation(DeciNetwork network, int width)
        {
            _width = width;
            _scale = network.Add(Enumerable.Repeat(1.0, width).ToArray());
            _shift = network.Add(new double[width]);
        }

        public double[] Forward(double[] values)
        {
            int rows = values.Length / _width;
            double[] normalized = _normalized = new double[values.Length], output = _output = new double[values.Length];
            double[] deviations = _deviations = new double[rows], scale = _scale.Value, shift = _shift.Value;
            CpuParallelSettings.ParallelForOrSerial(0, rows, 4L * values.Length, r =>
            {
                int start = r * _width;
                double mean = 0, variance = 0;
                for (int k = 0; k < scale.Length; k++) mean += values[start + k];
                mean /= scale.Length;
                for (int k = 0; k < scale.Length; k++) variance += (values[start + k] - mean) * (values[start + k] - mean);
                double deviation = deviations[r] = Math.Sqrt((variance / scale.Length) + 1e-5), inverse = 1 / deviation;
                for (int k = 0; k < scale.Length; k++)
                {
                    double value = normalized[start + k] = (values[start + k] - mean) * inverse;
                    double activation = (scale[k] * value) + shift[k];
                    output[start + k] = activation > 0 ? activation : LeakySlope * activation;
                }
            });

            return (double[])output.Clone();
        }

        /// <summary>Adds the gradients of the parameters and returns that of the last input.</summary>
        public double[] Backward(double[] toOutput)
        {
            double[] normalized = _normalized, scale = _scale.Value, toScale = _scale.Gradient, toShift = _shift.Gradient;
            var gradient = new double[toOutput.Length];
            for (int r = 0; r < _deviations.Length; r++)
            {
                int start = r * _width;
                double mean = 0, projection = 0;
                for (int k = 0; k < scale.Length; k++)
                {
                    double toActivation = _output[start + k] > 0 ? toOutput[start + k] : LeakySlope * toOutput[start + k];
                    toScale[k] += toActivation * normalized[start + k];
                    toShift[k] += toActivation;
                    double toNormalized = gradient[start + k] = toActivation * scale[k];
                    mean += toNormalized;
                    projection += toNormalized * normalized[start + k];
                }

                double inverse = 1 / _deviations[r];
                mean /= scale.Length;
                projection /= scale.Length;
                for (int k = 0; k < scale.Length; k++)
                    gradient[start + k] = (gradient[start + k] - mean - (normalized[start + k] * projection)) * inverse;
            }

            return gradient;
        }
    }
}
