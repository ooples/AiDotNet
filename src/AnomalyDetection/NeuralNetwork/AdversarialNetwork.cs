using AiDotNet.Enums;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.NeuralNetwork;

/// <summary>
/// The generator and the discriminator of AnoGAN, their training, and the search for the code that best reproduces a row
/// (Schlegl et al., 2017). The discriminator's last layer gives the logit of "real".
/// </summary>
internal sealed class AdversarialNetwork<T>
{
    private readonly DenseNetwork<T> _generator;
    private readonly DenseNetwork<T> _discriminator;
    private readonly int _latentDim;
    // Dropout also acts on both networks' inputs, which their blocks cannot hold
    private readonly double _inputDropout;

    private AdversarialNetwork(DenseBlock[][] blocks, DenseNetwork<T> generator, DenseNetwork<T> discriminator, double inputDropout)
    {
        _generator = generator;
        _discriminator = discriminator;
        _latentDim = blocks[0][0].Inputs;
        _inputDropout = inputDropout;
    }

    /// <summary>The blocks of the generator and the discriminator. Dropout acts before every layer but the last.</summary>
    internal static DenseBlock[][] Blocks(int columns, int latentDim, int[] generatorSizes, int[] discriminatorSizes,
        ActivationFunction activation, ActivationFunction outputActivation, double dropoutRate)
    {
        DenseBlock[] Chain(int inputs, int[] hidden, int outputs, ActivationFunction last)
        {
            var chain = new DenseBlock[hidden.Length + 1];
            for (int i = 0; i < hidden.Length; i++)
            {
                chain[i] = new DenseBlock(i == 0 ? inputs : hidden[i - 1], hidden[i], activation,
                    dropoutRate: i < hidden.Length - 1 ? dropoutRate : 0.0);
            }

            chain[hidden.Length] = new DenseBlock(hidden[hidden.Length - 1], outputs, last);
            return chain;
        }

        return new[]
        {
            Chain(latentDim, generatorSizes, columns, outputActivation),
            Chain(columns, discriminatorSizes, 1, ActivationFunction.Identity),
        };
    }

    internal static AdversarialNetwork<T> Create(DenseBlock[][] blocks, double inputDropout, Random random)
        => new(blocks, DenseNetwork<T>.Create(blocks[0], random), DenseNetwork<T>.Create(blocks[1], random), inputDropout);

    internal static AdversarialNetwork<T> Restore(DenseBlock[][] blocks, Vector<T> parameters)
    {
        int count = blocks[0].Sum(b => b.ParameterCount);
        return new AdversarialNetwork<T>(blocks,
            DenseNetwork<T>.Restore(blocks[0], parameters.GetSubVector(0, count), new Vector<T>(0)),
            DenseNetwork<T>.Restore(blocks[1], parameters.GetSubVector(count, parameters.Length - count), new Vector<T>(0)), 0.0);
    }

    internal Vector<T> Parameters => Vector<T>.Concatenate(_generator.Parameters, _discriminator.Parameters);

    /// <summary>
    /// One Adam step of the discriminator on a batch and as many generated rows, then one of the generator, which learns to
    /// make the discriminator call its rows real. Both losses are cross-entropies.
    /// </summary>
    /// <param name="rows">The batch.</param>
    /// <param name="codes">The generator's inputs, one row per generated row.</param>
    /// <param name="random">Draws the dropped units.</param>
    /// <param name="realLabel">What the discriminator should answer for real rows; below 1 it stays less certain.</param>
    /// <param name="learningRate">Adam's learning rate.</param>
    /// <param name="firstDecay">Adam's decay of the mean gradient.</param>
    internal (double Discriminator, double Generator) Train(Tensor<T> rows, Tensor<T> codes, Random random, double realLabel,
        double learningRate, double firstDecay)
    {
        var generated = _generator.Forward(DropInputs(codes, random, out _), random, out var generatorPass);
        double discriminatorLoss = 0.0;
        foreach (var (input, label) in new[] { (rows, realLabel), (generated, 0.0) })
        {
            var logits = _discriminator.Forward(DropInputs(input, random, out _), random, out var pass);
            var (loss, gradient) = CrossEntropy(logits, label);
            discriminatorLoss += loss;
            _discriminator.Backward(pass, gradient);
        }

        _discriminator.Step(learningRate, 0.0, firstDecay);

        var answer = _discriminator.Forward(DropInputs(generated, random, out var mask), random, out var answerPass);
        var (generatorLoss, answerGradient) = CrossEntropy(answer, 1.0);
        var towards = _discriminator.Backward(answerPass, answerGradient, collect: false);
        if (mask is not null) towards = AiDotNetEngine.Current.TensorMultiply(towards, mask);
        _generator.Backward(generatorPass, towards);
        _generator.Step(learningRate, 0.0, firstDecay);
        return (discriminatorLoss, generatorLoss);
    }

    /// <summary>
    /// The anomaly score of every row (equations 5 and 6): Adam moves each starting code towards reproducing the row, and the
    /// loss after the last step, the smallest over the starting codes, is the score. Rows do not influence each other.
    /// </summary>
    /// <param name="rows">The rows to score.</param>
    /// <param name="starts">The starting codes, one after the other.</param>
    /// <param name="steps">Steps of the search.</param>
    /// <param name="learningRate">Adam's learning rate for the code.</param>
    /// <param name="discriminationWeight">Weight of the difference in the discriminator's features; the rest weights the residual.</param>
    /// <param name="featureLayer">The discriminator's hidden layer, counted from 1, whose output is the features.</param>
    internal double[] Search(Tensor<T> rows, double[] starts, int steps, double learningRate, double discriminationWeight, int featureLayer)
    {
        int count = rows.Shape[0];
        int columns = rows.Shape[1];
        int restarts = starts.Length / _latentDim;
        int total = count * restarts;
        double[] repeated = new double[total * columns];
        double[] codes = new double[total * _latentDim];
        double[] x = AnomalyTensorOps.ToDoubles(rows);
        for (int i = 0; i < total; i++)
        {
            Array.Copy(x, i / restarts * columns, repeated, i * columns, columns);
            Array.Copy(starts, i % restarts * _latentDim, codes, i * _latentDim, _latentDim);
        }

        double[] features = AnomalyTensorOps.ToDoubles(_discriminator.Forward(
            AnomalyTensorOps.FromDoubles<T>(repeated, total, columns), featureLayer));
        double[] first = new double[codes.Length];
        double[] second = new double[codes.Length];
        for (int step = 1; step <= steps; step++)
        {
            var generated = _generator.Forward(Codes(codes, total), out var generatorPass);
            var described = _discriminator.Forward(generated, out var pass, featureLayer);
            var towards = _discriminator.Backward(pass, Signs(described, features, discriminationWeight), collect: false, featureLayer);
            towards = AiDotNetEngine.Current.TensorAdd(towards, Signs(generated, repeated, 1.0 - discriminationWeight));
            double[] slope = AnomalyTensorOps.ToDoubles(_generator.Backward(generatorPass, towards, collect: false));
            double rate = learningRate / (1.0 - Math.Pow(0.9, step));
            double correction = Math.Sqrt(1.0 - Math.Pow(0.999, step));
            for (int i = 0; i < codes.Length; i++)
            {
                first[i] = 0.9 * first[i] + 0.1 * slope[i];
                second[i] = 0.999 * second[i] + 0.001 * slope[i] * slope[i];
                codes[i] -= rate * first[i] / (Math.Sqrt(second[i]) / correction + 1e-8);
            }
        }

        var found = _generator.Forward(Codes(codes, total));
        double[] residual = Distances(AnomalyTensorOps.ToDoubles(found), repeated, total);
        double[] discrimination = Distances(AnomalyTensorOps.ToDoubles(_discriminator.Forward(found, featureLayer)), features, total);
        var scores = new double[count];
        for (int r = 0; r < count; r++)
        {
            scores[r] = double.PositiveInfinity;
            for (int i = r * restarts; i < (r + 1) * restarts; i++)
            {
                scores[r] = Math.Min(scores[r], (1.0 - discriminationWeight) * residual[i] + discriminationWeight * discrimination[i]);
            }
        }

        return scores;
    }

    private Tensor<T> Codes(double[] codes, int count) => AnomalyTensorOps.FromDoubles<T>(codes, count, _latentDim);

    // The gradient of the weighted sum of absolute differences
    private static Tensor<T> Signs(Tensor<T> values, double[] targets, double weight)
    {
        double[] differences = AnomalyTensorOps.ToDoubles(values);
        for (int i = 0; i < differences.Length; i++) differences[i] = weight * (differences[i].CompareTo(targets[i]) switch { > 0 => 1.0, < 0 => -1.0, _ => 0.0 });
        return AnomalyTensorOps.FromDoubles<T>(differences, values.Shape[0], values.Shape[1]);
    }

    private static double[] Distances(double[] values, double[] targets, int rows)
    {
        int columns = values.Length / rows;
        var sums = new double[rows];
        for (int i = 0; i < values.Length; i++) sums[i / columns] += Math.Abs(values[i] - targets[i]);
        return sums;
    }

    // The mean cross-entropy between a label and the sigmoid of the logits, and its gradient for the logits
    internal static (double Loss, Tensor<T> Gradient) CrossEntropy(Tensor<T> logits, double label)
    {
        double[] values = AnomalyTensorOps.ToDoubles(logits);
        double loss = 0.0;
        for (int i = 0; i < values.Length; i++)
        {
            double logit = values[i];
            loss += Math.Max(logit, 0.0) - logit * label + Math.Log(1.0 + Math.Exp(-Math.Abs(logit)));
            values[i] = (1.0 / (1.0 + Math.Exp(-logit)) - label) / values.Length;
        }

        return (loss / values.Length, AnomalyTensorOps.FromDoubles<T>(values, values.Length, 1));
    }

    private Tensor<T> DropInputs(Tensor<T> rows, Random random, out Tensor<T>? mask)
    {
        mask = _inputDropout > 0.0 ? DenseNetwork<T>.DropoutMask(rows.Shape[0], rows.Shape[1], _inputDropout, random) : null;
        return mask is null ? rows : AiDotNetEngine.Current.TensorMultiply(rows, mask);
    }
}
