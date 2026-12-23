using AiDotNet.Enums;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.NeuralNetwork;

/// <summary>
/// The two networks of DAGMM: an autoencoder, and an estimation network that predicts mixture memberships from a row's code,
/// the relative distance to its reconstruction and the cosine similarity with it.
/// </summary>
internal sealed class MixtureNetwork<T>
{
    // Smallest length a row is divided by
    private const double SmallestLength = 1e-8;

    // Encoder, decoder, estimation network
    private readonly DenseNetwork<T>[] _parts;
    private readonly int _latentDim;
    private readonly int _components;

    private MixtureNetwork(DenseBlock[][] blocks, DenseNetwork<T>[] parts)
    {
        _parts = parts;
        _latentDim = blocks[0][blocks[0].Length - 1].Outputs;
        _components = blocks[2][blocks[2].Length - 1].Outputs;
    }

    /// <summary>The blocks of the three parts. The decoder mirrors the encoder.</summary>
    internal static DenseBlock[][] Blocks(int columns, int[] hiddenSizes, int latentDim, int[] estimationSizes, int components,
        ActivationFunction activation, double dropoutRate)
    {
        DenseBlock[] Chain(int[] sizes, double dropout)
        {
            var chain = new DenseBlock[sizes.Length - 1];
            for (int i = 0; i < chain.Length; i++)
            {
                chain[i] = i < chain.Length - 1
                    ? new DenseBlock(sizes[i], sizes[i + 1], activation, dropoutRate: dropout)
                    : new DenseBlock(sizes[i], sizes[i + 1]);
            }

            return chain;
        }

        int[] encoder = new[] { columns }.Concat(hiddenSizes).Concat(new[] { latentDim }).ToArray();
        int[] estimation = new[] { latentDim + 2 }.Concat(estimationSizes).Concat(new[] { components }).ToArray();
        return new[] { Chain(encoder, 0.0), Chain(Enumerable.Reverse(encoder).ToArray(), 0.0), Chain(estimation, dropoutRate) };
    }

    internal static MixtureNetwork<T> Create(DenseBlock[][] blocks, Random random)
        => new(blocks, blocks.Select(b => DenseNetwork<T>.Create(b, random)).ToArray());

    internal static MixtureNetwork<T> Restore(DenseBlock[][] blocks, Vector<T> parameters)
    {
        int next = 0;
        var parts = new DenseNetwork<T>[blocks.Length];
        for (int i = 0; i < blocks.Length; i++)
        {
            int count = blocks[i].Sum(b => b.ParameterCount);
            parts[i] = DenseNetwork<T>.Restore(blocks[i], parameters.GetSubVector(next, count), new Vector<T>(0));
            next += count;
        }

        return new MixtureNetwork<T>(blocks, parts);
    }

    internal Vector<T> Parameters => Vector<T>.Concatenate(_parts.Select(p => p.Parameters).ToArray());

    /// <summary>The features the mixture models: the code, the relative distance and the cosine similarity of every row.</summary>
    internal double[] Features(Tensor<T> rows)
    {
        var code = _parts[0].Forward(rows);
        return Features(AnomalyTensorOps.ToDoubles(rows), AnomalyTensorOps.ToDoubles(code),
            AnomalyTensorOps.ToDoubles(_parts[1].Forward(code)), rows.Shape[0]);
    }

    /// <summary>The memberships of rows of features.</summary>
    internal double[] Memberships(double[] features)
        => Softmax(AnomalyTensorOps.ToDoubles(_parts[2].Forward(
            AnomalyTensorOps.FromDoubles<T>(features, features.Length / (_latentDim + 2), _latentDim + 2))));

    /// <summary>
    /// One Adam step on a batch for the paper's objective (equation 7): the mean squared distance to the reconstruction, plus
    /// the weighted mean energy, plus the weighted penalty on small variances. All parts are trained together.
    /// </summary>
    /// <returns>The objective before the step.</returns>
    internal double Train(Tensor<T> batch, Random random, double energyWeight, double covariancePenalty, double regularization,
        double learningRate, double weightDecay)
    {
        int count = batch.Shape[0];
        int columns = batch.Shape[1];
        int width = _latentDim + 2;
        var code = _parts[0].Forward(batch, random, out var encoderPass);
        var output = _parts[1].Forward(code, random, out var decoderPass);
        double[] x = AnomalyTensorOps.ToDoubles(batch);
        double[] y = AnomalyTensorOps.ToDoubles(output);
        double[] features = Features(x, AnomalyTensorOps.ToDoubles(code), y, count);
        var logits = _parts[2].Forward(AnomalyTensorOps.FromDoubles<T>(features, count, width), random, out var estimationPass);
        double[] memberships = Softmax(AnomalyTensorOps.ToDoubles(logits));

        var featureGradient = new double[features.Length];
        var membershipGradient = new double[memberships.Length];
        double loss = MixtureEnergy.Fit(features, memberships, _components, regularization)
            .Loss(features, memberships, regularization, energyWeight, covariancePenalty, featureGradient, membershipGradient);

        for (int i = 0; i < count; i++)
        {
            double mean = 0.0;
            for (int k = i * _components; k < (i + 1) * _components; k++) mean += memberships[k] * membershipGradient[k];
            for (int k = i * _components; k < (i + 1) * _components; k++) membershipGradient[k] = memberships[k] * (membershipGradient[k] - mean);
        }

        double[] throughMemberships = AnomalyTensorOps.ToDoubles(_parts[2].Backward(estimationPass,
            AnomalyTensorOps.FromDoubles<T>(membershipGradient, count, _components)));
        for (int i = 0; i < features.Length; i++) featureGradient[i] += throughMemberships[i];

        var outputGradient = new double[y.Length];
        var codeGradient = new double[count * _latentDim];
        for (int i = 0; i < count; i++)
        {
            Array.Copy(featureGradient, i * width, codeGradient, i * _latentDim, _latentDim);
            double byDistance = featureGradient[i * width + _latentDim];
            double bySimilarity = featureGradient[i * width + _latentDim + 1];
            var (distance, rowLength, outputLength, _) = Lengths(x, y, i, columns);
            double similarity = features[i * width + _latentDim + 1];
            loss += distance * distance / count;
            double fromDifference = 2.0 / count + (distance > 0.0 ? byDistance / (distance * rowLength) : 0.0);
            double fromRow = bySimilarity / (rowLength * outputLength);
            double fromOutput = outputLength > SmallestLength ? bySimilarity * similarity / (outputLength * outputLength) : 0.0;
            for (int j = i * columns; j < (i + 1) * columns; j++)
            {
                outputGradient[j] = fromDifference * (y[j] - x[j]) + fromRow * x[j] - fromOutput * y[j];
            }
        }

        var throughDecoder = _parts[1].Backward(decoderPass, AnomalyTensorOps.FromDoubles<T>(outputGradient, count, columns));
        _parts[0].Backward(encoderPass, AiDotNetEngine.Current.TensorAdd(throughDecoder,
            AnomalyTensorOps.FromDoubles<T>(codeGradient, count, _latentDim)));
        foreach (var part in _parts) part.Step(learningRate, weightDecay);
        return loss;
    }

    private double[] Features(double[] x, double[] code, double[] y, int count)
    {
        int columns = x.Length / count;
        int width = _latentDim + 2;
        var features = new double[count * width];
        for (int i = 0; i < count; i++)
        {
            Array.Copy(code, i * _latentDim, features, i * width, _latentDim);
            var (distance, rowLength, outputLength, product) = Lengths(x, y, i, columns);
            features[i * width + _latentDim] = distance / rowLength;
            features[i * width + _latentDim + 1] = product / (rowLength * outputLength);
        }

        return features;
    }

    private static (double Distance, double RowLength, double OutputLength, double Product) Lengths(double[] x, double[] y,
        int row, int columns)
    {
        double distance = 0.0, rowLength = 0.0, outputLength = 0.0, product = 0.0;
        for (int j = row * columns; j < (row + 1) * columns; j++)
        {
            distance += (x[j] - y[j]) * (x[j] - y[j]);
            rowLength += x[j] * x[j];
            outputLength += y[j] * y[j];
            product += x[j] * y[j];
        }

        return (Math.Sqrt(distance), Math.Max(Math.Sqrt(rowLength), SmallestLength),
            Math.Max(Math.Sqrt(outputLength), SmallestLength), product);
    }

    private double[] Softmax(double[] logits)
    {
        var result = new double[logits.Length];
        for (int start = 0; start < logits.Length; start += _components)
        {
            double largest = double.NegativeInfinity;
            for (int k = start; k < start + _components; k++) largest = Math.Max(largest, logits[k]);
            double sum = 0.0;
            for (int k = start; k < start + _components; k++) sum += result[k] = Math.Exp(logits[k] - largest);
            for (int k = start; k < start + _components; k++) result[k] /= sum;
        }

        return result;
    }
}
