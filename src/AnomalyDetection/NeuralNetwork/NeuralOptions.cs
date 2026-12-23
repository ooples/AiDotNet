using AiDotNet.Enums;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.NeuralNetwork;

/// <summary>
/// Option checks, scaling and batches shared by the neural detectors.
/// </summary>
internal static class NeuralOptions
{
    /// <summary>A copy of the layer sizes, or of the defaults when null.</summary>
    internal static int[] Sizes(int[]? sizes, int[] defaults, string name)
    {
        var used = (int[])(sizes ?? defaults).Clone();
        if (used.Length == 0 || used.Any(size => size < 1))
        {
            throw new ArgumentOutOfRangeException(name, "Give at least one layer, each with at least 1 unit.");
        }

        return used;
    }

    internal static void Training(int epochs, double learningRate, int batchSize, double dropoutRate, double weightDecay)
    {
        if (epochs < 1) throw new ArgumentOutOfRangeException(nameof(epochs), "Epochs must be at least 1.");
        if (!(learningRate > 0.0 && learningRate <= double.MaxValue))
        {
            throw new ArgumentOutOfRangeException(nameof(learningRate), "The learning rate must be positive.");
        }

        if (batchSize < 1) throw new ArgumentOutOfRangeException(nameof(batchSize), "The batch size must be at least 1.");
        if (!(dropoutRate >= 0.0 && dropoutRate < 1.0))
        {
            throw new ArgumentOutOfRangeException(nameof(dropoutRate), "The dropout rate must be at least 0 and below 1.");
        }

        if (!(weightDecay >= 0.0 && weightDecay <= double.MaxValue))
        {
            throw new ArgumentOutOfRangeException(nameof(weightDecay), "The weight decay must be 0 or more.");
        }
    }

    /// <summary>Refuses softmax, whose units depend on each other.</summary>
    internal static void Elementwise(ActivationFunction activation, string name)
    {
        if (activation == ActivationFunction.Softmax)
        {
            throw new ArgumentException("Softmax ties the units of a layer together. Choose an activation of single units.", name);
        }
    }

    internal static Tensor<T> FiniteRows<T>(Matrix<T> x)
    {
        var rows = AnomalyTensorOps.ToTensor(x);
        AnomalyTensorOps.ToFiniteDoubles(rows, "X");
        return rows;
    }

    /// <summary>
    /// The training means and standard deviations, the latter plus 1e-8 as in PyOD, or zeros and ones without scaling.
    /// </summary>
    internal static (Vector<T> Means, Vector<T> Stds) Scaling<T>(Tensor<T> rows, bool standardize)
    {
        int columns = rows.Shape[1];
        if (!standardize) return (new Vector<T>(columns), Tensor<T>.CreateOnes(new[] { columns }).ToVector());
        var engine = AiDotNetEngine.Current;
        var (std, mean) = engine.TensorStdMean(rows, new[] { 0 }, 0, false);
        return (mean.ToVector(), engine.TensorAddScalar(std, MathHelper.GetNumericOperations<T>().FromDouble(1e-8)).ToVector());
    }

    /// <summary>
    /// The row numbers of every training batch: shuffled anew in each epoch, without an incomplete last batch unless it is
    /// the only one.
    /// </summary>
    internal static IEnumerable<int[]> Batches(int rows, int batchSize, int epochs, Random random)
    {
        var order = Enumerable.Range(0, rows).ToArray();
        int size = Math.Min(rows, batchSize);
        for (int epoch = 0; epoch < epochs; epoch++)
        {
            for (int i = rows - 1; i > 0; i--)
            {
                int j = random.Next(i + 1);
                (order[i], order[j]) = (order[j], order[i]);
            }

            for (int start = 0; start + size <= rows; start += size)
            {
                var batch = new int[size];
                Array.Copy(order, start, batch, 0, size);
                yield return batch;
            }
        }
    }
}
