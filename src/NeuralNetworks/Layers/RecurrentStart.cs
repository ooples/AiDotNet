using AiDotNet.Helpers;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>The starting weights of PyTorch's recurrent layers.</summary>
internal static class RecurrentStart
{
    /// <summary>
    /// Fills <paramref name="tensor"/> as <c>torch.nn.RNNBase.reset_parameters</c> does for <c>nn.RNN</c>, <c>nn.LSTM</c> and
    /// <c>nn.GRU</c>: uniform within 1 / sqrt(hidden size), whatever the width of the input.
    /// </summary>
    /// <param name="tensor">A weight or bias.</param>
    /// <param name="hiddenSize">The layer's hidden size.</param>
    /// <param name="random">The layer's own generator, so that a seeded layer starts the same way every time.</param>
    /// <param name="draws">How many draws to add up. PyTorch has an input bias and a hidden bias where a layer here has one,
    /// which then starts as the sum of two.</param>
    public static void Fill<T>(Tensor<T> tensor, int hiddenSize, Random random, int draws = 1)
    {
        double bound = 1.0 / Math.Sqrt(hiddenSize);
        ConversionsHelper.FillFromSamples(tensor.AsWritableSpan(), () =>
        {
            double value = 0;
            for (int draw = 0; draw < draws; draw++) value += bound * ((2.0 * random.NextDouble()) - 1.0);
            return value;
        });
    }
}
