using AiDotNet.Enums;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.NeuralNetwork;

/// <summary>
/// The networks of GANomaly (Akcay et al., 2018): an encoder, a decoder, a second encoder that encodes the reconstruction, and a
/// discriminator, whose last hidden layer gives the features of the adversarial loss and whose output is the logit of "real".
/// </summary>
internal sealed class ReencodingNetwork<T>
{
    // Below this loss the authors' program starts the discriminator again
    private const double CollapsedLoss = 1e-5;

    // Encoder, decoder, second encoder, discriminator
    private readonly DenseNetwork<T>[] _parts;
    private readonly int _featureBlocks;

    private ReencodingNetwork(DenseBlock[][] blocks, DenseNetwork<T>[] parts)
    {
        _parts = parts;
        _featureBlocks = blocks[3].Length - 1;
    }

    /// <summary>
    /// The blocks of the four parts. The decoder mirrors the encoder. As in the paper, encoders and discriminator use leaky ReLU
    /// and normalize every hidden layer but the first; the decoder uses ReLU and normalizes all of them.
    /// </summary>
    internal static DenseBlock[][] Blocks(int columns, int[] hiddenSizes, int latentDim, ActivationFunction outputActivation,
        double leakySlope, bool batchNormalization)
    {
        DenseBlock[] Chain(int[] sizes, bool decoder, ActivationFunction last)
        {
            var chain = new DenseBlock[sizes.Length - 1];
            for (int i = 0; i < chain.Length; i++)
            {
                chain[i] = i == chain.Length - 1
                    ? new DenseBlock(sizes[i], sizes[i + 1], last)
                    : new DenseBlock(sizes[i], sizes[i + 1], decoder ? ActivationFunction.ReLU : ActivationFunction.LeakyReLU,
                        batchNormalization && (decoder || i > 0), leakySlope: leakySlope);
            }

            return chain;
        }

        int[] encoder = new[] { columns }.Concat(hiddenSizes).Concat(new[] { latentDim }).ToArray();
        int[] discriminator = new[] { columns }.Concat(hiddenSizes).Concat(new[] { 1 }).ToArray();
        return new[]
        {
            Chain(encoder, false, ActivationFunction.Identity),
            Chain(Enumerable.Reverse(encoder).ToArray(), true, outputActivation),
            Chain(encoder, false, ActivationFunction.Identity),
            Chain(discriminator, false, ActivationFunction.Identity),
        };
    }

    internal static ReencodingNetwork<T> Create(DenseBlock[][] blocks, Random random)
        => new(blocks, blocks.Select(b => DenseNetwork<T>.Create(b, random)).ToArray());

    internal static ReencodingNetwork<T> Restore(DenseBlock[][] blocks, Vector<T> parameters, Vector<T> statistics)
    {
        int next = 0;
        int nextStatistic = 0;
        var parts = new DenseNetwork<T>[blocks.Length];
        for (int i = 0; i < blocks.Length; i++)
        {
            int count = blocks[i].Sum(b => b.ParameterCount);
            int statisticCount = blocks[i].Sum(b => b.BatchNormalization ? 2 * b.Outputs : 0);
            parts[i] = DenseNetwork<T>.Restore(blocks[i], parameters.GetSubVector(next, count),
                statisticCount == 0 ? new Vector<T>(0) : statistics.GetSubVector(nextStatistic, statisticCount));
            next += count;
            nextStatistic += statisticCount;
        }

        return new ReencodingNetwork<T>(blocks, parts);
    }

    private static IEngine Engine => AiDotNetEngine.Current;

    internal Vector<T> Parameters => Vector<T>.Concatenate(_parts.Select(p => p.Parameters).ToArray());

    internal Vector<T> Statistics => Vector<T>.Concatenate(_parts.Select(p => p.Statistics).Where(s => s.Length > 0).ToArray());

    /// <summary>The differences between the codes of the rows and those of their reconstructions.</summary>
    internal Tensor<T> CodeDifferences(Tensor<T> rows)
    {
        var code = _parts[0].Forward(rows);
        return Engine.TensorSubtract(code, _parts[2].Forward(_parts[1].Forward(code)));
    }

    /// <summary>
    /// One Adam step of the encoders and the decoder on the paper's equation 4, then one of the discriminator, which learns to
    /// tell the batch from its reconstructions made before the first step. Every loss is a mean over the entries.
    /// </summary>
    /// <param name="batch">The rows.</param>
    /// <param name="random">Draws the discriminator's new weights when it starts again.</param>
    /// <param name="adversarialWeight">Weight of the squared difference between the discriminator's features.</param>
    /// <param name="contextualWeight">Weight of the absolute difference between rows and reconstructions.</param>
    /// <param name="encoderWeight">Weight of the squared difference between the codes.</param>
    /// <param name="learningRate">Adam's learning rate.</param>
    /// <param name="firstDecay">Adam's decay of the mean gradient.</param>
    /// <param name="restartCollapsed">Whether a discriminator that separates the two perfectly starts again.</param>
    internal (double Generator, double Discriminator) Train(Tensor<T> batch, Random random, double adversarialWeight,
        double contextualWeight, double encoderWeight, double learningRate, double firstDecay, bool restartCollapsed)
    {
        var code = _parts[0].Forward(batch, random, out var encoderPass);
        var output = _parts[1].Forward(code, random, out var decoderPass);
        var again = _parts[2].Forward(output, random, out var secondPass);
        var realLogits = _parts[3].Forward(batch, random, out var realPass);
        var fakeLogits = _parts[3].Forward(output, random, out var fakePass);

        // What the last layer of the discriminator reads is the output of its last hidden layer
        var features = Engine.TensorSubtract(fakePass.Inputs[_featureBlocks], realPass.Inputs[_featureBlocks]);
        var residual = Engine.TensorSubtract(output, batch);
        var codes = Engine.TensorSubtract(again, code);
        double generatorLoss = adversarialWeight * Mean(Engine.TensorSquare(features))
            + contextualWeight * Mean(Engine.TensorAbs(residual)) + encoderWeight * Mean(Engine.TensorSquare(codes));

        var codeGradient = Scale(codes, 2.0 * encoderWeight / codes.Length);
        var towards = Engine.TensorAdd(_parts[2].Backward(secondPass, codeGradient),
            Scale(Engine.TensorSign(residual), contextualWeight / residual.Length));
        towards = Engine.TensorAdd(towards, _parts[3].Backward(fakePass, Scale(features, 2.0 * adversarialWeight / features.Length),
            collect: false, _featureBlocks));
        _parts[0].Backward(encoderPass, Engine.TensorSubtract(_parts[1].Backward(decoderPass, towards), codeGradient));
        for (int i = 0; i < 3; i++) _parts[i].Step(learningRate, 0.0, firstDecay);

        var (realLoss, realGradient) = AdversarialNetwork<T>.CrossEntropy(realLogits, 1.0);
        var (fakeLoss, fakeGradient) = AdversarialNetwork<T>.CrossEntropy(fakeLogits, 0.0);
        _parts[3].Backward(realPass, Scale(realGradient, 0.5));
        _parts[3].Backward(fakePass, Scale(fakeGradient, 0.5));
        _parts[3].Step(learningRate, 0.0, firstDecay);
        double discriminatorLoss = 0.5 * (realLoss + fakeLoss);
        if (restartCollapsed && discriminatorLoss < CollapsedLoss) _parts[3].Restart(random);
        return (generatorLoss, discriminatorLoss);
    }

    private static double Mean(Tensor<T> values) => MathHelper.GetNumericOperations<T>().ToDouble(Engine.TensorMean(values));

    private static Tensor<T> Scale(Tensor<T> values, double factor)
        => Engine.TensorMultiplyScalar(values, MathHelper.GetNumericOperations<T>().FromDouble(factor));
}
