using System.Collections.Generic;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Turns every number of a row into a vector: cosines and sines of the number at learned frequencies, a linear layer and ReLU.
/// </summary>
/// <remarks>
/// <para>
/// Gorishniy, Rubachev and Babenko 2022, "On Embeddings for Numerical Features in Tabular Deep Learning" (the PLR embedding), and its
/// lighter form from Gorishniy et al. 2024 (TabR), where all columns share the linear layer.
/// </para>
/// <para><b>For Beginners:</b> a plain network finds it hard to react sharply to small changes of a number. Waves of different
/// lengths give it a detailed description of where the number lies.</para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[LayerCategory(LayerCategory.Embedding)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerProperty(IsTrainable = true, ChangesShape = true, TestInputShape = "4, 3", TestConstructorArgs = "3, 4, 2")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class PeriodicEmbeddingLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _featureCount;
    private readonly int _frequencyCount;
    private readonly int _embeddingDimension;
    private readonly double _frequencyInitScale;
    private readonly bool _truncateFrequencies;
    private readonly bool _shareLinear;

    [TrainableParameter]
    private readonly Tensor<T> _frequencies;  // [features, frequencies]
    [TrainableParameter]
    private readonly Tensor<T> _weights;      // [2 * frequencies, width], or one such matrix per feature
    [TrainableParameter]
    private readonly Tensor<T> _bias;         // [width], or [features, width]

    /// <summary>Creates the layer.</summary>
    /// <param name="featureCount">How many numbers a row has.</param>
    /// <param name="frequencyCount">How many frequencies each number gets.</param>
    /// <param name="embeddingDimension">The length of each number's vector.</param>
    /// <param name="frequencyInitScale">The standard deviation of the frequencies at the start.</param>
    /// <param name="shareLinear">Whether all numbers share one linear layer, or each has its own.</param>
    /// <param name="truncateFrequencies">Whether starting frequencies beyond three deviations are drawn again.</param>
    public PeriodicEmbeddingLayer(
        [LayerState] int featureCount,
        [LayerState] int frequencyCount = 48,
        [LayerState] int embeddingDimension = 24,
        [LayerState] double frequencyInitScale = 0.01,
        [LayerState] bool shareLinear = true,
        [LayerState] bool truncateFrequencies = false)
        : base(new[] { featureCount }, new[] { featureCount * embeddingDimension })
    {
        if (featureCount <= 0) throw new ArgumentOutOfRangeException(nameof(featureCount));
        if (frequencyCount <= 0) throw new ArgumentOutOfRangeException(nameof(frequencyCount));
        if (embeddingDimension <= 0) throw new ArgumentOutOfRangeException(nameof(embeddingDimension));
        if (!(frequencyInitScale > 0) || double.IsInfinity(frequencyInitScale)) throw new ArgumentOutOfRangeException(nameof(frequencyInitScale));
        _featureCount = featureCount;
        _frequencyCount = frequencyCount;
        _embeddingDimension = embeddingDimension;
        _frequencyInitScale = frequencyInitScale;
        _shareLinear = shareLinear;
        _truncateFrequencies = truncateFrequencies;

        var random = RandomSeed.HasValue ? RandomHelper.CreateSeededRandom(RandomSeed.Value) : RandomHelper.CreateSecureRandom();
        _frequencies = new Tensor<T>(new[] { featureCount, frequencyCount });
        Engine.TensorNormalInPlace(_frequencies, 0.0, frequencyInitScale, random.Next());
        if (truncateFrequencies)
        {
            var values = _frequencies.AsWritableSpan();
            for (int i = 0; i < values.Length; i++)
                while (Math.Abs(NumOps.ToDouble(values[i])) > 3 * frequencyInitScale)
                    values[i] = NumOps.FromDouble(random.NextGaussian() * frequencyInitScale);
        }
        // The start of a linear layer in PyTorch: uniform within 1 / sqrt(inputs).
        double bound = 1.0 / Math.Sqrt(2.0 * frequencyCount);
        _weights = new Tensor<T>(shareLinear
            ? new[] { 2 * frequencyCount, embeddingDimension }
            : new[] { featureCount, 2 * frequencyCount, embeddingDimension });
        _bias = new Tensor<T>(shareLinear ? new[] { embeddingDimension } : new[] { featureCount, embeddingDimension });
        Engine.TensorUniformInPlace(_weights, -bound, bound, random.Next());
        Engine.TensorUniformInPlace(_bias, -bound, bound, random.Next());
        RegisterTrainableParameter(_frequencies, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_weights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_bias, PersistentTensorRole.Biases);
    }

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <inheritdoc/>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 2
            ? null
            : new[]
            {
                new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
                new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_featureCount * _embeddingDimension)),
            };

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        var numbers = input.Rank == 1 ? Engine.Reshape(input, new[] { 1, input.Shape[0] }) : input;
        int rows = numbers.Shape[0], waves = 2 * _frequencyCount;
        var wide = new[] { rows, _featureCount, _frequencyCount };
        var phases = Engine.TensorMultiplyScalar(
            Engine.TensorMultiply(
                Engine.TensorBroadcastTo(Engine.Reshape(numbers, new[] { rows, _featureCount, 1 }), wide),
                Engine.TensorBroadcastTo(Engine.Reshape(_frequencies, new[] { 1, _featureCount, _frequencyCount }), wide)),
            NumOps.FromDouble(2.0 * Math.PI));
        var periodic = Engine.TensorConcatenate(new[] { Engine.TensorCos(phases), Engine.TensorSin(phases) }, axis: 2);
        Tensor<T> vectors;
        if (_shareLinear)
        {
            vectors = Engine.Reshape(
                Engine.TensorMatMul(Engine.Reshape(periodic, new[] { rows * _featureCount, waves }), _weights),
                new[] { rows, _featureCount, _embeddingDimension });
        }
        else
        {
            var byFeature = Engine.BatchMatMul(Engine.TensorPermute(periodic, new[] { 1, 0, 2 }).Contiguous(), _weights);
            vectors = Engine.TensorPermute(byFeature, new[] { 1, 0, 2 }).Contiguous();
        }
        var bias = Engine.Reshape(_bias, new[] { 1, _shareLinear ? 1 : _featureCount, _embeddingDimension });
        vectors = Engine.ReLU(Engine.TensorAdd(vectors, Engine.TensorBroadcastTo(bias, vectors._shape)));
        return Engine.Reshape(vectors, new[] { rows, _featureCount * _embeddingDimension });
    }

    /// <inheritdoc/>
    public override void ResetState()
    {
    }
}
