using AiDotNet.Attributes;
using AiDotNet.Interfaces;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Adds one learned number per vocabulary word to its score: the bias of BERT's masked-language-model head, whose weights are the
/// word embeddings.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class VocabularyBiasLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _vocabularySize;

    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _bias;

    public VocabularyBiasLayer([LayerState] int vocabularySize)
        : base(new[] { vocabularySize }, new[] { vocabularySize })
    {
        if (vocabularySize <= 0) throw new ArgumentOutOfRangeException(nameof(vocabularySize));
        _vocabularySize = vocabularySize;
        _bias = new Tensor<T>(new[] { vocabularySize });
        RegisterTrainableParameter(_bias, PersistentTensorRole.Biases);
    }

    /// <summary>The biases, zero at the start as in BERT.</summary>
    internal Tensor<T> Bias => _bias;

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <inheritdoc/>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 2 ? null :
        [
            new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new(TensorAxis.Features, AxisRelation.Same(TensorAxis.Features)),
        ];

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 2 || input.Shape[1] != _vocabularySize)
            throw new ArgumentException($"Expected [rows, {_vocabularySize}], got [{string.Join(", ", input.Shape.ToArray())}].", nameof(input));
        return Engine.TensorAdd(input, Engine.TensorBroadcastTo(Engine.Reshape(_bias, new[] { 1, _vocabularySize }), input.Shape.ToArray()));
    }

    /// <inheritdoc/>
    public override void ResetState()
    {
    }

    /// <inheritdoc/>
    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        metadata["VocabularySize"] = _vocabularySize.ToString(System.Globalization.CultureInfo.InvariantCulture);
        return metadata;
    }
}
