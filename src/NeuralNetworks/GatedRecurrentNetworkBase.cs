using AiDotNet.Enums;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks.Options;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// What <see cref="LSTMNeuralNetwork{T}"/> and <see cref="GRUNeuralNetwork{T}"/> share: stacked recurrent layers, one
/// output per step or one per sequence, and a last layer that fits the task.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The input is <c>[batch, time, features]</c>, or <c>[time, features]</c> for one sequence. When the architecture's input
/// is one-dimensional and the network gives one output per sequence, a two-dimensional input is a batch of samples with
/// one step each: <c>[batch, features]</c>.
/// </para>
/// <para>
/// The output has probabilities for classification tasks (softmax, or sigmoid for binary and multi-label tasks) and plain
/// values otherwise. With a loss that takes logits, it has logits.
/// </para>
/// </remarks>
public abstract class GatedRecurrentNetworkBase<T> : SequenceModelLayoutBase<T>
{
    private protected GatedRecurrentNetworkBase(
        NeuralNetworkArchitecture<T> architecture, ILossFunction<T>? lossFunction, double maxGradNorm)
        : base(architecture, lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType), maxGradNorm)
    {
    }

    private protected abstract RecurrentNetworkOptions Settings { get; }

    private protected abstract IEnumerable<ILayer<T>> CreateDefaultLayers();

    /// <summary>Whether the layers take the input as given: the caller's own, or those of a file from before release 0.238.0.
    /// Such a generated LSTM begins with an input layer; such a GRU has no recurrent bias or adds its two directions.</summary>
    private bool RunsAsWritten => Architecture.Layers is { Count: > 0 } || (Layers.Count > 0
        && Layers[0] is InputLayer<T> or GRULayer<T> { RecurrentBias: false } or BidirectionalLayer<T> { Concatenates: false });

    /// <summary>
    /// Whether the generated layers end in a softmax, so the output is a probability distribution.
    /// </summary>
    internal bool WritesDistribution => !RunsAsWritten && !TakesLogits(LossFunction)
        && NeuralNetworkHelper<T>.GetDefaultLossFunction(Architecture.TaskType) is CategoricalCrossEntropyLoss<T>;

    private protected static bool TakesLogits(ILossFunction<T> loss)
        => loss is CrossEntropyWithLogitsLoss<T> or BinaryCrossEntropyWithLogitsLoss<T>;

    private protected override int? UnbatchedInputRank => RunsAsWritten ? null : TakesSingleSteps ? 1 : 2;

    private bool TakesSingleSteps => Architecture.InputType == InputType.OneDimensional
        && !LayerHelper<T>.ReturnsSequences(Architecture, Settings);

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers is { Count: > 0 } own)
        {
            Layers.AddRange(own);
            ValidateCustomLayers(Layers);
        }
        else
        {
            Layers.AddRange(CreateDefaultLayers());
        }
    }

    /// <summary>
    /// Gives the generated layers the <c>[batch, time, features]</c> input they are built for.
    /// </summary>
    private Tensor<T> AsSequences(Tensor<T> input)
    {
        if (RunsAsWritten)
        {
            SeparateFinalStates();
            return input;
        }

        return input.Rank switch
        {
            1 => Engine.Reshape(input, [1, 1, input.Shape[0]]),
            2 when TakesSingleSteps => Engine.Reshape(input, [input.Shape[0], 1, input.Shape[1]]),
            2 => Engine.Reshape(input, [1, input.Shape[0], input.Shape[1]]),
            _ => input,
        };
    }

    /// <summary>
    /// The deep GRU of a file from before release 0.238.0 hands its second GRU one final state per sequence. Read as
    /// <c>[time, features]</c> the sequences of a batch would run into each other, in prediction and in training.
    /// </summary>
    private void SeparateFinalStates()
    {
        if (Architecture.Layers is { Count: > 0 }) return;
        GRULayer<T>? previous = null;
        foreach (var gru in Layers.OfType<GRULayer<T>>())
        {
            if (previous is { ReturnsSequences: false }) gru.ReadsOneStepPerSequence = true;
            previous = gru;
        }
    }

    /// <inheritdoc/>
    protected override Tensor<T> PrepareInputForTraining(Tensor<T> input) => AsSequences(input);

    /// <inheritdoc/>
    protected override void OnTrainingStepStarting(Tensor<T> input, Tensor<T> target)
    {
        // A step's sequences do not continue the previous step's. Dropout keeps its counter, or every step would drop
        // the same units.
        foreach (var layer in Layers)
            if (layer is not DropoutLayer<T>) layer.ResetState();
    }

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        SetTrainingMode(false);
        foreach (var layer in Layers) layer.ResetState();

        var sequences = AsSequences(input);
        var output = Accelerate(sequences, () => RunLayers(sequences));

        bool oneSample = !RunsAsWritten && (input.Rank == 1 || (input.Rank == 2 && !TakesSingleSteps));
        if (!oneSample) return output;
        return input.Rank == 1
            ? output.Reshape([output.Length])
            : output.Reshape(output.Shape.ToArray().Skip(1).ToArray());
    }

    private Tensor<T> RunLayers(Tensor<T> sequences)
    {
        var current = sequences;
        for (int i = 0; i < Layers.Count; i++)
        {
            // Only the last step is needed when the next layer reads nothing else.
            if (Layers[i] is LSTMLayer<T> lstm && i + 1 < Layers.Count
                && Layers[i + 1] is LastStepLayer<T> { ReadsLastStepOnly: true }
                    or SequenceTokenSliceLayer<T> { CanConsumeLastHiddenState: true }
                && lstm.TryForwardLastHiddenState(current, out var last))
            {
                current = last;
                i++;
            }
            else
            {
                current = Layers[i].Forward(current);
            }
        }

        return current;
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var recurrent = Layers.Where(layer => layer is LSTMLayer<T> or GRULayer<T> or BidirectionalLayer<T>).ToList();
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "RecurrentLayerCount", recurrent.Count },
                { "RecurrentLayerSizes", recurrent.Select(layer => layer.GetOutputShape()[^1]).ToList() },
                { "TotalLayers", Layers.Count },
                { "TotalParameters", ParameterCount },
                { "InputSize", Architecture.InputSize },
                { "OutputSize", Architecture.OutputSize },
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }
}
