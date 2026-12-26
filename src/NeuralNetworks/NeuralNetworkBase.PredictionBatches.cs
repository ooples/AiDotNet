using AiDotNet.ActivationFunctions;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;

namespace AiDotNet.NeuralNetworks;

// Predict answers many rows in batches, like Keras' Model.predict: every layer then holds the activations of one batch
// instead of the whole input. Only a network whose rows are known not to influence each other in inference is split.
public abstract partial class NeuralNetworkBase<T>
{
    /// <summary>
    /// Rows <see cref="Predict(Tensor{T})"/> answers at once unless the network was trained on larger batches: the default
    /// of Keras' <c>Model.predict</c>.
    /// </summary>
    internal const int DefaultPredictionBatchSize = 32;

    // Layers that compute each row from that row alone, whatever its axes mean. Matched by exact type: a subclass may do
    // something else, and a layer that isn't listed keeps its network's predictions in one pass.
    private static readonly HashSet<Type> s_rowLayers =
    [
        typeof(DenseLayer<T>), typeof(FullyConnectedLayer<T>), typeof(FeedForwardLayer<T>), typeof(ActivationLayer<T>),
        typeof(DropoutLayer<T>), typeof(GaussianNoiseLayer<T>), typeof(InputLayer<T>), typeof(BatchNormalizationLayer<T>),
        typeof(LayerNormalizationLayer<T>),
    ];

    // Layers that read a rank-3 input as one picture [C, H, W], so a row needs its three axes for the first to be the batch.
    private static readonly HashSet<Type> s_pictureLayers =
    [
        typeof(ConvolutionalLayer<T>), typeof(DilatedConvolutionalLayer<T>), typeof(DepthwiseSeparableConvolutionalLayer<T>),
        typeof(MaxPoolingLayer<T>), typeof(AveragePoolingLayer<T>), typeof(PoolingLayer<T>),
        typeof(AdaptiveAveragePoolingLayer<T>), typeof(GroupNormalizationLayer<T>), typeof(BasicBlock<T>),
        typeof(BottleneckBlock<T>), typeof(DenseBlock<T>), typeof(TransitionLayer<T>), typeof(InvertedResidualBlock<T>),
    ];

    // Vector activations that work along the last axis or on each value.
    private static readonly HashSet<Type> s_rowVectorActivations =
    [
        typeof(SoftmaxActivation<T>), typeof(LogSoftmaxActivation<T>), typeof(IdentityActivation<T>), typeof(ReLUActivation<T>),
        typeof(LeakyReLUActivation<T>), typeof(SigmoidActivation<T>), typeof(TanhActivation<T>), typeof(GELUActivation<T>),
    ];

    // The network whose caller has already chosen the batch size on this thread.
    [ThreadStatic] private static NeuralNetworkBase<T>? t_batchSizeChosenFor;

    private int _largestTrainedBatch;

    /// <summary>Records the rows of a batch whose training step succeeded: one that ran out of memory shows no size that fits.</summary>
    private void NoteTrainedBatch(Tensor<T> input)
    {
        if (input is null || input.Rank < 2 || input.Shape[0] <= Math.Max(DefaultPredictionBatchSize, _largestTrainedBatch)) return;
        if (input.Rank == GetExpectedUnbatchedInputRank() + 1 && !IsOneSample(input)) _largestTrainedBatch = input.Shape[0];
    }

    private readonly struct ChosenBatchSize : IDisposable
    {
        private readonly NeuralNetworkBase<T>? _previous;

        internal ChosenBatchSize(NeuralNetworkBase<T> network)
        {
            _previous = t_batchSizeChosenFor;
            t_batchSizeChosenFor = network;
        }

        public void Dispose() => t_batchSizeChosenFor = _previous;
    }

    /// <summary><see cref="Predict(Tensor{T})"/> in one pass, for a caller that chose or measures the batch size.</summary>
    internal Tensor<T> PredictAsOneBatch(Tensor<T> input)
    {
        using var chosen = new ChosenBatchSize(this);
        return Predict(input);
    }

    /// <summary>
    /// The rows per batch <paramref name="input"/> is predicted in, or null when it takes one pass: it fits one batch, its
    /// first axis isn't known to be the batch, its rows may influence each other, the model chooses its next step from
    /// computed values, or something records this forward.
    /// </summary>
    internal int? PredictionBatchRows(Tensor<T> input)
    {
        int rows = Math.Max(DefaultPredictionBatchSize, _largestTrainedBatch);
        if (input is null || input.Rank < 2 || input.Shape[0] <= rows) return null;
        // How long the answer gets can depend on all rows together, and answers of different lengths don't join.
        if (ChoosesNextStepWhilePredicting) return null;
        if (ReferenceEquals(t_batchSizeChosenFor, this) || ReferenceEquals(t_callerArena.Owner, this)
            || AuxiliaryInput is not null || t_differentiablePredict || GradientRecording.IsRecording<T>()
            || GraphMode.IsActive || GraphCaptureCompatibility.IsActive || Graph.LayerForwardObserver<T>.Current is not null)
            return null;

        // A model that assembles its layers lazily does so here, as in the prediction itself.
        RequireArchitectureAgreesWithInput();
        EnsureParametersReady();
        int sampleRank = GetExpectedUnbatchedInputRank();
        if (sampleRank < 1 || input.Rank != sampleRank + 1 || IsOneSample(input)) return null;
        return RowsPredictIndependently(sampleRank) ? rows : null;
    }

    /// <summary>
    /// <paramref name="predict"/> on every batch of <paramref name="rows"/> rows, concatenated. The caller of a prediction
    /// owns its result, so each batch's is released here.
    /// </summary>
    /// <param name="first">The answer for the first batch when it is already known. It is released too.</param>
    internal static Tensor<T> PredictBatches(Tensor<T> input, int rows, Func<Tensor<T>, Tensor<T>> predict, Tensor<T>? first = null)
    {
        int count = input.Shape[0];
        var outputs = new List<Tensor<T>>((count + rows - 1) / rows);
        try
        {
            if (first is not null) outputs.Add(first);
            for (int start = first is null ? 0 : rows; start < count; start += rows)
                outputs.Add(KeepPastNextBatch(predict(SliceAlongAxis0(input, start, Math.Min(start + rows, count)))));
            return Tensor<T>.Concatenate(outputs.ToArray(), axis: 0);
        }
        finally
        {
            foreach (var output in outputs) output.Dispose();
        }
    }

    // With the scratch path on, a layer writes every answer into one buffer, so the next batch would overwrite this one.
    private static Tensor<T> KeepPastNextBatch(Tensor<T> output) => ForwardScratchGate.Enabled ? output.Clone() : output;

    /// <summary>
    /// Whether inference computes each row of a batch from that row alone. False unless it is known: a model with a forward
    /// of its own says so by overriding this.
    /// </summary>
    /// <param name="sampleRank">The number of axes of one row.</param>
    private protected virtual bool RowsPredictIndependently(int sampleRank)
        => InferenceForwardIsLayerChain && LayersKeepRowsApart(sampleRank);

    /// <summary>
    /// Whether a dense layer holds int8 weights: it uses them for small batches only, so the batch size changes the answer.
    /// </summary>
    private protected bool HasBatchSizeDependentWeights()
        => Layers.Any(layer => layer is DenseLayer<T> { HasCachedQ8Weights: true });

    /// <summary>Whether running <see cref="Layers"/> in order computes each row from that row alone.</summary>
    private protected bool LayersKeepRowsApart(int sampleRank)
    {
        if (Layers.Count == 0) return false;
        int axes = sampleRank;
        foreach (var layer in Layers)
            if (!KeepsRowsApart(layer, ref axes)) return false;
        return true;
    }

    // axes: how many axes one row has where the layer runs.
    private static bool KeepsRowsApart(ILayer<T> layer, ref int axes)
    {
        if (layer is not LayerBase<T> known || !ActivationKeepsRowsApart(known)) return false;
        var type = layer.GetType();
        if (s_rowLayers.Contains(type)) return layer is not DenseLayer<T> { HasCachedQ8Weights: true };
        if (s_pictureLayers.Contains(type)) return axes >= 3;

        switch (layer)
        {
            case FlattenLayer<T> when type == typeof(FlattenLayer<T>):
                axes = 1;
                return true;
            case ReshapeLayer<T> when type == typeof(ReshapeLayer<T>):
                axes = known.GetOutputShape().Length;
                return true;
            case GlobalPoolingLayer<T> when type == typeof(GlobalPoolingLayer<T>):
                if (axes < 3) axes = 1;
                return true;
            case EmbeddingLayer<T> when type == typeof(EmbeddingLayer<T>):
                axes = 2;
                return true;
            // Without a token axis of its own, a row would be read as one token of a single sequence.
            case PositionalEncodingLayer<T> when type == typeof(PositionalEncodingLayer<T>):
                return axes >= 2;
            case MultiHeadAttentionLayer<T> attention when type == typeof(MultiHeadAttentionLayer<T>):
                return axes >= 2 && attention.QkvTransform is null && attention.AdditiveAttentionMask is null
                    && attention.DeStationaryTau is null && attention.DeStationaryDelta is null
                    && attention.AdditiveLogitBias is null;
            case TransformerEncoderBlock<T> block when type == typeof(TransformerEncoderBlock<T>):
                if (axes < 2) return false;
                foreach (var part in block.GetSubLayers())
                {
                    int partAxes = axes;
                    if (!KeepsRowsApart(part, ref partAxes)) return false;
                }

                return true;
            default:
                return false;
        }
    }

    private static bool ActivationKeepsRowsApart(LayerBase<T> layer)
    {
        // A caller's own activation may do anything; these two draw random numbers for the whole batch.
        if (layer.ScalarActivation is { } scalar
            && (scalar.GetType().Assembly != typeof(NeuralNetworkBase<T>).Assembly
                || scalar is GumbelSoftmaxActivation<T> or RReLUActivation<T>))
            return false;
        return layer.VectorActivation is not { } vector || s_rowVectorActivations.Contains(vector.GetType());
    }
}
