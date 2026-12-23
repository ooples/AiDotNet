using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks.Generation;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.NeuralNetworks;

/// <content>
/// The encoder-decoder: an encoder reads the source, a decoder reads the target so far and the encoder's output, and the
/// output layer scores the next step of the target.
/// </content>
public partial class Transformer<T>
{
    /// <summary>The layers of an encoder-decoder by their role. They stand in <c>Layers</c> in this order.</summary>
    private sealed record Stacks(
        IReadOnlyList<ILayer<T>> Encoder,
        ILayer<T> TargetInput,
        IReadOnlyList<ILayer<T>> BeforeBlocks,
        IReadOnlyList<TransformerDecoderBlock<T>> Blocks,
        IReadOnlyList<ILayer<T>> Head);

    private bool IsEncoderDecoder => _transformerArchitecture.IsEncoderDecoder;

    private Stacks SplitLayers()
    {
        int lastEncoder = Layers.FindLastIndex(layer => layer is TransformerEncoderBlock<T>);
        int firstBlock = Layers.FindIndex(layer => layer is TransformerDecoderBlock<T>);
        if (lastEncoder < 0 || firstBlock <= lastEncoder)
            throw new InvalidOperationException("An encoder-decoder needs encoder blocks followed by decoder blocks.");
        int decoder = lastEncoder + 1;
        if (Layers[decoder] is LayerNormalizationLayer<T>) decoder++;
        int blocks = firstBlock;
        while (blocks < Layers.Count && Layers[blocks] is TransformerDecoderBlock<T>) blocks++;
        // Without a target embedding of its own the decoder shares the source's.
        bool shared = Layers[decoder] is PositionalEncodingLayer<T> or DropoutLayer<T> or TransformerDecoderBlock<T>;
        int before = shared ? decoder : decoder + 1;
        // The final softmax is applied by Probabilities, so that generation reads the scores themselves.
        int head = Layers.Count - (Layers[Layers.Count - 1] is ActivationLayer<T> ? 1 : 0);
        return new Stacks(
            Layers.GetRange(0, decoder),
            shared ? Layers[0] : Layers[decoder],
            Layers.GetRange(before, firstBlock - before),
            Layers.GetRange(firstBlock, blocks - firstBlock).Cast<TransformerDecoderBlock<T>>().ToList(),
            Layers.GetRange(blocks, head - blocks));
    }

    private static Tensor<T> Through(IEnumerable<ILayer<T>> layers, Tensor<T> stream)
    {
        foreach (var layer in layers) stream = layer.Forward(stream);
        return stream;
    }

    private static Tensor<T> Encode(Stacks stacks, Tensor<T> source, Tensor<T>? sourceMask)
    {
        var stream = source;
        foreach (var layer in stacks.Encoder)
            stream = sourceMask is not null && layer is TransformerEncoderBlock<T> block ? block.ForwardMasked(stream, sourceMask, null) : layer.Forward(stream);
        return stream;
    }

    // The scores [batch, steps, OutputSize] of every step of a target whose decoder input is known in full.
    private static Tensor<T> Decode(Stacks stacks, Tensor<T> decoderInput, Tensor<T> memory, Tensor<T>? inputMask, Tensor<T>? sourceMask)
    {
        var stream = Through(stacks.BeforeBlocks, stacks.TargetInput.Forward(decoderInput));
        foreach (var block in stacks.Blocks) stream = block.ForwardMasked(stream, memory, inputMask, sourceMask);
        return Through(stacks.Head, stream);
    }

    // ---- Shapes ----

    private int TargetWidth => _transformerArchitecture.OutputSize;

    // Sources are token ids [batch, steps] or features [batch, steps, width]; one sequence may leave the batch axis out.
    private Tensor<T> BatchedSource(Tensor<T> source, out bool single)
    {
        int rank = _transformerArchitecture.VocabularySize > 0 ? 2 : 3;
        single = source.Rank == rank - 1;
        if (!single && source.Rank != rank)
            throw new ArgumentException(
                $"The source must be {(rank == 2 ? "token ids [batch, steps]" : "features [batch, steps, width]")}; got [{Describe(source)}].", nameof(source));
        return single ? Engine.Reshape(source, new[] { 1 }.Concat(source.Shape.ToArray()).ToArray()) : source;
    }

    // Targets that are tokens come as ids [batch, steps] or as distributions [batch, steps, OutputSize]; numbers always as the latter.
    private Tensor<T> BatchedTarget(Tensor<T> target, int batch)
    {
        var shape = target.Shape.ToArray();
        bool distributions = shape.Length >= 2 && shape[shape.Length - 1] == TargetWidth
            && (shape.Length == 3 || !_transformerArchitecture.WritesTokens || batch == 1 && shape[0] != 1);
        int full = distributions ? 3 : 2;
        var batched = shape.Length == full - 1 && batch == 1 ? new[] { 1 }.Concat(shape).ToArray() : shape;
        if (batched.Length != full || batched[0] != batch || batched[1] == 0 || !distributions && !_transformerArchitecture.WritesTokens)
            throw new ArgumentException(
                $"The target must be {(_transformerArchitecture.WritesTokens ? $"token ids [{batch}, steps] or " : "")}[{batch}, steps, {TargetWidth}]; got [{Describe(target)}].",
                nameof(target));
        return Engine.Reshape(target, batched);
    }

    private static string Describe(Tensor<T> tensor) => string.Join(", ", tensor.Shape.ToArray());

    // The target one step later behind the start token, or behind a row of zeros: what the decoder reads at each step.
    private Tensor<T> ShiftRight(Tensor<T> target)
    {
        int batch = target.Shape[0], steps = target.Shape[1];
        if (!_transformerArchitecture.WritesTokens)
        {
            var zeros = new Tensor<T>(new[] { batch, 1, TargetWidth });
            return steps == 1 ? zeros : Engine.TensorConcatenate(new[] { zeros, Engine.TensorNarrow(target, 1, 0, steps - 1) }, 1);
        }
        var start = StartTokens(batch);
        return steps == 1 ? start : Engine.TensorConcatenate(new[] { start, Engine.TensorNarrow(TokenIds(target), 1, 0, steps - 1) }, 1);
    }

    private Tensor<T> StartTokens(int batch) =>
        Tensor<T>.CreateDefault(new[] { batch, 1 }, NumOps.FromDouble(_options.DecoderStartTokenId));

    private Tensor<T> TokenIds(Tensor<T> target) => target.Rank == 2 ? target
        : Engine.Reshape(Engine.TensorArgMax(target, 2).Cast<T>(), new[] { target.Shape[0], target.Shape[1] });

    // 1 for a real token and 0 for padding, or null when nothing marks padding.
    private Tensor<T>? RealTokens(Tensor<T> ids) => _options.PadTokenId is { } pad
        ? Engine.TensorAddScalar(Engine.TensorNegate(Engine.TensorEquals(ids, NumOps.FromDouble(pad))), NumOps.One)
        : null;

    private Tensor<T>? SourceMask(Tensor<T> source)
    {
        if (AttentionMask is { } mask)
        {
            if (mask.Rank == 3)
                throw new InvalidOperationException("An encoder-decoder takes the attention mask of the source's positions, [batch, steps], not of pairs of positions.");
            return PositionMask(mask, source.Shape[0], source.Shape[1]);
        }
        return source.Rank == 2 && _transformerArchitecture.VocabularySize > 0 ? RealTokens(source) : null;
    }

    // ---- Training ----

    /// <inheritdoc/>
    private protected override bool DeclaresTrainingObjectives() => IsEncoderDecoder || AttentionMask is not null;

    /// <inheritdoc/>
    private protected override bool AccumulatesDeclaredObjective => IsEncoderDecoder;

    /// <inheritdoc/>
    /// <remarks>
    /// An encoder-decoder predicts every step of the target from the source and the true steps before it (teacher forcing).
    /// Its input is the source and its target the sequence to write, without the start token.
    /// </remarks>
    protected override IReadOnlyList<Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> target)
    {
        if (!IsEncoderDecoder)
        {
            if (AttentionMask is not { } mask) return null;
            RejectDecoderInput();
            var batched = BatchedSource(input, out _);
            return new[]
            {
                new Training.TrainingObjective<T>(new[] { batched, target, mask }, data =>
                {
                    var output = ForwardForTraining(data[0], data[2]);
                    return ApplyCompositeObjective(LossTensor(output, AlignTargetToOutputShape(output, data[1])), data[0]);
                }),
            };
        }

        var source = BatchedSource(input, out _);
        var goal = BatchedTarget(target, source.Shape[0]);
        int batch = goal.Shape[0], steps = goal.Shape[1], width = TargetWidth, positions = batch * steps;
        bool tokens = _transformerArchitecture.WritesTokens;
        var real = tokens ? RealTokens(TokenIds(goal)) : null;
        EnsureLayerRandomSeedsWired();
        var decoderInput = AuxiliaryInput is { } given ? DecoderInput(given, batch) : ShiftRight(goal);
        if (decoderInput.Shape[1] != steps)
            throw new ArgumentException($"The decoder's input has {decoderInput.Shape[1]} steps and the target {steps}.", nameof(target));
        var dataset = new List<Tensor<T>> { source, decoderInput };
        int Take(Tensor<T>? tensor)
        {
            if (tensor is null) return -1;
            dataset.Add(tensor);
            return dataset.Count - 1;
        }
        int sourceMask = Take(SourceMask(source));
        // The decoder reads padding only behind the real target, where the causal mask hides it from every real step, so it
        // needs no mask of its own.
        var rows = goal.Rank == 3 ? Engine.Reshape(goal, new[] { positions, width }) : OneHot(Engine.Reshape(goal, new[] { positions }), width);
        int weight = -1, scale = -1;
        if (real is not null)
        {
            var kept = Engine.Reshape(real, new[] { positions, 1 });
            double count = NumOps.ToDouble(Engine.TensorSum(kept));
            if (count == 0) throw new ArgumentException("The target holds nothing but padding.", nameof(target));
            var uniform = NumOps.FromDouble(1.0 / width);
            rows = Engine.TensorAdd(Scale(rows, kept),
                Engine.TensorBroadcastTo(Engine.TensorMultiplyScalar(Engine.TensorAddScalar(Engine.TensorNegate(kept), NumOps.One), uniform), rows.Shape.ToArray()));
            weight = Take(kept);
            scale = Take(new Tensor<T>(new[] { NumOps.FromDouble(positions / count), NumOps.FromDouble((positions - count) / count) }, new[] { 2 }));
        }
        int expected = Take(rows);

        return new[]
        {
            new Training.TrainingObjective<T>(dataset, data =>
            {
                var scores = Scores(data[0], data[1], sourceMask < 0 ? null : data[sourceMask]);
                var predicted = Engine.Reshape(TrainingOutput(scores), new[] { positions, width });
                Tensor<T> loss;
                if (weight < 0)
                {
                    loss = LossTensor(predicted, data[expected]);
                }
                else
                {
                    // Every padded row predicts and expects the same constant, so its loss is a constant that is taken off
                    // the mean again: what is left is the mean over the real tokens, for any loss that averages rows.
                    var constant = Tensor<T>.CreateDefault(new[] { 1, width }, NumOps.FromDouble(1.0 / width));
                    var padding = Engine.TensorAddScalar(Engine.TensorNegate(data[weight]), NumOps.One);
                    var filled = Engine.TensorAdd(Scale(predicted, data[weight]),
                        Scale(Engine.TensorBroadcastTo(constant, new[] { positions, width }), padding));
                    var all = LossTensor(filled, data[expected]);
                    var padded = Engine.Reshape(LossTensor(constant, constant), all.Shape.ToArray());
                    loss = Engine.TensorSubtract(
                        Engine.TensorMultiply(all, Engine.Reshape(Engine.TensorNarrow(data[scale], 0, 0, 1), all.Shape.ToArray())),
                        Engine.TensorMultiply(padded, Engine.Reshape(Engine.TensorNarrow(data[scale], 0, 1, 1), all.Shape.ToArray())));
                }
                return ApplyCompositeObjective(loss, data[0]);
            }),
        };
    }

    // The training forward. The decoder is one checkpoint segment, whose input is the encoder's output that every block reads:
    // inside a smaller segment the gradient of that second input would be lost.
    private Tensor<T> Scores(Tensor<T> source, Tensor<T> decoderInput, Tensor<T>? sourceMask)
    {
        var stacks = SplitLayers();
        int segment = TrainingSegmentSize(source);
        if (segment <= 0 || Layers.Count <= segment || !CanUseGradientCheckpointingForCurrentLayerGraph())
            return Decode(stacks, decoderInput, Encode(stacks, source, sourceMask), null, sourceMask);
        var encoder = stacks.Encoder.Select(layer => (Func<Tensor<T>, Tensor<T>>)(stream =>
            sourceMask is not null && layer is TransformerEncoderBlock<T> block ? block.ForwardMasked(stream, sourceMask, null) : layer.Forward(stream))).ToArray();
        var memory = GradientCheckpointing<T>.Checkpoint(encoder, source, segment);
        var decoder = new Func<Tensor<T>, Tensor<T>>[] { encoded => Decode(stacks, decoderInput, encoded, null, sourceMask) };
        return GradientCheckpointing<T>.Checkpoint(decoder, memory, 1);
    }

    private Tensor<T> TeacherForced(Tensor<T> source, Tensor<T> decoderInput)
    {
        EnsureLayerRandomSeedsWired();
        return Scores(source, DecoderInput(decoderInput, source.Shape[0]), SourceMask(source));
    }

    // A decoder input the caller gave: ids [batch, steps] or values [batch, steps, OutputSize], beginning with the start.
    private Tensor<T> DecoderInput(Tensor<T> given, int batch)
    {
        var batched = BatchedTarget(given, batch);
        return _transformerArchitecture.WritesTokens ? TokenIds(batched) : batched;
    }

    private void RejectDecoderInput()
    {
        if (AuxiliaryInput is not null) RequireEncoderDecoder();
    }

    // Each row of [rows, width] times its weight [rows, 1].
    private Tensor<T> Scale(Tensor<T> rows, Tensor<T> weights) =>
        Engine.TensorMultiply(rows, Engine.TensorBroadcastTo(weights, rows.Shape.ToArray()));

    private Tensor<T> LossTensor(Tensor<T> predicted, Tensor<T> expected) => LossFunction is LossFunctionBase<T> loss
        ? loss.ComputeTapeLoss(predicted, expected)
        : throw new NotSupportedException($"{LossFunction.GetType().Name} cannot train this model: it does not derive from LossFunctionBase.");

    private Tensor<T> OneHot(Tensor<T> ids, int classes)
    {
        double low = NumOps.ToDouble(Engine.TensorMinValue(ids)), high = NumOps.ToDouble(Engine.TensorMaxValue(ids));
        if (!(low >= 0 && high < classes))
            throw new ArgumentException($"The target holds a token outside 0 to {classes - 1}.", nameof(ids));
        return Engine.TensorOneHot<T>(ids.Cast<int>(), classes);
    }

    // What the loss reads: probabilities, or the scores for a loss that applies the softmax itself.
    private Tensor<T> TrainingOutput(Tensor<T> scores) =>
        _transformerArchitecture.WritesTokens && !_headEmitsLogits ? Engine.Softmax(scores, scores.Rank - 1) : scores;

    // What a prediction returns: probabilities at the architecture's temperature, or the numbers.
    private Tensor<T> PredictionOutput(Tensor<T> scores)
    {
        if (!_transformerArchitecture.WritesTokens) return scores;
        double temperature = _transformerArchitecture.Temperature;
        return Engine.Softmax(temperature == 1.0 ? scores : Engine.TensorMultiplyScalar(scores, NumOps.FromDouble(1.0 / temperature)), scores.Rank - 1);
    }

    // ---- Prediction ----

    // Predict(source) writes the target step by step; Predict(source, decoderInput) scores every step of a given one.
    private Tensor<T> PredictTarget(Tensor<T> input)
    {
        if (AuxiliaryInput is not { } decoderInput) return WriteTargets(input);
        var source = BatchedSource(input, out _);
        var stacks = SplitLayers();
        var mask = SourceMask(source);
        return PredictionOutput(Decode(stacks, DecoderInput(decoderInput, source.Shape[0]), Encode(stacks, source, mask), null, mask));
    }

    /// <summary>
    /// Writes a target for each source with an encoder-decoder over tokens: the likeliest token at each step, sampling, or beam
    /// search.
    /// </summary>
    /// <param name="source">Token ids <c>[batch, steps]</c>, or features <c>[batch, steps, width]</c>.</param>
    /// <param name="options">
    /// How to write; null takes the likeliest token until the end token or <see cref="Options.TransformerOptions.MaxTargetLength"/>.
    /// Stop texts need a tokenizer and are refused.
    /// </param>
    /// <returns>The token ids for each source, without the start and end tokens.</returns>
    /// <exception cref="InvalidOperationException">The model is not an encoder-decoder over tokens.</exception>
    public IReadOnlyList<int[]> GenerateTokens(Tensor<T> source, TextGenerationOptions? options = null)
    {
        RequireEncoderDecoder();
        if (source is null) throw new ArgumentNullException(nameof(source));
        if (!_transformerArchitecture.WritesTokens)
            throw new InvalidOperationException("This model writes numbers, not tokens. Use Predict.");
        if (options?.StopSequences is { Count: > 0 })
            throw new ArgumentException($"{nameof(TextGenerationOptions)}: {nameof(options.StopSequences)} needs a tokenizer, which this model has none of. Use {nameof(options.StopTokenIds)}.", nameof(options));
        var ends = _options.EndTokenId is { } end ? new[] { end } : Array.Empty<int>();
        var published = new TextGenerationOptions { MaxNewTokens = TargetLimit, Temperature = _transformerArchitecture.Temperature };
        var decoding = TextDecoding.Resolve(options, published, ends, count: 1, room: _transformerArchitecture.MaxSequenceLength, reportsTokens: false);
        return WhileEvaluating(() =>
        {
            var read = BatchedSource(source, out _);
            var mask = SourceMask(read);
            var random = TextGenerator.RandomFor(decoding.Seed);
            var written = new List<int[]>();
            for (int row = 0; row < read.Shape[0]; row++)
            {
                var writer = new TargetWriter(this, Engine.TensorNarrow(read, 0, row, 1), mask is null ? null : Engine.TensorNarrow(mask, 0, row, 1));
                var generator = new TextGenerator(new TokenState(writer, StartTokens(1)), decoding, Array.Empty<int>(), ends, _ => string.Empty, random);
                var sequence = generator.Generate(1, _ => string.Empty)[0];
                written.Add(sequence.EndsWithStopToken ? sequence.Tokens.Take(sequence.Tokens.Length - 1).ToArray() : sequence.Tokens);
            }
            return (IReadOnlyList<int[]>)written;
        });
    }

    private int TargetLimit => _options.MaxTargetLength ?? _transformerArchitecture.MaxSequenceLength;

    private void RequireEncoderDecoder()
    {
        if (!IsEncoderDecoder)
            throw new InvalidOperationException(
                "This model has one stream. Only an encoder-decoder reads a source and a target: encoder and decoder layers, with the task "
                + "Translation, SequenceToSequence, SpeechRecognition or TimeSeriesForecasting.");
    }

    private TResult WhileEvaluating<TResult>(Func<TResult> read)
    {
        EnsureParametersReady();
        bool training = IsTrainingMode;
        if (training) SetTrainingMode(false);
        try
        {
            using var _ = new NoGradScope<T>();
            return read();
        }
        finally
        {
            if (training) SetTrainingMode(true);
        }
    }

    // Writes the targets of a batch of sources step by step, each step the likeliest token or the predicted values. Returns the
    // predictions of the steps, [batch, steps, OutputSize]; a finished row goes on with certain padding.
    private Tensor<T> WriteTargets(Tensor<T> input)
    {
        var source = BatchedSource(input, out bool single);
        int batch = source.Shape[0], width = TargetWidth, limit = TargetLimit;
        bool tokens = _transformerArchitecture.WritesTokens;
        var writer = new TargetWriter(this, source, SourceMask(source));
        var steps = new List<Tensor<T>>();
        var next = tokens ? StartTokens(batch) : new Tensor<T>(new[] { batch, 1, width });
        var finished = new bool[batch];
        int filler = _options.PadTokenId ?? _options.EndTokenId ?? 0;
        while (steps.Count < limit)
        {
            var predicted = PredictionOutput(writer.Next(next));
            if (!tokens)
            {
                steps.Add(predicted);
                next = predicted;
                continue;
            }
            var ids = Engine.TensorArgMax(Engine.Reshape(predicted, new[] { batch, width }), 1).ToArray();
            if (finished.Any(done => done))
            {
                for (int row = 0; row < batch; row++)
                    if (finished[row]) ids[row] = filler;
                var certain = OneHot(new Tensor<T>(ids.Select(id => NumOps.FromDouble(id)).ToArray(), new[] { batch }), width);
                var done = new Tensor<T>(finished.Select(value => value ? NumOps.One : NumOps.Zero).ToArray(), new[] { batch, 1 });
                var open = Engine.TensorAddScalar(Engine.TensorNegate(done), NumOps.One);
                predicted = Engine.Reshape(Engine.TensorAdd(
                    Scale(Engine.Reshape(predicted, new[] { batch, width }), open),
                    Scale(certain, done)), new[] { batch, 1, width });
            }
            steps.Add(predicted);
            for (int row = 0; row < batch; row++) finished[row] |= ids[row] == _options.EndTokenId;
            if (finished.All(done => done)) break;
            next = new Tensor<T>(ids.Select(id => NumOps.FromDouble(id)).ToArray(), new[] { batch, 1 });
        }
        var written = steps.Count == 1 ? steps[0] : Engine.TensorConcatenate(steps.ToArray(), 1);
        return single ? Engine.Reshape(written, new[] { written.Shape[1], width }) : written;
    }

    /// <summary>
    /// The decoder in the middle of a target. It keeps each block's keys and values, so a step reads only the new position; with
    /// a block that cannot keep them it reads the whole target again.
    /// </summary>
    private sealed class TargetWriter
    {
        private readonly Transformer<T> _model;
        private readonly Stacks _stacks;
        private readonly Tensor<T> _encoded;
        private readonly bool _keeps;
        private Tensor<T>? _mask;
        private Tensor<T> _memory;
        private (Tensor<T> Keys, Tensor<T> Values)[] _read;
        private (Tensor<T> Keys, Tensor<T> Values)?[] _written;
        private Tensor<T>? _inputs;
        private int _position;

        public TargetWriter(Transformer<T> model, Tensor<T> source, Tensor<T>? mask)
        {
            _model = model;
            _stacks = model.SplitLayers();
            _mask = mask;
            _encoded = _memory = Encode(_stacks, source, mask);
            _keeps = _stacks.Blocks.All(block => block.SupportsSteps)
                && _stacks.BeforeBlocks.All(layer => layer is PositionalEncodingLayer<T> or DropoutLayer<T>);
            _read = _keeps ? _stacks.Blocks.Select(block => block.ReadMemory(_memory)).ToArray() : Array.Empty<(Tensor<T>, Tensor<T>)>();
            _written = new (Tensor<T>, Tensor<T>)?[_stacks.Blocks.Count];
        }

        private TargetWriter(TargetWriter other, Tensor<int>? rows)
        {
            Tensor<T> Pick(Tensor<T> tensor) => rows is null ? tensor : other._model.Engine.TensorIndexSelect(tensor, rows, 0);
            _model = other._model;
            _stacks = other._stacks;
            _encoded = other._encoded;
            _keeps = other._keeps;
            _position = other._position;
            _mask = other._mask is null ? null : Pick(other._mask);
            _memory = _keeps ? other._memory : Pick(other._memory);
            _read = other._read.Select(part => (Pick(part.Keys), Pick(part.Values))).ToArray();
            _written = other._written.Select(part => part is { } held ? (Pick(held.Keys), Pick(held.Values)) : ((Tensor<T>, Tensor<T>)?)null).ToArray();
            _inputs = other._inputs is null ? null : Pick(other._inputs);
        }

        /// <summary>A copy whose row i continues this one's row <paramref name="rows"/>[i]; null keeps the rows.</summary>
        public TargetWriter Continue(Tensor<int>? rows) => new(this, rows);

        /// <summary>Reads the next decoder input, <c>[batch, 1]</c> or <c>[batch, 1, width]</c>, and scores the step after it.</summary>
        public Tensor<T> Next(Tensor<T> input)
        {
            var engine = _model.Engine;
            if (!_keeps)
            {
                _inputs = _inputs is null ? input : engine.TensorConcatenate(new[] { _inputs, input }, 1);
                var all = Decode(_stacks, _inputs, _memory, null, _mask);
                return engine.TensorNarrow(all, 1, all.Shape[1] - 1, 1);
            }

            var stream = _stacks.TargetInput.Forward(input);
            foreach (var layer in _stacks.BeforeBlocks)
                stream = layer is PositionalEncodingLayer<T> positions ? positions.ForwardAt(stream, _position) : layer.Forward(stream);
            for (int i = 0; i < _stacks.Blocks.Count; i++)
                stream = _stacks.Blocks[i].Step(stream, ref _written[i], _read[i], _mask);
            _position++;
            return Through(_stacks.Head, stream);
        }
    }

    /// <summary>A <see cref="TargetWriter"/> for the shared text generator.</summary>
    private sealed class TokenState : IDecodingState
    {
        private readonly TargetWriter _start;
        private readonly double[] _first;
        private TargetWriter _writer;

        public TokenState(TargetWriter writer, Tensor<T> startToken)
        {
            _first = Rows(writer.Next(startToken))[0];
            _start = _writer = writer;
            Logits = new[] { _first };
        }

        public IReadOnlyList<double[]> Logits { get; private set; }

        public void Restart()
        {
            _writer = _start;
            Logits = new[] { _first };
        }

        public void Advance(IReadOnlyList<int> sources, IReadOnlyList<int> tokens)
        {
            bool same = sources.Count == Logits.Count && sources.Select((source, i) => source == i).All(unchanged => unchanged);
            // Always a copy: the start must stay as it is.
            _writer = _writer.Continue(same ? null : new Tensor<int>(sources.ToArray(), new[] { sources.Count }));
            var ops = MathHelper.GetNumericOperations<T>();
            Logits = Rows(_writer.Next(new Tensor<T>(tokens.Select(token => ops.FromDouble(token)).ToArray(), new[] { tokens.Count, 1 })));
        }

        private static double[][] Rows(Tensor<T> scores)
        {
            int rows = scores.Shape[0], width = scores.Shape[scores.Rank - 1];
            var values = scores.Cast<double>().ToArray();
            return Enumerable.Range(0, rows).Select(row => values.Skip(row * width).Take(width).ToArray()).ToArray();
        }
    }
}
