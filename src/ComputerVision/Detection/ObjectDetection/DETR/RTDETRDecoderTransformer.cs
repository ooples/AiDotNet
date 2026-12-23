using AiDotNet.ModelLoading;
using AiDotNet.Models.Parameters;
using AiDotNet.Tensors;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.ComputerVision.Detection.ObjectDetection.DETR;

/// <summary>
/// RT-DETR's decoder (reference <c>RTDETRTransformer</c>). It runs these stages:
/// <list type="bullet">
/// <item>A 1x1 ConvNorm projection of the hybrid encoder's three levels, and a strided 3x3 one for each further level,
/// flattened into the memory.</item>
/// <item>Token-centered anchors of size 0.05 * 2^level.</item>
/// <item>IoU-aware query selection: the top-K tokens by encoder class score. Their encoder features, detached,
/// are the content queries (or learned vectors), and their refined anchors, detached, are the reference boxes.</item>
/// <item>The decoder layers: masked self-attention, deformable cross-attention and an FFN, with
/// <c>query_pos</c> an MLP of the raw box.</item>
/// <item>Per-layer class and box heads with iterative refinement. During training, each layer's box uses the
/// previous layer's undetached box ("look forward twice").</item>
/// </list>
/// </summary>
internal sealed class RtdetrDecoderTransformer<T> : CvParameterModule<T>
{
    private readonly RtdetrSettings _settings;
    private readonly int _d;
    private readonly int _numLevels;
    private readonly int _numClasses;

    private readonly List<RtdetrConvNorm<T>> _inputProjections = new();
    private readonly DetrLinear<T> _encoderOutput;
    private readonly LayerNorm<T> _encoderOutputNorm;
    private readonly DetrLinear<T> _encoderScore;
    private readonly DetrMlp<T> _encoderBox;
    private readonly Tensor<T>? _labelEmbed;
    private readonly Tensor<T>? _learnedQueries;
    private readonly List<DeformableDecoderLayer<T>> _layers = new();
    private readonly DetrMlp<T> _queryPosHead;
    private readonly List<DetrLinear<T>> _scoreHeads = new();
    private readonly List<DetrMlp<T>> _boxHeads = new();
    private (string Shapes, Tensor<T> Logits, Tensor<T> Valid)? _anchors;

    public RtdetrDecoderTransformer(RtdetrSettings settings, int numClasses)
    {
        _settings = settings;
        int dModel = _d = settings.DecoderHidden;
        _numLevels = settings.Levels;
        _numClasses = numClasses;
        var prior = MathHelper.GetNumericOperations<T>().FromDouble(-Math.Log((1 - 0.01) / 0.01));

        for (int l = 0; l < _numLevels; l++)
            _inputProjections.Add(l < 3 ? new RtdetrConvNorm<T>(settings.EncoderHidden, dModel, 1)
                : new RtdetrConvNorm<T>(l == 3 ? settings.EncoderHidden : dModel, dModel, 3, 2));
        _encoderOutput = new DetrLinear<T>(dModel, dModel);
        _encoderOutput.XavierUniformWeight();
        _encoderOutputNorm = new LayerNorm<T>(dModel, 1e-5);
        _encoderScore = new DetrLinear<T>(dModel, numClasses);
        _encoderScore.Bias.Fill(prior);
        _encoderBox = new DetrMlp<T>(dModel, dModel, 4, 3);
        _encoderBox.Layers[_encoderBox.Layers.Count - 1].Zero();

        var random = AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.NextRandom();
        if (settings.DenoisingQueries > 0)
        {
            // denoising_class_embed: nn.Embedding(num_classes + 1, d, padding_idx=num_classes), N(0, 1), padding row 0.
            _labelEmbed = new Tensor<T>(new[] { numClasses + 1, dModel });
            SeededNoiseTensors.WriteStandardNormal(_labelEmbed.AsWritableSpan().Slice(0, numClasses * dModel), random);
        }
        if (settings.LearnedQueries)
        {
            _learnedQueries = new Tensor<T>(new[] { settings.Queries, dModel });
            CvTensorOps<T>.FillUniform(_learnedQueries, random, Math.Sqrt(6.0 / (settings.Queries + dModel)));
        }

        for (int i = 0; i < settings.DecoderLayers; i++)
        {
            _layers.Add(new DeformableDecoderLayer<T>(dModel, settings.DecoderFeedForward, _numLevels, settings.Heads, settings.SamplingPoints,
                transformerWideXavier: false, settings.DecoderDropout));
            var score = new DetrLinear<T>(dModel, numClasses);
            score.Bias.Fill(prior);
            _scoreHeads.Add(score);
            var box = new DetrMlp<T>(dModel, dModel, 4, 3);
            box.Layers[box.Layers.Count - 1].Zero();
            _boxHeads.Add(box);
        }
        _queryPosHead = new DetrMlp<T>(4, 2 * dModel, dModel, 2);
        foreach (var layer in _queryPosHead.Layers) layer.XavierUniformWeight();
    }

    /// <summary>
    /// The scale of the layer norm behind the encoder's selection. The authors' weight-decay rules exempt norms by the word
    /// "norm" in their name, which this one lacks.
    /// </summary>
    internal Tensor<T> UnnamedNormScale => _encoderOutputNorm.Gamma;

    // Test access for controlled-weight fixtures.
    internal IEnumerable<Tensor<T>> InputProjectionBetas() => _inputProjections.Select(projection => projection.NormBeta);
    internal IReadOnlyList<DeformableDecoderLayer<T>> Layers => _layers;
    internal DetrMlp<T> QueryPosHead => _queryPosHead;
    internal IReadOnlyList<DetrLinear<T>> ScoreHeads => _scoreHeads;
    internal IReadOnlyList<DetrMlp<T>> BoxHeads => _boxHeads;
    internal IEnumerable<Tensor<T>> LayerNormGammas()
    {
        yield return _encoderOutputNorm.Gamma;
        foreach (var layer in _layers) foreach (var norm in layer.Norms()) yield return norm.Gamma;
    }

    /// <summary>Runs the decoder.</summary>
    /// <param name="encoderLevels">The hybrid encoder's three feature maps, finest first.</param>
    /// <param name="denoising">The denoising queries of a training step.</param>
    /// <param name="everyLayer">Whether to predict from every layer (training) or stop at the one inference reads.</param>
    public DetrPass<T> Forward(IReadOnlyList<Tensor<T>> encoderLevels, ContrastiveDenoisingPlan<T>? denoising, bool everyLayer)
    {
        var engine = AiDotNetEngine.Current;
        if (encoderLevels.Count != 3) throw new ArgumentException("RT-DETR's decoder takes the encoder's three levels.", nameof(encoderLevels));
        int batch = encoderLevels[0].Shape[0];
        var maps = new List<Tensor<T>>();
        for (int l = 0; l < _numLevels; l++)
            maps.Add(_inputProjections[l].Forward(l < 3 ? encoderLevels[l] : l == 3 ? encoderLevels[2] : maps[l - 1]));
        var shapes = maps.Select(map => new[] { map.Shape[2], map.Shape[3] }).ToArray();
        var starts = new int[_numLevels];
        for (int l = 1; l < _numLevels; l++) starts[l] = starts[l - 1] + (shapes[l - 1][0] * shapes[l - 1][1]);
        int tokens = starts[_numLevels - 1] + (shapes[_numLevels - 1][0] * shapes[_numLevels - 1][1]);
        var memory = engine.TensorConcatenate(maps.Select(CvTensorOps<T>.FlattenSpatial).ToArray(), 1);

        var (anchors, valid) = Anchors(shapes, tokens);
        anchors = engine.TensorBroadcastTo(anchors, new[] { batch, tokens, 4 });
        valid = engine.TensorBroadcastTo(valid, new[] { batch, tokens, _d });
        var outputMemory = _encoderOutputNorm.Forward(_encoderOutput.Forward(
            engine.TensorMultiply(memory, valid)));
        var encoderClassAll = _encoderScore.Forward(outputMemory);
        var encoderBoxAll = engine.TensorAdd(_encoderBox.Forward(outputMemory), anchors);

        int k = Math.Min(_settings.Queries, tokens);
        if (_learnedQueries is not null && k < _settings.Queries)
            throw new ArgumentException($"The image gives {tokens} positions for {_settings.Queries} learned queries; use a larger image or fewer queries.", nameof(encoderLevels));
        int numClasses = _numClasses;
        var rows = AiDotNet.Training.CompiledStepHostValue<T>.Compute(
            "RtdetrQuerySelection",
            new[] { encoderClassAll },
            new[] { batch * k },
            (inputs, dst) => SelectTopKQueries(inputs[0], batch, tokens, numClasses, k, dst));
        var referenceUndetached = engine.Reshape(
            engine.TensorEmbeddingLookupFromFloatIndices(engine.Reshape(encoderBoxAll, new[] { batch * tokens, 4 }), rows),
            new[] { batch, k, 4 });
        var pass = new DetrPass<T>
        {
            EncoderClasses = engine.Reshape(
                engine.TensorEmbeddingLookupFromFloatIndices(engine.Reshape(encoderClassAll, new[] { batch * tokens, _numClasses }), rows),
                new[] { batch, k, _numClasses }),
            EncoderBoxes = engine.Sigmoid(referenceUndetached),
            EncoderBoxLogits = referenceUndetached,
            Denoising = denoising
        };

        // Content queries: the selected encoder features, detached, or the learned vectors.
        var content = _learnedQueries is not null
            ? engine.TensorBroadcastTo(engine.Reshape(_learnedQueries, new[] { 1, k, _d }), new[] { batch, k, _d })
            : engine.StopGradient(engine.Reshape(
                engine.TensorEmbeddingLookupFromFloatIndices(engine.Reshape(outputMemory, new[] { batch * tokens, _d }), rows),
                new[] { batch, k, _d }));
        int pad = denoising?.PadSize ?? 0;
        int total = pad + k;
        var referenceSigmoidTensor = engine.StopGradient(engine.Sigmoid(referenceUndetached));
        var target = content;
        Tensor<bool>? mask = null;
        if (denoising is not null)
        {
            if (_labelEmbed is null) throw new InvalidOperationException("RT-DETR was built without denoising queries.");
            var labelRows = Enumerable.Range(0, batch * pad).Select(slot => denoising.Occupied[slot] ? denoising.Labels[slot] : _numClasses).ToArray();
            var labelQueries = engine.Reshape(CvTensorOps<T>.Select(_labelEmbed, labelRows, 0), new[] { batch, pad, _d });
            if (Array.IndexOf(denoising.Occupied, false) >= 0)
            {
                // Slots without an object use the embedding's padding row, which PyTorch never trains.
                var occupied = new double[batch * pad];
                for (int slot = 0; slot < occupied.Length; slot++) occupied[slot] = denoising.Occupied[slot] ? 1.0 : 0.0;
                var trained = engine.TensorBroadcastTo(new Tensor<double>(occupied, new[] { batch, pad, 1 }).Cast<T>(), new[] { batch, pad, _d });
                labelQueries = engine.TensorAdd(engine.TensorMultiply(labelQueries, trained),
                    engine.TensorMultiply(engine.StopGradient(labelQueries), engine.ScalarMinusTensor(MathHelper.GetNumericOperations<T>().One, trained)));
            }
            target = engine.TensorConcatenate(new[] { labelQueries, content }, 1);
            var dnSigmoid = new double[batch * pad * 4];
            for (int idx = 0; idx < dnSigmoid.Length; idx++)
                dnSigmoid[idx] = Sigmoid(denoising.UnsigmoidBoxes[idx]);
            referenceSigmoidTensor = engine.TensorConcatenate(
                new[] { new Tensor<double>(dnSigmoid, new[] { batch, pad, 4 }).Cast<T>(), referenceSigmoidTensor }, 1);
            mask = ContrastiveDenoising<T>.AttendMask(batch, _settings.Heads, total, denoising);
        }

        var output = target;
        Tensor<T>? previous = null;
        int count = everyLayer ? _layers.Count : _settings.EvaluationLayer + 1;
        for (int i = 0; i < count; i++)
        {
            var referenceBoxes = engine.TensorBroadcastTo(
                engine.Reshape(referenceSigmoidTensor, new[] { batch, total, 1, 4 }),
                new[] { batch, total, _numLevels, 4 });
            var queryPosition = _queryPosHead.Forward(referenceSigmoidTensor);
            output = _layers[i].Forward(output, queryPosition, referenceBoxes,
                memory, shapes, starts, mask);

            var delta = _boxHeads[i].Forward(output);
            var detachedInvSigmoid = DetrHeads<T>.InverseSigmoid(referenceSigmoidTensor);
            var inter = engine.Sigmoid(engine.TensorAdd(delta, detachedInvSigmoid));
            var boxLogits = previous is null
                ? engine.TensorAdd(delta, detachedInvSigmoid)
                : engine.TensorAdd(delta, DetrHeads<T>.InverseSigmoid(previous));
            previous = inter;
            referenceSigmoidTensor = engine.StopGradient(inter);
            if (!everyLayer && i < count - 1) continue;
            var classes = _scoreHeads[i].Forward(output);

            var matchingBoxLogits = engine.TensorSlice(boxLogits, new[] { 0, pad, 0 }, new[] { batch, k, 4 });
            pass.Classes.Add(engine.TensorSlice(classes, new[] { 0, pad, 0 }, new[] { batch, k, _numClasses }));
            pass.BoxLogits.Add(matchingBoxLogits);
            pass.Boxes.Add(engine.Sigmoid(matchingBoxLogits));
            if (pad > 0)
            {
                pass.DenoisingClasses.Add(engine.TensorSlice(classes, new[] { 0, 0, 0 }, new[] { batch, pad, _numClasses }));
                pass.DenoisingBoxes.Add(engine.Sigmoid(engine.TensorSlice(boxLogits, new[] { 0, 0, 0 }, new[] { batch, pad, 4 })));
            }
            if (i == count - 1) pass.FinalBoxLogits = matchingBoxLogits;
        }

        return pass;
    }

    /// <summary>
    /// <c>_generate_anchors</c>: grid centers with size 0.05 * 2^level in logit space <c>[1, tokens, 4]</c>, and whether all
    /// four values lie inside (0.01, 0.99), <c>[1, tokens, 1]</c>. The reference's infinity for an invalid anchor is a large
    /// finite logit here: its sigmoid is exactly 1 and its gradient 0.
    /// </summary>
    private (Tensor<T> Logits, Tensor<T> Valid) Anchors(int[][] shapes, int tokens)
    {
        string key = string.Join(";", shapes.Select(shape => $"{shape[0]}x{shape[1]}"));
        if (_anchors is { } cached && cached.Shapes == key) return (cached.Logits, cached.Valid);
        var logits = new double[tokens * 4];
        var valid = new double[tokens];
        int token = 0;
        for (int l = 0; l < shapes.Length; l++)
        {
            int height = shapes[l][0], width = shapes[l][1];
            double size = 0.05 * Math.Pow(2, l);
            for (int cell = 0; cell < height * width; cell++, token++)
            {
                double[] anchor = { ((cell % width) + 0.5) / width, ((cell / width) + 0.5) / height, size, size };
                bool inside = anchor.All(v => v > 0.01 && v < 1 - 0.01);
                valid[token] = inside ? 1.0 : 0.0;
                for (int c = 0; c < 4; c++) logits[(token * 4) + c] = inside ? Math.Log(anchor[c] / (1 - anchor[c])) : 1e4;
            }
        }
        var result = (new Tensor<double>(logits, new[] { 1, tokens, 4 }).Cast<T>(), new Tensor<double>(valid, new[] { 1, tokens, 1 }).Cast<T>());
        _anchors = (key, result.Item1, result.Item2);
        return result;
    }

    private static void SelectTopKQueries(Tensor<T> encoderClassAll, int batch, int tokens, int numClasses, int k, Tensor<T> dst)
    {
        var classValues = encoderClassAll.Contiguous().Cast<double>().ToArray();
        var rows = new double[batch * k];
        for (int b = 0; b < batch; b++)
        {
            var best = new double[tokens];
            for (int t = 0; t < tokens; t++)
            {
                double m = double.NegativeInfinity;
                for (int c = 0; c < numClasses; c++)
                    m = Math.Max(m, classValues[(((b * tokens) + t) * numClasses) + c]);
                best[t] = m;
            }
            var order = Enumerable.Range(0, tokens).OrderByDescending(t => best[t]).ThenBy(t => t).Take(k).ToArray();
            for (int i = 0; i < k; i++)
                rows[(b * k) + i] = (b * tokens) + order[i];
        }
        var typed = new Tensor<double>(dst._shape, new Vector<double>(rows)).Cast<T>();
        typed.AsSpan().CopyTo(dst.AsWritableSpan());
    }

    public void SetTrainingMode(bool training)
    {
        foreach (var projection in _inputProjections) projection.SetTrainingMode(training);
        foreach (var dropout in _layers.SelectMany(layer => layer.Dropouts())) dropout.SetTrainingMode(training);
    }

    private static double Sigmoid(double x) => 1.0 / (1.0 + Math.Exp(-x));

    internal void LoadTorchWeights(TorchTensorSource source)
    {
        for (int i = 0; i < _inputProjections.Count; i++) _inputProjections[i].LoadTorchWeights(source, $"input_proj.{i}");
        _encoderOutput.LoadTorchWeights(source, "enc_output.0");
        _encoderOutputNorm.LoadTorchWeights(source, "enc_output.1");
        _encoderScore.LoadTorchWeights(source, "enc_score_head");
        LoadMlp(_encoderBox, "enc_bbox_head");
        LoadMlp(_queryPosHead, "query_pos_head");
        if (_labelEmbed is not null) source.CopyTo("denoising_class_embed.weight", _labelEmbed.Shape.ToArray(), _labelEmbed);
        if (_learnedQueries is not null) source.CopyTo("tgt_embed.weight", _learnedQueries.Shape.ToArray(), _learnedQueries);
        for (int i = 0; i < _layers.Count; i++)
        {
            _layers[i].LoadTorchWeights(source, $"decoder.layers.{i}", selfNorm: "norm1", crossNorm: "norm2");
            _scoreHeads[i].LoadTorchWeights(source, $"dec_score_head.{i}");
            LoadMlp(_boxHeads[i], $"dec_bbox_head.{i}");
        }

        void LoadMlp(DetrMlp<T> mlp, string prefix)
        {
            for (int i = 0; i < mlp.Layers.Count; i++) mlp.Layers[i].LoadTorchWeights(source, $"{prefix}.layers.{i}");
        }
    }

    protected override IEnumerable<IParameterSource<T>?> ParameterChildren()
    {
        foreach (var projection in _inputProjections) yield return projection;
        yield return _encoderOutput;
        yield return _encoderOutputNorm;
        yield return _encoderScore;
        yield return _encoderBox;
        foreach (var layer in _layers) yield return layer;
        yield return _queryPosHead;
        foreach (var head in _scoreHeads) yield return head;
        foreach (var head in _boxHeads) yield return head;
    }

    protected override IEnumerable<Tensor<T>> OwnParameterTensors()
    {
        if (_labelEmbed is not null) yield return _labelEmbed;
        if (_learnedQueries is not null) yield return _learnedQueries;
    }
}
