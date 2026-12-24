using AiDotNet.ComputerVision.Detection.Backbones;
using AiDotNet.ModelLoading;
using AiDotNet.Models.Parameters;
using AiDotNet.Tensors;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.ComputerVision.Detection.ObjectDetection.DETR;

/// <summary>Every head output of one DETR-family forward (DINO, RT-DETR). Boxes are sigmoid (cx, cy, w, h) in [0, 1].</summary>
internal sealed class DetrPass<T>
{
    public List<Tensor<T>> Classes { get; } = new();
    public List<Tensor<T>> Boxes { get; } = new();
    /// <summary>Pre-sigmoid box logits of every layer's matching queries (Predict's box format).</summary>
    public List<Tensor<T>> BoxLogits { get; } = new();
    public List<Tensor<T>> DenoisingClasses { get; } = new();
    public List<Tensor<T>> DenoisingBoxes { get; } = new();
    public Tensor<T> EncoderClasses { get; set; } = new Tensor<T>(new[] { 0 });
    public Tensor<T> EncoderBoxes { get; set; } = new Tensor<T>(new[] { 0 });
    /// <summary>Pre-sigmoid encoder proposal boxes of the selected queries.</summary>
    public Tensor<T> EncoderBoxLogits { get; set; } = new Tensor<T>(new[] { 0 });
    public Tensor<T> FinalBoxLogits { get; set; } = new Tensor<T>(new[] { 0 });
    public ContrastiveDenoisingPlan<T>? Denoising { get; set; }

    public List<Tensor<T>> All()
    {
        var all = new List<Tensor<T>>();
        all.AddRange(Classes);
        all.AddRange(Boxes);
        all.AddRange(DenoisingClasses);
        all.AddRange(DenoisingBoxes);
        all.Add(EncoderClasses);
        all.Add(EncoderBoxes);
        return all;
    }
}

/// <summary>
/// DINO's deformable transformer and heads (reference <c>DeformableTransformer</c> with two-stage mixed query
/// selection, plus the DINO heads):
/// <list type="bullet">
/// <item>Input projection: a 1x1 conv + GroupNorm(32) per backbone level, plus a 3x3 stride-2 conv +
/// GroupNorm for each further level, the first on the last backbone map and the next on the level before.</item>
/// <item>A 2-D sine positional encoding with a learnable level embedding.</item>
/// <item>The deformable encoder.</item>
/// <item>Encoder proposals scored by their own class/box heads. The top-K positions become the anchors,
/// and the content queries are learnable.</item>
/// <item>A six-layer decoder with iterative box refinement, where each prediction uses the previous
/// layer's undetached box ("look forward twice").</item>
/// <item>Class and box heads, shared by the layers unless the settings give each its own.</item>
/// </list>
/// </summary>
internal sealed class DinoDetectionTransformer<T> : CvParameterModule<T>
{
    private const int NormalizationGroups = 32;

    private readonly DinoSettings _settings;
    private readonly int _d;
    private readonly int _numLevels;
    private readonly int _backboneLevels;
    private readonly int _numClasses;

    private readonly List<Conv2D<T>> _projections = new();
    private readonly List<DinoGroupNorm<T>> _projectionNorms = new();
    private readonly Tensor<T>? _levelEmbed;
    private readonly List<DeformableEncoderLayer<T>> _encoder = new();
    private readonly DetrLinear<T> _encoderOutput;
    private readonly LayerNorm<T> _encoderOutputNorm;
    private readonly DetrLinear<T> _encoderClass;
    private readonly DetrMlp<T> _encoderBox;
    private readonly Tensor<T> _targetEmbed;
    private readonly Tensor<T>? _labelEmbed;
    private readonly List<DeformableDecoderLayer<T>> _decoder = new();
    private readonly DetrMlp<T> _refPointHead;
    private readonly LayerNorm<T> _decoderNorm;

    // One of each when the decoder layers share them, otherwise one per layer.
    private readonly List<DetrLinear<T>> _classHeads = new();
    private readonly List<DetrMlp<T>> _boxHeads = new();

    // What depends on the size of the feature maps only, for the last size seen.
    private (string Shapes, Tensor<T> Position, int[] LevelOfToken, Tensor<T> References)? _geometry;

    public DinoDetectionTransformer(DinoSettings settings, IReadOnlyList<int> backboneChannels, int numClasses)
    {
        _settings = settings;
        _d = settings.Hidden;
        _numClasses = numClasses;
        _numLevels = settings.Levels;
        _backboneLevels = backboneChannels.Count;

        var random = AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.NextRandom();
        for (int l = 0; l < _numLevels; l++)
        {
            int channels = l < _backboneLevels ? backboneChannels[l] : l == _backboneLevels ? backboneChannels[_backboneLevels - 1] : _d;
            // DINO._reset_parameters: Xavier-uniform kernels and zero biases.
            _projections.Add(l < _backboneLevels ? new Conv2D<T>(channels, _d, 1, xavier: random) : new Conv2D<T>(channels, _d, 3, 2, 1, xavier: random));
            _projectionNorms.Add(new DinoGroupNorm<T>(NormalizationGroups, _d));
        }

        for (int i = 0; i < settings.EncoderLayers; i++)
            _encoder.Add(new DeformableEncoderLayer<T>(_d, settings.FeedForward, _numLevels, settings.Heads, settings.EncoderPoints, settings.Dropout));
        if (settings.EncoderLayers > 0) _levelEmbed = SeededNoiseTensors.StandardNormal<T>(new[] { _numLevels, _d }, random);

        _encoderOutput = new DetrLinear<T>(_d, _d);
        _encoderOutput.XavierUniformWeight();
        _encoderOutputNorm = new LayerNorm<T>(_d, 1e-5);

        // tgt_embed is created with normal_ and then re-initialized by _reset_parameters (Xavier), so Xavier.
        _targetEmbed = new Tensor<T>(new[] { settings.Queries, _d });
        CvTensorOps<T>.FillUniform(_targetEmbed, random, Math.Sqrt(6.0 / (settings.Queries + _d)));
        // label_enc: nn.Embedding(dn_labelbook_size + 1, d), N(0, 1).
        if (settings.DenoisingQueries > 0) _labelEmbed = SeededNoiseTensors.StandardNormal<T>(new[] { numClasses + 1, _d }, random);

        for (int i = 0; i < settings.DecoderLayers; i++)
            _decoder.Add(new DeformableDecoderLayer<T>(_d, settings.FeedForward, _numLevels, settings.Heads, settings.DecoderPoints,
                transformerWideXavier: true, settings.Dropout));
        _refPointHead = new DetrMlp<T>(2 * _d, _d, _d, 2);
        foreach (var layer in _refPointHead.Layers) layer.XavierUniformWeight();
        _decoderNorm = new LayerNorm<T>(_d, 1e-5);

        // All heads start as copies of one: class bias = -log((1 - 0.01) / 0.01), the box MLP's last layer at zero.
        _encoderClass = new DetrLinear<T>(_d, numClasses);
        _encoderClass.Bias.Fill(MathHelper.GetNumericOperations<T>().FromDouble(-Math.Log((1 - 0.01) / 0.01)));
        _encoderBox = new DetrMlp<T>(_d, _d, 4, 3);
        _encoderBox.Layers[_encoderBox.Layers.Count - 1].Zero();
        for (int i = 0; i < (settings.SharedHeads ? 1 : settings.DecoderLayers); i++)
        {
            var classes = new DetrLinear<T>(_d, numClasses);
            classes.CopyFrom(_encoderClass);
            _classHeads.Add(classes);
            var boxes = new DetrMlp<T>(_d, _d, 4, 3);
            boxes.CopyFrom(_encoderBox);
            _boxHeads.Add(boxes);
        }
    }

    private DetrLinear<T> ClassHeadOf(int layer) => _classHeads[_settings.SharedHeads ? 0 : layer];

    private DetrMlp<T> BoxHeadOf(int layer) => _boxHeads[_settings.SharedHeads ? 0 : layer];

    /// <summary>Every LayerNorm gamma in forward order (test access for controlled-weight fixtures).</summary>
    internal IEnumerable<Tensor<T>> LayerNormGammas()
    {
        foreach (var layer in _encoder) foreach (var norm in layer.Norms()) yield return norm.Gamma;
        yield return _encoderOutputNorm.Gamma;
        foreach (var layer in _decoder) foreach (var norm in layer.Norms()) yield return norm.Gamma;
        yield return _decoderNorm.Gamma;
    }

    /// <summary>The learnable content queries, <c>[numQueries, d]</c>.</summary>
    internal Tensor<T> ContentQueries => _targetEmbed;

    /// <summary>The first decoder layer's class head.</summary>
    internal DetrLinear<T> ClassHead => _classHeads[0];

    /// <summary>The first decoder layer's box-refinement MLP.</summary>
    internal DetrMlp<T> BoxHead => _boxHeads[0];

    /// <summary>Runs the transformer.</summary>
    /// <param name="backboneLevels">The backbone's feature maps, finest first.</param>
    /// <param name="denoising">The denoising queries of a training step.</param>
    /// <param name="everyLayer">Whether to predict from every decoder layer or from the last alone.</param>
    public DetrPass<T> Forward(IReadOnlyList<Tensor<T>> backboneLevels, ContrastiveDenoisingPlan<T>? denoising, bool everyLayer)
    {
        var engine = AiDotNetEngine.Current;
        if (backboneLevels.Count != _backboneLevels)
            throw new ArgumentException($"Expected {_backboneLevels} backbone levels.", nameof(backboneLevels));

        // Input projection and flattening, level by level in the reference's order.
        var maps = new List<Tensor<T>>();
        for (int l = 0; l < _numLevels; l++)
        {
            var from = l < _backboneLevels ? backboneLevels[l] : l == _backboneLevels ? backboneLevels[l - 1] : maps[l - 1];
            maps.Add(_projectionNorms[l].Forward(_projections[l].Forward(from)));
        }
        int batch = maps[0].Shape[0];
        var shapes = maps.Select(map => new[] { map.Shape[2], map.Shape[3] }).ToArray();
        var starts = new int[_numLevels];
        for (int l = 1; l < _numLevels; l++) starts[l] = starts[l - 1] + (shapes[l - 1][0] * shapes[l - 1][1]);
        int tokens = starts[_numLevels - 1] + (shapes[_numLevels - 1][0] * shapes[_numLevels - 1][1]);
        var memory = engine.TensorConcatenate(maps.Select(CvTensorOps<T>.FlattenSpatial).ToArray(), 1);

        if (_levelEmbed is not null)
        {
            // Positions: a sine code of the place in the map plus the learned code of the map.
            var (sine, levelOfToken, references) = Geometry(shapes, tokens);
            var position = engine.TensorBroadcastTo(engine.TensorAdd(sine,
                engine.Reshape(CvTensorOps<T>.Select(_levelEmbed, levelOfToken, 0), new[] { 1, tokens, _d })), new[] { batch, tokens, _d });
            references = engine.TensorBroadcastTo(references, new[] { batch, tokens, _numLevels, 2 });
            foreach (var layer in _encoder) memory = layer.Forward(memory, position, references, shapes, starts);
        }

        // Two-stage proposals (gen_encoder_output_proposals): token-centered boxes of size 0.05 * 2^level. Tokens whose box is
        // not inside (0.01, 0.99) take part with zeroed memory.
        var (proposals, valid) = _proposals.For(shapes, tokens);
        var outputMemory = _encoderOutputNorm.Forward(_encoderOutput.Forward(
            engine.TensorMultiply(memory, engine.TensorBroadcastTo(valid, new[] { batch, tokens, _d }))));
        var encoderClassAll = _encoderClass.Forward(outputMemory);
        var encoderBoxAll = engine.TensorAdd(_encoderBox.Forward(outputMemory), engine.TensorBroadcastTo(proposals, new[] { batch, tokens, 4 }));

        // Top-K tokens by their best class logit (ties keep the lower index, like a stable sort).
        int k = Math.Min(_settings.Queries, tokens);
        int numClasses = _numClasses;
        var rows = AiDotNet.Training.CompiledStepHostValue<T>.Compute(
            "DinoQuerySelection",
            new[] { encoderClassAll },
            new[] { batch * k },
            (inputs, dst) => DetrProposals<T>.SelectTopK(inputs[0], batch, tokens, numClasses, k, dst));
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

        // Queries: learnable content (mixed query selection) with detached encoder anchors; denoising first.
        int pad = denoising?.PadSize ?? 0;
        int total = pad + k;
        var content = engine.TensorBroadcastTo(
            engine.Reshape(engine.TensorSlice(_targetEmbed, new[] { 0, 0 }, new[] { k, _d }), new[] { 1, k, _d }), new[] { batch, k, _d });
        var referenceSigmoidTensor = engine.StopGradient(engine.Sigmoid(referenceUndetached));
        var target = content;
        Tensor<bool>? mask = null;
        if (denoising is not null)
        {
            if (_labelEmbed is null) throw new InvalidOperationException("DINO was built without denoising queries.");
            // Slots without an object hold a zero query.
            var labelRows = Enumerable.Range(0, batch * pad).Select(slot => denoising.Occupied[slot] ? denoising.Labels[slot] : 0).ToArray();
            var occupied = Array.ConvertAll(denoising.Occupied, held => held ? 1.0 : 0.0);
            var labelQueries = engine.TensorMultiply(
                engine.Reshape(CvTensorOps<T>.Select(_labelEmbed, labelRows, 0), new[] { batch, pad, _d }),
                engine.TensorBroadcastTo(new Tensor<double>(occupied, new[] { batch, pad, 1 }).Cast<T>(), new[] { batch, pad, _d }));
            target = engine.TensorConcatenate(new[] { labelQueries, content }, 1);
            var dnSigmoid = new double[batch * pad * 4];
            for (int idx = 0; idx < dnSigmoid.Length; idx++)
                dnSigmoid[idx] = Sigmoid(denoising.UnsigmoidBoxes[idx]);
            referenceSigmoidTensor = engine.TensorConcatenate(
                new[] { new Tensor<double>(dnSigmoid, new[] { batch, pad, 4 }).Cast<T>(), referenceSigmoidTensor }, 1);
            mask = ContrastiveDenoising<T>.AttendMask(batch, _settings.Heads, total, denoising);
        }

        // Decoder with iterative refinement. References entering a layer are detached; each layer's refined
        // box stays on the tape for the next layer's prediction (look forward twice).
        var output = target;
        var previous = referenceSigmoidTensor;
        for (int i = 0; i < _decoder.Count; i++)
        {
            var referenceBoxes = engine.TensorBroadcastTo(
                engine.Reshape(referenceSigmoidTensor, new[] { batch, total, 1, 4 }),
                new[] { batch, total, _numLevels, 4 });
            // d/2 per coordinate, so 4 x d/2 = 2d matches _refPointHead's input at any hidden width (128 at d=256).
            var queryPosition = _refPointHead.Forward(BoxSineEmbeddingTensor(engine, referenceSigmoidTensor, batch, total, _d / 2));
            output = _decoder[i].Forward(output, queryPosition, referenceBoxes, memory, shapes, starts, mask);

            bool last = i == _decoder.Count - 1;
            if (everyLayer || last)
            {
                // The prediction reads the normalized output; the reference of the next layer, below, the raw one.
                var hidden = _decoderNorm.Forward(output);
                var boxLogits = engine.TensorAdd(BoxHeadOf(i).Forward(hidden), DetrHeads<T>.InverseSigmoid(previous));
                var classes = ClassHeadOf(i).Forward(hidden);
                var matchingBoxLogits = engine.TensorSlice(boxLogits, new[] { 0, pad, 0 }, new[] { batch, k, 4 });
                pass.Classes.Add(engine.TensorSlice(classes, new[] { 0, pad, 0 }, new[] { batch, k, _numClasses }));
                pass.BoxLogits.Add(matchingBoxLogits);
                pass.Boxes.Add(engine.Sigmoid(matchingBoxLogits));
                if (pad > 0)
                {
                    pass.DenoisingClasses.Add(engine.TensorSlice(classes, new[] { 0, 0, 0 }, new[] { batch, pad, _numClasses }));
                    pass.DenoisingBoxes.Add(engine.Sigmoid(engine.TensorSlice(boxLogits, new[] { 0, 0, 0 }, new[] { batch, pad, 4 })));
                }
                if (last) pass.FinalBoxLogits = matchingBoxLogits;
            }
            if (last) break;

            previous = engine.Sigmoid(engine.TensorAdd(BoxHeadOf(i).Forward(output), DetrHeads<T>.InverseSigmoid(referenceSigmoidTensor)));
            referenceSigmoidTensor = engine.StopGradient(previous);
        }

        return pass;
    }

    private readonly DetrProposals<T> _proposals = new();

    /// <summary>
    /// For feature maps of these sizes: the sine position code <c>[1, tokens, d]</c>, each token's level, and each token's center
    /// as the encoder's reference point on every level, <c>[1, tokens, levels, 2]</c>.
    /// </summary>
    private (Tensor<T> Position, int[] LevelOfToken, Tensor<T> References) Geometry(int[][] shapes, int tokens)
    {
        string key = DetrProposals<T>.Key(shapes);
        if (_geometry is { } cached && cached.Shapes == key) return (cached.Position, cached.LevelOfToken, cached.References);
        var codes = new List<double>(tokens * _d);
        var levels = new int[tokens];
        var centers = new double[tokens * _numLevels * 2];
        int token = 0;
        for (int l = 0; l < shapes.Length; l++)
        {
            int height = shapes[l][0], width = shapes[l][1];
            codes.AddRange(DetrEmbeddings.SinePositionalEncoding(height, width, _d / 2, _settings.PositionalTemperature));
            for (int cell = 0; cell < height * width; cell++, token++)
            {
                levels[token] = l;
                for (int level = 0; level < _numLevels; level++)
                {
                    int index = ((token * _numLevels) + level) * 2;
                    centers[index] = ((cell % width) + 0.5) / width;
                    centers[index + 1] = ((cell / width) + 0.5) / height;
                }
            }
        }
        var position = new Tensor<double>(codes.ToArray(), new[] { 1, tokens, _d }).Cast<T>();
        var references = new Tensor<double>(centers, new[] { 1, tokens, _numLevels, 2 }).Cast<T>();
        _geometry = (key, position, levels, references);
        return (position, levels, references);
    }

    private static Tensor<T> BoxSineEmbeddingTensor(IEngine engine, Tensor<T> boxes, int batch, int count, int featsPerCoordinate)
    {
        int pairs = featsPerCoordinate / 2;
        var invFreqValues = new double[pairs];
        for (int p = 0; p < pairs; p++)
            invFreqValues[p] = (2.0 * Math.PI) / Math.Pow(10000.0, (2.0 * p) / featsPerCoordinate);
        var invFreq = new Tensor<double>(invFreqValues, new[] { 1, 1, 1, pairs }).Cast<T>();

        var cx = engine.TensorSlice(boxes, new[] { 0, 0, 0 }, new[] { batch, count, 1 });
        var cy = engine.TensorSlice(boxes, new[] { 0, 0, 1 }, new[] { batch, count, 1 });
        var w = engine.TensorSlice(boxes, new[] { 0, 0, 2 }, new[] { batch, count, 1 });
        var h = engine.TensorSlice(boxes, new[] { 0, 0, 3 }, new[] { batch, count, 1 });
        var reordered = engine.Reshape(engine.TensorConcatenate(new[] { cy, cx, w, h }, 2), new[] { batch, count, 4, 1 });
        var angles = engine.TensorMultiply(
            engine.TensorBroadcastTo(reordered, new[] { batch, count, 4, pairs }),
            engine.TensorBroadcastTo(invFreq, new[] { batch, count, 4, pairs }));
        var interleaved = engine.Reshape(
            engine.TensorStack(new[] { engine.TensorSin(angles), engine.TensorCos(angles) }, 4),
            new[] { batch, count, 4 * featsPerCoordinate });
        return interleaved;
    }

    private static double Sigmoid(double x) => 1.0 / (1.0 + Math.Exp(-x));

    public void SetTrainingMode(bool training)
    {
        foreach (var dropout in _encoder.SelectMany(layer => layer.Dropouts()).Concat(_decoder.SelectMany(layer => layer.Dropouts())))
            dropout.SetTrainingMode(training);
    }

    /// <summary>Loads the authors' weights.</summary>
    internal void LoadTorchWeights(TorchTensorSource source)
    {
        for (int l = 0; l < _projections.Count; l++)
        {
            YoloTorchWeights.Conv2d(source, _projections[l].Layer, $"input_proj.{l}.0");
            _projectionNorms[l].LoadTorchWeights(source, $"input_proj.{l}.1");
        }
        if (_levelEmbed is not null) source.CopyTo("transformer.level_embed", new[] { _numLevels, _d }, _levelEmbed);
        for (int i = 0; i < _encoder.Count; i++) _encoder[i].LoadTorchWeights(source, $"transformer.encoder.layers.{i}");
        _encoderOutput.LoadTorchWeights(source, "transformer.enc_output");
        _encoderOutputNorm.LoadTorchWeights(source, "transformer.enc_output_norm");
        _encoderClass.LoadTorchWeights(source, "transformer.enc_out_class_embed");
        _encoderBox.LoadTorchWeights(source, "transformer.enc_out_bbox_embed");
        source.CopyTo("transformer.tgt_embed.weight", _targetEmbed.Shape.ToArray(), _targetEmbed);
        if (_labelEmbed is not null) source.CopyTo("label_enc.weight", _labelEmbed.Shape.ToArray(), _labelEmbed);
        for (int i = 0; i < _decoder.Count; i++)
            _decoder[i].LoadTorchWeights(source, $"transformer.decoder.layers.{i}", selfNorm: "norm2", crossNorm: "norm1");
        _refPointHead.LoadTorchWeights(source, "transformer.decoder.ref_point_head");
        _decoderNorm.LoadTorchWeights(source, "transformer.decoder.norm");
        for (int i = 0; i < _classHeads.Count; i++)
        {
            _classHeads[i].LoadTorchWeights(source, $"class_embed.{i}");
            _boxHeads[i].LoadTorchWeights(source, $"bbox_embed.{i}");
        }
    }

    /// <summary>
    /// Whether a tensor of the authors' file repeats another: the decoder holds the heads a second time, and shared heads appear
    /// once per layer.
    /// </summary>
    internal bool Repeats(string name)
    {
        if (name.StartsWith("transformer.decoder.class_embed.", StringComparison.Ordinal)
            || name.StartsWith("transformer.decoder.bbox_embed.", StringComparison.Ordinal)) return true;
        if (!_settings.SharedHeads) return false;
        var parts = name.Split('.');
        return parts[0] is "class_embed" or "bbox_embed" && parts[1] != "0";
    }

    protected override IEnumerable<IParameterSource<T>?> ParameterChildren()
    {
        foreach (var conv in _projections) yield return conv;
        foreach (var norm in _projectionNorms) yield return norm;
        foreach (var layer in _encoder) yield return layer;
        yield return _encoderOutput;
        yield return _encoderOutputNorm;
        yield return _encoderClass;
        yield return _encoderBox;
        foreach (var layer in _decoder) yield return layer;
        yield return _refPointHead;
        yield return _decoderNorm;
        foreach (var head in _classHeads) yield return head;
        foreach (var head in _boxHeads) yield return head;
    }

    protected override IEnumerable<Tensor<T>> OwnParameterTensors()
    {
        if (_levelEmbed is not null) yield return _levelEmbed;
        yield return _targetEmbed;
        if (_labelEmbed is not null) yield return _labelEmbed;
    }
}

/// <summary>
/// The boxes the two-stage DETRs start from, one per token of the feature maps, and the choice of the best tokens.
/// </summary>
internal sealed class DetrProposals<T>
{
    private (string Shapes, Tensor<T> Logits, Tensor<T> Valid)? _cached;

    /// <summary>Names the sizes of the feature maps.</summary>
    public static string Key(int[][] shapes) => string.Join(";", shapes.Select(shape => $"{shape[0]}x{shape[1]}"));

    /// <summary>
    /// Grid centers with size 0.05 * 2^level in logit space <c>[1, tokens, 4]</c>, and whether all
    /// four values lie inside (0.01, 0.99), <c>[1, tokens, 1]</c>. The reference's infinity for an invalid anchor is a large
    /// finite logit here: its sigmoid is exactly 1 and its gradient 0.
    /// </summary>
    public (Tensor<T> Logits, Tensor<T> Valid) For(int[][] shapes, int tokens)
    {
        string key = Key(shapes);
        if (_cached is { } cached && cached.Shapes == key) return (cached.Logits, cached.Valid);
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
        _cached = (key, result.Item1, result.Item2);
        return result;
    }

    /// <summary>The rows of each image's <paramref name="k"/> tokens with the best class score; ties keep the lower index.</summary>
    public static void SelectTopK(Tensor<T> encoderClassAll, int batch, int tokens, int numClasses, int k, Tensor<T> dst)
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
}
