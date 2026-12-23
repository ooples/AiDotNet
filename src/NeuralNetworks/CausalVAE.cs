using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Initialization;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using Newtonsoft.Json;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// CausalVAE — an autoencoder for images with labelled concepts that learns how the concepts cause each other.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// An encoder reads the image and gives every concept a few features of its own noise. A linear structural model with a learned
/// graph turns the noise into the concepts, a small network per concept rebuilds it from its causes, and a decoder per concept
/// draws the image; the drawings are averaged. In training each concept is pulled towards its label, and small networks predict
/// each label from the labels of its causes. That is what ties the graph to the labels.
/// </para>
/// <para>
/// Train with images as the input and one label per concept as the target. The prediction is one value per concept, in the
/// units of the labels; the authors' program predicts no labels, so this is the mean of the concept's features.
/// <see cref="Intervene"/> sets one concept and draws the image that follows, with the effects of that concept changed too.
/// </para>
/// <para>
/// The labels can only show the direction between two concepts when an effect has several causes. In a chain or a fork the
/// directions are arbitrary. Give the known part in <see cref="CausalVAEOptions.InitialGraph"/>, as the authors do.
/// </para>
/// <para>
/// <b>For Beginners:</b> Think of photos of a pendulum with a lamp and its shadow, each labelled with the angle of the pendulum,
/// the position of the lamp, and the length and position of the shadow. This model learns that the angle and the lamp decide the
/// shadow. You can then ask what a photo would look like with the pendulum at another angle, and the shadow moves along.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var images = Tensor&lt;float&gt;.CreateRandom(new[] { 64, 4, 96, 96 });
/// var labels = Tensor&lt;float&gt;.CreateRandom(new[] { 64, 4 });
/// var model = new CausalVAE&lt;float&gt;(
///     new NeuralNetworkArchitecture&lt;float&gt;(InputType.ThreeDimensional, NeuralNetworkTaskType.Regression,
///         inputDepth: 4, inputHeight: 96, inputWidth: 96, outputSize: 4),
///     concepts: 4);
/// model.Train(images, labels);
/// var changed = model.Intervene(images, concept: 0, value: 0.8);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Causal)]
[ModelDomain(ModelDomain.Generative)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Autoencoder)]
[ModelCategory(ModelCategory.CausalModel)]
[ModelTask(ModelTask.Generation)]
[ModelTask(ModelTask.CausalInference)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, BatchOptional = true)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, BatchOptional = true, Direction = TensorLayoutDirection.Output)]
[ResearchPaper("CausalVAE: Disentangled Representation Learning via Neural Structural Causal Models", "https://openaccess.thecvf.com/content/CVPR2021/papers/Yang_CausalVAE_Disentangled_Representation_Learning_via_Neural_Structural_Causal_Models_CVPR_2021_paper.pdf", Year = 2021, Authors = "Mengyue Yang, Furui Liu, Zuozhu Liu, Xiaojian Ma, Zongqing Lu, Jun Zhu")]
public partial class CausalVAE<T> : NeuralNetworkBase<T>
{
    /// <summary>Weaker entries of the graph matrix don't count as an effect when <see cref="Intervene"/> sets a concept.</summary>
    private const double WeakestEffect = 0.3;

    private const int MaskLayers = 2;

    private readonly CausalVAEOptions _options;
    private readonly int _concepts;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly Random _random;

    /// <summary>The graph matrix, [cause, effect].</summary>
    [TrainableParameter]
    private Tensor<T> _graph;

    /// <summary>The matrix that compares the concepts with the encoder's output, [feature, feature].</summary>
    [TrainableParameter]
    private Tensor<T> _attention;

    // The labels seen in training: their number, and their means and sums of squared differences from the mean per concept.
    private double _labelCount;
    private double[] _labelMeans;
    private double[] _labelSquares;

    /// <summary>Creates a CausalVAE.</summary>
    /// <param name="architecture">The size of the images. An output size, when given, must be the number of concepts.</param>
    /// <param name="concepts">The number of labelled concepts.</param>
    /// <param name="options">The settings; null for the defaults.</param>
    /// <param name="optimizer">The optimizer; null for Adam with a learning rate of 0.001.</param>
    public CausalVAE(NeuralNetworkArchitecture<T> architecture, int concepts, CausalVAEOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture, new MeanSquaredErrorLoss<T>(), (options ??= new CausalVAEOptions()).MaxGradNorm)
    {
        if (concepts < 1) throw new ArgumentOutOfRangeException(nameof(concepts), concepts, "There must be at least one concept.");
        if (architecture.OutputSize > 0 && architecture.OutputSize != concepts)
        {
            throw new ArgumentException(
                $"The architecture has {architecture.OutputSize} outputs, but there are {concepts} concepts.", nameof(architecture));
        }

        if (architecture.Layers is { Count: > 0 })
            throw new ArgumentException("CausalVAE builds its own layers; set their sizes in CausalVAEOptions.", nameof(architecture));

        options.Validate(concepts);
        _options = options;
        Options = options;
        _concepts = concepts;
        _random = options.Seed is int seed ? RandomHelper.CreateSeededRandom(seed) : RandomHelper.CreateSecureRandom();
        _labelMeans = new double[concepts];
        _labelSquares = new double[concepts];
        _graph = new Tensor<T>(new[] { concepts, concepts });
        for (int k = 0; k < concepts * concepts && options.InitialGraph is not null; k++)
            _graph.SetFlat(k, NumOps.FromDouble(options.InitialGraph[k / concepts, k % concepts]));
        _attention = Normal(options.ConceptSize, options.ConceptSize);
        InitializeLayers();
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = 0.001,
                UseAdaptiveBetas = false,

                // CausalVAEOptions.MaxGradNorm decides, and the authors don't clip.
                EnableGradientClipping = false,
            });
    }

    /// <summary>The learned graph, [cause, effect]. An entry near zero means no effect.</summary>
    public Matrix<T> ConceptGraph => _graph.Clone().ToMatrix();

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <summary>The step inverts the graph matrix outside the tape, which a recorded plan would not repeat.</summary>
    protected override bool SupportsFusedCompiledTraining => false;

    /// <summary>A saved result builds the model again with its constructor; these two are the arguments besides the architecture.</summary>
    [JsonProperty("concepts")]
    private int SavedConcepts => _concepts;

    /// <inheritdoc cref="SavedConcepts"/>
    [JsonProperty("options")]
    private CausalVAEOptions SavedOptions => _options;

    private int Pixels => Architecture.CalculatedInputSize;

    /// <summary>
    /// The encoder, then for every concept the network that rebuilds it, then for every label its network, then for every
    /// concept its decoder.
    /// </summary>
    protected override void InitializeLayers()
    {
        var start = new TorchDefaultInitializationStrategy<T>(_random);
        AddNetwork(Pixels, _options.EncoderUnits, _concepts * _options.ConceptSize);
        for (int k = 0; k < _concepts; k++) AddNetwork(_options.ConceptSize, new[] { _options.MaskUnits }, _options.ConceptSize);
        for (int k = 0; k < _concepts; k++) AddNetwork(1, new[] { _options.MaskUnits }, 1);
        for (int k = 0; k < _concepts; k++) AddNetwork(_options.ConceptSize, _options.DecoderUnits, Pixels);

        void AddNetwork(int inputs, int[] hidden, int outputs)
        {
            foreach (int units in hidden)
            {
                AddLayer(inputs, new DenseLayer<T>(units, (IActivationFunction<T>)new ELUActivation<T>(), start));
                inputs = units;
            }

            AddLayer(inputs, new DenseLayer<T>(outputs, (IActivationFunction<T>)new IdentityActivation<T>(), start));
        }

        // The networks don't follow each other, so every layer learns its input size here.
        void AddLayer(int inputs, DenseLayer<T> layer)
        {
            layer.ResolveFromShape(new[] { 1, inputs });
            Layers.Add(layer);
        }
    }

    /// <summary>
    /// The features of every concept, [image, concept, feature]: what the decoders draw the images from.
    /// </summary>
    /// <param name="images">One image or a batch.</param>
    public Tensor<T> EncodeConcepts(Tensor<T> images)
        => WithoutTraining(images, flat => Flatten(Latent(flat).Latent, flat.Shape[0], _concepts, _options.ConceptSize));

    /// <summary>The images as the model draws them from its concepts, with values between 0 and 1.</summary>
    /// <param name="images">One image or a batch.</param>
    public Tensor<T> Reconstruct(Tensor<T> images)
        => WithoutTraining(images, flat => Engine.Reshape(Engine.Sigmoid(Draw(Latent(flat).Latent)), images.Shape.ToArray()));

    /// <summary>
    /// The images as they would look if <paramref name="concept"/> had the given value, with values between 0 and 1.
    /// </summary>
    /// <param name="images">One image or a batch.</param>
    /// <param name="concept">The number of the concept, from 0.</param>
    /// <param name="value">The new value, in the units of the concept's label.</param>
    /// <remarks>
    /// <para>
    /// The concepts that the set one affects change with it; its causes stay as they are. The authors' program does the same
    /// with a fixed list of causes and effects; here the learned graph decides.
    /// </para>
    /// </remarks>
    public Tensor<T> Intervene(Tensor<T> images, int concept, double value)
    {
        if (concept < 0 || concept >= _concepts)
            throw new ArgumentOutOfRangeException(nameof(concept), concept, $"The concepts are numbered from 0 to {_concepts - 1}.");
        if (double.IsNaN(value) || double.IsInfinity(value))
            throw new ArgumentOutOfRangeException(nameof(value), value, "The value of a concept must be finite.");
        var (centres, scales) = LabelUnits();
        return WithoutTraining(images, flat => Engine.Reshape(
            Engine.Sigmoid(Draw(Latent(flat, concept, (value - centres[concept]) / scales[concept]).Latent)), images.Shape.ToArray()));
    }

    /// <summary>One value per concept, in the units of the labels.</summary>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        var flat = Rows(input, out bool single);
        var means = Engine.TensorTranspose(Engine.ReduceMean(Latent(flat).Latent, new[] { 2 }, false));
        var (centres, scales) = LabelUnits();
        var labels = Engine.TensorAdd(
            Engine.TensorMultiply(means, Engine.TensorBroadcastTo(Row(scales), means.Shape.ToArray())),
            Engine.TensorBroadcastTo(Row(centres), means.Shape.ToArray()));
        return single ? Engine.Reshape(labels, new[] { _concepts }) : labels;
    }

    /// <inheritdoc/>
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => PredictCore(input);

    /// <inheritdoc/>
    protected override IReadOnlyList<Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> target)
    {
        var flat = Rows(input, out _);
        int rows = flat.Shape[0];
        if (target.Length != rows * _concepts)
        {
            throw new ArgumentException(
                $"The targets must be one label per concept, [{rows}, {_concepts}]; got [{string.Join(", ", target.Shape.ToArray())}].",
                nameof(target));
        }

        var labels = Engine.Reshape(target, new[] { rows, _concepts });
        SeeLabels(labels);
        var (centres, scales) = LabelUnits();
        var shape = new[] { rows, _concepts };
        var priors = Engine.TensorDivide(
            Engine.TensorSubtract(labels, Engine.TensorBroadcastTo(Row(centres), shape)),
            Engine.TensorBroadcastTo(Row(scales), shape));
        var noise = Normal(_concepts, rows, _options.ConceptSize);
        return new[]
        {
            new Training.TrainingObjective<T>(new[] { flat, labels, priors, noise },
                data => Loss(data[0], data[1], data[2], data[3])),
        };
    }

    /// <summary>
    /// The authors' loss: the error of the images, the two pulls towards the priors, the errors of the rebuilt concepts and
    /// labels, and the penalty on cycles.
    /// </summary>
    /// <param name="images">[image, pixel], with values between 0 and 1.</param>
    /// <param name="labels">[image, concept], in their own units.</param>
    /// <param name="priors">[image, concept], the standardized labels.</param>
    /// <param name="noise">[concept, image, feature], standard normal.</param>
    internal Tensor<T> Loss(Tensor<T> images, Tensor<T> labels, Tensor<T> priors, Tensor<T> noise)
    {
        int rows = images.Shape[0], size = _options.ConceptSize;
        var (exogenous, endogenous, latent) = Latent(images);
        var labelColumns = Engine.Reshape(Engine.TensorTranspose(labels), new[] { _concepts, rows, 1 });
        var rebuiltLabels = Networks(Combine(Engine.TensorTranspose(_graph), labelColumns), LabelMasks, MaskLayers);
        var sample = Engine.TensorAdd(latent,
            Engine.TensorMultiplyScalar(noise, NumOps.FromDouble(Math.Sqrt(_options.LatentVariance))));
        var drawn = Draw(sample);

        // All variances are 1. The authors sum the image error over the width only and take the mean over the rest.
        var prior = Engine.TensorBroadcastTo(
            Engine.Reshape(Engine.TensorTranspose(priors), new[] { _concepts, rows, 1 }), new[] { _concepts, rows, size });
        int width = Architecture.InputWidth > 0 ? Architecture.InputWidth : Pixels;
        var loss = Scaled(Engine.TensorSubtract(Engine.Softplus(drawn), Engine.TensorMultiply(drawn, images)),
            (double)width / (rows * Pixels));
        loss = Engine.TensorAdd(loss, Squares(exogenous, 0.5 * _options.LatentPriorWeight / rows));
        loss = Engine.TensorAdd(loss, Squares(Engine.TensorSubtract(endogenous, prior), 0.5 * _options.ConceptPriorWeight / rows));
        loss = Engine.TensorAdd(loss, Squares(Engine.TensorSubtract(latent, prior), 0.5 / rows));
        loss = Engine.TensorAdd(loss, Squares(Engine.TensorSubtract(rebuiltLabels, labelColumns), 1.0 / (rows * _concepts)));
        var cycles = Cycles();
        loss = Engine.TensorAdd(loss, Engine.TensorMultiplyScalar(cycles, NumOps.FromDouble(_options.CyclePenalty)));
        return Engine.TensorAdd(loss, Engine.TensorMultiplyScalar(
            Engine.TensorMultiply(cycles, cycles), NumOps.FromDouble(_options.SquaredCyclePenalty)));
    }

    private int LatentMasks => _options.EncoderUnits.Length + 1;

    private int LabelMasks => LatentMasks + (MaskLayers * _concepts);

    private int Decoders => LabelMasks + (MaskLayers * _concepts);

    /// <summary>
    /// The encoder's output, the concepts that follow from it, and the rebuilt concepts that the decoders read, all
    /// [concept, image, feature]. With <paramref name="set"/> that concept gets <paramref name="value"/> in all its features.
    /// </summary>
    private (Tensor<T> Exogenous, Tensor<T> Endogenous, Tensor<T> Latent) Latent(Tensor<T> images, int? set = null, double value = 0)
    {
        int rows = images.Shape[0], size = _options.ConceptSize;
        var encoded = images;
        for (int layer = 0; layer < LatentMasks; layer++) encoded = Layers[layer].Forward(encoded);
        var byImage = Engine.Reshape(encoded, new[] { rows, _concepts, size });
        var exogenous = Engine.TensorPermute(byImage, new[] { 1, 0, 2 });
        var causes = Engine.TensorTranspose(_graph);
        var endogenous = Combine(StructuralSolution(causes), exogenous);

        // A concept without effects is changed at the end only, one without causes at the start only, as the authors do.
        bool causesOthers = set is int from && Enumerable.Range(0, _concepts).Any(j => j != from && Affects(from, j));
        bool hasCauses = set is int to && Enumerable.Range(0, _concepts).Any(i => i != to && Affects(i, to));
        if (causesOthers) endogenous = With(endogenous);
        var masked = Networks(Combine(causes, endogenous), LatentMasks, MaskLayers);

        // Attention between the concepts of an image, normalized over the first of them.
        var left = Engine.Reshape(Engine.TensorPermute(endogenous, new[] { 1, 0, 2 }), new[] { rows * _concepts, size });
        var projected = Engine.Reshape(Engine.TensorMatMul(left, _attention), new[] { rows, _concepts, size });
        var similarity = Engine.TensorSigmoid(
            Engine.TensorBatchMatMul(projected, Engine.TensorPermute(byImage, new[] { 0, 2, 1 })));
        var shares = Engine.TensorPermute(
            Engine.Softmax(Engine.TensorPermute(similarity, new[] { 0, 2, 1 }), -1), new[] { 0, 2, 1 });
        var attended = Engine.TensorPermute(Engine.TensorBatchMatMul(shares, byImage), new[] { 1, 0, 2 });
        if (causesOthers && !hasCauses) attended = With(attended);
        var latent = Engine.TensorAdd(masked, attended);
        if (set is not null && (hasCauses || !causesOthers)) latent = With(latent);
        return (exogenous, endogenous, latent);

        bool Affects(int cause, int effect) => Math.Abs(NumOps.ToDouble(_graph[cause, effect])) >= WeakestEffect;

        Tensor<T> With(Tensor<T> concepts)
        {
            var parts = Enumerable.Range(0, _concepts).Select(k => k == set
                ? Engine.TensorAddScalar(new Tensor<T>(new[] { 1, rows, size }), NumOps.FromDouble(value))
                : Engine.TensorSlice(concepts, new[] { k, 0, 0 }, new[] { 1, rows, size })).ToArray();
            return Engine.TensorConcatenate(parts, 0);
        }
    }

    /// <summary>The logits of the images: the mean of what the decoders draw, [image, pixel].</summary>
    private Tensor<T> Draw(Tensor<T> latent)
        => Engine.ReduceMean(Networks(latent, Decoders, _options.DecoderUnits.Length + 1), new[] { 0 }, false);

    /// <summary>Applies to each concept [concept, image, feature] its own network, the first of which begins at a layer.</summary>
    private Tensor<T> Networks(Tensor<T> concepts, int firstLayer, int layers)
    {
        int rows = concepts.Shape[1], size = concepts.Shape[2];
        var results = new Tensor<T>[_concepts];
        for (int k = 0; k < _concepts; k++)
        {
            var values = Engine.Reshape(
                Engine.TensorSlice(concepts, new[] { k, 0, 0 }, new[] { 1, rows, size }), new[] { rows, size });
            for (int layer = 0; layer < layers; layer++) values = Layers[firstLayer + (k * layers) + layer].Forward(values);
            results[k] = Engine.Reshape(values, new[] { 1, rows, values.Shape[1] });
        }

        return Engine.TensorConcatenate(results, 0);
    }

    /// <summary>Weighted sums of the concepts, with <paramref name="weights"/>[result, concept].</summary>
    private Tensor<T> Combine(Tensor<T> weights, Tensor<T> concepts)
    {
        var shape = concepts.Shape.ToArray();
        return Engine.Reshape(
            Engine.TensorMatMul(weights, Engine.Reshape(concepts, new[] { _concepts, shape[1] * shape[2] })), shape);
    }

    /// <summary>
    /// (I - A')^-1. With P its value, P + P (A' - A'_0) P has that value at A = A_0 and also its derivative.
    /// </summary>
    private Tensor<T> StructuralSolution(Tensor<T> causes)
    {
        var shape = new[] { _concepts, _concepts };
        Tensor<T> fixedCauses, inverse;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            fixedCauses = _graph.Clone().Transpose(new[] { 1, 0 });
            var identity = Engine.TensorEye<T>(_concepts);
            var (solution, info) = LinalgDispatch<T>.SolveEx(Engine.TensorSubtract(identity, fixedCauses), identity);
            if (Engine.TensorCountNonzero(info) > 0)
            {
                throw new InvalidOperationException(
                    "The graph between the concepts has no solution (I - A is singular). Use a smaller learning rate.");
            }

            inverse = Engine.Reshape(solution, shape);
        }

        return Engine.TensorAdd(inverse, Engine.TensorMatMul(
            Engine.TensorMatMul(inverse, Engine.TensorSubtract(causes, fixedCauses)), inverse));
    }

    /// <summary>tr((I + A o A / d)^d) - d, which is zero without cycles.</summary>
    private Tensor<T> Cycles()
    {
        var identity = Engine.TensorEye<T>(_concepts);
        var step = Engine.TensorAdd(identity, Engine.TensorMultiplyScalar(
            Engine.TensorMultiply(_graph, _graph), NumOps.FromDouble(1.0 / _concepts)));
        Tensor<T>? power = null;
        for (int exponent = _concepts; exponent > 0; exponent >>= 1)
        {
            if ((exponent & 1) == 1) power = power is null ? step : Engine.TensorMatMul(power, step);
            if (exponent > 1) step = Engine.TensorMatMul(step, step);
        }

        return Engine.TensorAddScalar(Scaled(Engine.TensorMultiply(power ?? identity, identity), 1), NumOps.FromDouble(-_concepts));
    }

    private Tensor<T> Squares(Tensor<T> values, double weight) => Scaled(Engine.TensorMultiply(values, values), weight);

    /// <summary>The sum of all values times a weight.</summary>
    private Tensor<T> Scaled(Tensor<T> values, double weight) => Engine.TensorMultiplyScalar(
        Engine.ReduceSum(values, Enumerable.Range(0, values.Shape.Length).ToArray(), false), NumOps.FromDouble(weight));

    /// <summary>The images as [image, pixel].</summary>
    private Tensor<T> Rows(Tensor<T> images, out bool single)
    {
        int rows = images.Length / Pixels;
        if (rows * Pixels != images.Length || rows == 0)
        {
            throw new ArgumentException(
                $"An image has {Pixels} values; got [{string.Join(", ", images.Shape.ToArray())}].", nameof(images));
        }

        single = rows == 1 && images.Shape[0] != 1;
        return Engine.Reshape(images, new[] { rows, Pixels });
    }

    private Tensor<T> Flatten(Tensor<T> concepts, int rows, int count, int size)
        => Engine.Reshape(Engine.TensorPermute(concepts, new[] { 1, 0, 2 }), new[] { rows, count, size });

    private Tensor<T> WithoutTraining(Tensor<T> images, Func<Tensor<T>, Tensor<T>> compute)
    {
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return compute(Rows(images, out bool single));
    }

    /// <summary>Adds the labels of a batch to the running means and spreads (Chan et al. 1983).</summary>
    private void SeeLabels(Tensor<T> labels)
    {
        if (_options.LabelCentres is not null && _options.LabelScales is not null) return;
        int rows = labels.Shape[0];
        double total = _labelCount + rows;
        for (int k = 0; k < _concepts; k++)
        {
            double mean = 0, squares = 0;
            for (int i = 0; i < rows; i++) mean += NumOps.ToDouble(labels[i, k]) / rows;
            for (int i = 0; i < rows; i++) squares += Math.Pow(NumOps.ToDouble(labels[i, k]) - mean, 2);
            double difference = mean - _labelMeans[k];
            _labelMeans[k] += difference * rows / total;
            _labelSquares[k] += squares + (difference * difference * _labelCount * rows / total);
        }

        _labelCount = total;
    }

    /// <summary>The zero and the unit of every label. Labels that don't vary, or were never seen, have the unit 1.</summary>
    private (double[] Centres, double[] Scales) LabelUnits()
        => (_options.LabelCentres ?? _labelMeans, _options.LabelScales ?? _labelSquares
            .Select(squares => squares > 0 ? Math.Sqrt(squares / _labelCount) : 1).ToArray());

    private Tensor<T> Row(double[] values)
        => new(values.Select(value => NumOps.FromDouble(value)).ToArray(), new[] { 1, values.Length });

    private Tensor<T> Normal(params int[] shape)
    {
        var values = new T[shape.Aggregate(1, (a, b) => a * b)];
        for (int k = 0; k < values.Length; k++) values[k] = NumOps.FromDouble(_random.NextGaussian());
        return new Tensor<T>(values, shape);
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata() => new()
    {
        Name = "CausalVAE",
        FeatureCount = Pixels,
        Complexity = ParameterCount,
        Description = $"CausalVAE with {_concepts} concepts of {_options.ConceptSize} features",
        AdditionalInfo = new Dictionary<string, object>
        {
            { "Concepts", _concepts },
            { "ConceptSize", _options.ConceptSize },
        },
    };
}
