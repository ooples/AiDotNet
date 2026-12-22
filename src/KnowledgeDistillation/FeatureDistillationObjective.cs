using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Graph;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.KnowledgeDistillation;

/// <summary>
/// Feature distillation (FitNets, Romero et al. 2015): the mean squared error between named intermediate features of the
/// student and the teacher, from <see cref="Models.Options.KnowledgeDistillationOptions{T, TInput, TOutput}.FeatureLayerPairs"/>,
/// and attention transfer (Zagoruyko and Komodakis 2017) between the layers of
/// <see cref="Models.Options.KnowledgeDistillationOptions{T, TInput, TOutput}.AttentionLayers"/>.
/// </summary>
/// <remarks>
/// <para>
/// A feature is named either as <see cref="NeuralNetworkBase{T}.GetNamedLayerActivations"/> keys a layer's output
/// (<c>Layer_{i}_{Type}</c>), or by the name a model reports it under through <see cref="DistillationFeatureTap{T}"/>
/// (every SAM-family model reports its image embedding as <c>image_encoder</c>).
/// </para>
/// <para>
/// Each step runs the teacher on the step's input without gradients and keeps the teacher's features; the student's
/// features are taken from its own training forward, on the tape. The term is <c>FeatureWeight</c> times the mean over
/// the pairs of each pair's mean squared error, and the strategy's own loss is weighted by <c>1 − FeatureWeight</c>, so
/// a weight of 1 is pure feature distillation (MobileSAM's decoupled encoder distillation).
/// </para>
/// <para>
/// An attention pair compares where the two layers are active, not the activations: each sample's map is the mean of the
/// squared activations over the channels, scaled to unit length. As in the authors' code, a pair's term is the mean squared
/// difference of the maps over the batch and the positions, and <c>AttentionWeight</c> (their β) times the sum over the
/// pairs is added to the main loss. The channel counts may differ; the positions must match.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
internal sealed class FeatureDistillationObjective<T> : IDistillationAuxiliaryObjective<T>
{
    private const string LayerPrefix = "Layer_";

    private readonly NeuralNetworkBase<T> _student;
    private readonly Func<Tensor<T>, Tensor<T>> _teacher;
    private readonly NeuralNetworkBase<T>? _teacherNetwork;
    private readonly (string Teacher, string Student, bool Attention)[] _pairs;
    private readonly double _featureWeight;
    private readonly bool _studentNeedsObserver;
    private readonly bool _teacherNeedsObserver;

    private Dictionary<string, Tensor<T>>? _teacherFeatures;
    private DistillationFeatureTap<T>? _studentTap;
    private LayerForwardObserver<T>? _studentObserver;
    // The student's features of the step's main training forward, taken before any other objective runs a forward.
    private Dictionary<string, Tensor<T>>? _studentFeatures;
    // Where the training forward's calls begin in the observer: after a warm-up forward that sized lazy layers.
    private int _trainingCallsStart;
    private readonly Action _markTrainingForward;
    private IDisposable? _checkpointingSuspension;

    /// <summary>Creates the objective.</summary>
    /// <param name="student">The student network.</param>
    /// <param name="teacher">Runs the teacher on a step's input.</param>
    /// <param name="teacherNetwork">The teacher as a network, which keys its layers' outputs; null for another teacher.</param>
    /// <param name="layerPairs">The <c>teacher:student</c> feature pairs.</param>
    /// <param name="weight">The feature term's weight in [0, 1].</param>
    /// <param name="attentionLayers">
    /// The layers whose attention maps are matched: one name for both models, or a <c>teacher:student</c> pair.
    /// </param>
    /// <param name="attentionWeight">The factor β of the attention term, which is added to the main loss.</param>
    internal FeatureDistillationObjective(
        NeuralNetworkBase<T> student, Func<Tensor<T>, Tensor<T>> teacher, NeuralNetworkBase<T>? teacherNetwork,
        IEnumerable<string> layerPairs, double weight, IEnumerable<string> attentionLayers, double attentionWeight)
    {
        _student = student ?? throw new ArgumentNullException(nameof(student));
        _teacher = teacher ?? throw new ArgumentNullException(nameof(teacher));
        _teacherNetwork = teacherNetwork;
        if (layerPairs is null) throw new ArgumentNullException(nameof(layerPairs));
        if (double.IsNaN(weight) || weight < 0 || weight > 1)
            throw new ArgumentOutOfRangeException(nameof(weight), weight, "FeatureWeight must be in [0, 1].");
        if (attentionLayers is null) throw new ArgumentNullException(nameof(attentionLayers));
        if (double.IsNaN(attentionWeight) || double.IsInfinity(attentionWeight) || attentionWeight < 0)
            throw new ArgumentOutOfRangeException(
                nameof(attentionWeight), attentionWeight, "AttentionWeight must be finite and not negative.");
        _pairs = layerPairs.Select(pair => Parse(pair, attention: false))
            .Concat(attentionLayers.Select(ParseAttention)).ToArray();
        if (_pairs.Length == 0)
            throw new ArgumentException(
                "Feature distillation needs at least one \"teacher:student\" feature pair or attention layer.", nameof(layerPairs));
        // A term without pairs is absent, whatever its weight says.
        _featureWeight = _pairs.Any(p => !p.Attention) ? weight : 0.0;
        AttentionWeight = attentionWeight;
        _studentNeedsObserver = _pairs.Any(p => p.Student.StartsWith(LayerPrefix, StringComparison.Ordinal));
        _teacherNeedsObserver = _pairs.Any(p => p.Teacher.StartsWith(LayerPrefix, StringComparison.Ordinal));
        _markTrainingForward = () => _trainingCallsStart = _studentObserver?.Calls.Count ?? 0;
    }

    private static (string Teacher, string Student, bool Attention) ParseAttention(string layer)
        => Parse(layer is not null && layer.Contains(":") ? layer : $"{layer}:{layer}", attention: true);

    private static (string Teacher, string Student, bool Attention) Parse(string pair, bool attention)
    {
        var parts = (pair ?? string.Empty).Split(':');
        if (parts.Length != 2 || string.IsNullOrWhiteSpace(parts[0]) || string.IsNullOrWhiteSpace(parts[1]))
            throw new ArgumentException($"A feature layer pair is \"teacher_feature:student_feature\"; got \"{pair}\".", nameof(pair));
        return (parts[0].Trim(), parts[1].Trim(), attention);
    }

    /// <summary>The factor of the attention loss, which a schedule changes between epochs.</summary>
    internal double AttentionWeight { get; set; }

    /// <inheritdoc />
    public double MainLossWeight => 1.0 - _featureWeight;

    /// <inheritdoc />
    public void BeginStep(Tensor<T> input, Tensor<T>? labels)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        EndStep();
        _teacherFeatures = TeacherFeatures(input);
        _studentTap = new DistillationFeatureTap<T>(copy: false);
        if (_studentNeedsObserver)
        {
            // A named layer's output must be the one the training forward computed on the tape: a checkpointed segment
            // runs its inner layers without recording, so the feature term would reach no student parameter.
            _checkpointingSuspension = _student.SuspendGradientCheckpointing();
            _trainingCallsStart = 0;
            _student.AfterShapeWarmupForward += _markTrainingForward;
            _studentObserver = new LayerForwardObserver<T>();
        }
    }

    private Dictionary<string, Tensor<T>> TeacherFeatures(Tensor<T> input)
    {
        var wanted = new HashSet<string>(_pairs.Select(p => p.Teacher), StringComparer.Ordinal);
        var features = new Dictionary<string, Tensor<T>>(StringComparer.Ordinal);
        using (new NoGradScope<T>())
        using (var tap = new DistillationFeatureTap<T>(copy: true))
        {
            var observer = _teacherNeedsObserver ? new LayerForwardObserver<T>() : null;
            try
            {
                _teacher(input);
                if (observer is not null)
                {
                    var keyed = _teacherNetwork is not null
                        ? _teacherNetwork.KeyLayerCalls(observer.Calls, wanted.Contains, copy: true)
                        : KeyByCallOrder(observer.Calls, wanted);
                    foreach (var feature in keyed) features[feature.Key] = feature.Value;
                }
            }
            finally
            {
                observer?.Dispose();
            }

            foreach (var feature in tap.Features)
                if (wanted.Contains(feature.Key)) features[feature.Key] = feature.Value;
        }

        foreach (var name in wanted)
            if (!features.ContainsKey(name))
                throw new InvalidOperationException(
                    $"The teacher produced no feature named \"{name}\". Name a layer output as GetNamedLayerActivations keys it "
                    + "(\"Layer_{index}_{Type}\") or a feature the model reports (such as \"image_encoder\" for the SAM family).");
        return features;
    }

    /// <summary>Layer-output keys for a teacher that is not a network: the call order and the layer's type.</summary>
    private static Dictionary<string, Tensor<T>> KeyByCallOrder(
        IReadOnlyList<(AiDotNet.Interfaces.ILayer<T> Layer, Tensor<T> Input, Tensor<T> Output)> calls, HashSet<string> wanted)
    {
        var keyed = new Dictionary<string, Tensor<T>>(StringComparer.Ordinal);
        for (int i = 0; i < calls.Count; i++)
        {
            string key = $"{LayerPrefix}{i}_{calls[i].Layer.GetType().Name}";
            if (wanted.Contains(key) && calls[i].Output is { } output) keyed[key] = output.Clone();
        }
        return keyed;
    }

    /// <inheritdoc />
    /// <remarks>
    /// Layer outputs are keyed as <see cref="NeuralNetworkBase{T}.GetNamedLayerActivations"/> and the teacher side key
    /// them, <c>#n</c> suffixes on a layer's later calls included, counting from the training forward: a warm-up forward
    /// that sized lazily shaped layers before it is left out. The observer stops here, so a forward another objective
    /// runs afterwards (multi-token prediction's heads call the output head again) is not taken for this one.
    /// </remarks>
    public void CaptureMainForward()
    {
        if (_studentFeatures is not null || _studentTap is not { } tap) return;
        var student = new Dictionary<string, Tensor<T>>(StringComparer.Ordinal);
        if (_studentObserver is { } observer)
        {
            var wanted = new HashSet<string>(_pairs.Select(p => p.Student), StringComparer.Ordinal);
            // The calls since the builder's shape warm-up (when it ran one), then the training forward among them: a
            // warm-up forward off the tape that raised no event is skipped by where the tape starts.
            var calls = new List<(AiDotNet.Interfaces.ILayer<T> Layer, Tensor<T> Input, Tensor<T> Output)>();
            for (int i = Math.Max(0, _trainingCallsStart); i < observer.Calls.Count; i++) calls.Add(observer.Calls[i]);
            foreach (var feature in _student.KeyLayerCalls(TrainingForwardCalls(calls), wanted.Contains, copy: false))
                student[feature.Key] = feature.Value;
            observer.Dispose();
            _studentObserver = null;
            _student.AfterShapeWarmupForward -= _markTrainingForward;
        }
        foreach (var feature in tap.Features) student[feature.Key] = feature.Value;
        _studentFeatures = student;
    }

    /// <inheritdoc />
    public Tensor<T>? ComputeTapeLoss(Tensor<T> mainPrediction)
    {
        var teacher = _teacherFeatures;
        if (teacher is null || _studentTap is null) return null;
        CaptureMainForward();
        var student = _studentFeatures ?? throw new InvalidOperationException("The student's features were not captured.");

        var engine = AiDotNetEngine.Current;
        var numOps = MathHelper.GetNumericOperations<T>();
        double featureShare = _featureWeight / Math.Max(1, _pairs.Count(p => !p.Attention));
        Tensor<T>? total = null;
        foreach (var (teacherName, studentName, attention) in _pairs)
        {
            if (!student.TryGetValue(studentName, out var s))
                throw new InvalidOperationException(
                    $"The student's training forward produced no feature named \"{studentName}\". Name a layer output as "
                    + "GetNamedLayerActivations keys it (\"Layer_{index}_{Type}\") or a feature the model reports.");
            var t = teacher[teacherName];
            if (attention)
            {
                var distance = engine.TensorMultiplyScalar(
                    AttentionMapDistance(engine, s, t, $"{teacherName}:{studentName}"), numOps.FromDouble(AttentionWeight));
                total = total is null ? distance : engine.TensorAdd(total, engine.Reshape(distance, total.Shape.ToArray()));
                continue;
            }

            if (s.Length != t.Length)
                throw new InvalidOperationException(
                    $"Feature pair \"{teacherName}:{studentName}\" has teacher shape [{string.Join(", ", t.Shape.ToArray())}] "
                    + $"and student shape [{string.Join(", ", s.Shape.ToArray())}]; feature distillation needs equal sizes.");
            var difference = engine.TensorSubtract(engine.Reshape(s, t.Shape.ToArray()), t);
            var squared = engine.TensorMultiply(difference, difference);
            var mse = engine.TensorMultiplyScalar(
                engine.ReduceMean(squared, Enumerable.Range(0, squared.Rank).ToArray(), false), numOps.FromDouble(featureShare));
            total = total is null ? mse : engine.TensorAdd(total, engine.Reshape(mse, total.Shape.ToArray()));
        }

        return total;
    }

    /// <summary>
    /// The mean over samples and positions of <c>(Q_S/‖Q_S‖ − Q_T/‖Q_T‖)²</c>, with the paper's <c>F²_sum</c> maps:
    /// <c>at_loss</c> of the authors' code (github.com/szagoruyko/attention-transfer, utils.py).
    /// </summary>
    /// <remarks>
    /// Equation 2 of the paper writes <c>β/2</c> and an unsquared norm, but the paper's β, "10³ divided by number of
    /// elements in attention map and batch size", is that of the code, whose experiments run <c>--beta 1e+3</c>.
    /// </remarks>
    private static Tensor<T> AttentionMapDistance(IEngine engine, Tensor<T> student, Tensor<T> teacher, string pair)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var s = AttentionMap(engine, student, pair);
        var t = AttentionMap(engine, teacher, pair);
        if (s.Shape[0] != t.Shape[0] || s.Shape[1] != t.Shape[1])
            throw new InvalidOperationException(
                $"Attention pair \"{pair}\" has teacher shape [{string.Join(", ", teacher.Shape.ToArray())}] and student shape "
                + $"[{string.Join(", ", student.Shape.ToArray())}]; attention transfer needs the same samples and positions "
                + "(only the channels may differ).");

        // For unit vectors, ‖a − b‖² = 2 − 2·a·b, which needs no broadcast division of the maps by their norms.
        var positions = new[] { 1 };
        var dot = engine.ReduceSum(engine.TensorMultiply(s, t), positions, false);
        var squaredNorms = engine.TensorMultiply(
            engine.ReduceSum(engine.TensorSquare(s), positions, false), engine.ReduceSum(engine.TensorSquare(t), positions, false));
        var cosine = engine.TensorDivide(dot, engine.TensorSqrt(engine.TensorAddScalar(squaredNorms, numOps.FromDouble(1e-30))));
        var distances = engine.TensorAddScalar(engine.TensorMultiplyScalar(cosine, numOps.FromDouble(-2.0)), numOps.FromDouble(2.0));
        return engine.TensorMultiplyScalar(
            engine.ReduceMean(distances, new[] { 0 }, false), numOps.FromDouble(1.0 / s.Shape[1]));
    }

    /// <summary>Each sample's mean squared activation over the channels, as <c>[samples, positions]</c>.</summary>
    private static Tensor<T> AttentionMap(IEngine engine, Tensor<T> activation, string pair)
    {
        if (activation.Rank < 3)
            throw new NotSupportedException(
                $"Attention pair \"{pair}\" names a layer whose output [{string.Join(", ", activation.Shape.ToArray())}] has no "
                + "positions; attention transfer needs [batch, positions, features] or [batch, channels, height, width].");
        int channelAxis = activation.Rank == 3 ? 2 : 1;
        int samples = activation.Shape[0];
        int positions = activation.Length / (samples * activation.Shape[channelAxis]);
        return engine.Reshape(
            engine.ReduceMean(engine.TensorSquare(activation), new[] { channelAxis }, false), new[] { samples, positions });
    }

    /// <summary>
    /// The calls of the step's training forward among those the student's observer recorded since the step began.
    /// </summary>
    /// <remarks>
    /// A first step may run one forward without gradients before it (a warm-up that sizes lazily shaped layers), and
    /// none of that forward's outputs is on the tape. The training forward is the one from the first call whose output
    /// carries a gradient, backed up to where that forward started: its leading calls that come before any trainable
    /// layer have no gradient either, and the forward starts with the layer every forward of the model starts with.
    /// Later forwards (another objective running the student's layers again) are scored after this one
    /// (<see cref="CompositeDistillationObjective{T}"/> scores feature terms first), so they are not among the calls yet.
    /// </remarks>
    private static IReadOnlyList<(AiDotNet.Interfaces.ILayer<T> Layer, Tensor<T> Input, Tensor<T> Output)> TrainingForwardCalls(
        IReadOnlyList<(AiDotNet.Interfaces.ILayer<T> Layer, Tensor<T> Input, Tensor<T> Output)> calls)
    {
        int onTape = -1;
        for (int i = 0; i < calls.Count; i++)
            if (calls[i].Output?.GradFn is not null) { onTape = i; break; }
        if (onTape <= 0) return calls;
        var first = calls[0].Layer;
        int start = 0;
        for (int i = onTape; i >= 0; i--)
            if (ReferenceEquals(calls[i].Layer, first)) { start = i; break; }
        if (start == 0) return calls;
        var forward = new List<(AiDotNet.Interfaces.ILayer<T> Layer, Tensor<T> Input, Tensor<T> Output)>(calls.Count - start);
        for (int i = start; i < calls.Count; i++) forward.Add(calls[i]);
        return forward;
    }

    /// <inheritdoc />
    public void EndStep()
    {
        _student.AfterShapeWarmupForward -= _markTrainingForward;
        _studentObserver?.Dispose();
        _studentObserver = null;
        _studentTap?.Dispose();
        _studentTap = null;
        _checkpointingSuspension?.Dispose();
        _checkpointingSuspension = null;
        _studentFeatures = null;
        _teacherFeatures = null;
        _trainingCallsStart = 0;
    }
}
