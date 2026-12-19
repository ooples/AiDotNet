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
/// student and the teacher, from <see cref="Models.Options.KnowledgeDistillationOptions{T, TInput, TOutput}.FeatureLayerPairs"/>.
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
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
internal sealed class FeatureDistillationObjective<T> : IDistillationAuxiliaryObjective<T>
{
    private const string LayerPrefix = "Layer_";

    private readonly NeuralNetworkBase<T> _student;
    private readonly Func<Tensor<T>, Tensor<T>> _teacher;
    private readonly NeuralNetworkBase<T>? _teacherNetwork;
    private readonly (string Teacher, string Student)[] _pairs;
    private readonly double _weight;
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
    internal FeatureDistillationObjective(
        NeuralNetworkBase<T> student, Func<Tensor<T>, Tensor<T>> teacher, NeuralNetworkBase<T>? teacherNetwork,
        IEnumerable<string> layerPairs, double weight)
    {
        _student = student ?? throw new ArgumentNullException(nameof(student));
        _teacher = teacher ?? throw new ArgumentNullException(nameof(teacher));
        _teacherNetwork = teacherNetwork;
        if (layerPairs is null) throw new ArgumentNullException(nameof(layerPairs));
        if (double.IsNaN(weight) || weight < 0 || weight > 1)
            throw new ArgumentOutOfRangeException(nameof(weight), weight, "FeatureWeight must be in [0, 1].");
        _weight = weight;
        _pairs = layerPairs.Select(Parse).ToArray();
        if (_pairs.Length == 0)
            throw new ArgumentException("FeatureLayerPairs needs at least one \"teacher:student\" pair.", nameof(layerPairs));
        _studentNeedsObserver = _pairs.Any(p => p.Student.StartsWith(LayerPrefix, StringComparison.Ordinal));
        _teacherNeedsObserver = _pairs.Any(p => p.Teacher.StartsWith(LayerPrefix, StringComparison.Ordinal));
        _markTrainingForward = () => _trainingCallsStart = _studentObserver?.Calls.Count ?? 0;
    }

    private static (string Teacher, string Student) Parse(string pair)
    {
        var parts = (pair ?? string.Empty).Split(':');
        if (parts.Length != 2 || string.IsNullOrWhiteSpace(parts[0]) || string.IsNullOrWhiteSpace(parts[1]))
            throw new ArgumentException($"A feature layer pair is \"teacher_feature:student_feature\"; got \"{pair}\".", nameof(pair));
        return (parts[0].Trim(), parts[1].Trim());
    }

    /// <inheritdoc />
    public double MainLossWeight => 1.0 - _weight;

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
        Tensor<T>? total = null;
        foreach (var (teacherName, studentName) in _pairs)
        {
            if (!student.TryGetValue(studentName, out var s))
                throw new InvalidOperationException(
                    $"The student's training forward produced no feature named \"{studentName}\". Name a layer output as "
                    + "GetNamedLayerActivations keys it (\"Layer_{index}_{Type}\") or a feature the model reports.");
            var t = teacher[teacherName];
            if (s.Length != t.Length)
                throw new InvalidOperationException(
                    $"Feature pair \"{teacherName}:{studentName}\" has teacher shape [{string.Join(", ", t.Shape.ToArray())}] "
                    + $"and student shape [{string.Join(", ", s.Shape.ToArray())}]; feature distillation needs equal sizes.");
            var difference = engine.TensorSubtract(engine.Reshape(s, t.Shape.ToArray()), t);
            var squared = engine.TensorMultiply(difference, difference);
            var mse = engine.ReduceMean(squared, Enumerable.Range(0, squared.Rank).ToArray(), false);
            total = total is null ? mse : engine.TensorAdd(total, mse);
        }

        if (total is null) return null;
        var numOps = MathHelper.GetNumericOperations<T>();
        return engine.TensorMultiplyScalar(total, numOps.FromDouble(_weight / _pairs.Length));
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
