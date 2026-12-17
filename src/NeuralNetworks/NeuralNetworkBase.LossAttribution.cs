using AiDotNet.Diagnostics;
using AiDotNet.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Measured loss attribution shared by every neural network: FP16 stored-bit entropy of every parameter tensor,
/// held-out token NLL and stored information, per-layer zero-ablation and bit-plane sensitivity, and NLL
/// stratification. Produced at the end of training when the profiling configuration asks for it.
/// </summary>
public abstract partial class NeuralNetworkBase<T>
{
    private static readonly int[] FrequencyRankBounds = { 0, 9, 99, 999, 9999, 99999 };
    private static readonly int[] PositionBounds = { 15, 63, 255, 1023, 4095, 16383 };

    /// <summary>Tolerance on each probability and on each row's sum when an output is read as probabilities.</summary>
    private const double ProbabilityRowTolerance = 1e-3;

    /// <summary>How the network's output encodes the categorical distribution its loss scores.</summary>
    private enum CategoricalOutputKind
    {
        Logits,
        Probabilities,
    }

    /// <summary>
    /// The loss-attribution report of <see cref="MeasureLossAttribution"/>: the measured evaluation sections alone, with
    /// no build-prediction or weight-histogram sections.
    /// </summary>
    internal LossAttributionReport ComputeLossAttribution(
        Tensor<T>? evalInput, Tensor<T>? evalTarget, LossAttributionRequest request, Tensor<T>? trainingTargets = null)
        => MeasureLossAttribution(evalInput, evalTarget, request, trainingTargets).ToReport();

    /// <summary>
    /// Measures the loss-attribution report on the trained network. Sections that cannot be measured are left
    /// <c>null</c> with the reason in <see cref="LossAttributionMeasurement.Notes"/>; a failure is recorded in
    /// <see cref="LossAttributionMeasurement.Error"/> and never thrown. Afterwards the network is returned to the state it
    /// was in: every parameter bit for bit, the training mode of the network and of every layer, the layers' own
    /// random streams and the network's, with recurrent state and forward caches reset (<see cref="ResetState"/>).
    /// </summary>
    /// <param name="evalInput">The held-out inputs.</param>
    /// <param name="evalTarget">The held-out targets.</param>
    /// <param name="request">The sections and budgets.</param>
    /// <param name="trainingTargets">The training targets, used only to rank target classes by frequency.</param>
    internal LossAttributionMeasurement MeasureLossAttribution(
        Tensor<T>? evalInput, Tensor<T>? evalTarget, LossAttributionRequest request, Tensor<T>? trainingTargets = null)
    {
        if (request is null) throw new ArgumentNullException(nameof(request));
        var report = new LossAttributionMeasurement { ModelName = GetType().Name, EvaluationSplit = request.EvaluationSplit };
        var snapshot = CaptureExecutionState();
        Vector<T>? original = null;
        bool ranForward = false;
        try
        {
            SetTrainingMode(false);
            if (request.WeightBitEntropy)
            {
                report.WeightBitEntropies = CollectWeightBitEntropies(report);
            }

            if (request.TokenMetrics || request.BitPlaneSensitivity)
            {
                if (evalInput is null || evalTarget is null)
                {
                    report.AddNote("No held-out data was available, so the token-level sections were not measured.");
                }
                else
                {
                    original = CopyVector(GetParameters());
                    ranForward = true;
                    if (PrepareTokenEvaluation(evalInput, evalTarget, request, report) is { } eval)
                    {
                        MeasureTokenSections(report, eval, request, original, trainingTargets);
                    }
                }
            }
        }
        catch (Exception ex)
        {
            report.Error = $"{ex.GetType().Name}: {ex.Message}";
            System.Diagnostics.Trace.TraceWarning($"{GetType().Name}: loss attribution failed and was skipped: {ex}");
        }
        finally
        {
            try
            {
                RestoreExecutionState(snapshot, original, ranForward);
            }
            catch (Exception ex)
            {
                string message = $"restoring the model after loss attribution failed: {ex.GetType().Name}: {ex.Message}";
                report.Error = report.Error is null ? message : report.Error + "; " + message;
                System.Diagnostics.Trace.TraceError($"{GetType().Name}: {message}");
            }
        }

        return report;
    }

    /// <summary>The network's execution state that the probes disturb and must put back.</summary>
    private sealed class ExecutionStateSnapshot
    {
        public ExecutionStateSnapshot(bool wasTraining, Random? modelRandom, List<LayerStateSnapshot> layers)
        {
            WasTraining = wasTraining;
            ModelRandom = modelRandom;
            Layers = layers;
        }

        public bool WasTraining { get; }
        public Random? ModelRandom { get; }
        public List<LayerStateSnapshot> Layers { get; }
    }

    private sealed class LayerStateSnapshot
    {
        public LayerStateSnapshot(Layers.LayerBase<T> layer, bool training, (Random? SeededRandom, long? DrawCounter) random)
        {
            Layer = layer;
            Training = training;
            Random = random;
        }

        public Layers.LayerBase<T> Layer { get; }
        public bool Training { get; }
        public (Random? SeededRandom, long? DrawCounter) Random { get; }
    }

    /// <summary>Every layer the network runs, its components and their sub-layers, parents before children.</summary>
    private List<Layers.LayerBase<T>> AllLayersPreOrder()
    {
        var result = new List<Layers.LayerBase<T>>();
        var seen = new HashSet<ILayer<T>>(AiDotNet.Tensors.Engines.Autodiff.ReferenceEqualityComparer<ILayer<T>>.Instance);
        void Visit(ILayer<T> layer)
        {
            if (!seen.Add(layer)) return;
            if (layer is Layers.LayerBase<T> layerBase) result.Add(layerBase);
            var children = layer.GetSubLayers();
            if (children is null) return;
            foreach (var child in children)
            {
                if (child is not null) Visit(child);
            }
        }

        foreach (var layer in LayersIncludingComponents()) Visit(layer);
        return result;
    }

    /// <summary>
    /// Snapshots the random progress of the network and every layer (seeded streams, per-step draw counters) and
    /// returns an action that puts it back, so a caller can replay the same stochastic draws (dropout masks) for
    /// several forwards, as a finite-difference derivative of a stochastic loss requires.
    /// </summary>
    internal Action CaptureRandomProgress()
    {
        var layers = AllLayersPreOrder().Select(l => (Layer: l, State: l.CaptureRandomState())).ToList();
        var modelRandom = _modelRandom is null ? null : AiDotNet.NeuralNetworks.Layers.LayerCloning.CloneRandom(_modelRandom);
        return () =>
        {
            foreach (var (layer, state) in layers) layer.RestoreRandomState(state);
            _modelRandom = modelRandom is null ? null : AiDotNet.NeuralNetworks.Layers.LayerCloning.CloneRandom(modelRandom);
        };
    }

    private ExecutionStateSnapshot CaptureExecutionState()
    {
        var layers = AllLayersPreOrder()
            .Select(l => new LayerStateSnapshot(l, l.InTrainingMode, l.CaptureRandomState()))
            .ToList();
        var modelRandom = _modelRandom is null ? null : AiDotNet.NeuralNetworks.Layers.LayerCloning.CloneRandom(_modelRandom);
        return new ExecutionStateSnapshot(IsTrainingMode, modelRandom, layers);
    }

    private void RestoreExecutionState(ExecutionStateSnapshot snapshot, Vector<T>? original, bool ranForward)
    {
        if (original is not null && !ParametersEqual(GetParameters(), original))
        {
            SetParameters(CopyVector(original));
            if (!ParametersEqual(GetParameters(), original))
            {
                throw new InvalidOperationException("the parameters could not be restored exactly.");
            }
        }

        // The probes ran forwards with perturbed weights: drop recurrent state and forward caches they left behind.
        if (ranForward) ResetState();

        // The network-level switch propagates one mode to every layer; then each layer gets its own mode back, parents
        // first so a composite's propagation to its children is overridden by the children's own recorded modes.
        SetTrainingMode(snapshot.WasTraining);
        foreach (var layer in snapshot.Layers)
        {
            if (layer.Layer.InTrainingMode != layer.Training) layer.Layer.SetTrainingMode(layer.Training);
        }

        foreach (var layer in snapshot.Layers) layer.Layer.RestoreRandomState(layer.Random);
        _modelRandom = snapshot.ModelRandom is null ? null : AiDotNet.NeuralNetworks.Layers.LayerCloning.CloneRandom(snapshot.ModelRandom);
    }

    private static bool ParametersEqual(Vector<T> a, Vector<T> b)
    {
        if (a.Length != b.Length) return false;
        var cmp = EqualityComparer<T>.Default;
        var x = a.AsSpan();
        var y = b.AsSpan();
        for (int i = 0; i < x.Length; i++)
        {
            if (!cmp.Equals(x[i], y[i])) return false;
        }

        return true;
    }

    /// <summary>
    /// The held-out evaluation: a bounded set of samples run in micro-batches, with one target class per scored output
    /// row. Ignored targets (as the configured loss ignores them) have no slot; the scored rows' scores are written
    /// into a caller-owned buffer of <c>ScoredRows x Classes</c> doubles.
    /// </summary>
    private sealed class TokenEvaluation
    {
        public TokenEvaluation(
            List<Tensor<T>> batches, int samples, CategoricalOutputKind kind, int[] sampleOutputShape, int rowsPerSample,
            int rowsConsidered, int[] slotOf, int[] targets, int[] positions, long ignored, double clampLow, double clampHigh)
        {
            Batches = batches;
            Samples = samples;
            Kind = kind;
            SampleOutputShape = sampleOutputShape;
            RowsPerSample = rowsPerSample;
            RowsConsidered = rowsConsidered;
            SlotOf = slotOf;
            Targets = targets;
            Positions = positions;
            Ignored = ignored;
            ClampLow = clampLow;
            ClampHigh = clampHigh;
        }

        public List<Tensor<T>> Batches { get; }
        public int Samples { get; }
        public CategoricalOutputKind Kind { get; }

        /// <summary>The output shape of one sample, leading batch axis of 1 included.</summary>
        public int[] SampleOutputShape { get; }

        public int RowsPerSample { get; }
        public int RowsConsidered { get; }

        /// <summary>For sample <c>s</c> and row <c>r</c>, <c>SlotOf[s * RowsConsidered + r]</c> is the buffer row, or -1.</summary>
        public int[] SlotOf { get; }

        public int[] Targets { get; }
        public int[] Positions { get; }
        public long Ignored { get; }
        public double ClampLow { get; }
        public double ClampHigh { get; }
        public int Classes => SampleOutputShape[SampleOutputShape.Length - 1];
        public bool LogProbabilities => Kind == CategoricalOutputKind.Probabilities;
    }

    private void MeasureTokenSections(
        LossAttributionMeasurement report, TokenEvaluation eval, LossAttributionRequest request, Vector<T> original,
        Tensor<T>? trainingTargets)
    {
        int classes = eval.Classes;
        var buffer = new double[(long)eval.Targets.Length * classes];
        if (!EvaluateInto(eval, buffer, validateProbabilities: true))
        {
            report.AddNote(
                $"The loss {DefaultLossFunction.GetType().Name} scores probabilities, but the output rows are not " +
                $"probability distributions (each value in [0, 1] and each row summing to 1 within {ProbabilityRowTolerance}); " +
                "the token-level sections were not measured.");
            return;
        }

        var nll = LossAttributionAnalyzer.TokenNllCore(buffer, classes, eval.Targets, eval.LogProbabilities);
        report.EvaluatedSamples = eval.Samples;
        var summary = LossAttributionAnalyzer.SummarizeTokenNll(nll, classes);
        summary.IgnoredTokens = eval.Ignored;
        report.TokenNll = summary;
        if (eval.Ignored > 0)
        {
            report.AddNote($"{eval.Ignored} target token(s) the loss ignores (padding or out-of-range indices, all-zero one-hot rows) were not scored.");
        }

        if (eval.LogProbabilities)
        {
            report.AddNote(
                $"The output is read as probabilities; log p is taken after clamping p to [{eval.ClampLow:G3}, {eval.ClampHigh:R}] " +
                "as the loss does (a non-finite probability scores as the lower clamp).");
        }

        var referenceCounts = trainingTargets is null ? null : CountReferenceTargets(trainingTargets, eval);
        int[] ranks;
        if (referenceCounts is not null)
        {
            ranks = LossAttributionAnalyzer.FrequencyRanks(eval.Targets, referenceCounts);
            report.AddNote("Target frequency ranks come from the training targets.");
        }
        else
        {
            ranks = LossAttributionAnalyzer.FrequencyRanks(eval.Targets);
            report.AddNote("Target frequency ranks come from the evaluated targets themselves (no usable training targets were available).");
        }

        var (rankBounds, rankLabels) = LossAttributionAnalyzer.BuildBuckets(ranks.Length == 0 ? 0 : ranks.Max(), FrequencyRankBounds, "rank");
        report.TokenFrequencyBuckets = LossAttributionAnalyzer.StratifyByBounds(nll, ranks, rankBounds, rankLabels, out long excluded);
        if (excluded > 0)
        {
            report.AddNote($"{excluded} token(s) with a non-finite NLL are counted in the total but left out of the stratified buckets.");
        }

        if (eval.SampleOutputShape.Length == 3)
        {
            var (posBounds, posLabels) = LossAttributionAnalyzer.BuildBuckets(eval.RowsPerSample - 1, PositionBounds, "position");
            report.ContextPositionBuckets = LossAttributionAnalyzer.StratifyByBounds(nll, eval.Positions, posBounds, posLabels, out _);
        }
        else if (eval.SampleOutputShape.Length > 3)
        {
            report.AddNote($"The output has rank {eval.SampleOutputShape.Length}, with no single position axis; context-position buckets were not measured.");
        }

        if (!request.TokenMetrics && !request.BitPlaneSensitivity) return;
        if (!TryGetLayerSlices(original, out var slices, out int layerTotal))
        {
            report.AddNote("The layers' parameters are not laid out as a prefix of the parameter vector; the per-layer probes were not run.");
            return;
        }

        if (original.Length > layerTotal)
        {
            report.AddNote($"{original.Length - layerTotal} parameter(s) outside the top-level layers (component layers, extra tensors) are not probed per layer.");
        }

        var probed = slices.Where(s => s.Length > 0).Take(Math.Max(0, request.MaxLayers)).ToList();
        double[] Evaluate()
        {
            EvaluateInto(eval, buffer, validateProbabilities: false);
            return buffer;
        }

        if (request.TokenMetrics)
        {
            double baseline = summary.MeanNllNats;
            var ablations = new List<LayerContributionEntry>(probed.Count);
            report.LayerContributions = ablations;
            foreach (var slice in probed)
            {
                double ablated;
                WriteLayerParameters(slice.Index, ZeroVector(slice.Length));
                try
                {
                    ablated = LossAttributionAnalyzer.MeanNllCore(Evaluate(), classes, eval.Targets, 1.0, eval.LogProbabilities);
                }
                finally
                {
                    WriteLayerParameters(slice.Index, SliceOf(original, slice));
                }

                ablations.Add(new LayerContributionEntry
                {
                    LayerIndex = slice.Index,
                    LayerName = slice.Name,
                    ParameterCount = slice.Length,
                    BaselineNll = baseline,
                    ZeroAblatedNll = ablated,
                    ZeroAblationDeltaNll = ablated - baseline,
                });
            }
        }

        if (request.BitPlaneSensitivity)
        {
            var planes = new List<LayerBitPlaneSensitivity>(probed.Count);
            report.BitPlaneSensitivities = planes;
            foreach (var slice in probed)
            {
                var own = SliceOf(original, slice);
                int layerIndex = slice.Index;
                try
                {
                    planes.Add(LossAttributionAnalyzer.MeasureBitPlanesCore(
                        slice.Index, slice.Name, ToHalfBits(own), h => WriteLayerParameters(layerIndex, FromHalfBits(h)), Evaluate,
                        eval.Targets, classes, unchecked(request.Seed * 31 + slice.Index), eval.LogProbabilities));
                }
                finally
                {
                    WriteLayerParameters(slice.Index, own);
                }
            }
        }
    }

    private readonly struct LayerSlice
    {
        public LayerSlice(int index, string name, int offset, int length)
        {
            Index = index;
            Name = name;
            Offset = offset;
            Length = length;
        }

        public int Index { get; }
        public string Name { get; }
        public int Offset { get; }
        public int Length { get; }
    }

    /// <summary>
    /// Locates each top-level layer's slice of the flat parameter vector (layers come first, in order) and verifies it
    /// against the layer's own parameters, so a probe written to that layer is exactly that slice.
    /// </summary>
    private bool TryGetLayerSlices(Vector<T> parameters, out List<LayerSlice> slices, out int total)
    {
        slices = new List<LayerSlice>();
        total = 0;
        var cmp = EqualityComparer<T>.Default;
        var all = parameters.AsSpan();
        int offset = 0;
        var layers = Layers;
        for (int i = 0; i < layers.Count; i++)
        {
            var own = layers[i].GetParameters();
            int length = own.Length;
            if (offset > all.Length - length) return false;
            var ownSpan = own.AsSpan();
            for (int j = 0; j < length; j++)
            {
                if (!cmp.Equals(all[offset + j], ownSpan[j])) return false;
            }

            slices.Add(new LayerSlice(i, layers[i].LayerName, offset, length));
            offset += length;
        }

        total = offset;
        return true;
    }

    /// <summary>
    /// The FP16 bit entropy of every trainable tensor, in the order of <see cref="GetParameters"/>: each top-level
    /// layer (per tensor when its tensors tile its parameter vector), each extra trainable layer, each extra trainable
    /// tensor, and the registered components' tail.
    /// </summary>
    private List<WeightBitEntropy> CollectWeightBitEntropies(LossAttributionMeasurement report)
    {
        var result = new List<WeightBitEntropy>();
        var flat = GetParameters();
        long covered = 0;
        var layers = Layers;
        for (int i = 0; i < layers.Count; i++)
        {
            covered += AddLayerEntropies(result, $"{i}:{layers[i].LayerName}", layers[i]);
        }

        int extra = 0;
        foreach (var layer in GetExtraTrainableLayers())
        {
            if (layer is null) continue;
            covered += AddLayerEntropies(result, $"extra{extra++}:{layer.LayerName}", layer);
        }

        int extraTensor = 0;
        foreach (var tensor in GetExtraTrainableTensors())
        {
            if (tensor is null) continue;
            int index = extraTensor++;
            if (tensor.Length == 0) continue;
            result.Add(LossAttributionAnalyzer.ComputeHalfBitEntropy(
                $"tensor{index}({string.Join("x", tensor._shape)})", ToHalfBits(TensorValues(tensor))));
            covered += tensor.Length;
        }

        long tail = flat.Length - covered;
        if (tail > 0)
        {
            result.Add(LossAttributionAnalyzer.ComputeHalfBitEntropy(
                "components", ToHalfBits(flat.AsSpan().Slice((int)covered, (int)tail))));
        }
        else if (tail < 0)
        {
            report.AddNote($"The trainable tensors hold {covered} values but the parameter vector has {flat.Length}; the entropy covers the tensors.");
        }

        return result;
    }

    private static long AddLayerEntropies(List<WeightBitEntropy> result, string name, ILayer<T> layer)
    {
        var flat = layer.GetParameters();
        if (flat.Length == 0) return 0;
        var tensors = layer is Layers.LayerBase<T> layerBase ? layerBase.GetTrainableParameters() : null;
        if (tensors is { Count: > 0 } && tensors.Sum(t => (long)(t?.Length ?? 0)) == flat.Length)
        {
            for (int j = 0; j < tensors.Count; j++)
            {
                var tensor = tensors[j];
                if (tensor is null || tensor.Length == 0) continue;
                result.Add(LossAttributionAnalyzer.ComputeHalfBitEntropy(
                    $"{name}[{j}]({string.Join("x", tensor._shape)})", ToHalfBits(TensorValues(tensor))));
            }
        }
        else
        {
            result.Add(LossAttributionAnalyzer.ComputeHalfBitEntropy(name, ToHalfBits(flat.AsSpan())));
        }

        return flat.Length;
    }

    /// <summary>
    /// Resolves the loss, chooses a sample count and micro-batch size within the logit budget, slices the inputs and
    /// reads one target per scored row. Returns <c>null</c>, with the reason as a report note, when the token sections
    /// cannot be measured.
    /// </summary>
    private TokenEvaluation? PrepareTokenEvaluation(Tensor<T> input, Tensor<T> target, LossAttributionRequest request, LossAttributionMeasurement report)
    {
        var loss = DefaultLossFunction;
        if (ResolveCategoricalOutput(loss, out double clampLow, out double clampHigh) is not { } kind)
        {
            report.AddNote($"The loss {loss?.GetType().Name ?? "(none)"} is not a categorical likelihood; the token-level sections were not measured.");
            return null;
        }

        if (input.Rank == 0 || target.Rank == 0 || request.MaxEvalSamples <= 0)
        {
            report.AddNote("The held-out data has no samples; the token-level sections were not measured.");
            return null;
        }

        int samples = Math.Min(Math.Min(input._shape[0], target._shape[0]), request.MaxEvalSamples);
        if (samples <= 0)
        {
            report.AddNote("The held-out data has no samples; the token-level sections were not measured.");
            return null;
        }

        if (!input.IsContiguous) input = input.Contiguous();
        if (!target.IsContiguous) target = target.Contiguous();

        // One sample's forward fixes the per-sample output layout before any budget is spent.
        var first = Predict(TakeRange(input, 0, 1));
        var sampleShape = first._shape.ToArray();
        if (sampleShape.Length < 2 || sampleShape[0] != 1)
        {
            report.AddNote($"The output shape [{string.Join(", ", sampleShape)}] has no batch and class axes; the token-level sections were not measured.");
            return null;
        }

        if (loss is LossFunctions.CrossEntropyWithLogitsLoss<T> { ClassAxis: int axis }
            && (axis < 0 ? sampleShape.Length + axis : axis) != sampleShape.Length - 1)
        {
            report.AddNote($"The loss's class axis {axis} is not the last output axis; the token-level sections were not measured.");
            return null;
        }

        int classes = sampleShape[sampleShape.Length - 1];
        if (classes < 2)
        {
            report.AddNote("The output has fewer than 2 classes; the token-level sections were not measured.");
            return null;
        }

        int rowsPerSample = first.Length / classes;
        long rowsBudget = Math.Max(1L, Math.Max(1L, request.MaxScoredLogits) / classes);
        int rowsConsidered = rowsPerSample;
        if (rowsPerSample > rowsBudget)
        {
            rowsConsidered = (int)rowsBudget;
            samples = 1;
            report.AddNote(
                $"One sample's output holds {rowsPerSample} x {classes} scores, more than the {request.MaxScoredLogits}-score budget: " +
                $"only the first {rowsConsidered} rows of 1 sample were scored.");
        }
        else if ((long)samples * rowsPerSample > rowsBudget)
        {
            int capped = (int)Math.Max(1L, rowsBudget / rowsPerSample);
            report.AddNote($"The {request.MaxScoredLogits}-score budget limited the evaluation to {capped} of {samples} samples.");
            samples = capped;
        }

        long perSampleScores = (long)rowsPerSample * classes;
        int batchSize = (int)Math.Max(1L, Math.Min(Math.Min(request.BatchSize, samples), Math.Max(1L, request.MaxScoredLogits / perSampleScores)));

        var targetShape = target._shape;
        var outputTail = sampleShape.Skip(1).ToArray();
        var indexTail = outputTail.Take(outputTail.Length - 1).ToArray();
        var tTail = targetShape.Skip(1).ToArray();
        bool oneHot = tTail.SequenceEqual(outputTail);
        bool index = !oneHot
            && (tTail.SequenceEqual(indexTail)
                || (tTail.Length == outputTail.Length && tTail[tTail.Length - 1] == 1 && tTail.Take(tTail.Length - 1).SequenceEqual(indexTail)));
        if (!oneHot && !index)
        {
            report.AddNote(
                $"The targets [{string.Join(", ", targetShape)}] are neither one-hot rows nor class indices shaped like the output " +
                $"[{string.Join(", ", sampleShape)}]; the token-level sections were not measured.");
            return null;
        }

        var rowTargets = ReadRowTargets(target, oneHot, samples, rowsPerSample, rowsConsidered, classes);
        if (rowTargets is null)
        {
            report.AddNote("Some target rows are soft distributions rather than one-hot rows; the token-level sections were not measured.");
            return null;
        }

        var slotOf = new int[samples * rowsConsidered];
        var targets = new List<int>();
        var positions = new List<int>();
        long ignored = 0;
        for (int s = 0; s < samples; s++)
        {
            for (int r = 0; r < rowsConsidered; r++)
            {
                int k = s * rowsConsidered + r;
                int cls = rowTargets[k];
                if (cls < 0)
                {
                    slotOf[k] = -1;
                    ignored++;
                    continue;
                }

                slotOf[k] = targets.Count;
                targets.Add(cls);
                positions.Add(r);
            }
        }

        if (targets.Count == 0)
        {
            report.AddNote("Every evaluated target is one the loss ignores; the token-level sections were not measured.");
            return null;
        }

        var batches = new List<Tensor<T>>();
        for (int start = 0; start < samples; start += batchSize)
        {
            batches.Add(TakeRange(input, start, Math.Min(batchSize, samples - start)));
        }

        return new TokenEvaluation(
            batches, samples, kind, sampleShape, rowsPerSample, rowsConsidered, slotOf, targets.ToArray(), positions.ToArray(),
            ignored, clampLow, clampHigh);
    }

    /// <summary>
    /// The categorical head the loss scores: logits for <c>CrossEntropyWithLogitsLoss</c>, probabilities (with the
    /// loss's own clamp of <c>p</c> before the log) for the probability cross-entropies; <c>null</c> otherwise.
    /// </summary>
    private static CategoricalOutputKind? ResolveCategoricalOutput(ILossFunction<T>? loss, out double clampLow, out double clampHigh)
    {
        double eps = NumericalStabilityHelper.SmallEpsilon;
        clampLow = 0.0;
        clampHigh = 1.0;
        switch (loss)
        {
            case LossFunctions.CrossEntropyWithLogitsLoss<T>:
                return CategoricalOutputKind.Logits;
            case LossFunctions.CategoricalCrossEntropyLoss<T>:
                // CalculateLoss clamps from below only: log(max(p, eps)).
                clampLow = eps;
                return CategoricalOutputKind.Probabilities;
            case LossFunctions.CrossEntropyLoss<T>:
            case LossFunctions.SparseCategoricalCrossEntropyLoss<T>:
                // Both clamp p into [eps, 1 - eps] before the log.
                clampLow = eps;
                clampHigh = 1.0 - eps;
                return CategoricalOutputKind.Probabilities;
            default:
                return null;
        }
    }

    /// <summary>
    /// One class per considered row (sample-major), -1 for a row the loss ignores, or <c>null</c> when a one-hot row
    /// is a soft distribution. One-hot: a row of zeros is ignored (the loss counts rows by their target mass), exactly
    /// one 1 gives its class. Class index: NaN, or a value outside <c>[0, V)</c> after rounding, is ignored, as the
    /// loss's gather and one-hot encoding ignore it.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Diagnostic read of one target per output row, run once at the end of training.")]
    private static int[]? ReadRowTargets(Tensor<T> target, bool oneHot, int samples, int rowsPerSample, int rowsConsidered, int classes)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var data = target.AsSpan();
        int stride = target.Length / target._shape[0];
        var result = new int[samples * rowsConsidered];
        for (int s = 0; s < samples; s++)
        {
            for (int r = 0; r < rowsConsidered; r++)
            {
                int k = s * rowsConsidered + r;
                if (oneHot)
                {
                    int cls = ReadOneHotRow(numOps, data.Slice(s * stride + r * classes, classes));
                    if (cls == -2) return null;
                    result[k] = cls;
                }
                else
                {
                    result[k] = ReadClassIndex(numOps.ToDouble(data[s * stride + r]), classes);
                }
            }
        }

        return result;
    }

    /// <summary>The class of a one-hot row, -1 for an all-zero (ignored) row, -2 for a soft row.</summary>
    [AiDotNet.Attributes.ScalarKernel("Diagnostic read of one target row, run once at the end of training.")]
    private static int ReadOneHotRow(INumericOperations<T> numOps, ReadOnlySpan<T> row)
    {
        int hot = -1;
        for (int c = 0; c < row.Length; c++)
        {
            double v = numOps.ToDouble(row[c]);
            if (v == 0.0) continue;
            if (v == 1.0 && hot < 0) hot = c;
            else return -2;
        }

        return hot;
    }

    private static int ReadClassIndex(double value, int classes)
    {
        if (double.IsNaN(value)) return -1;
        double rounded = Math.Round(value, MidpointRounding.ToEven);
        return rounded >= 0 && rounded < classes ? (int)rounded : -1;
    }

    /// <summary>
    /// Class counts of the training targets read with the evaluation's layout, or <c>null</c> when they do not share
    /// it (or contain soft rows).
    /// </summary>
    private static Dictionary<int, long>? CountReferenceTargets(Tensor<T> trainingTargets, TokenEvaluation eval)
    {
        if (trainingTargets.Rank == 0 || trainingTargets._shape[0] == 0) return null;
        var outputTail = eval.SampleOutputShape.Skip(1).ToArray();
        var indexTail = outputTail.Take(outputTail.Length - 1).ToArray();
        var tTail = trainingTargets._shape.Skip(1).ToArray();
        bool oneHot = tTail.SequenceEqual(outputTail);
        bool index = !oneHot
            && (tTail.SequenceEqual(indexTail)
                || (tTail.Length == outputTail.Length && tTail[tTail.Length - 1] == 1 && tTail.Take(tTail.Length - 1).SequenceEqual(indexTail)));
        if (!oneHot && !index) return null;
        var y = trainingTargets.IsContiguous ? trainingTargets : trainingTargets.Contiguous();
        var rows = ReadRowTargets(y, oneHot, y._shape[0], eval.RowsPerSample, eval.RowsPerSample, eval.Classes);
        if (rows is null) return null;
        var counts = new Dictionary<int, long>();
        foreach (int cls in rows)
        {
            if (cls < 0) continue;
            counts.TryGetValue(cls, out long c);
            counts[cls] = c + 1;
        }

        return counts.Count == 0 ? null : counts;
    }

    /// <summary>
    /// Runs the evaluation micro-batches and writes each scored row's scores (logits, or the clamped <c>log p</c> of a
    /// probability head) into <paramref name="buffer"/> as doubles. With <paramref name="validateProbabilities"/>, a
    /// probability head's scored rows must be distributions; returns <c>false</c> when one is not.
    /// </summary>
    private bool EvaluateInto(TokenEvaluation eval, double[] buffer, bool validateProbabilities)
    {
        int classes = eval.Classes;
        int perSample = eval.RowsPerSample * classes;
        int sample = 0;
        bool valid = true;
        foreach (var batch in eval.Batches)
        {
            int count = batch._shape[0];
            var output = Predict(batch);
            if (output.Rank != eval.SampleOutputShape.Length || output._shape[0] != count || output.Length != (long)count * perSample)
            {
                throw new InvalidOperationException(
                    $"The output shape [{string.Join(", ", output._shape)}] of a {count}-sample batch does not match the " +
                    $"per-sample shape [{string.Join(", ", eval.SampleOutputShape)}].");
            }

            if (!output.IsContiguous) output = output.Contiguous();
            valid &= CopyScoredRows(eval, output.AsSpan(), sample, count, buffer, validateProbabilities && eval.LogProbabilities);
            sample += count;
        }

        return valid;
    }

    [AiDotNet.Attributes.ScalarKernel("Diagnostic conversion of the scored output rows to double, once per probe at the end of training.")]
    private static bool CopyScoredRows(TokenEvaluation eval, ReadOnlySpan<T> output, int firstSample, int count, double[] buffer, bool validate)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        int classes = eval.Classes;
        int perSample = eval.RowsPerSample * classes;
        bool valid = true;
        for (int s = 0; s < count; s++)
        {
            for (int r = 0; r < eval.RowsConsidered; r++)
            {
                int slot = eval.SlotOf[(firstSample + s) * eval.RowsConsidered + r];
                if (slot < 0) continue;
                var row = output.Slice(s * perSample + r * classes, classes);
                int dst = slot * classes;
                if (!eval.LogProbabilities)
                {
                    for (int c = 0; c < classes; c++) buffer[dst + c] = numOps.ToDouble(row[c]);
                    continue;
                }

                double sum = 0.0;
                for (int c = 0; c < classes; c++)
                {
                    double p = numOps.ToDouble(row[c]);
                    if (validate && (double.IsNaN(p) || p < -ProbabilityRowTolerance || p > 1.0 + ProbabilityRowTolerance)) valid = false;
                    sum += p;
                    double clamped = double.IsNaN(p) ? eval.ClampLow : Math.Min(eval.ClampHigh, Math.Max(eval.ClampLow, p));
                    buffer[dst + c] = Math.Log(clamped);
                }

                if (validate && !(Math.Abs(sum - 1.0) <= ProbabilityRowTolerance)) valid = false;
            }
        }

        return valid;
    }

    private static Tensor<T> TakeRange(Tensor<T> source, int start, int count)
    {
        if (start == 0 && source._shape[0] == count) return source;
        var shape = source._shape.ToArray();
        int stride = source.Length / shape[0];
        shape[0] = count;
        var result = new Tensor<T>(shape);
        source.AsSpan().Slice(start * stride, count * stride).CopyTo(result.AsWritableSpan());
        return result;
    }

    private static ReadOnlySpan<T> TensorValues(Tensor<T> tensor)
        => (tensor.IsContiguous ? tensor : tensor.Contiguous()).AsSpan();

    /// <summary>Each value rounded directly to FP16 (no intermediate single rounding).</summary>
    [AiDotNet.Attributes.ScalarKernel("Diagnostic conversion of each value to FP16 bits, run once per tensor at the end of training.")]
    private static ushort[] ToHalfBits(ReadOnlySpan<T> values)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var result = new ushort[values.Length];
        for (int i = 0; i < result.Length; i++) result[i] = AiDotNet.Diagnostics.HalfBits.FromDouble(numOps.ToDouble(values[i]));
        return result;
    }

    private static ushort[] ToHalfBits(Vector<T> values) => ToHalfBits(values.AsSpan());

    /// <summary>FP16 words as exact values of <typeparamref name="T"/> (every FP16 value is exact in single precision).</summary>
    [AiDotNet.Attributes.ScalarKernel("Diagnostic conversion of FP16 bits to T, once per probe at the end of training.")]
    private static Vector<T> FromHalfBits(ushort[] halves)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var result = new Vector<T>(halves.Length);
        var span = result.AsWritableSpan();
        for (int i = 0; i < halves.Length; i++) span[i] = numOps.FromDouble(AiDotNet.Diagnostics.HalfBits.ToSingle(halves[i]));
        return result;
    }

    private static Vector<T> ZeroVector(int length)
    {
        var result = new Vector<T>(length);
        result.AsWritableSpan().Fill(MathHelper.GetNumericOperations<T>().Zero);
        return result;
    }

    private static Vector<T> SliceOf(Vector<T> source, LayerSlice slice)
    {
        var copy = new Vector<T>(slice.Length);
        source.AsSpan().Slice(slice.Offset, slice.Length).CopyTo(copy.AsWritableSpan());
        return copy;
    }

    private static Vector<T> CopyVector(Vector<T> source)
    {
        var copy = new Vector<T>(source.Length);
        source.AsSpan().CopyTo(copy.AsWritableSpan());
        return copy;
    }
}
