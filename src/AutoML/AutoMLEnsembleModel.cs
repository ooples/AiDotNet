using System.Text;
using AiDotNet.Helpers;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Serialization;

using System.Linq;
using AiDotNet.Models.Parameters;

namespace AiDotNet.AutoML;

/// <summary>
/// A simple tabular ensemble model used as a facade-safe AutoML final model.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// This ensemble combines multiple <see cref="IFullModel{T,TInput,TOutput}"/> members by averaging (regression/binary)
/// or voting (multi-class) over their predictions.
/// </para>
/// <para>
/// <b>For Beginners:</b> Instead of trusting one model, an ensemble uses multiple models and combines their answers.
/// This often improves stability and accuracy.
/// </para>
/// </remarks>
/// <para><b>Recommended:</b> Use <c>AiModelBuilder</c> for the simplest entry point.</para>
/// <example>
/// <code>
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 3.1, 7.2, 11.0, 15.1 });
///
/// // Any IFullModel over the same input and output types can join the ensemble.
/// var models = new List&lt;IFullModel&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;&gt;
/// {
///     new SimpleRegression&lt;double&gt;(),
///     new SimpleRegression&lt;double&gt;(),
///     new SimpleRegression&lt;double&gt;()
/// };
///
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new AutoMLEnsembleModel&lt;double&gt;(models, PredictionType.Regression))
///     .Build(features, targets);
///
/// var testData = new Matrix&lt;double&gt;(new double[,] { { 9.0, 10.0 } });
/// Vector&lt;double&gt; predictions = result.Predict(testData);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Ensemble)]
[ModelTask(ModelTask.Regression)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Ensemble Methods in Machine Learning", "https://doi.org/10.1007/3-540-45014-9_1")]
public sealed partial class AutoMLEnsembleModel<T> : ModelBase<T, Matrix<T>, Vector<T>>
{

    [JsonProperty("Members")]
    private List<IFullModel<T, Matrix<T>, Vector<T>>> _members = new();

    [JsonIgnore]
    private IReadOnlyList<IFullModel<T, Matrix<T>, Vector<T>>> _membersView = Array.Empty<IFullModel<T, Matrix<T>, Vector<T>>>();

    // The constructor accepts caller-owned models. Only the copies made for a
    // selection belong to this ensemble and must be retired when replaced.
    [Scratch, JsonIgnore]
    private List<IFullModel<T, Matrix<T>, Vector<T>>>? _selectionCopies;

    /// <summary>
    /// Initializes a new instance of the <see cref="AutoMLEnsembleModel{T}"/> class.
    /// </summary>
    /// <remarks>
    /// This constructor exists for serialization only. Prefer the overload that accepts members.
    /// </remarks>
    public AutoMLEnsembleModel()
    {
        SetMembers(new List<IFullModel<T, Matrix<T>, Vector<T>>>());
        Weights = Array.Empty<double>();
    }

    public AutoMLEnsembleModel(
        IEnumerable<IFullModel<T, Matrix<T>, Vector<T>>> members,
        PredictionType predictionType,
        IReadOnlyList<double>? weights = null)
    {
        if (members is null)
        {
            throw new ArgumentNullException(nameof(members));
        }

        var list = members.ToList();
        if (list.Count == 0)
        {
            throw new ArgumentException("Ensemble must include at least one member.", nameof(members));
        }

        SetMembers(list);
        PredictionType = predictionType;
        Weights = weights is null ? CreateUniformWeights(list.Count) : NormalizeWeights(weights, list.Count);
    }

    /// <summary>
    /// Gets the member models in the ensemble.
    /// </summary>
    [JsonIgnore]
    public IReadOnlyList<IFullModel<T, Matrix<T>, Vector<T>>> Members => _membersView;

    /// <summary>
    /// Gets or sets the prediction type used to combine outputs (regression vs classification).
    /// </summary>
    public PredictionType PredictionType { get; set; } = PredictionType.Regression;

    /// <summary>
    /// Gets or sets the per-member weights used when combining predictions.
    /// </summary>
    /// <remarks>
    /// Weights are normalized to sum to 1.0.
    /// </remarks>
    public double[] Weights { get; set; }

    /// <inheritdoc />
    public override ILossFunction<T> DefaultLossFunction => Members.Count == 0
        ? throw new InvalidOperationException("Ensemble has no members.")
        : Members[0].DefaultLossFunction;

    /// <inheritdoc />
    public override void Train(Matrix<T> input, Vector<T> expectedOutput)
    {
        if (Members.Count == 0)
        {
            throw new InvalidOperationException("Ensemble has no members.");
        }

        foreach (var member in Members)
        {
            member.Train(input, expectedOutput);
        }
    }

    /// <inheritdoc />
    public override Vector<T> Predict(Matrix<T> input)
    {
        if (Members.Count == 0)
        {
            throw new InvalidOperationException("Ensemble has no members.");
        }

        return CombinePredictions(Members.Select(m => m.Predict(input)).ToList());
    }

    /// <summary>
    /// Combines per-member predictions (in member order) with the ensemble's weights and prediction type.
    /// </summary>
    internal Vector<T> CombinePredictions(IReadOnlyList<Vector<T>> predictions)
    {
        if (predictions.Count != Members.Count)
        {
            throw new ArgumentException("One prediction vector per member is required.", nameof(predictions));
        }

        if (predictions.Count == 1)
        {
            return predictions[0];
        }

        return PredictionType switch
        {
            PredictionType.MultiClass => Vote(predictions),
            PredictionType.BinaryClassification => predictions.All(IsHardLabels)
                ? ThresholdBinary(WeightedAverage(predictions))
                : WeightedAverage(predictions),
            _ => WeightedAverage(predictions)
        };
    }

    /// <summary>
    /// True when every value is a 0/1 class label. Members that emit labels vote; members that emit positive-class
    /// probabilities (logistic regression's Predict) are averaged and the average stays a probability, so the
    /// ensemble keeps the score ranking ROC/PR AUC evaluates, as a single probabilistic member does.
    /// </summary>
    private bool IsHardLabels(Vector<T> prediction)
    {
        // x (x - 1) is zero exactly at 0 and 1.
        var engine = AiDotNetEngine.Current;
        var values = prediction.AsTensor();
        var offLabel = engine.TensorAbs(engine.TensorMultiply(values, engine.TensorSubtractScalar(values, NumOps.One)));
        return NumOps.Equals(engine.TensorSum(offLabel), NumOps.Zero);
    }

    /// <summary>
    /// Turns the weighted average of the members' 0/1 labels into a
    /// class label: 1 where the weighted positive vote exceeds 0.5, else 0 (a tie goes to class 0,
    /// like the multi-class vote's smallest-label tie-break).
    /// </summary>
    private Vector<T> ThresholdBinary(Vector<T> averaged)
    {
        var engine = AiDotNetEngine.Current;
        return engine.TensorGreaterThan(averaged.AsTensor(), NumOps.FromDouble(0.5)).ToVector();
    }

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = Members.Count == 0
            ? new ModelMetadata<T>()
            : Members[0].GetModelMetadata();

        metadata.Name = string.IsNullOrWhiteSpace(metadata.Name) ? "AutoML Ensemble" : $"{metadata.Name} (Ensemble)";
        metadata.Description = $"AutoML ensemble with {Members.Count} members.";
        metadata.SetProperty("EnsembleSize", Members.Count);
        metadata.SetProperty("PredictionType", PredictionType.ToString());

        return metadata;
    }

    private void SetMembers(List<IFullModel<T, Matrix<T>, Vector<T>>>? members)
    {
        _members = members ?? new List<IFullModel<T, Matrix<T>, Vector<T>>>();
        _membersView = _members.AsReadOnly();
    }

    /// <inheritdoc />
    public override void SaveModel(string filePath)
    {
        Helpers.ModelPersistenceGuard.EnforceBeforeSave();
        using (Helpers.ModelPersistenceGuard.InternalOperation())
        {
            File.WriteAllBytes(filePath, Serialize());
        }
    }

    /// <inheritdoc />
    public override void LoadModel(string filePath)
    {
        Helpers.ModelPersistenceGuard.EnforceBeforeLoad();
        using (Helpers.ModelPersistenceGuard.InternalOperation())
        {
            Deserialize(File.ReadAllBytes(filePath));
        }
    }

    /// <inheritdoc />
    public override void SaveState(Stream stream)
    {
        if (stream is null)
        {
            throw new ArgumentNullException(nameof(stream));
        }

        if (!stream.CanWrite)
        {
            throw new ArgumentException("Stream must be writable.", nameof(stream));
        }

        var data = Serialize();
        stream.Write(data, 0, data.Length);
        stream.Flush();
    }

    /// <inheritdoc />
    public override void LoadState(Stream stream)
    {
        if (stream is null)
        {
            throw new ArgumentNullException(nameof(stream));
        }

        if (!stream.CanRead)
        {
            throw new ArgumentException("Stream must be readable.", nameof(stream));
        }

        using var ms = new MemoryStream();
        stream.CopyTo(ms);
        Deserialize(ms.ToArray());
    }

    /// <summary>
    /// The ensemble's parameters are its members', concatenated in member order.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Declared by hand rather than discovered, and the reason is worth recording: IFullModel does
    /// NOT derive from IParameterizable or IParameterSource, so a collection of models is not
    /// statically a collection of parameter sources and automatic discovery correctly skips it. The
    /// three surfaces this replaces each got round that by CASTING members to IParameterizable --
    /// they depended on a relationship the type system does not express, three separate times.
    /// </para>
    /// <para>
    /// One source makes the count and the vector agree, and the cast now happens in one place
    /// instead of three. If IFullModel ever declares the relationship it already relies on, this
    /// becomes discoverable and the declaration can go.
    /// </para>
    /// <para>
    /// Members are re-read on every access, not captured: an ensemble gains members after
    /// construction, and registration runs once and lazily.
    /// </para>
    /// </remarks>
    protected override void RegisterComponents()
    {
        base.RegisterComponents();
        RegisterParameterComponent(new ComponentCollectionParameterSource<T>(
            () => Members.OfType<IParameterizable<T, Matrix<T>, Vector<T>>>()));
    }

    // Replaced by the declared parameter source below. Removed under AIDN082.

    // Replaced by the declared parameter source below. Removed under AIDN082.

    // Replaced by the declared parameter source below. Removed under AIDN082.

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var copy = DeepCopy();
        ((IParameterizable<T, Matrix<T>, Vector<T>>)copy).SetParameters(parameters);
        return copy;
    }

    /// <inheritdoc />
    public override IEnumerable<int> GetActiveFeatureIndices()
    {
        if (Members.Count == 0)
        {
            return Array.Empty<int>();
        }

        var indices = new HashSet<int>();
        foreach (var member in Members)
        {
            foreach (var idx in InterfaceGuard.FeatureAware(member).GetActiveFeatureIndices())
            {
                indices.Add(idx);
            }
        }

        return indices.OrderBy(i => i).ToArray();
    }

    /// <inheritdoc />
    public override void SetActiveFeatureIndices(IEnumerable<int> featureIndices)
    {
        if (Members.Count == 0)
        {
            throw new InvalidOperationException("The ensemble has no members to select features for.");
        }

        int[] selection = InputFeatureSelection.Validate(featureIndices, 0);
        // Only publish a new set of members once every model has accepted the same selection.
        var staged = new List<IFullModel<T, Matrix<T>, Vector<T>>>(Members.Count);
        try
        {
            foreach (var member in Members)
            {
                var copy = member.DeepCopy();
                if (ReferenceEquals(copy, member))
                    throw new NotSupportedException("A feature selection requires independent ensemble member copies.");
                staged.Add(copy);
                InterfaceGuard.FeatureAware(copy).SetActiveFeatureIndices(selection);
            }
        }
        catch
        {
            foreach (var copy in staged) copy.Dispose();
            throw;
        }
        var previous = _selectionCopies;
        SetMembers(staged);
        _selectionCopies = staged;
        if (previous is not null)
            foreach (var copy in previous) copy.Dispose();
    }

    /// <inheritdoc/>
    protected override void Dispose(bool disposing)
    {
        try
        {
            if (disposing && _selectionCopies is { } copies)
            {
                _selectionCopies = null;
                foreach (var copy in copies) copy.Dispose();
            }
        }
        finally
        {
            base.Dispose(disposing);
        }
    }

    /// <inheritdoc />
    public override bool IsFeatureUsed(int featureIndex)
    {
        return Members.Any(m => InterfaceGuard.FeatureAware(m).IsFeatureUsed(featureIndex));
    }

    /// <inheritdoc />
    public override Dictionary<string, T> GetFeatureImportance()
    {
        if (Members.Count == 0)
        {
            return new Dictionary<string, T>(StringComparer.Ordinal);
        }

        var entries = new List<KeyValuePair<string, T>>();

        foreach (var member in Members)
        {
            Dictionary<string, T> importance;
            try
            {
                importance = member.GetFeatureImportance();
            }
            catch (InvalidOperationException)
            {
                continue;
            }
            catch (NotSupportedException)
            {
                continue;
            }

            entries.AddRange(importance);
        }

        // Mean importance per feature over the members that report it, in first-seen feature order.
        var engine = AiDotNetEngine.Current;
        var result = new Dictionary<string, T>(StringComparer.Ordinal);
        foreach (var feature in entries.GroupBy(e => e.Key, StringComparer.Ordinal))
        {
            result[feature.Key] = engine.TensorMean(new Vector<T>(feature.Select(e => e.Value)).AsTensor());
        }

        return result;
    }

    /// <inheritdoc />
    public override Vector<T> ComputeGradients(Matrix<T> input, Vector<T> target, ILossFunction<T>? lossFunction = null)
    {
        if (Members.Count == 0)
        {
            throw new InvalidOperationException("Ensemble has no members.");
        }

        var gradients = Members
            .Select(m => ((IGradientComputable<T, Matrix<T>, Vector<T>>)m).ComputeGradients(input, target, lossFunction))
            .ToArray();

        return Vector<T>.Concatenate(gradients);
    }

    /// <inheritdoc />
    public override void ApplyGradients(Vector<T> gradients, T learningRate)
    {
        if (Members.Count == 0)
        {
            throw new InvalidOperationException("Ensemble has no members.");
        }

        int expected = ParameterCountHelper.ToFlatVectorSize(ParameterCount);
        if (gradients.Length != expected)
        {
            throw new ArgumentException($"Gradient vector length {gradients.Length} does not match expected {expected}.", nameof(gradients));
        }

        int offset = 0;
        foreach (var member in Members)
        {
            var paramMember = (IParameterizable<T, Matrix<T>, Vector<T>>)member;
            int count = checked((int)paramMember.ParameterCount);
            var segment = gradients.GetSubVector(offset, count);

            ((IGradientComputable<T, Matrix<T>, Vector<T>>)member).ApplyGradients(segment, learningRate);
            offset += count;
        }
    }

    private Vector<T> WeightedAverage(IReadOnlyList<Vector<T>> predictions)
    {
        int length = predictions[0].Length;
        var weightVector = GetSafeNormalizedWeights(predictions.Count);
        var weightsT = weightVector.Select(NumOps.FromDouble).ToArray();

        // output = sum_m w_m * prediction_m, as a [1, M] x [M, L] product.
        var engine = AiDotNetEngine.Current;
        var stacked = Tensor<T>.Stack(predictions.Select(p => p.AsTensor()).ToArray(), 0);
        var weights = new Vector<T>(weightsT).AsTensor().Reshape(new[] { 1, predictions.Count });
        return engine.TensorMatMul(weights, stacked).Reshape(new[] { length }).ToVector();
    }

    private Vector<T> Vote(IReadOnlyList<Vector<T>> predictions)
    {
        if (predictions.Count == 0 || predictions[0].Length == 0)
        {
            return new Vector<T>(0);
        }

        int memberCount = predictions.Count;
        int length = predictions[0].Length;
        var weightVector = GetSafeNormalizedWeights(memberCount);

        var predictionData = new double[memberCount][];
        for (int m = 0; m < memberCount; m++)
        {
            predictionData[m] = ConversionsHelper.ToDoubles<T>(predictions[m].AsSpan());
        }

        var bestLabels = new double[length];
        var counts = new Dictionary<int, double>();
        for (int i = 0; i < length; i++)
        {
            counts.Clear();
            for (int m = 0; m < memberCount; m++)
            {
                int label = (int)Math.Round(predictionData[m][i]);
                double weight = weightVector[m];

                counts[label] = counts.TryGetValue(label, out var existing)
                    ? existing + weight
                    : weight;
            }

            int bestLabel = 0;
            double bestWeight = double.NegativeInfinity;
            bool hasBest = false;
            foreach (var kvp in counts)
            {
                if (!hasBest || kvp.Value > bestWeight || (kvp.Value == bestWeight && kvp.Key < bestLabel))
                {
                    bestWeight = kvp.Value;
                    bestLabel = kvp.Key;
                    hasBest = true;
                }
            }

            bestLabels[i] = bestLabel;
        }

        return new Vector<T>(ConversionsHelper.FromDoubles<T>(bestLabels));
    }

    private double[] GetSafeNormalizedWeights(int expectedCount)
    {
        if (expectedCount <= 0)
        {
            return Array.Empty<double>();
        }

        if (Weights is null || Weights.Length != expectedCount)
        {
            return CreateUniformWeights(expectedCount);
        }

        double sum = 0.0;
        for (int i = 0; i < Weights.Length; i++)
        {
            double value = Weights[i];
            if (double.IsNaN(value) || double.IsInfinity(value))
            {
                return CreateUniformWeights(expectedCount);
            }

            sum += value;
        }

        if (sum <= 0 || double.IsNaN(sum) || double.IsInfinity(sum))
        {
            return CreateUniformWeights(expectedCount);
        }

        if (Math.Abs(sum - 1.0) <= 1e-12)
        {
            return Weights;
        }

        var normalized = new double[expectedCount];
        for (int i = 0; i < expectedCount; i++)
        {
            normalized[i] = Weights[i] / sum;
        }

        return normalized;
    }

    private static double[] CreateUniformWeights(int count)
    {
        if (count <= 0)
        {
            return Array.Empty<double>();
        }

        double w = 1.0 / count;
        var weights = new double[count];
        for (int i = 0; i < count; i++)
        {
            weights[i] = w;
        }

        return weights;
    }

    private static double[] NormalizeWeights(IReadOnlyList<double> weights, int count)
    {
        if (count <= 0)
        {
            return Array.Empty<double>();
        }

        if (weights.Count != count)
        {
            throw new ArgumentException($"Expected {count} weights but received {weights.Count}.", nameof(weights));
        }

        double sum = weights.Sum();
        if (sum <= 0 || double.IsNaN(sum) || double.IsInfinity(sum))
        {
            return CreateUniformWeights(count);
        }

        var normalized = new double[count];
        for (int i = 0; i < count; i++)
        {
            normalized[i] = weights[i] / sum;
        }

        return normalized;
    }
}
