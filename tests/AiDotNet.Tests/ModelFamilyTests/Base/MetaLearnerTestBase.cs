using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Threading.Tasks;
using AiDotNet.Data.Structures;
using AiDotNet.Interfaces;
using AiDotNet.MetaLearning.Models;
using AiDotNet.Models.Options;
using AiDotNet.Tensors;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>
/// Family invariants for meta-learners: MAML and its variants, Reptile, the metric learners, the neural
/// processes and the rest (#2139).
/// </summary>
/// <remarks>
/// <para>
/// A meta-learner wraps an inner model its caller chooses, so no model family could build one, and every
/// meta-learner was excluded from generation: a hundred shipped algorithms ran none of the family invariants.
/// </para>
/// <para>
/// <b>The base owns the composition.</b> It builds the inner model, a <c>LinearVectorModel</c> over
/// <see cref="FeatureCount"/> features, and hands it to <see cref="CreateLearner(IFullModel{double, Matrix{double}, Vector{double}})"/>,
/// which the generated fixture implements as <c>new X(new XOptions(innerModel))</c>. The episodic tasks come from
/// the same feature count, so a learner, its inner model and its tasks cannot disagree. Matrix in, vector out,
/// class indices as targets is the contract the meta-learning integration tests already run these algorithms
/// under.
/// </para>
/// <para>
/// The invariants hold for any meta-learner, whatever its paper. A meta-training step is finite and moves the
/// meta-model. Adaptation returns a model that predicts the query set and leaves the meta-model as it was, since
/// adapted parameters are per task (Finn et al. 2017: theta'_i is computed from theta, and theta moves only in the
/// meta-update). Evaluation is finite.
/// </para>
/// </remarks>
public abstract class MetaLearnerTestBase
{
    /// <summary>Features per sample, shared by the inner model and every task.</summary>
    protected virtual int FeatureCount => 3;

    /// <summary>Classes per task; the targets are class indices.</summary>
    protected virtual int NumWays => 2;

    private const int SupportRows = 4;
    private const int QueryRows = 4;

    /// <summary>Subclasses build the learner around exactly the inner model they are handed.</summary>
    protected abstract IMetaLearner<double, Matrix<double>, Vector<double>> CreateLearner(
        IFullModel<double, Matrix<double>, Vector<double>> innerModel);

    private IMetaLearner<double, Matrix<double>, Vector<double>> CreateLearner()
        => CreateLearner(new LinearVectorModel(FeatureCount));

    private MetaLearningTask<double, Matrix<double>, Vector<double>> CreateTask(int seed)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);

        Matrix<double> Features(int rows)
        {
            var features = new Matrix<double>(rows, FeatureCount);
            for (int i = 0; i < rows; i++)
            {
                for (int j = 0; j < FeatureCount; j++) features[i, j] = rng.NextDouble() - 0.5;
            }

            return features;
        }

        Vector<double> Labels(int rows)
        {
            var labels = new Vector<double>(rows);
            for (int i = 0; i < rows; i++) labels[i] = i % NumWays;
            return labels;
        }

        var supportX = Features(SupportRows);
        var queryX = Features(QueryRows);
        return new MetaLearningTask<double, Matrix<double>, Vector<double>>
        {
            SupportSetX = supportX,
            SupportSetY = Labels(SupportRows),
            QuerySetX = queryX,
            QuerySetY = Labels(QueryRows),
            NumWays = NumWays,
            NumShots = Math.Max(1, SupportRows / NumWays),
            NumQueryPerClass = Math.Max(1, QueryRows / NumWays),
            Name = $"family-task-{seed}",
        };
    }

    private TaskBatch<double, Matrix<double>, Vector<double>> CreateBatch(int seed, int count = 2)
        => new TaskBatch<double, Matrix<double>, Vector<double>>(
            Enumerable.Range(0, count).Select(i => CreateTask(seed + i)).ToArray());

    private static double[] MetaParameters(IMetaLearner<double, Matrix<double>, Vector<double>> learner)
    {
        var parameters = learner.GetMetaModel().GetParameters();
        return Enumerable.Range(0, parameters.Length).Select(i => parameters[i]).ToArray();
    }

    private static void AssertFinite(double value, string what)
        => Assert.False(double.IsNaN(value) || double.IsInfinity(value), $"{what} is {value}.");

    /// <summary>
    /// <c>GetOptions()</c> must hand back the options object the model reads, not another one its base class made.
    /// </summary>
    [ScaledFact(120000)]
    public async Task GetOptions_ReturnsTheOptionsTheModelUses()
    {
        await Task.Yield();
        var model = CreateLearner();
        try
        {
            ReportedOptions.AssertOwn(model);
        }
        finally
        {
            (model as IDisposable)?.Dispose();
        }
    }

    // =====================================================
    // CONTRACT: Fitted State Lives Outside The Arena
    // An engine op run under an active TensorArena returns arena scratch, which the arena reissues
    // after Reset/Dispose. Fitted state built that way is silently overwritten by a later step, so
    // after training (and a predict, which builds any lazy state) nothing persistent may still sit
    // in arena memory. See ArenaResidency.
    // =====================================================

    [ScaledFact(120000)]
    public async Task TrainedUnderArena_KeepsNoFittedStateInArenaMemory()
    {
        await Task.Yield();
        using var arena = TensorArena.Create();
        var learner = CreateLearner();

        learner.MetaTrain(CreateBatch(seed: 2));
        learner.MetaTrain(CreateBatch(seed: 4));

        var failure = ArenaResidency.Describe(learner);
        Assert.True(failure is null, failure);
    }

    [ScaledFact(120000)]
    public async Task MetaTrain_ReturnsAFiniteLoss()
    {
        await Task.Yield();
        using var arena = TensorArena.Create();
        var learner = CreateLearner();

        AssertFinite(learner.MetaTrain(CreateBatch(seed: 1)), "The meta-training loss");
    }

    /// <summary>
    /// True for a learner whose paper keeps the meta-model frozen and meta-trains other state instead - CAML's
    /// pretrained feature extractor beside its context module (Fifty et al. 2024).
    /// </summary>
    protected virtual bool MetaModelFrozenByDesign => false;

    [ScaledFact(120000)]
    public async Task MetaTrain_MovesTheMetaModel()
    {
        await Task.Yield();
        using var arena = TensorArena.Create();
        var learner = CreateLearner();
        var before = MetaParameters(learner);
        var stateBefore = LearnedState(learner);

        learner.MetaTrain(CreateBatch(seed: 2));
        learner.MetaTrain(CreateBatch(seed: 4));

        var after = MetaParameters(learner);
        if (MetaModelFrozenByDesign)
        {
            // Frozen means frozen, and the state the paper does meta-train has to move instead.
            Assert.Equal(before, after);
            Assert.NotEqual(stateBefore, LearnedState(learner));
            return;
        }

        Assert.True(before.Length != after.Length || before.Zip(after, (a, b) => a != b).Any(changed => changed),
            "Two meta-training steps left every meta-model parameter where it was.");
    }

    [ScaledFact(120000)]
    public async Task Adapt_PredictsOneValuePerQueryRow()
    {
        await Task.Yield();
        using var arena = TensorArena.Create();
        var learner = CreateLearner();
        var task = CreateTask(seed: 5);

        var predictions = learner.Adapt(task).Predict(task.QuerySetX);

        Assert.Equal(QueryRows, predictions.Length);
        for (int i = 0; i < predictions.Length; i++) AssertFinite(predictions[i], $"Query prediction {i}");
    }

    [ScaledFact(120000)]
    public async Task Adapt_LeavesTheMetaModelUnchanged()
    {
        await Task.Yield();
        using var arena = TensorArena.Create();
        var learner = CreateLearner();
        var before = MetaParameters(learner);

        learner.Adapt(CreateTask(seed: 6));

        Assert.Equal(before, MetaParameters(learner));
    }

    [ScaledFact(120000)]
    public async Task PredictingWithAnAdaptedModel_LeavesTheMetaModelUnchanged()
    {
        // Adaptation is per task (Finn et al. 2017: theta'_i is computed from theta), so using the adapted model must
        // not write theta'_i back into the meta-model either. NeuralProcessModel.Predict once pushed its parameters
        // into the meta-learner's own MetaModel, which this checks for every learner.
        await Task.Yield();
        using var arena = TensorArena.Create();
        var learner = CreateLearner();
        var task = CreateTask(seed: 8);
        var adapted = learner.Adapt(task);
        var before = MetaParameters(learner);

        adapted.Predict(task.QuerySetX);

        Assert.Equal(before, MetaParameters(learner));
    }

    /// <summary>The learner's parameters and declared state, as its own serializer writes them.</summary>
    private static byte[] LearnedState(IMetaLearner<double, Matrix<double>, Vector<double>> learner)
    {
        var serializer = Assert.IsAssignableFrom<IModelSerializer>(learner);
        using (AiDotNet.Helpers.ModelPersistenceGuard.InternalOperation())
        {
            return serializer.Serialize();
        }
    }

    [ScaledFact(120000)]
    public async Task Clone_IsIndependentAndEquivalent()
    {
        // A copy starts where the original is and shares nothing with it: meta-training the copy must leave the
        // original's meta-model and learned state exactly as they were.
        await Task.Yield();
        using var arena = TensorArena.Create();
        var learner = CreateLearner();
        learner.MetaTrain(CreateBatch(seed: 8));
        var parameters = MetaParameters(learner);
        var state = LearnedState(learner);

        var model = Assert.IsAssignableFrom<IFullModel<double, Matrix<double>, Vector<double>>>(learner);
        var copy = Assert.IsAssignableFrom<IMetaLearner<double, Matrix<double>, Vector<double>>>(model.DeepCopy());
        Assert.NotSame(learner.GetMetaModel(), copy.GetMetaModel());
        Assert.Equal(parameters, MetaParameters(copy));
        Assert.Equal(state, LearnedState(copy));

        copy.MetaTrain(CreateBatch(seed: 9));

        Assert.Equal(parameters, MetaParameters(learner));
        Assert.Equal(state, LearnedState(learner));
    }

    [ScaledFact(120000)]
    public async Task Evaluate_ReturnsAFiniteLoss()
    {
        await Task.Yield();
        using var arena = TensorArena.Create();
        var learner = CreateLearner();

        AssertFinite(learner.Evaluate(CreateBatch(seed: 7, count: 3)), "The evaluation loss");
    }

    [Fact(Timeout = 120000)]
    public async Task SavedLearner_LoadsIntoFreshInstance()
    {
        // A fresh learner configured exactly like the saved one.
        await Task.Yield();
        using var arena = TensorArena.Create();
        AssertLoadsInto(() => CreateLearner());
    }

    [Fact(Timeout = 120000)]
    public async Task SavedLearner_LoadsIntoFreshInstanceWithAnotherInnerModelWidth()
    {
        // A consumer that rebuilds the learner from defaults gets an inner model of another width (two extra input
        // features here). Loading must restore the saved meta-model and everything the learner sized from it - not
        // pour the saved parameter vector into the constructed shapes.
        await Task.Yield();
        using var arena = TensorArena.Create();
        AssertLoadsInto(() => CreateLearner(new LinearVectorModel(FeatureCount + 2)));
    }

    /// <summary>Meta-trains a learner, loads its payload into <paramref name="createFresh"/>'s learner and compares.</summary>
    private void AssertLoadsInto(Func<IMetaLearner<double, Matrix<double>, Vector<double>>> createFresh)
    {
        var learner = CreateLearner();
        learner.MetaTrain(CreateBatch(seed: 3));
        var query = CreateTask(seed: 21).QuerySetX;
        var expected = Assert.IsAssignableFrom<IFullModel<double, Matrix<double>, Vector<double>>>(learner).Predict(query);
        byte[] payload = LearnedState(learner);

        var fresh = createFresh();
        using (AiDotNet.Helpers.ModelPersistenceGuard.InternalOperation())
        {
            Assert.IsAssignableFrom<IModelSerializer>(fresh).Deserialize(payload);
        }

        Assert.Equal(MetaParameters(learner), MetaParameters(fresh));
        Assert.Equal(payload, LearnedState(fresh));
        var actual = Assert.IsAssignableFrom<IFullModel<double, Matrix<double>, Vector<double>>>(fresh).Predict(query);
        Assert.Equal(expected.ToArray(), actual.ToArray());
    }
}

/// <summary>
/// Checks that a model reports the options object it uses.
/// </summary>
/// <remarks>
/// <para>
/// A model that keeps its options in a field of its own while its base class holds another object gives callers of
/// <c>GetOptions()</c> settings that nothing reads: a hyperparameter search tunes them without any effect, and a
/// clone built from them loses the caller's settings.
/// </para>
/// </remarks>
internal static class ReportedOptions
{
    private const BindingFlags OwnFields =
        BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public | BindingFlags.DeclaredOnly;

    /// <summary>Fails when <paramref name="model"/> reports other options than the ones it keeps.</summary>
    internal static void AssertOwn(object model)
    {
        var problem = FindProblem(model);
        Assert.True(problem is null, problem);
    }

    /// <summary>Returns what is wrong with the options <paramref name="model"/> reports, or null.</summary>
    internal static string? FindProblem(object model)
    {
        var configurable = ConfigurableInterface(model.GetType());
        if (configurable is null)
        {
            return null;
        }

        var getOptions = configurable.GetMethod("GetOptions")
            ?? throw new InvalidOperationException("IConfigurableModel declares no GetOptions.");
        var reported = getOptions.Invoke(model, null);
        if (reported is null)
        {
            return $"{model.GetType().Name}.GetOptions() returned null.";
        }

        // The most derived class that keeps options decides: its field is the one the model's own code reads.
        for (var type = model.GetType(); type is not null; type = type.BaseType)
        {
            var kept = new List<KeyValuePair<string, object>>();
            foreach (var field in OptionFields(type))
            {
                if (field.GetValue(model) is ModelOptions value && !IsOptimizerOptions(value.GetType()))
                {
                    kept.Add(new KeyValuePair<string, object>(field.Name, value));
                }
            }

            if (kept.Count == 0)
            {
                continue;
            }

            return kept.Any(field => ReferenceEquals(field.Value, reported))
                ? null
                : $"{model.GetType().Name}.GetOptions() returned a {reported.GetType().Name} that is not the object in "
                  + string.Join(", ", kept.Select(field => $"{type.Name}.{field.Key}")) + ".";
        }

        return null;
    }

    /// <summary>The options fields <paramref name="type"/> itself declares, such as <c>_options</c>.</summary>
    internal static IEnumerable<FieldInfo> OptionFields(Type type) =>
        type.GetFields(OwnFields).Where(field => field.Name.EndsWith("ptions", StringComparison.Ordinal));

    /// <summary>The closed or open <c>IConfigurableModel</c> interface of <paramref name="type"/>, or null.</summary>
    internal static Type? ConfigurableInterface(Type type) =>
        type.GetInterfaces().FirstOrDefault(contract => contract.IsGenericType
            && contract.GetGenericTypeDefinition().FullName == "AiDotNet.Interfaces.IConfigurableModel`1");

    private static bool IsOptimizerOptions(Type type)
    {
        for (var current = type; current is not null; current = current.BaseType)
        {
            if (current.IsGenericType && current.GetGenericTypeDefinition() == typeof(OptimizationAlgorithmOptions<,,>))
            {
                return true;
            }
        }

        return false;
    }
}
