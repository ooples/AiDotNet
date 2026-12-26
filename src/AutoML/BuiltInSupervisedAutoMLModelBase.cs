using AiDotNet.AutoML.Policies;
using AiDotNet.AutoML.Registry;
using AiDotNet.Enums;
using AiDotNet.Interfaces;

namespace AiDotNet.AutoML;

/// <summary>
/// Base class for built-in supervised AutoML strategies that operate on tabular Matrix/Vector tasks.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type.</typeparam>
/// <typeparam name="TOutput">The output data type.</typeparam>
/// <remarks>
/// <para>
/// This class centralizes built-in model construction and default candidate selection so different search
/// strategies (random, Bayesian, evolutionary, etc.) can focus on "how to propose the next trial".
/// </para>
/// <para>
/// <b>For Beginners:</b> AutoML tries many "trials". Each trial picks a model family and some settings, then trains
/// and scores it. Different strategies decide which settings to try next.
/// </para>
/// </remarks>
public abstract class BuiltInSupervisedAutoMLModelBase<T, TInput, TOutput> : SupervisedAutoMLModelBase<T, TInput, TOutput>
{
    protected BuiltInSupervisedAutoMLModelBase(Random? random = null)
        : base(random)
    {
    }

    /// <inheritdoc />
    protected override Task<IFullModel<T, TInput, TOutput>> CreateModelAsync(Type modelType, Dictionary<string, object> parameters)
    {
        if (typeof(TInput) != typeof(Matrix<T>) || typeof(TOutput) != typeof(Vector<T>))
        {
            throw new NotSupportedException(
                $"Built-in supervised AutoML currently supports Matrix<T>/Vector<T> tasks. Received {typeof(TInput).Name}/{typeof(TOutput).Name}.");
        }

        var model = AutoMLTabularModelFactory<T>.Create(modelType, parameters);
        return Task.FromResult((IFullModel<T, TInput, TOutput>)model);
    }

    /// <inheritdoc />
    protected override Dictionary<string, ParameterRange> GetDefaultSearchSpace(Type modelType)
    {
        return AutoMLTabularSearchSpaceRegistry.GetDefaultSearchSpace(modelType);
    }

    /// <summary>
    /// Applies built-in default candidate models when the user has not configured candidates explicitly.
    /// </summary>
    /// <remarks>
    /// Kernel ridge and Gaussian process regression are among them only up to 5,000 training rows, because one step of their
    /// training cannot be stopped at the time limit. Candidates set explicitly are always tried.
    /// </remarks>
    protected void EnsureDefaultCandidateModels(TInput inputs, TOutput targets)
    {
        lock (_lock)
        {
            if (_candidateModels.Count != 0 && !_candidateModelsAreDefaults)
            {
                return;
            }

            if (typeof(TInput) != typeof(Matrix<T>) || typeof(TOutput) != typeof(Vector<T>))
            {
                return;
            }

            // They depend on the data, so an earlier search's are not kept.
            _candidateModels.Clear();
            _candidateModelsAreDefaults = true;
            int featureCount = InputHelper<T, TInput>.GetInputSize(inputs);
            var taskFamily = AutoMLTaskFamilyInference.InferFromTargets<T, TOutput>(targets);
            foreach (var candidate in AutoMLDefaultCandidateModelsPolicy.GetDefaultCandidates(
                taskFamily, featureCount, BudgetPreset, InputHelper<T, TInput>.GetBatchSize(inputs)))
            {
                _candidateModels.Add(candidate);
            }
        }
    }
}
