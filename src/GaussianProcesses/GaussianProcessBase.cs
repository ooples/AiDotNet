using System.Collections.Concurrent;
using AiDotNet.Attributes;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Kernels;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.GaussianProcesses;

/// <summary>
/// Abstract base class for Gaussian Process models that provides IFullModel compliance.
/// Maps the GP Fit/Predict(single) API to the standard Train/Predict(batch) API.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public abstract partial class GaussianProcessBase<T> : ModelBase<T, Matrix<T>, Vector<T>>, IGaussianProcess<T>
{
    // NumOps and Engine inherited from ModelBase

    // The columns in use, in the order given, or null for all; the number of columns of the training data, or 0 when it is
    // not known; and whether the selection changed since the last fit, which then no longer applies.
    private int[]? _activeFeatures;
    private int _inputFeatures;
    private bool _fitDiscarded;

    /// <summary>
    /// Fits the process to training data.
    /// </summary>
    /// <param name="X">One sample per row: all columns, or just the selected ones in the order they were selected.</param>
    /// <param name="y">The target of each row.</param>
    public void Fit(Matrix<T> X, Vector<T> y) => FitSelected(X, selected => FitCore(selected, y));

    /// <summary>
    /// Fits the process to the columns in use.
    /// </summary>
    /// <param name="X">The training samples, already cut to the selected features.</param>
    /// <param name="y">The target of each row.</param>
    protected abstract void FitCore(Matrix<T> X, Vector<T> y);

    /// <summary>
    /// Predicts the mean and variance at one point.
    /// </summary>
    /// <param name="x">The point: all features, or just the selected ones in the order they were selected.</param>
    public (T mean, T variance) Predict(Vector<T> x) => PredictCore(SelectInput(x));

    /// <summary>
    /// Predicts the mean and variance at one point.
    /// </summary>
    /// <param name="x">The point, already cut to the selected features.</param>
    protected abstract (T mean, T variance) PredictCore(Vector<T> x);

    /// <summary>Cuts the training data to the selected features, fits, and then records the width of the data.</summary>
    private protected void FitSelected(Matrix<T> X, Action<Matrix<T>> fit)
    {
        if (X is null) throw new ArgumentNullException(nameof(X));
        BuildCancellation.ThrowIfRequested();
        int previousWidth = _inputFeatures;
        int width = InputFeatureSelection.InputWidth(_activeFeatures, X.Columns, previousWidth);
        var selected = InputFeatureSelection.Cut(X, _activeFeatures, width);
        _inputFeatures = width;
        ResetSelectedKernels();
        try
        {
            RunFit(() => fit(selected));
        }
        catch
        {
            _inputFeatures = previousWidth;
            ResetSelectedKernels();
            throw;
        }
    }

    /// <summary>Reject incomplete state after a failed fit, including refits on retained training rows.</summary>
    private protected void RunFit(Action fit)
    {
        try
        {
            fit();
            BuildCancellation.ThrowIfRequested();
        }
        catch
        {
            // Derived processes update their training data and factors in place.
            _fitDiscarded = true;
            throw;
        }

        _fitDiscarded = false;
    }

    // The kernels as they apply to the selected columns, built on first use.
    [Scratch]
    private readonly ConcurrentDictionary<IKernelFunction<T>, IKernelFunction<T>> _kernelsOnSelection = new();

    /// <summary>
    /// The kernel to use on data that is cut to the selected features: its settings per feature are written for the full
    /// data, so this picks those of the features in use.
    /// </summary>
    private protected IKernelFunction<T> OnSelection(IKernelFunction<T> kernel)
    {
        if (_activeFeatures is not { } active || active.Length == _inputFeatures) return kernel;
        if (_kernelsOnSelection.TryGetValue(kernel, out var selected)) return selected;
        return _kernelsOnSelection.GetOrAdd(kernel, kernel.SelectColumns(active, _inputFeatures));
    }

    /// <summary>Discard projections of kernels whose settings may have changed, including in-place updates.</summary>
    private protected void ResetSelectedKernels() => _kernelsOnSelection.Clear();

    /// <summary>Reject incompatible input kernels before discarding the current fit.</summary>
    private protected virtual void ValidateKernelSelection(int[] active, int width) { }

    /// <summary>The values of a point that the fit uses.</summary>
    private protected Vector<T> SelectInput(Vector<T> x)
    {
        EnsureFitIsCurrent();
        return InputFeatureSelection.Cut(x, _activeFeatures, _inputFeatures);
    }

    /// <summary>The columns of the samples that the fit uses.</summary>
    private protected Matrix<T> SelectInput(Matrix<T> X)
    {
        EnsureFitIsCurrent();
        return InputFeatureSelection.Cut(X, _activeFeatures, _inputFeatures);
    }

    /// <summary>
    /// Whether training data kept from the last fit still has the columns in use, so that a new kernel can be fitted to it.
    /// </summary>
    private protected bool TrainingDataIsCurrent => !_fitDiscarded;

    /// <summary>Refuses to describe a fit that no longer matches the selected features.</summary>
    private protected void EnsureFitIsCurrent()
    {
        if (_fitDiscarded)
        {
            throw new InvalidOperationException(
                "The last fit failed or the selected features changed. Fit the model before using it.");
        }
    }

    /// <summary>
    /// Gets the columns of the data that the process uses, in the order the kernel sees them; empty before the first fit
    /// when nothing is selected.
    /// </summary>
    public override IEnumerable<int> GetActiveFeatureIndices()
        => InputFeatureSelection.Active(_activeFeatures, _inputFeatures);

    /// <summary>
    /// Restricts the process to some columns of the data: fitting and prediction then ignore the rest.
    /// </summary>
    /// <param name="featureIndices">Column numbers, starting at 0: at least one, and none twice.</param>
    /// <remarks>
    /// <para>
    /// Write kernel settings for the full data: one length scale per column for <see cref="Kernels.ARDKernel{T}"/>, and
    /// column numbers of the full data in feature groups. The model picks out those of the selected features. Settings for
    /// another number of features are an error. A custom kernel with per-column settings should implement
    /// <see cref="Kernels.IColumnKernel{T}"/> to project them. Other kernels receive the selected columns directly.
    /// </para>
    /// <para>
    /// A different selection discards the fit, so fit again after changing it. Selecting every column of the data the
    /// process was fitted on requires the original order, since full and selected input have equal width.
    /// The selection is saved and copied with the model.
    /// </para>
    /// <para><b>For Beginners:</b> Use this to leave out columns that do not help. You can keep passing the full table: the
    /// model picks out the columns you chose.</para>
    /// </remarks>
    public override void SetActiveFeatureIndices(IEnumerable<int> featureIndices)
    {
        int[] selection = InputFeatureSelection.Validate(featureIndices, _inputFeatures);
        if (InputFeatureSelection.IsCurrent(selection, _activeFeatures, _inputFeatures)) return;
        if (selection.Length < _inputFeatures) ValidateKernelSelection(selection, _inputFeatures);
        _activeFeatures = selection;
        ResetSelectedKernels();
        _fitDiscarded = true;
    }

    /// <inheritdoc/>
    public override bool IsFeatureUsed(int featureIndex) => GetActiveFeatureIndices().Contains(featureIndex);

    /// <inheritdoc/>
    public abstract void UpdateKernel(IKernelFunction<T> kernel);

    /// <summary>
    /// Trains the GP. Delegates to Fit.
    /// </summary>
    public override void Train(Matrix<T> input, Vector<T> expectedOutput)
    {
        Fit(input, expectedOutput);
    }

    /// <summary>
    /// Predicts mean values for each row of the input matrix.
    /// </summary>
    public override Vector<T> Predict(Matrix<T> input)
    {
        var selected = SelectInput(input);
        var predictions = new Vector<T>(selected.Rows);
        for (int i = 0; i < selected.Rows; i++)
        {
            BuildCancellation.ThrowIfRequested();
            var row = selected.GetRow(i);
            var (mean, _) = PredictCore(row);
            predictions[i] = mean;
        }
        return predictions;
    }

    /// <inheritdoc/>
    public override ILossFunction<T> DefaultLossFunction => new MeanSquaredErrorLoss<T>();


    /// <inheritdoc/>
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var clone = DeepCopy();
        ((IParameterizable<T, Matrix<T>, Vector<T>>)clone).SetParameters(parameters);
        return clone;
    }
}
