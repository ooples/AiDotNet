using AiDotNet.Helpers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Enums;
using AiDotNet.TreeBoosting;

namespace AiDotNet.Regression;

/// <summary>
/// Represents an abstract base class for asynchronous decision tree regression models.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
/// <remarks>
/// <para>
/// This class provides a foundation for implementing decision tree regression models that can be trained
/// and used for predictions asynchronously. It includes methods for training, prediction, serialization,
/// and deserialization of the model.
/// </para>
/// <para><b>For Beginners:</b> A decision tree is a type of machine learning model that makes predictions
/// by following a series of yes/no questions about the input data. It's like a flowchart that helps the
/// computer decide what prediction to make.
/// 
/// For example, if you're trying to predict if it will rain:
/// - Is the humidity high? If yes, go to next question. If no, predict no rain.
/// - Are there clouds? If yes, predict rain. If no, predict no rain.
/// 
/// This class provides the basic structure for building these types of models, but with more complex
/// questions and answers based on numerical data.
/// </para>
/// </remarks>
public abstract partial class AsyncDecisionTreeRegressionBase<T> : IRecordsUsedSeed, IAsyncTreeBasedModel<T>, ISampleWeightedModel<T, Matrix<T>, Vector<T>>, IConfigurableModel<T>, IModelShape, IDirectFitModel
{
    /// <summary>
    /// Gets the seed the last random draws came from, or null when nothing was drawn or no seed was recorded.
    /// </summary>
    /// <remarks>
    /// With no seed set, a random one is drawn and kept here. Setting the seed to this value repeats the run. It is saved and loaded with the rest of the state.
    /// </remarks>
    public int? UsedSeed { get; private protected set; }

    /// <inheritdoc/>
    public virtual bool FitsInTrain => true;

    // --- declared state (ModelStateRegistry) ---
    // Identical in every model base because these bases are siblings over the same interfaces rather
    // than one hierarchy; the logic itself lives once in ModelStateRegistry/ModelStateEnvelope.

    /// <summary>State that is not a parameter vector, declared once and persisted by this base.</summary>
    private readonly AiDotNet.Models.ModelStateRegistry<T> _declaredState = new();
    private bool _declaredStateRegistered;

    /// <summary>
    /// Declare state here that the parameter vector does not carry -- a retained training set,
    /// fitted knots, kernel centres, an ensemble's children. Both halves of the payload are driven
    /// by the declaration, so they cannot drift.
    /// </summary>
    /// <param name="state">The registry to declare into.</param>
    protected virtual void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        AiDotNet.Helpers.FitSeed.Declare(state, nameof(UsedSeed), () => UsedSeed, seed => UsedSeed = seed);
        EarlierState?.Invoke(state);
    }

    /// <summary>
    /// Declares what a file of an earlier version lacks, so that loading one can restore how that version worked. Null when
    /// such a file lacks nothing.
    /// </summary>
    private protected virtual Action<AiDotNet.Models.ModelStateRegistry<T>>? EarlierState => null;
    /// <summary>Generated state declarations for fields declared across this model's hierarchy.</summary>
    /// <param name="state">The registry to declare into.</param>
    /// <remarks>
    /// Emitted by ModelStateGenerator into the partial model, so a model author declares nothing. The
    /// hand-written <c>RegisterState</c> beside it exists only for state the classifier genuinely
    /// cannot place; anything it CAN place belongs here, where it cannot be forgotten.
    /// </remarks>
    protected virtual void RegisterGeneratedState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        RegisterGeneratedStateCore(state);
    }

    /// <summary>The declared state, registered once and lazily so it runs after the constructor.</summary>
    protected AiDotNet.Models.ModelStateRegistry<T> DeclaredState
    {
        get
        {
            if (!_declaredStateRegistered)
            {
                _declaredStateRegistered = true;
                RegisterGeneratedState(_declaredState);
                RegisterState(_declaredState);
            }
            return _declaredState;
        }
    }
    /// <summary>
    /// Gets the numeric operations for the type T.
    /// </summary>
    protected readonly INumericOperations<T> NumOps;

    /// <summary>
    /// Gets the global execution engine for vector operations.
    /// </summary>
    protected IEngine Engine => AiDotNetEngine.Current;

    /// <summary>
    /// Gets or sets the root node of the decision tree.
    /// </summary>
    protected DecisionTreeNode<T>? Root;

    /// <summary>
    /// Gets the options used to configure the decision tree.
    /// </summary>
    protected DecisionTreeOptions Options { get; private set; }

    /// <inheritdoc/>
    public virtual ModelOptions GetOptions() => Options;


    /// <summary>
    /// Gets the default loss function for this async tree-based regression model.
    /// </summary>
    /// <value>
    /// The loss function used for gradient computation.
    /// </value>
    private readonly ILossFunction<T> _defaultLossFunction;

    /// <summary>
    /// Gets the maximum depth of the decision tree.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> The maximum depth is the longest path from the root of the tree to a leaf.
    /// A deeper tree can capture more complex patterns but may also overfit to the training data.
    /// 
    /// Imagine a game of "20 Questions":
    /// - A shallow tree is like having only 5 questions (less detailed, but quicker).
    /// - A deep tree is like having all 20 questions (more detailed, but might be too specific).
    /// </para>
    /// </remarks>
    public virtual int MaxDepth => Options.MaxDepth;

    /// <summary>
    /// Gets or sets the importance of each feature in making predictions.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Feature importance tells you how much each input variable (feature)
    /// contributes to the model's predictions. Higher values mean that feature is more important.
    /// 
    /// For example, if predicting house prices:
    /// - Location might have high importance (big impact on price)
    /// - Wall color might have low importance (small impact on price)
    /// </para>
    /// </remarks>
    public Vector<T> FeatureImportances { get; protected set; }

    /// <summary>
    /// Gets the number of trees in the model. For a single decision tree, this is always 1.
    /// </summary>
    public virtual int NumberOfTrees => 1;

    /// <summary>
    /// Random number generator used for tree building and sampling.
    /// </summary>
    private Random? _random;
    protected Random Random
    {
        get
        {
            if (_random is null)
            {
                _random = AiDotNet.Helpers.FitSeed.Start(Options.Seed, out int usedSeed);
                UsedSeed = usedSeed;
            }
            return _random;
        }
    }

    /// <summary>
    /// Gets or sets the feature names.
    /// </summary>
    /// <value>
    /// An array of feature names. If not set, feature indices will be used as names.
    /// </value>
    public string[]? FeatureNames { get; set; }

    /// <summary>
    /// Initializes a new instance of the AsyncDecisionTreeRegressionBase class.
    /// </summary>
    /// <param name="options">The options for configuring the decision tree.</param>
    /// <param name="lossFunction">Loss function for gradient computation. If null, defaults to Mean Squared Error.</param>
    protected AsyncDecisionTreeRegressionBase(DecisionTreeOptions? options, ILossFunction<T>? lossFunction = null)
    {
        Options = options ?? new();
        NumOps = MathHelper.GetNumericOperations<T>();
        FeatureImportances = new Vector<T>(0);
        _defaultLossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();
    }

    /// <summary>
    /// Asynchronously trains the decision tree model on the provided data.
    /// </summary>
    /// <param name="x">The input features matrix.</param>
    /// <param name="y">The target values vector.</param>
    /// <returns>A task representing the asynchronous operation.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Training is the process where the model learns from the data you provide.
    /// It's like teaching the model to recognize patterns in your data.
    /// 
    /// - x: This is your input data, like the features of houses (size, location, etc.)
    /// - y: This is what you're trying to predict, like house prices
    /// 
    /// After training, the model will have learned how to use the features to predict the target values.
    /// </para>
    /// </remarks>
    public abstract Task TrainAsync(Matrix<T> x, Vector<T> y);

    /// <summary>
    /// Asynchronously makes predictions using the trained model.
    /// </summary>
    /// <param name="input">The input features matrix to make predictions for.</param>
    /// <returns>A task representing the asynchronous operation, which resolves to a vector of predictions.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Prediction is using the trained model to estimate outcomes for new data.
    /// It's like using what the model learned to make educated guesses about new situations.
    /// 
    /// For example, if you trained a model on house features and prices:
    /// - Input: Features of a new house (size, location, etc.)
    /// - Output: The model's estimate of what that house might cost
    /// </para>
    /// </remarks>
    public abstract Task<Vector<T>> PredictAsync(Matrix<T> input);

    /// <summary>
    /// Gets metadata about the trained model.
    /// </summary>
    /// <returns>A ModelMetadata object containing information about the model.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Model metadata is information about the trained model itself,
    /// not about the predictions it makes. This can include things like:
    /// 
    /// - How well the model performs
    /// - How complex the model is
    /// - What settings were used to train it
    /// 
    /// It's like getting a report card for your model, showing how well it learned and what it learned.
    /// </para>
    /// </remarks>
    public abstract ModelMetadata<T> GetModelMetadata();

    /// <summary>
    /// Asynchronously calculates the importance of each feature in the model.
    /// </summary>
    /// <param name="featureCount">The number of features in the input data.</param>
    /// <returns>A task representing the asynchronous operation.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method figures out how much each input feature contributes
    /// to the model's predictions. It helps you understand which pieces of information are most
    /// useful for making accurate predictions.
    /// 
    /// For example, in predicting house prices:
    /// - It might find that location is very important
    /// - While the house's paint color is less important
    /// 
    /// This can help you focus on collecting the most relevant data for future predictions.
    /// </para>
    /// </remarks>
    protected abstract Task CalculateFeatureImportancesAsync(int featureCount);

    /// <summary>
    /// Trains the decision tree model on the provided data.
    /// </summary>
    /// <param name="x">The input features matrix.</param>
    /// <param name="y">The target values vector.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method is a synchronous wrapper around the asynchronous TrainAsync method.
    /// It does the same thing as TrainAsync, but it waits for the training to complete before moving on.
    ///
    /// Use this method when you want to train the model and wait for it to finish before doing anything else.
    /// It's like waiting for a cake to finish baking before you start decorating it.
    /// </para>
    /// </remarks>
    public void Train(Matrix<T> x, Vector<T> y)
    {
        ThrowIfSoftTreeUnsupported(SoftOptions.Enabled);
        ParallelProcessingHelper.WaitFor(() => TrainAsync(x, y));
    }

    /// <inheritdoc/>
    public virtual bool SupportsSampleWeights => false;

    /// <summary>
    /// Gets whether negative sample weights are accepted. Override it where scikit-learn's counterpart accepts them.
    /// </summary>
    private protected virtual bool AllowsNegativeSampleWeights => false;

    /// <inheritdoc/>
    public void Train(Matrix<T> x, Vector<T> y, Vector<T> sampleWeights)
    {
        if (!SupportsSampleWeights) throw TrainingWeights.NotSupported(this);
        TrainingWeights.Validate(sampleWeights, x.Rows, AllowsNegativeSampleWeights);
        TrainWeighted(x, y, sampleWeights);
    }

    /// <summary>
    /// Trains the model with optional sample weights. A model that supports them overrides this and
    /// <see cref="SupportsSampleWeights"/>, and calls it with null from its unweighted training, so both are one fit.
    /// </summary>
    /// <param name="x">The input features matrix.</param>
    /// <param name="y">The target values.</param>
    /// <param name="sampleWeights">One checked weight per row, or null when every row weighs 1.</param>
    protected virtual void TrainWeighted(Matrix<T> x, Vector<T> y, Vector<T>? sampleWeights)
        => throw TrainingWeights.NotSupported(this);

    /// <summary>
    /// Makes predictions using the trained model.
    /// </summary>
    /// <param name="input">The input features matrix to make predictions for.</param>
    /// <returns>A vector of predictions.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method is a synchronous wrapper around the asynchronous PredictAsync method.
    /// It does the same thing as PredictAsync, but it waits for the predictions to be made before moving on.
    ///
    /// Use this method when you want to get predictions immediately and wait for them to be ready.
    /// It's like asking a question and waiting for the answer before you do anything else.
    /// </para>
    /// </remarks>
    public Vector<T> Predict(Matrix<T> input)
    {
        return ParallelProcessingHelper.WaitFor(() => PredictAsync(input));
    }

    // Version 1 added every tree setting and the side missing values take; the unversioned layout before it had neither.
    private const int SavedFormatVersion = 1;

    /// <summary>
    /// Serializes the model to a byte array.
    /// </summary>
    /// <returns>A byte array representing the serialized model.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Serialization is the process of converting the model into a format
    /// that can be easily stored or transmitted. It's like packing up the model into a suitcase so you
    /// can take it with you or save it for later.
    /// 
    /// This method saves:
    /// - The model's settings (like max depth)
    /// - The importance of each feature
    /// - The structure of the decision tree
    /// 
    /// You can use this to save your trained model and load it later without having to retrain.
    /// </para>
    /// </remarks>
    public virtual byte[] Serialize()
    {
        ModelPersistenceGuard.EnforceBeforeSerialize();
        using var ms = new MemoryStream();
        using var writer = new BinaryWriter(ms);

        SavedModelFormat.Write(writer, SavedFormatVersion);
        // Serialize options
        writer.Write(Options.MaxDepth);
        writer.Write(Options.MinSamplesSplit);
        writer.Write(Options.MinSamplesLeaf);
        writer.Write(Options.MinImpurityDecrease);
        writer.Write(Options.MaxFeatures);
        writer.Write(Options.Seed.HasValue);
        writer.Write(Options.Seed ?? 0);
        writer.Write((int)Options.SplitCriterion);
        SoftOptions.Write(writer);

        // Serialize feature importances
        writer.Write(FeatureImportances.Length);
        foreach (var importance in FeatureImportances)
        {
            writer.Write(Convert.ToDouble(importance));
        }


        return AiDotNet.Models.ModelStateEnvelope.AppendOwned(DeclaredState, ms.ToArray());
    }

    /// <summary>
    /// Deserializes the model from a byte array.
    /// </summary>
    /// <param name="modelData">The byte array containing the serialized model data.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> Deserialization is the process of reconstructing the model from
    /// saved data. It's like unpacking the model from the suitcase you packed it in earlier.
    /// 
    /// This method:
    /// - Reads the saved settings and restores them
    /// - Rebuilds the decision tree structure
    /// - Sets up the feature importances
    /// 
    /// After calling this method, your model will be ready to use for making predictions,
    /// just like it was before you serialized it.
    /// </para>
    /// </remarks>
    public virtual void Deserialize(byte[] modelData)
    {
        // Strips and applies any declared-state trailer, so the body below reads the payload
        // exactly as it did before this existed.
        ModelPersistenceGuard.EnforceBeforeDeserialize();
        if (SavedModelFormat.IsEarlierLayout(modelData))
        {
            if (EarlierVersionProblem is { } problem) throw SavedModelFormat.EarlierVersion(GetType(), problem);

            // The state block repeats the settings and importances in front of it, without the rounding of MaxFeatures.
            // A model may still refuse the file while it is read, and then keeps what it had.
            byte[] before = AiDotNet.Models.ModelStateEnvelope.AppendOwned(DeclaredState, Array.Empty<byte>());
            try
            {
                AiDotNet.Models.ModelStateEnvelope.ExtractOwned(DeclaredState, modelData);
                RestoreEarlierVersion();
            }
            catch
            {
                AiDotNet.Models.ModelStateEnvelope.ExtractOwned(DeclaredState, before);
                throw;
            }

            // Those versions had the soft-tree settings but predicted with hard splits whatever they were.
            _trainedSpreads = null;
            ChangeSoftOptions(new SoftTreeSettings(false, 1.0, scaled: false, default, columns: null));
            return;
        }

        SavedModelFormat.Check(modelData, GetType(), SavedFormatVersion);
        modelData = AiDotNet.Models.ModelStateEnvelope.ExtractOwned(DeclaredState, modelData);
        using var ms = new MemoryStream(modelData);
        using var reader = new BinaryReader(ms);

        SavedModelFormat.Skip(reader);
        // Deserialize options
        Options.MaxDepth = reader.ReadInt32();
        Options.MinSamplesSplit = reader.ReadInt32();
        Options.MinSamplesLeaf = reader.ReadInt32();
        Options.MinImpurityDecrease = reader.ReadDouble();
        Options.MaxFeatures = reader.ReadDouble();
        bool hasSeed = reader.ReadBoolean();
        int seed = reader.ReadInt32();
        Options.Seed = hasSeed ? seed : null;
        Options.SplitCriterion = (SplitCriterion)reader.ReadInt32();
        SoftTreeSettings soft = SoftTreeSettings.Read(reader);
        _trainedSpreads = soft.Columns;
        ChangeSoftOptions(soft);

        // Deserialize feature importances
        int featureCount = reader.ReadInt32();
        var importances = new T[featureCount];
        for (int i = 0; i < featureCount; i++)
        {
            importances[i] = NumOps.FromDouble(reader.ReadDouble());
        }
        FeatureImportances = new Vector<T>(importances);

    }



    /// <summary>
    /// Why a model saved by 0.236.1 or earlier cannot be loaded: its scores were wrong or the file lacks something. A
    /// full sentence; null when such a model loads and predicts as it did.
    /// </summary>
    private protected virtual string? EarlierVersionProblem => null;

    /// <summary>
    /// Maps the state of a model saved by 0.236.1 or earlier onto this version's. Runs after that state is restored.
    /// </summary>
    private protected virtual void RestoreEarlierVersion()
    {
    }

    /// <summary>
    /// Gets the model parameters as a vector representation.
    /// </summary>
    /// <returns>A vector containing a serialized representation of the decision tree structure.</returns>
    /// <remarks>
    /// <para>
    /// This method provides a vector representation of the asynchronous decision tree model. Decision trees
    /// have a hierarchical structure that doesn't naturally fit into a flat vector format,
    /// so this representation is a simplified encoding of the tree structure suitable for
    /// certain optimization algorithms or model comparison techniques.
    /// </para>
    /// <para><b>For Beginners:</b> This method converts the tree structure into a flat list of numbers.
    /// 
    /// Decision trees are complex structures with branches and nodes, which don't naturally fit
    /// into a simple list of parameters like linear models do. This method creates a specialized
    /// representation of the tree that can be used by certain algorithms or for model comparison.
    /// 
    /// The exact format of this representation depends on the specific implementation, but
    /// generally includes information about:
    /// - Each node's feature index (which feature it splits on)
    /// - Each node's split value (the threshold for the decision)
    /// - Each node's prediction value (for leaf nodes)
    /// - The tree structure (how nodes connect to each other)
    /// 
    /// This is primarily used by advanced algorithms and not typically needed for regular use.
    /// </para>
    /// </remarks>
    public virtual Vector<T> GetParameters()
    {
        // One block per tree: the node count, then four values per node (split feature, split value, prediction, and
        // 1 for a leaf, 0 for a split, 2 for a split that sends missing values left). A model without trees is a single 0.
        var roots = FittedTrees;
        Vector<T> parameters = new(ParameterCountHelper.ToFlatVectorSize(ParameterCount));
        int currentIndex = 0;
        if (roots.Count == 0)
        {
            parameters[0] = NumOps.Zero;
        }

        var nodeCounts = ConversionsHelper.FromDoubles<T>(roots.Select(root => (double)CountNodes(root)).ToArray());
        for (int t = 0; t < roots.Count; t++)
        {
            nodeCounts.AsSpan(t, 1).CopyTo(parameters.AsWritableSpan().Slice(currentIndex, 1));
            currentIndex++;
            SerializeNodeToVector(roots[t], parameters, ref currentIndex);
        }

        return parameters;
    }

    /// <summary>
    /// The fitted trees. A single-tree model has its <see cref="Root"/>; an ensemble returns its members' roots, so the
    /// feature and parameter methods of this class describe the whole ensemble.
    /// </summary>
    private protected virtual IReadOnlyList<DecisionTreeNode<T>> FittedTrees =>
        Root is null ? Array.Empty<DecisionTreeNode<T>>() : new[] { Root };

    /// <summary>Replaces the fitted trees, one root per tree.</summary>
    private protected virtual void ReplaceFittedTrees(IReadOnlyList<DecisionTreeNode<T>> roots)
    {
        if (roots.Count != 1)
        {
            throw new ArgumentException($"{GetType().Name} holds one tree; the parameters describe {roots.Count}.", nameof(roots));
        }

        Root = roots[0];
    }

    /// <summary>Puts <paramref name="roots"/> into <paramref name="trees"/>, whose settings are kept; the counts must match.</summary>
    private protected static void ReplaceRoots(List<DecisionTreeRegression<T>> trees, IReadOnlyList<DecisionTreeNode<T>> roots)
    {
        if (roots.Count != trees.Count)
        {
            throw new ArgumentException($"The model has {trees.Count} trees; the parameters describe {roots.Count}.", nameof(roots));
        }

        for (int i = 0; i < trees.Count; i++) trees[i].SetRoot(roots[i]);
    }

    /// <summary>The roots of an ensemble's fitted trees, in order.</summary>
    private protected static IReadOnlyList<DecisionTreeNode<T>> RootsOf(List<DecisionTreeRegression<T>> trees)
    {
        var roots = new List<DecisionTreeNode<T>>(trees.Count);
        foreach (var tree in trees)
        {
            if (tree.GetRoot() is { } root) roots.Add(root);
        }

        return roots;
    }

    /// <summary>
    /// Creates a new instance of the model with the specified parameters.
    /// </summary>
    /// <param name="parameters">A vector containing a serialized representation of the decision tree structure.</param>
    /// <returns>A new model instance with the reconstructed tree structure.</returns>
    /// <remarks>
    /// <para>
    /// This method reconstructs a decision tree model from a parameter vector that was previously
    /// created using the GetParameters method. Due to the complex nature of tree structures,
    /// this reconstruction is approximate and is primarily intended for use with optimization
    /// algorithms or model comparison techniques.
    /// </para>
    /// <para><b>For Beginners:</b> This method rebuilds a decision tree from a flat list of numbers.
    /// 
    /// It takes the specialized vector representation created by GetParameters() and attempts
    /// to reconstruct a decision tree from it. This is challenging because decision trees
    /// are complex structures that don't easily convert to and from simple lists of numbers.
    /// 
    /// This method is primarily used by advanced algorithms and not typically needed for regular use.
    /// For most purposes, the Serialize and Deserialize methods provide a more reliable way to
    /// save and load tree models.
    /// </para>
    /// </remarks>
    /// <summary>
    /// Writes a parameter vector into this tree. Only an EMPTY vector is accepted.
    /// </summary>
    /// <remarks>
    /// <para>
    /// A tree's learned state is its node structure -- split feature, threshold, child links -- not
    /// a fixed set of slots, so there is nothing for a flat vector to be written into. The vector
    /// surface reports zero and hands back nothing, and this accepts the empty vector that implies.
    /// </para>
    /// <para>
    /// Empty rather than a throw, deliberately. That is what nn.Module.parameters() does for a
    /// module holding no parameters, and it keeps a caller that walks every model uniformly from
    /// having to special-case tree models. A NON-empty vector still fails, on the length, which is
    /// the same way PyTorch rejects a mismatched state_dict.
    /// </para>
    /// <para>
    /// To rebuild a tree from a vector, use <see cref="WithParameters"/>, which is what that vector
    /// came from.
    /// </para>
    /// </remarks>
    public virtual void SetParameters(Vector<T> parameters)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        if (parameters.Length == 0) return;

        throw new ArgumentException(
            $"Expected 0 parameters for {GetType().Name}: a tree's learned state is its node "
            + $"structure, not a flat vector, so nothing can be written in place. Got "
            + $"{parameters.Length}. Use WithParameters(vector) to rebuild the tree from one.",
            nameof(parameters));
    }

    /// <inheritdoc />
    public virtual IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));

        // A copy of this model, so everything the vector does not hold (an ensemble's starting value, learning rate and
        // tree weights) is kept, with the trees replaced by the vector's.
        var copy = (AsyncDecisionTreeRegressionBase<T>)Clone();
        var roots = new List<DecisionTreeNode<T>>();
        // Each tree's node count says where the next tree's is, so all values are converted once and the counts read from there.
        double[] values = ConversionsHelper.ToDoubles<T>(parameters.ToArray());
        int currentIndex = 0;
        while (currentIndex < values.Length)
        {
            double count = values[currentIndex++];
            if (!(count >= 0 && count <= (values.Length - currentIndex) / 4 && count == Math.Truncate(count)))
            {
                throw new ArgumentException("Invalid parameter vector length", nameof(parameters));
            }

            int nodeCount = (int)count;
            if (nodeCount == 0) continue;
            int end = currentIndex + (4 * nodeCount);
            if (DeserializeNodeFromVector(parameters, ref currentIndex, end) is not { } root || currentIndex != end)
            {
                throw new ArgumentException("The parameter vector does not describe complete trees.", nameof(parameters));
            }

            roots.Add(root);
        }

        if (roots.Count == 0 && FittedTrees.Count == 0) return copy;
        copy.ReplaceFittedTrees(roots);
        return copy;
    }

    /// <summary>
    /// Gets the indices of all features that are used in the decision tree.
    /// </summary>
    /// <returns>An enumerable collection of indices for features used in the tree.</returns>
    /// <remarks>
    /// <para>
    /// This method identifies all features that are used as split criteria in the decision tree.
    /// Features that don't appear in any decision node are not considered active.
    /// </para>
    /// <para><b>For Beginners:</b> This method tells you which input features are actually used in the tree.
    /// 
    /// Decision trees often don't use all available features - they select the most informative ones
    /// during training. This method returns the positions (indices) of features that are actually
    /// used in decision nodes throughout the tree.
    /// 
    /// For example, if your dataset has 10 features but the tree only uses features at positions
    /// 2, 5, and 7, this method would return [2, 5, 7].
    /// 
    /// This is useful for:
    /// - Feature selection (identifying which features matter)
    /// - Model simplification (removing unused features)
    /// - Understanding which inputs actually affect the prediction
    /// </para>
    /// </remarks>
    public virtual IEnumerable<int> GetActiveFeatureIndices()
    {
        var activeFeatures = new HashSet<int>();
        foreach (var root in FittedTrees) CollectActiveFeatures(root, activeFeatures);

        // Models that don't use tree structure (EBM, DeepHit, DeepSurv, etc.)
        // have null Root. Return all feature indices based on FeatureImportances.
        if (activeFeatures.Count == 0 && FeatureImportances.Length > 0)
        {
            for (int i = 0; i < FeatureImportances.Length; i++)
                activeFeatures.Add(i);
        }

        return activeFeatures;
    }

    /// <summary>
    /// Determines whether a specific feature is used in the decision tree.
    /// </summary>
    /// <param name="featureIndex">The zero-based index of the feature to check.</param>
    /// <returns>True if the feature is used in at least one decision node; otherwise, false.</returns>
    /// <remarks>
    /// <para>
    /// This method checks whether a specific feature is used as a split criterion in any node of the decision tree.
    /// </para>
    /// <para><b>For Beginners:</b> This method checks if a specific input feature is used in the tree.
    /// 
    /// You provide the position (index) of a feature, and the method tells you whether that feature
    /// is used in any decision node throughout the tree.
    /// 
    /// For example, if feature #3 is never used to make a decision in the tree, this method would
    /// return false because that feature doesn't affect the model's predictions.
    /// 
    /// This is useful when you want to check a specific feature's importance rather than
    /// getting all important features at once.
    /// </para>
    /// </remarks>
    public virtual bool IsFeatureUsed(int featureIndex)
    {
        return FittedTrees.Any(root => IsFeatureUsedInSubtree(root, featureIndex));
    }

    /// <summary>
    /// Gets the feature importance scores as a dictionary.
    /// </summary>
    /// <returns>A dictionary mapping feature names to their importance scores.</returns>
    public virtual Dictionary<string, T> GetFeatureImportance()
    {
        if (Root == null)
        {
            // An ensemble has no root of its own: its importances are the ones it aggregated over its trees.
            var ensemble = new Dictionary<string, T>();
            var importances = FeatureImportances.AsSpan();
            for (int f = 0; f < importances.Length; f++)
            {
                ensemble[FeatureNames != null && f < FeatureNames.Length ? FeatureNames[f] : $"Feature_{f}"] = importances[f];
            }

            return ensemble;
        }

        var importanceScores = new Dictionary<int, T>();
        CalculateFeatureImportanceRecursive(Root, importanceScores);

        var result = new Dictionary<string, T>();
        foreach (var kvp in importanceScores)
        {
            string featureName = FeatureNames != null && kvp.Key < FeatureNames.Length
                ? FeatureNames[kvp.Key]
                : $"Feature_{kvp.Key}";
            result[featureName] = kvp.Value;
        }

        return result;
    }

    private void CalculateFeatureImportanceRecursive(DecisionTreeNode<T>? node, Dictionary<int, T> importanceScores)
    {
        if (node == null || node.IsLeaf)
            return;

        if (!importanceScores.ContainsKey(node.FeatureIndex))
        {
            importanceScores[node.FeatureIndex] = NumOps.Zero;
        }

        // NOTE: This is a simple count-based approach to feature importance.
        // It increments the score for each time a feature is used to split a node,
        // but does NOT account for the quality of the split (e.g., reduction in impurity or error).
        // This limitation means the importance scores may not reflect the true predictive power of each feature.
        importanceScores[node.FeatureIndex] = NumOps.Add(importanceScores[node.FeatureIndex], NumOps.One);

        CalculateFeatureImportanceRecursive(node.Left, importanceScores);
        CalculateFeatureImportanceRecursive(node.Right, importanceScores);
    }

    /// <summary>
    /// Creates a deep copy of the decision tree model.
    /// </summary>
    /// <returns>A new instance of the model with the same parameters and tree structure.</returns>
    /// <remarks>
    /// <para>
    /// This method creates a complete copy of the asynchronous decision tree model, including all nodes, connections,
    /// and learned parameters. The copy is independent of the original model, so modifications to one
    /// don't affect the other.
    /// </para>
    /// <para><b>For Beginners:</b> This method creates an exact independent copy of your model.
    /// 
    /// The copy has the same:
    /// - Tree structure (all nodes and their connections)
    /// - Decision rules (which features to split on and at what values)
    /// - Prediction values at leaf nodes
    /// - Feature importance scores
    /// 
    /// But it's completely separate from the original model - changes to one won't affect the other.
    /// 
    /// This is useful when you want to:
    /// - Experiment with modifying a model without affecting the original
    /// - Create multiple similar models to use in different contexts
    /// - Save a "checkpoint" of your model before making changes
    /// </para>
    /// </remarks>
    public virtual IFullModel<T, Matrix<T>, Vector<T>> DeepCopy()
    {
        return Clone();
    }

    /// <summary>
    /// Creates a clone of the decision tree model.
    /// </summary>
    /// <returns>A new instance of the model with the same parameters and tree structure.</returns>
    /// <remarks>
    /// <para>
    /// This method creates a complete copy of the asynchronous decision tree model, including the entire tree structure
    /// and all learned parameters. Specific implementations should override this method to ensure all
    /// implementation-specific properties are properly copied.
    /// </para>
    /// <para><b>For Beginners:</b> This method creates an exact independent copy of your model.
    /// 
    /// Cloning a model means creating a new model that's exactly the same as the original,
    /// including all its learned parameters and settings. However, the clone is independent -
    /// changes to one model won't affect the other.
    /// 
    /// Think of it like photocopying a document - the copy has all the same information,
    /// but you can mark up the copy without changing the original.
    /// 
    /// Note: Specific decision tree algorithms will customize this method to ensure all their
    /// unique properties are properly copied.
    /// </para>
    /// </remarks>
    public virtual IFullModel<T, Matrix<T>, Vector<T>> Clone()
    {
        // Through the complete declared-state payload, not a base-class list of fields. Many models
        // on this historical trunk are ensembles or probabilistic regressors rather than one Root;
        // the former implementation copied only Root and FeatureImportances and forced every model
        // to repeat the same serialize/new/deserialize override. Generated state now owns those
        // fitted structures, so the shared base can provide the correct clone once.
        using (ModelPersistenceGuard.InternalOperation())
        {
            byte[] state = Serialize();
            var clone = (AsyncDecisionTreeRegressionBase<T>)CreateNewInstance();
            clone.Deserialize(state);
            return clone;
        }
    }

    /// <summary>
    /// Creates a new instance of the async decision tree model with the same options.
    /// </summary>
    /// <returns>A new instance of the model with the same configuration but no trained parameters.</returns>
    /// <remarks>
    /// <para>
    /// This abstract method must be implemented by derived classes to create a new instance of the specific
    /// decision tree model type with the same configuration options but without copying the trained parameters.
    /// </para>
    /// <para><b>For Beginners:</b> This method creates a fresh copy of the model configuration without 
    /// any learned parameters.
    /// 
    /// Think of it like getting a blank notepad with the same paper quality and size, 
    /// but without any writing on it yet. The new model has the same:
    /// - Maximum depth setting
    /// - Minimum samples split setting
    /// - Split criterion (how nodes decide which feature to split on)
    /// - Other configuration options
    /// 
    /// But it doesn't have any of the actual tree structure that was learned from data.
    /// 
    /// This is mainly used internally when doing things like cross-validation or 
    /// creating ensembles of similar models with different training data.
    /// </para>
    /// </remarks>
    /// <remarks>
    /// <para>
    /// No longer abstract. Every concrete model used to be forced to write this, and 1147 of them
    /// did -- each one a hand-copied list of constructor arguments that a new option could fall out
    /// of without anything failing. The clone plan records that constructor at compile time instead,
    /// so the base can rebuild the type and a model only overrides this when the generator says it
    /// cannot: a constructor parameter with nothing holding its value, which the build reports by
    /// name rather than leaving to be discovered by a clone that comes back subtly different.
    /// </para>
    /// </remarks>
    protected virtual IFullModel<T, Matrix<T>, Vector<T>> CreateNewInstance()
        => (IFullModel<T, Matrix<T>, Vector<T>>)AiDotNet.Models.CloneEngine.CopyConfiguration(this);

    /// <summary>
    /// Counts the total number of nodes in the tree.
    /// </summary>
    /// <param name="node">The current node being counted.</param>
    /// <returns>The total number of nodes in the subtree rooted at the given node.</returns>
    private int CountNodes(DecisionTreeNode<T>? node)
    {
        if (node == null)
            return 0;

        return 1 + CountNodes(node.Left) + CountNodes(node.Right);
    }

    /// <summary>
    /// Serializes a node and its children to a parameter vector.
    /// </summary>
    /// <param name="node">The node to serialize.</param>
    /// <param name="parameters">The parameter vector to write to.</param>
    /// <param name="currentIndex">The current index in the parameter vector.</param>
    private void SerializeNodeToVector(DecisionTreeNode<T> node, Vector<T> parameters, ref int currentIndex)
    {
        // Store the node's parameters
        parameters[currentIndex++] = NumOps.FromDouble(node.FeatureIndex);
        parameters[currentIndex++] = node.SplitValue;
        parameters[currentIndex++] = node.Prediction;
        parameters[currentIndex++] = NumOps.FromDouble(node.IsLeaf ? 1.0 : node.MissingGoesLeft ? 2.0 : 0.0);

        // Recursively serialize child nodes
        if (node.Left != null)
            SerializeNodeToVector(node.Left, parameters, ref currentIndex);

        if (node.Right != null)
            SerializeNodeToVector(node.Right, parameters, ref currentIndex);
    }

    /// <summary>
    /// Deserializes a node and its children from a parameter vector.
    /// </summary>
    /// <param name="parameters">The parameter vector to read from.</param>
    /// <param name="currentIndex">The current index in the parameter vector.</param>
    /// <param name="end">Exclusive end of this tree's block.</param>
    /// <returns>The reconstructed node.</returns>
    private DecisionTreeNode<T>? DeserializeNodeFromVector(Vector<T> parameters, ref int currentIndex, int end)
    {
        if (end - currentIndex < 4)
            throw new ArgumentException("A split is missing a child in its tree block.", nameof(parameters));

        // Read the node's parameters
        int featureIndex = NumOps.ToInt32(parameters[currentIndex++]);
        T splitValue = parameters[currentIndex++];
        T prediction = parameters[currentIndex++];
        int kind = NumOps.ToInt32(parameters[currentIndex++]);
        if (kind is < 0 or > 2) throw new ArgumentException("Unknown tree node type.", nameof(parameters));
        bool isLeaf = kind == 1;

        // Create the node
        var node = new DecisionTreeNode<T>
        {
            FeatureIndex = featureIndex,
            SplitValue = splitValue,
            Prediction = prediction,
            IsLeaf = isLeaf,
            MissingGoesLeft = kind == 2
        };

        // If it's not a leaf node, recursively deserialize child nodes
        if (!isLeaf)
        {
            node.Left = DeserializeNodeFromVector(parameters, ref currentIndex, end);
            node.Right = DeserializeNodeFromVector(parameters, ref currentIndex, end);
        }

        return node;
    }

    /// <summary>
    /// Collects all feature indices used in the tree.
    /// </summary>
    /// <param name="node">The current node being examined.</param>
    /// <param name="activeFeatures">The set of active feature indices.</param>
    private void CollectActiveFeatures(DecisionTreeNode<T>? node, HashSet<int> activeFeatures)
    {
        if (node == null)
            return;

        // If it's not a leaf node, add its feature index to the set
        if (!node.IsLeaf)
        {
            activeFeatures.Add(node.FeatureIndex);
        }

        // Recursively collect features from child nodes
        CollectActiveFeatures(node.Left, activeFeatures);
        CollectActiveFeatures(node.Right, activeFeatures);
    }

    /// <summary>
    /// Checks if a specific feature is used in a subtree.
    /// </summary>
    /// <param name="node">The current node being examined.</param>
    /// <param name="featureIndex">The index of the feature to check for.</param>
    /// <returns>True if the feature is used in the subtree; otherwise, false.</returns>
    private bool IsFeatureUsedInSubtree(DecisionTreeNode<T>? node, int featureIndex)
    {
        if (node == null)
            return false;

        // Check if this node uses the feature
        if (!node.IsLeaf && node.FeatureIndex == featureIndex)
            return true;

        // Recursively check child nodes
        return IsFeatureUsedInSubtree(node.Left, featureIndex) ||
               IsFeatureUsedInSubtree(node.Right, featureIndex);
    }

    /// <summary>
    /// Creates a deep clone of a node and its children.
    /// </summary>
    /// <param name="node">The node to clone.</param>
    /// <returns>A new node that is an exact copy of the original node and its subtree.</returns>
    private DecisionTreeNode<T> DeepCloneNode(DecisionTreeNode<T> node)
    {
        var clone = new DecisionTreeNode<T>
        {
            FeatureIndex = node.FeatureIndex,
            SplitValue = node.SplitValue,
            Prediction = node.Prediction,
            IsLeaf = node.IsLeaf,
            MissingGoesLeft = node.MissingGoesLeft,
            LinearModel = node.LinearModel // M5 tree stores linear regression at leaves
        };

        // Recursively clone child nodes
        if (node.Left != null)
            clone.Left = DeepCloneNode(node.Left);

        if (node.Right != null)
            clone.Right = DeepCloneNode(node.Right);

        return clone;
    }

    /// <summary>
    /// Saves the model to a file.
    /// </summary>
    /// <param name="filePath">The path where the model should be saved.</param>
    /// <inheritdoc/>
    public virtual int[] GetInputShape()
    {
        // FeatureImportances is populated after training; guard against pre-training calls
        int featureCount = FeatureImportances is not null && FeatureImportances.Length > 0
            ? FeatureImportances.Length
            : 0;
        return featureCount > 0 ? new[] { featureCount } : Array.Empty<int>();
    }

    /// <inheritdoc/>
    public virtual int[] GetOutputShape()
    {
        return new[] { 1 };
    }

    /// <inheritdoc/>
    public virtual DynamicShapeInfo GetDynamicShapeInfo()
    {
        return DynamicShapeInfo.None;
    }


    /// <inheritdoc />
    public virtual void SaveModel(string filePath)
    {
        if (string.IsNullOrWhiteSpace(filePath))
        {
            throw new ArgumentException("File path must not be null or empty.", nameof(filePath));
        }
        var data = Serialize();
        // Ensure directory exists and handle IO exceptions with clearer context
        var directory = Path.GetDirectoryName(filePath);
        if (!string.IsNullOrEmpty(directory) && !Directory.Exists(directory))
        {
            Directory.CreateDirectory(directory);
        }
        try
        {
            byte[] envelopedData = ModelFileHeader.WrapWithHeader(
                data, this, GetInputShape(), GetOutputShape(), SerializationFormat.Binary);
            File.WriteAllBytes(filePath, envelopedData);
        }
        catch (Exception ex) when (ex is IOException || ex is UnauthorizedAccessException || ex is System.Security.SecurityException)
        {
            throw new InvalidOperationException($"Failed to save model to '{filePath}': {ex.Message}", ex);
        }
    }

    /// <summary>
    /// Loads the model from a file.
    /// </summary>
    /// <param name="filePath">The path from which to load the model.</param>
    public virtual void LoadModel(string filePath)
    {
        if (string.IsNullOrWhiteSpace(filePath))
        {
            throw new ArgumentException("File path must not be null or empty.", nameof(filePath));
        }
        if (!File.Exists(filePath))
        {
            throw new FileNotFoundException($"The specified model file does not exist: {filePath}", filePath);
        }
        try
        {
            var data = File.ReadAllBytes(filePath);

            // Extract payload from AIMF envelope if present, otherwise assume legacy raw format
            if (ModelFileHeader.HasHeader(data))
            {
                data = ModelFileHeader.ExtractPayload(data);
            }

            Deserialize(data);
        }
        catch (Exception ex) when (ex is not InvalidDataException)
        {
            throw new InvalidOperationException($"Failed to load or deserialize model from file '{filePath}'.", ex);
        }
    }

    /// <inheritdoc />
    public virtual long ParameterCount
    {
        get
        {
            long count = 0;
            foreach (var root in FittedTrees) count += (4L * CountNodes(root)) + 1;
            return Math.Max(1, count);
        }
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Decision trees learn their split structure during training; an arbitrary flat vector
    /// cannot initialize that structure safely.
    /// </remarks>
    public virtual bool SupportsParameterInitialization => false;

    /// <inheritdoc/>
    public virtual Vector<T> SanitizeParameters(Vector<T> parameters) => parameters;

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// For async tree-based regression models, the default loss function is Mean Squared Error (MSE).
    /// This can be customized by passing a different loss function to the constructor.
    /// </para>
    /// </remarks>
    public virtual ILossFunction<T> DefaultLossFunction => _defaultLossFunction;

    /// <inheritdoc/>
    /// <remarks>
    /// <para><b>IMPORTANT NOTE:</b> Decision trees (including async variants) are not continuously differentiable.
    /// This gradient computation provides a numerical approximation for compatibility with
    /// gradient-based distributed training, but it is NOT the gradient in the traditional sense.
    ///
    /// For proper tree-based distributed training with async models, consider:
    /// - Gradient Boosting (which uses gradients of the loss, not the tree)
    /// - Model averaging approaches (Random Forests, Extremely Randomized Trees)
    /// - Ensemble-based distributed training
    /// </para>
    /// <para><b>For Beginners:</b> Async tree models (like Random Forests) use multiple trees together.
    ///
    /// Each tree makes decisions using "if-then" rules, not smooth math functions.
    /// This method provides an approximation for compatibility, but true tree training
    /// happens through splitting algorithms, not gradient descent.
    ///
    /// For gradient-based training, use Gradient Boosting or other ensemble methods
    /// that explicitly use gradients.
    /// </para>
    /// </remarks>
    public virtual Vector<T> ComputeGradients(Matrix<T> input, Vector<T> target, ILossFunction<T>? lossFunction = null)
    {
        var loss = lossFunction ?? DefaultLossFunction;
        var predictions = Predict(input);

        // For gradient boosting: compute per-sample loss derivatives (pseudo-residuals)
        // These are ∂Loss/∂predictions, NOT ∂Loss/∂parameters
        // In gradient boosting, subsequent trees are fit to these negative gradients
        var sampleGradients = loss.ComputeGradient(predictions, target);

        // Snapshot the int-narrowed count ONCE — both the Vector<T>
        // allocation and the loop bound below reuse this single value.
        // Calling ToFlatVectorSize twice was a real waste (each call
        // walks the long->int guard) AND opened a race window where the
        // two calls could disagree if ParameterCount were ever to
        // change between them. The single call also means a model with
        // > int.MaxValue parameters fails with the helper's actionable
        // error message exactly here, instead of producing a truncated
        // samplesPerParam from a re-narrowed cast. Loop bound is also
        // the int snapshot so paramIdx (int) and the upper bound match
        // types — the previous `paramIdx < ParameterCount` mixed int
        // and long, which on a >int.MaxValue model would either
        // silently overflow paramIdx or run past the gradients array
        // (closes review-comment #1271.vDOQ, #1271.zD7G).
        int paramCount = ParameterCountHelper.ToFlatVectorSize(ParameterCount);

        // Map per-sample gradients to per-parameter gradients
        // For decision trees, parameters typically represent leaf values or split thresholds
        // We aggregate sample gradients into ParameterCount buckets
        var gradients = new Vector<T>(paramCount);

        if (sampleGradients.Length == 0 || ParameterCount == 0)
        {
            return gradients; // Return zeros
        }

        RegressionEngineOps.ContiguousBucketMeans(sampleGradients, paramCount)
            .AsSpan().CopyTo(gradients.AsWritableSpan());

        return gradients;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para><b>IMPORTANT NOTE:</b> Async tree models are not trained via gradient descent.
    /// This method is provided for interface compatibility.
    ///
    /// Async tree models are typically trained using:
    /// - Parallel tree construction algorithms
    /// - Bootstrap aggregating (Bagging) for Random Forests
    /// - Gradient-based ensemble methods for Gradient Boosting
    /// </para>
    /// <para><b>For Beginners:</b> This is a no-op for tree-based models.
    ///
    /// Trees are built differently than neural networks. They don't learn by
    /// adjusting weights with gradients. Instead, they:
    /// 1. Find the best feature to split on at each node
    /// 2. Build the tree structure recursively
    /// 3. Combine multiple trees in ensembles (Random Forests, etc.)
    ///
    /// This method exists for interface compatibility but doesn't perform gradient updates.
    /// </para>
    /// </remarks>
    public virtual void ApplyGradients(Vector<T> gradients, T learningRate)
    {
        if (gradients.Length != ParameterCount)
        {
            throw new ArgumentException($"Expected {ParameterCount} gradients, but got {gradients.Length}", nameof(gradients));
        }

        // No-op for async tree models - trees are trained via splitting algorithms
        // Derived classes like GradientBoostingRegression can override with proper gradient-based updates
    }

    /// <summary>
    /// Saves the model's current state to a stream.
    /// </summary>
    public virtual void SaveState(Stream stream)
    {
        if (stream == null) throw new ArgumentNullException(nameof(stream));
        if (!stream.CanWrite) throw new ArgumentException("Stream must be writable.", nameof(stream));
        var data = Serialize();
        stream.Write(data, 0, data.Length);
        stream.Flush();
    }

    /// <summary>
    /// Loads the model's state from a stream.
    /// </summary>
    public virtual void LoadState(Stream stream)
    {
        if (stream == null) throw new ArgumentNullException(nameof(stream));
        if (!stream.CanRead) throw new ArgumentException("Stream must be readable.", nameof(stream));
        using var ms = new MemoryStream();
        stream.CopyTo(ms);
        var data = ms.ToArray();
        if (data.Length == 0) throw new InvalidOperationException("Stream contains no data.");
        Deserialize(data);
    }

    #region Soft Tree Mode for JIT Compilation

    /// <summary>
    /// Gets or sets whether to use soft (differentiable) tree mode for JIT compilation support.
    /// </summary>
    /// <value><c>true</c> to enable soft tree mode; <c>false</c> (default) for traditional hard decision trees.</value>
    /// <remarks>
    /// <para>
    /// When enabled, the decision tree uses sigmoid-based soft gating instead of hard if-then splits.
    /// This makes the tree differentiable and enables JIT compilation support.
    /// </para>
    /// <para>
    /// Formula at each split: output = σ((threshold - x[feature]) / temperature) * left + (1 - σ) * right
    /// where σ is the sigmoid function.
    /// </para>
    /// <para><b>For Beginners:</b> Soft tree mode allows the decision tree to be JIT compiled for faster inference.
    ///
    /// Traditional decision trees make hard yes/no decisions:
    /// - "If feature &gt; 5, go LEFT, otherwise go RIGHT"
    ///
    /// Soft trees use smooth transitions instead:
    /// - Near the boundary, the output blends both left and right paths
    /// - This creates a smooth, differentiable function that can be JIT compiled
    /// </para>
    /// </remarks>
    public bool UseSoftTree
    {
        get => SoftOptions.Enabled;
        set
        {
            ThrowIfSoftTreeUnsupported(value);
            ChangeSoftOptions(SoftOptions.With(enabled: value));
        }
    }

    /// <summary>
    /// The soft-prediction options with the column spreads of the last fit. A model whose options do not derive from
    /// <see cref="DecisionTreeOptions"/> reads and writes its own.
    /// </summary>
    private protected virtual SoftTreeSettings SoftOptions
    {
        get => new(Options.UseSoftTree, Options.SoftTreeTemperature, Options.ScaleSoftTreeTemperature,
            Options.SoftTreeSpread, TrainedSpreads);
        set
        {
            Options.UseSoftTree = value.Enabled;
            Options.SoftTreeTemperature = value.Temperature;
            Options.ScaleSoftTreeTemperature = value.Scaled;
            Options.SoftTreeSpread = value.Spread;
        }
    }

    /// <summary>The spread of every training column; null before training.</summary>
    private protected ColumnSpreads? TrainedSpreads => _trainedSpreads;

    private ColumnSpreads? _trainedSpreads;

    /// <summary>Records the training columns' spreads and hands them to the member trees. Called at the end of a fit.</summary>
    private protected void RecordColumnSpreads(double[][] columns)
    {
        _trainedSpreads = ColumnSpreads.Measure(columns);
        CopySoftOptionsToMemberTrees();
    }

    private void ChangeSoftOptions(SoftTreeSettings settings)
    {
        SoftOptions = settings;
        CopySoftOptionsToMemberTrees();
    }

    // The members predict with their own copy.
    private void CopySoftOptionsToMemberTrees()
    {
        SoftTreeSettings settings = SoftOptions;
        foreach (var tree in FittedMemberTrees)
        {
            tree.SetSoftPrediction(settings);
        }
    }

    /// <summary>
    /// The fitted member trees, which predict from their own copies of <see cref="UseSoftTree"/> and
    /// <see cref="SoftTreeTemperature"/>; changing either here passes it on to them. Empty for a model without member
    /// trees.
    /// </summary>
    private protected virtual IEnumerable<DecisionTreeRegression<T>> FittedMemberTrees => Array.Empty<DecisionTreeRegression<T>>();

    /// <summary>
    /// Whether this model predicts with soft trees when <see cref="UseSoftTree"/> is set. A model without splits to
    /// soften returns false and refuses the option.
    /// </summary>
    private protected virtual bool SupportsSoftTree => false;

    private protected void ThrowIfSoftTreeUnsupported(bool useSoftTree)
    {
        if (useSoftTree && !SupportsSoftTree)
        {
            throw new NotSupportedException(
                $"{GetType().Name} does not support UseSoftTree: its predictions do not come from trees whose leaves can be "
                + "blended by sigmoid gates. Leave UseSoftTree false.");
        }
    }

    /// <summary>
    /// Gets or sets the temperature parameter for soft decision tree mode.
    /// </summary>
    /// <value>
    /// The temperature for sigmoid gating. Lower values produce sharper decisions.
    /// Default is 1.0.
    /// </value>
    /// <remarks>
    /// <para>
    /// Only used when <see cref="UseSoftTree"/> is enabled. Controls the smoothness of
    /// the soft split operations:
    /// </para>
    /// <list type="bullet">
    /// <item><description>Lower temperature (e.g., 0.1) = sharper, more discrete decisions</description></item>
    /// <item><description>Higher temperature (e.g., 10.0) = softer, more blended decisions</description></item>
    /// </list>
    /// </remarks>
    public T SoftTreeTemperature
    {
        get => NumOps.FromDouble(SoftOptions.Temperature);
        set => ChangeSoftOptions(SoftOptions.With(temperature: Convert.ToDouble(value)));
    }

    /// <summary>
    /// Gets or sets whether <see cref="SoftTreeTemperature"/> is relative to the spread of each column.
    /// </summary>
    /// <value>Default is false: the temperature is in the units of the column a split tests.</value>
    /// <remarks>
    /// <para>
    /// When true, the temperature at a split is <see cref="SoftTreeTemperature"/> times the spread of that split's column
    /// in the training data (see <see cref="SoftTreeSpread"/>), so one value suits columns on very different scales. The
    /// spreads are saved with the model, and the setting can be changed after training.
    /// </para>
    /// <para><b>For Beginners:</b> Turn this on when some columns hold large numbers (such as income) and others small
    /// ones (such as age), and you want the same amount of smoothing for all of them.</para>
    /// </remarks>
    public bool ScaleSoftTreeTemperature
    {
        get => SoftOptions.Scaled;
        set => ChangeSoftOptions(SoftOptions.With(scaled: value));
    }

    /// <summary>
    /// Gets or sets how the spread of a column is measured for <see cref="ScaleSoftTreeTemperature"/>.
    /// </summary>
    /// <value>Default is the standard deviation. It has no effect while the temperature is not relative.</value>
    /// <remarks>
    /// Missing and infinite values do not count. A column with extreme outliers has a large standard deviation, and so
    /// very soft splits; the interquartile range avoids that.
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">The value is not defined.</exception>
    public SoftTreeSpread SoftTreeSpread
    {
        get => SoftOptions.Spread;
        set => ChangeSoftOptions(SoftOptions.With(spread: value));
    }

    #endregion

    // --- IDisposable (issue #1136 plan part 3) ---

    private bool _disposed;

    /// <inheritdoc/>
    public void Dispose()
    {
        Dispose(disposing: true);
        System.GC.SuppressFinalize(this);
    }

    /// <summary>Releases resources held by this async decision-tree regressor. Override + call base for layer/tensor cleanup.</summary>
    protected virtual void Dispose(bool disposing)
    {
        if (_disposed) return;
        _disposed = true;
    }

}
