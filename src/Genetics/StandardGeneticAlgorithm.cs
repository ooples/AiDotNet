using AiDotNet.Helpers;
using AiDotNet.Extensions;
using AiDotNet.Validation;

namespace AiDotNet.Genetics;

public partial class StandardGeneticAlgorithm<T, TInput, TOutput> :
    GeneticBase<T, TInput, TOutput>
{
    private readonly Func<IFullModel<T, TInput, TOutput>> _modelFactory;

    public StandardGeneticAlgorithm(
        Func<IFullModel<T, TInput, TOutput>> modelFactory,
        IFitnessCalculator<T, TInput, TOutput> fitnessCalculator)
        : base(fitnessCalculator)
    {
        Guard.NotNull(modelFactory);
        _modelFactory = modelFactory;
    }

    /// <inheritdoc />
    protected override ModelParameterGene<T> MutateGene(ModelParameterGene<T> gene)
    {
        double perturbation = (Random.NextDouble() * 2 - 1) * 0.1; // Small random change

        var clone = new ModelParameterGene<T>(
            gene.Index,
            NumOps.Add(gene.Value, NumOps.FromDouble(perturbation))
        );

        return clone;
    }

    /// <inheritdoc />
    protected override ModelParameterGene<T> MutateGeneGaussian(ModelParameterGene<T> gene)
    {
        double stdDev = 0.1;
        double perturbation = Random.NextGaussian() * stdDev;

        var clone = new ModelParameterGene<T>(
            gene.Index,
            NumOps.Add(gene.Value, NumOps.FromDouble(perturbation))
        );

        return clone;
    }

    /// <inheritdoc />
    public override ICollection<ModelIndividual<T, TInput, TOutput, ModelParameterGene<T>>> InitializePopulation(
        int populationSize,
        InitializationMethod initializationMethod)
    {
        var population = new List<ModelIndividual<T, TInput, TOutput, ModelParameterGene<T>>>();

        for (int i = 0; i < populationSize; i++)
        {
            var model = _modelFactory();

            // Get model parameters - if insufficient (untrained model), determine correct dimensions
            var parameters = InterfaceGuard.Parameterizable(model).GetParameters();

            bool hasOwnParameters = parameters.Length > 0;

            // Check if model is untrained by comparing parameter count to input dimensions
            // Different model types have different parameter requirements:
            // - VectorModel: parameters = features only (no intercept)
            // - RegressionBase with UseIntercept=true: parameters = features + 1 (intercept)
            // - RegressionBase with UseIntercept=false: parameters = features only
            //
            // Heuristic: if parameters.Length < inputDimensions, model is untrained and needs resizing
            // For untrained models, GetParameters().Length indicates baseline params:
            //   0 = no intercept, 1 = has intercept
            if (TrainingInputForInitialization is not null)
            {
                int inputDimensions = InputHelper<T, TInput>.GetInputSize(TrainingInputForInitialization);

                // Model is considered untrained if it has fewer parameters than input dimensions
                // (properly initialized models have at least inputDimensions parameters)
                if (parameters.Length < inputDimensions)
                {
                    // For untrained models, parameters.Length tells us the intercept/bias term count
                    // (0 for VectorModel/no intercept, 1 for RegressionBase with intercept)
                    int interceptCount = parameters.Length;
                    int expectedParameterCount = inputDimensions + interceptCount;
                    parameters = new Vector<T>((int)(expectedParameterCount));
                    hasOwnParameters = false;
                }
            }
            else if (parameters.Length == 0)
            {
                // Fallback: no training input available and parameters are empty
                // This shouldn't happen in normal flow but prevents crashes
                parameters = new Vector<T>(1);
            }

            // The first individual keeps the parameters of a model that has them, so the search starts no worse than the
            // model it was given. The others are initialized based on the initialization method.
            if (i > 0 || !hasOwnParameters)
            {
                InitializeParameters(parameters, model, initializationMethod);
            }

            model = InterfaceGuard.Parameterizable(model).WithParameters(parameters);

            // Convert model to a ModelIndividual
            var genes = CreateGenesFromParameters(parameters);
            var individual = new ModelIndividual<T, TInput, TOutput, ModelParameterGene<T>>(
                genes,
                g => IndividualGenesConvertToModel(g)
            );

            population.Add(individual);
        }

        return population;
    }

    private ICollection<ModelParameterGene<T>> CreateGenesFromParameters(Vector<T> parameters)
    {
        var genes = new List<ModelParameterGene<T>>(parameters.Length);
        var values = parameters.AsSpan();
        for (int i = 0; i < values.Length; i++)
        {
            genes.Add(new ModelParameterGene<T>(i, values[i]));
        }
        return genes;
    }

    private IFullModel<T, TInput, TOutput> IndividualGenesConvertToModel(ICollection<ModelParameterGene<T>> genes)
    {
        var model = _modelFactory();

        // Create a parameters vector from the genes
        var genesList = genes.OrderBy(g => g.Index).ToList();
        var parameters = new Vector<T>(genesList.Select(g => g.Value).ToArray());

        return InterfaceGuard.Parameterizable(model).WithParameters(parameters);
    }

    private void InitializeParameters(Vector<T> parameters, IFullModel<T, TInput, TOutput> model,
    InitializationMethod method)
    {
        // Every case draws in the same order as before into double buffers; values become T in one pass, and
        // offsets (the case-based perturbation and the grid noise) are then added in T by one engine add.
        var values = new double[parameters.Length];
        double[]? offsets = null;
        bool[]? fromCase = null;
        Vector<T>? caseBase = null;

        switch (method)
        {
            case InitializationMethod.Random:
                // Simple random initialization between -1 and 1
                for (int i = 0; i < parameters.Length; i++)
                {
                    values[i] = Random.NextDouble() * 2 - 1;
                }
                break;

            case InitializationMethod.CaseBased:
                offsets = new double[parameters.Length];
                fromCase = new bool[parameters.Length];
                // Initialize based on known good solutions from a case library
                var caseLibrary = GetCaseLibrary();
                if (caseLibrary.Count > 0)
                {
                    // Select a random case from the library
                    var selectedCase = caseLibrary[Random.Next(caseLibrary.Count)];
                    var caseValues = ConversionsHelper.ToDoubles<T>(selectedCase.AsSpan());
                    caseBase = selectedCase;

                    // Copy its parameters with slight variations
                    for (int i = 0; i < parameters.Length; i++)
                    {
                        if (i < selectedCase.Length)
                        {
                            // Add small perturbation to the case parameters
                            double perturbation = (Random.NextDouble() * 0.2 - 0.1); // ±10% variation
                            offsets[i] = perturbation * caseValues[i];
                            fromCase[i] = true;
                        }
                        else
                        {
                            // Fill remaining parameters randomly
                            values[i] = Random.NextDouble() * 2 - 1;
                        }
                    }
                }
                else
                {
                    // Fall back to random if no cases available
                    for (int i = 0; i < parameters.Length; i++)
                    {
                        values[i] = Random.NextDouble() * 2 - 1;
                    }
                }
                break;

            case InitializationMethod.Heuristic:
                // Initialize using problem-specific heuristics
                if (model is IFeatureAware featureAware)
                {
                    // Get active features
                    var activeFeatures = featureAware.GetActiveFeatureIndices().ToList();
                    int activeFeatureCount = activeFeatures.Count;

                    // Basic heuristic: smaller weights for more inputs
                    double scale = activeFeatureCount > 0 ? 1.0 / Math.Sqrt(activeFeatureCount) : 0.5;

                    for (int i = 0; i < parameters.Length; i++)
                    {
                        // Give non-zero weights to active features, smaller weights to others
                        bool isActiveParameter = i < activeFeatures.Count;
                        double paramScale = isActiveParameter ? scale : scale * 0.5;
                        values[i] = (Random.NextDouble() * 2 - 1) * paramScale;
                    }
                }
                else
                {
                    // Fall back to random if no feature information available
                    for (int i = 0; i < parameters.Length; i++)
                    {
                        values[i] = Random.NextDouble() * 2 - 1;
                    }
                }
                break;

            case InitializationMethod.Diverse:
                // Create a diverse set of individuals by using different distributions
                int distributionIndex = Random.Next(4);

                switch (distributionIndex)
                {
                    case 0:
                        // Uniform distribution in [-1, 1]
                        for (int i = 0; i < parameters.Length; i++)
                        {
                            values[i] = Random.NextDouble() * 2 - 1;
                        }
                        break;

                    case 1:
                        // Normal distribution with mean 0, std 0.5
                        for (int i = 0; i < parameters.Length; i++)
                        {
                            values[i] = Random.NextGaussian() * 0.5;
                        }
                        break;

                    case 2:
                        // Small values [-0.1, 0.1]
                        for (int i = 0; i < parameters.Length; i++)
                        {
                            values[i] = (Random.NextDouble() * 0.2) - 0.1;
                        }
                        break;

                    case 3:
                        // Bimodal distribution (values near -0.5 or 0.5)
                        for (int i = 0; i < parameters.Length; i++)
                        {
                            double sign = Random.NextDouble() < 0.5 ? -1.0 : 1.0;
                            double value = 0.5 + (Random.NextDouble() * 0.2 - 0.1); // 0.4 to 0.6
                            values[i] = sign * value;
                        }
                        break;
                }
                break;

            case InitializationMethod.Grid:
                offsets = new double[parameters.Length];
                // Systematically cover the parameter space
                int populationIndex = GetPopulationIndex();
                int totalParameters = parameters.Length;

                // Determine grid dimensions based on population size
                int gridPointsPerDimension = Math.Max(2, (int)Math.Pow(GeneticParams.PopulationSize, 1.0 / totalParameters));

                // Map population index to grid coordinates
                int[] coordinates = new int[totalParameters];
                int remainingIndex = populationIndex;

                for (int dim = 0; dim < totalParameters; dim++)
                {
                    coordinates[dim] = remainingIndex % gridPointsPerDimension;
                    remainingIndex /= gridPointsPerDimension;
                }

                // Set parameters based on grid coordinates
                for (int i = 0; i < totalParameters; i++)
                {
                    double normalizedValue = coordinates[i] / (double)(gridPointsPerDimension - 1); // 0.0 to 1.0
                    double value = normalizedValue * 2.0 - 1.0; // Map to [-1.0, 1.0]
                    values[i] = value;

                    // Add small random noise to prevent exact duplication at grid points
                    double noise = (Random.NextDouble() * 0.02) - 0.01; // ±1% noise
                    offsets[i] = noise;
                }
                break;

            // Add a custom implementation for Xavier initialization
            case InitializationMethod.XavierUniform:
                int inputDimension = EstimateInputDimension(model);
                int outputDimension = EstimateOutputDimension(model);

                double limit = Math.Sqrt(6.0 / (inputDimension + outputDimension));

                for (int i = 0; i < parameters.Length; i++)
                {
                    values[i] = Random.NextDouble() * 2 * limit - limit;
                }
                break;

            default:
                // Default to random initialization
                for (int i = 0; i < parameters.Length; i++)
                {
                    values[i] = Random.NextDouble() * 2 - 1;
                }
                break;
        }

        var converted = ConversionsHelper.FromDoubles<T>(values);
        if (fromCase != null && caseBase != null)
        {
            // Case-based entries start from the selected case's value itself, not its double image.
            var caseSpan = caseBase.AsSpan();
            for (int i = 0; i < converted.Length; i++)
            {
                if (fromCase[i]) converted[i] = caseSpan[i];
            }
        }

        var result = new Vector<T>(converted);
        if (offsets != null && (fromCase == null || caseBase != null))
        {
            result = AiDotNetEngine.Current.Add(result, new Vector<T>(ConversionsHelper.FromDoubles<T>(offsets)));
        }

        result.AsSpan().CopyTo(parameters.AsWritableSpan());
    }

    // Helper methods
    private List<Vector<T>> GetCaseLibrary()
    {
        // This method should return a library of known good parameter sets
        // In a real implementation, these could be loaded from a database or file
        return new List<Vector<T>>();
    }

    private int GetPopulationIndex()
    {
        // This method should return the index of the current individual in the population
        _populationIndex = (_populationIndex + 1) % GeneticParams.PopulationSize;
        return _populationIndex;
    }

    private int EstimateInputDimension(IFullModel<T, TInput, TOutput> model)
    {
        // Try to estimate input dimension from model's metadata or type information
        var metadata = model.GetModelMetadata();
        var parameters = InterfaceGuard.Parameterizable(model).GetParameters();

        if (metadata.AdditionalInfo.TryGetValue("InputFeatures", out object? inputFeaturesObj))
        {
            // Handle object value properly
            if (inputFeaturesObj is int intValue)
            {
                return intValue;
            }
            else if (inputFeaturesObj is string strValue && int.TryParse(strValue, out int parsedValue))
            {
                return parsedValue;
            }
        }

        // If model implements IFeatureAware, count active features
        if (model is IFeatureAware featureAware)
        {
            int activeFeatureCount = featureAware.GetActiveFeatureIndices().Count();
            if (activeFeatureCount > 0)
            {
                return activeFeatureCount;
            }
        }

        // Default estimate based on parameter count
        return Math.Max(1, parameters.Length / 4);
    }

    private int EstimateOutputDimension(IFullModel<T, TInput, TOutput> model)
    {
        // Try to estimate output dimension from model's metadata
        var metadata = model.GetModelMetadata();

        if (metadata.AdditionalInfo.TryGetValue("OutputFeatures", out object? outputFeaturesObj))
        {
            // Handle object value properly
            if (outputFeaturesObj is int intValue)
            {
                return intValue;
            }
            else if (outputFeaturesObj is string strValue && int.TryParse(strValue, out int parsedValue))
            {
                return parsedValue;
            }
        }

        // Default estimate
        return 1;
    }

    // Field to track population index for grid initialization
    private int _populationIndex = -1;

    /// <inheritdoc />
    public override ModelIndividual<T, TInput, TOutput, ModelParameterGene<T>> CreateIndividual(
        ICollection<ModelParameterGene<T>> genes)
    {
        return new ModelIndividual<T, TInput, TOutput, ModelParameterGene<T>>(
            genes,
            g => IndividualGenesConvertToModel(g)
        );
    }

    /// <inheritdoc />
    public override IFullModel<T, TInput, TOutput> IndividualToModel(
        ModelIndividual<T, TInput, TOutput, ModelParameterGene<T>> individual)
    {
        var genes = individual.GetGenes();
        return IndividualGenesConvertToModel(genes);
    }

    /// <inheritdoc />
    public override ModelMetadata<T> GetMetaData()
    {
        return new ModelMetadata<T>
        {
            Description = "Model evolved using a standard genetic algorithm",
            AdditionalInfo = new Dictionary<string, object>
            {
                { "PopulationSize", GeneticParams.PopulationSize },
                { "Generations", CurrentStats?.Generation ?? 0 },
                { "CrossoverRate", GeneticParams.CrossoverRate },
                { "MutationRate", GeneticParams.MutationRate }
            }
        };
    }

    /// <inheritdoc />
    protected override byte[] SerializeIndividual(ModelIndividual<T, TInput, TOutput, ModelParameterGene<T>> individual)
    {
        // Convert individual to model and use its serialization
        var model = IndividualToModel(individual);

        // Also serialize the fitness
        using var ms = new MemoryStream();
        using var writer = new BinaryWriter(ms);

        byte[] modelData = model.Serialize();
        writer.Write(modelData.Length);
        writer.Write(modelData);

        // Write the fitness
        writer.Write(Convert.ToDouble(individual.GetFitness()));

        return ms.ToArray();
    }

    /// <inheritdoc />
    protected override ModelIndividual<T, TInput, TOutput, ModelParameterGene<T>> DeserializeIndividual(byte[] data)
    {
        using var ms = new MemoryStream(data);
        using var reader = new BinaryReader(ms);

        int modelDataLength = reader.ReadInt32();
        byte[] modelData = reader.ReadBytes(modelDataLength);

        var model = _modelFactory();
        model.Deserialize(modelData);

        // Get genes from model
        var parameters = InterfaceGuard.Parameterizable(model).GetParameters();
        var genes = CreateGenesFromParameters(parameters);

        var individual = new ModelIndividual<T, TInput, TOutput, ModelParameterGene<T>>(
            genes,
            g => IndividualGenesConvertToModel(g)
        );

        // Read fitness if available
        if (reader.BaseStream.Position < reader.BaseStream.Length)
        {
            double fitness = reader.ReadDouble();
            individual.SetFitness(MathHelper.GetNumericOperations<T>().FromDouble(fitness));
        }

        return individual;
    }

    /// <inheritdoc />
    protected override byte[] SerializeModelData()
    {
        // No additional data to serialize
        return Array.Empty<byte>();
    }

    /// <inheritdoc />
    protected override void DeserializeModelData(byte[] data)
    {
        // Nothing to deserialize
    }

    /// <inheritdoc />
    protected override byte[] SerializePopulation()
    {
        using var ms = new MemoryStream();
        using var writer = new BinaryWriter(ms);

        writer.Write(Population.Count);

        foreach (var individual in Population)
        {
            var individualData = SerializeIndividual(individual);
            writer.Write(individualData.Length);
            writer.Write(individualData);
        }

        return ms.ToArray();
    }

    /// <inheritdoc />
    protected override ICollection<ModelIndividual<T, TInput, TOutput, ModelParameterGene<T>>> DeserializePopulation(byte[] data)
    {
        var population = new List<ModelIndividual<T, TInput, TOutput, ModelParameterGene<T>>>();

        using var ms = new MemoryStream(data);
        using var reader = new BinaryReader(ms);

        int count = reader.ReadInt32();

        for (int i = 0; i < count; i++)
        {
            int length = reader.ReadInt32();
            byte[] individualData = reader.ReadBytes(length);

            var individual = DeserializeIndividual(individualData);
            population.Add(individual);
        }

        return population;
    }
}
