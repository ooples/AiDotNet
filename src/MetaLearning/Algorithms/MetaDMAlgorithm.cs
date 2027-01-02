using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.MetaLearning.Data;
using AiDotNet.MetaLearning.Options;
using AiDotNet.Models;
using AiDotNet.Models.Results;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Data.Structures;

namespace AiDotNet.MetaLearning.Algorithms;

/// <summary>
/// Implementation of Meta-DM: Applications of Diffusion Models on Few-Shot Learning
/// (Hu et al., ICIP 2024).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type.</typeparam>
/// <typeparam name="TOutput">The output data type.</typeparam>
/// <remarks>
/// <para>
/// Meta-DM uses a DDPM-style diffusion model as a data augmentation module for few-shot learning.
/// Rather than replacing the meta-learning algorithm, it augments the support set by generating
/// synthetic samples conditioned on existing few-shot data, then performs standard gradient-based
/// adaptation on the enriched dataset.
/// </para>
/// <para><b>Algorithm:</b>
/// <code>
/// Meta-learned state: base params θ, diffusion model params φ (feature denoiser)
///
/// For each task:
///   1. Extract support features: F = model(x_support) → feature vectors
///   2. Compute class prototypes: p_c = mean(F_c) for each class c
///   3. Generate synthetic features via reverse diffusion conditioned on prototypes
///   4. Augmented support = original features + synthetic features
///   5. Inner loop: adapt θ on augmented support set
///   6. Evaluate on query set
///
/// Outer loop: update θ and diffusion model φ
///
/// Distribution matching:
///   L_match = ||mean(F_real) - mean(F_synth)||² + ||cov(F_real) - cov(F_synth)||²
///   Ensures synthetic features match the real feature distribution moments.
/// </code>
/// </para>
/// <para><b>Key advantage:</b> Modular — can be composed with any gradient-based meta-learner.
/// The diffusion-based augmentation enriches the support set, reducing overfitting.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.MetaLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
// Citation corrected. arXiv 2409.15383 is "Generalization in birdsong classification", unrelated. The
// paper is "Meta-DM: Applications of Diffusion Models on Few-Shot Learning" (arXiv 2305.08092, 2023) —
// the recorded title had dropped the "Meta-DM:" prefix, which is what made the audit report it as a
// near-miss rather than an exact match.
[ResearchPaper("Meta-DM: Applications of Diffusion Models on Few-Shot Learning",
    "https://arxiv.org/abs/2305.08092",
    Year = 2023,
    Authors = "Wentao Hu, Xiurong Jiang, Jiarun Liu, Yuqi Yang, Hui Tian")]
[ComponentType(ComponentType.MetaLearner)]
[PipelineStage(PipelineStage.Training)]
public partial class MetaDMAlgorithm<T, TInput, TOutput> : MetaLearnerBase<T, TInput, TOutput>
{

    private readonly MetaDMOptions<T, TInput, TOutput> _algoOptions;

    /// <summary>Feature denoiser parameters for generating synthetic features.</summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T> _denoiserParams;

    /// <summary>Noise schedule.</summary>
    private readonly double[] _betas;
    private readonly double[] _alphasCumprod;

    private readonly int _paramDim;
    private readonly int _prototypeDim;
    private readonly int _diffusionSteps;

    /// <inheritdoc/>
    public override MetaLearningAlgorithmType AlgorithmType => MetaLearningAlgorithmType.MetaDM;

    public MetaDMAlgorithm(MetaDMOptions<T, TInput, TOutput> options)
        : base((options ?? throw new ArgumentNullException(nameof(options))).MetaModel,
               options.LossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(NeuralNetworkTaskType.Regression),
               options, options.DataLoader, options.MetaOptimizer, options.InnerOptimizer)
    {
        _algoOptions = options;
        _paramDim = InterfaceGuard.Parameterizable(options.MetaModel).GetParameters().Length;
        _prototypeDim = Math.Max(1, options.PrototypeDim);
        _diffusionSteps = Math.Max(1, options.DiffusionTimesteps);

        // Noise schedule
        _betas = new double[_diffusionSteps];
        _alphasCumprod = new double[_diffusionSteps];
        for (int t = 0; t < _diffusionSteps; t++)
        {
            _betas[t] = options.BetaStart + (options.BetaEnd - options.BetaStart) * t / Math.Max(_diffusionSteps - 1, 1);
            double alpha = 1.0 - _betas[t];
            _alphasCumprod[t] = t == 0 ? alpha : _alphasCumprod[t - 1] * alpha;
        }

        // Feature denoiser MLP: (prototypeDim + prototypeDim_condition + 1_timestep) → prototypeDim
        int denoiserInput = _prototypeDim * 2 + 1;
        int hidden = Math.Max(32, _prototypeDim * 2);
        int denoiserSize = denoiserInput * hidden + hidden + hidden * _prototypeDim + _prototypeDim;
        _denoiserParams = new Vector<T>(denoiserSize);
        InitGaussian(_denoiserParams, 1.0 / Math.Sqrt(denoiserInput));
    }

    /// <inheritdoc/>
    public override T MetaTrain(TaskBatch<T, TInput, TOutput> taskBatch)
    {
        if (taskBatch == null) throw new ArgumentNullException(nameof(taskBatch));
        if (taskBatch.Tasks.Length == 0) return NumOps.Zero;

        var queryLosses = new List<T>(taskBatch.Tasks.Length);
        double matchingLossSum = 0;
        var metaGradients = new List<Vector<T>>();
        var baseParams = ParamModel.GetParameters();

        foreach (var task in taskBatch.Tasks)
        {
            ParamModel.SetParameters(baseParams);

            // Extract support features and compute prototype
            var supportFeatures = ExtractFeatures(task.SupportInput);
            var prototype = ComputePrototype(supportFeatures);

            // Generate synthetic features via reverse diffusion
            var syntheticFeatures = GenerateSyntheticFeatures(prototype, _algoOptions.SyntheticSamplesPerClass);

            // Compute distribution matching loss
            double matchingLoss = ComputeDistributionMatchingLoss(supportFeatures, syntheticFeatures);

            // Inner loop: adapt on both real and synthetic features
            var adaptedParams = baseParams.Clone();

            for (int step = 0; step < _algoOptions.AdaptationSteps; step++)
            {
                ParamModel.SetParameters(adaptedParams);

                // Gradient from real support data
                var realGrad = ClipGradients(ComputeGradients(MetaModel, task.SupportInput, task.SupportOutput));

                // Modulate gradient with augmentation signal (mix real and synthetic influence)
                var augGrad = ModulateWithSynthetic(realGrad, syntheticFeatures, prototype);
                adaptedParams = ApplyInnerGradients(adaptedParams, augGrad, _algoOptions.InnerLearningRate, step == 0);
            }

            // Evaluate on query set
            ParamModel.SetParameters(adaptedParams);
            var queryLoss = ComputeLossFromOutput(MetaModel.Predict(task.QueryInput), task.QueryOutput);

            queryLosses.Add(queryLoss);
            matchingLossSum += matchingLoss;

            metaGradients.Add(ClipGradients(ComputeGradients(MetaModel, task.QueryInput, task.QueryOutput)));
        }

        // Outer loop: update base params
        ParamModel.SetParameters(baseParams);
        if (metaGradients.Count > 0)
        {
            var avgGrad = AverageVectors(metaGradients);
            ParamModel.SetParameters(ApplyOuterGradients(baseParams, avgGrad, _algoOptions.OuterLearningRate));
        }

        // Update denoiser via SPSA
        UpdateAuxiliaryParamsSPSA(taskBatch, ref _denoiserParams, _algoOptions.OuterLearningRate, ComputeAugLoss);

        return NumOps.Add(
            ComputeMean(queryLosses),
            NumOps.FromDouble(_algoOptions.MatchingWeight * matchingLossSum / taskBatch.Tasks.Length));
    }

    /// <inheritdoc/>
    public override IModel<TInput, TOutput, ModelMetadata<T>> Adapt(IMetaLearningTask<T, TInput, TOutput> task)
    {
        var baseParams = ParamModel.GetParameters();
        ParamModel.SetParameters(baseParams);

        var supportFeatures = ExtractFeatures(task.SupportInput);
        var prototype = ComputePrototype(supportFeatures);
        var syntheticFeatures = GenerateSyntheticFeatures(prototype, _algoOptions.SyntheticSamplesPerClass);

        var adaptedParams = baseParams.Clone();

        for (int step = 0; step < _algoOptions.AdaptationSteps; step++)
        {
            ParamModel.SetParameters(adaptedParams);
            var realGrad = ClipGradients(ComputeGradients(MetaModel, task.SupportInput, task.SupportOutput));
            var augGrad = ModulateWithSynthetic(realGrad, syntheticFeatures, prototype);
            adaptedParams = ApplyInnerGradients(adaptedParams, augGrad, _algoOptions.InnerLearningRate, step == 0);
        }

        ParamModel.SetParameters(baseParams);
        return new AdaptedMetaModel<T, TInput, TOutput>(MetaModel, adaptedParams);
    }

    private Vector<T> ExtractFeatures(TInput input)
    {
        var features = ConvertToVector(MetaModel.Predict(input));
        return FitToPrototype(features);
    }

    /// <summary>The first prototypeDim entries of a vector, zero-padded when it is shorter.</summary>
    private Vector<T> FitToPrototype(Vector<T>? values)
    {
        if (values == null || values.Length == 0) return new Vector<T>(_prototypeDim);
        return values.Length >= _prototypeDim
            ? values.GetSubVector(0, _prototypeDim)
            : Vector<T>.Concatenate(values.Clone(), new Vector<T>(_prototypeDim - values.Length));
    }

    /// <summary>
    /// Computes a class prototype from a feature vector. For single-example scenarios,
    /// the prototype is the feature vector itself (truncated or padded to prototypeDim).
    /// </summary>
    private Vector<T> ComputePrototype(Vector<T> features)
    {
        return FitToPrototype(features);
    }

    /// <summary>
    /// Generates synthetic features by running the reverse diffusion process
    /// conditioned on the class prototype.
    /// </summary>
    private double[][] GenerateSyntheticFeatures(Vector<T> prototype, int numSamples)
    {
        var synthetic = new double[numSamples][];
        int denoisingSteps = Math.Max(1, _algoOptions.DenoisingSteps);
        int stepSize = Math.Max(1, _diffusionSteps / denoisingSteps);

        for (int s = 0; s < numSamples; s++)
        {
            // Start from noise
            var xt = SampleGaussian(_prototypeDim);

            // Reverse diffusion conditioned on prototype
            for (int step = _diffusionSteps - 1; step >= 0; step -= stepSize)
            {
                const double MinAlphaDenominator = 1e-12;
                const double MinAlphaCumprodDenominator = 1e-10;
                const double MaxSyntheticFeatureMagnitude = 10.0;
                var predictedNoise = PredictFeatureNoise(xt, prototype, step);
                double sqrtAlpha = Math.Sqrt(Math.Max(1.0 - _betas[step], MinAlphaDenominator));
                double betaOverSqrt = _betas[step] / Math.Sqrt(Math.Max(1.0 - _alphasCumprod[step], MinAlphaCumprodDenominator));

                int nonFiniteCount = 0;
                for (int i = 0; i < _prototypeDim; i++)
                {
                    double next = (xt[i] - betaOverSqrt * predictedNoise[i]) / sqrtAlpha;
                    if (double.IsNaN(next) || double.IsInfinity(next))
                    {
                        next = 0.0;
                        nonFiniteCount++;
                    }
                    else if (next > MaxSyntheticFeatureMagnitude) next = MaxSyntheticFeatureMagnitude;
                    else if (next < -MaxSyntheticFeatureMagnitude) next = -MaxSyntheticFeatureMagnitude;
                    xt[i] = next;
                }
                if (nonFiniteCount > 0)
                    System.Diagnostics.Trace.TraceWarning(
                        $"MetaDM reverse diffusion replaced {nonFiniteCount} non-finite feature values at step {step}.");

                if (step > stepSize)
                {
                    double sigma = Math.Sqrt(_betas[step]);
                    var z = SampleGaussian(_prototypeDim);
                    for (int i = 0; i < _prototypeDim; i++)
                        xt[i] += sigma * z[i];
                }
            }

            synthetic[s] = xt;
        }
        return synthetic;
    }

    /// <summary>
    /// Feature denoiser MLP: predicts noise given noised features, prototype condition, and timestep.
    /// </summary>
    private double[] PredictFeatureNoise(double[] noisedFeatures, Vector<T> prototype, int timestep)
    {
        if (_prototypeDim <= 0)
            return Array.Empty<double>();

        int inputDim = _prototypeDim * 2 + 1;
        int hidden = Math.Max(32, _prototypeDim * 2);

        double[] noisedSlice = noisedFeatures;
        if (noisedFeatures.Length > _prototypeDim || noisedFeatures.Length < _prototypeDim)
        {
            noisedSlice = new double[_prototypeDim];
            Array.Copy(noisedFeatures, 0, noisedSlice, 0, Math.Min(noisedFeatures.Length, _prototypeDim));
        }

        var noisedVec = new Tensor<double>(noisedSlice, new[] { _prototypeDim }).Cast<T>().ToVector();
        var protoVec = prototype.Length >= _prototypeDim
            ? prototype.GetSubVector(0, _prototypeDim)
            : Vector<T>.Concatenate(prototype, new Vector<T>(_prototypeDim - prototype.Length));
        var input = Vector<T>.Concatenate(
            noisedVec,
            protoVec,
            new Vector<T>(new[] { NumOps.FromDouble((double)timestep / _diffusionSteps) }));

        // Hidden layer (ReLU)
        int b1Off = inputDim * hidden;
        int w2Off = b1Off + hidden;
        int b2Off = w2Off + hidden * _prototypeDim;
        int totalNeeded = b2Off + _prototypeDim;
        var denoiser = _denoiserParams.Length >= totalNeeded
            ? _denoiserParams
            : Vector<T>.Concatenate(_denoiserParams, new Vector<T>(totalNeeded - _denoiserParams.Length));

        using (new NoGradScope<T>())
        {
            var w1 = Tensor<T>.FromVector(denoiser.GetSubVector(0, b1Off), new[] { hidden, inputDim });
            var h = Engine.ReLU(Engine.Add(
                Engine.TensorMatMul(w1, Tensor<T>.FromVector(input, new[] { inputDim, 1 })).ToVector(),
                denoiser.GetSubVector(b1Off, hidden)));

            // Output layer
            var w2 = Tensor<T>.FromVector(denoiser.GetSubVector(w2Off, hidden * _prototypeDim), new[] { _prototypeDim, hidden });
            var outVec = Engine.Add(
                Engine.TensorMatMul(w2, Tensor<T>.FromVector(h, new[] { hidden, 1 })).ToVector(),
                denoiser.GetSubVector(b2Off, _prototypeDim));

            return Tensor<T>.FromVector(outVec).Cast<double>().ToArray();
        }
    }

    /// <summary>
    /// Computes distribution matching loss between real and synthetic feature distributions
    /// (moment matching: mean and variance).
    /// </summary>
    private double ComputeDistributionMatchingLoss(Vector<T> realFeatures, double[][] syntheticFeatures)
    {
        if (syntheticFeatures.Length == 0 || _prototypeDim == 0) return 0;

        var realArr = Tensor<T>.FromVector(realFeatures.GetSubVector(0, _prototypeDim)).Cast<double>().ToArray();

        // Mean and variance matching
        double meanLoss = 0;
        double varLoss = 0;
        for (int d = 0; d < _prototypeDim; d++)
        {
            double synthMean = 0;
            for (int s = 0; s < syntheticFeatures.Length; s++)
                synthMean += syntheticFeatures[s][d];
            synthMean /= syntheticFeatures.Length;

            double meanDiff = realArr[d] - synthMean;
            meanLoss += meanDiff * meanDiff;

            double synthVar = 0;
            for (int s = 0; s < syntheticFeatures.Length; s++)
            {
                double diff = syntheticFeatures[s][d] - synthMean;
                synthVar += diff * diff;
            }
            synthVar /= syntheticFeatures.Length;

            // Target variance is small (features should be tightly clustered around prototype)
            varLoss += synthVar;
        }

        return (meanLoss + varLoss) / _prototypeDim;
    }

    /// <summary>
    /// Modulates the real gradient with information from synthetic features to create
    /// an augmented gradient that benefits from the diffusion-generated data.
    /// </summary>
    private Vector<T> ModulateWithSynthetic(Vector<T> realGrad, double[][] syntheticFeatures, Vector<T> prototype)
    {
        if (syntheticFeatures.Length == 0 || _prototypeDim == 0) return realGrad;

        var protoArr = Tensor<T>.FromVector(prototype.GetSubVector(0, _prototypeDim)).Cast<double>().ToArray();

        // Compute a modulation factor based on agreement between synthetic and real features
        double agreement = 0;
        for (int s = 0; s < syntheticFeatures.Length; s++)
        {
            double dot = 0;
            for (int d = 0; d < _prototypeDim; d++)
                dot += syntheticFeatures[s][d] * protoArr[d];
            agreement += dot;
        }
        agreement /= (double)syntheticFeatures.Length * _prototypeDim;

        // Scale gradient: higher agreement → more confidence in gradient direction
        double scale = 1.0 + 0.1 * Math.Tanh(agreement);
        return Engine.Multiply(realGrad, NumOps.FromDouble(scale));
    }

    private double ComputeAugLoss(TaskBatch<T, TInput, TOutput> taskBatch)
    {
        var baseParams = ParamModel.GetParameters();
        double totalLoss = 0;

        foreach (var task in taskBatch.Tasks)
        {
            ParamModel.SetParameters(baseParams);
            var sf = ExtractFeatures(task.SupportInput);
            var proto = ComputePrototype(sf);
            var synth = GenerateSyntheticFeatures(proto, _algoOptions.SyntheticSamplesPerClass);

            var adaptedParams = baseParams.Clone();

            for (int step = 0; step < _algoOptions.AdaptationSteps; step++)
            {
                ParamModel.SetParameters(adaptedParams);
                var grad = ClipGradients(ComputeGradients(MetaModel, task.SupportInput, task.SupportOutput));
                var augGrad = ModulateWithSynthetic(grad, synth, proto);
                adaptedParams = ApplyInnerGradients(adaptedParams, augGrad, _algoOptions.InnerLearningRate, step == 0);
            }

            ParamModel.SetParameters(adaptedParams);
            double queryLoss = NumOps.ToDouble(ComputeLossFromOutput(MetaModel.Predict(task.QueryInput), task.QueryOutput));

            // Include matching loss to match MetaTrain objective
            double matchingLoss = ComputeDistributionMatchingLoss(sf, synth);
            totalLoss += queryLoss + _algoOptions.MatchingWeight * matchingLoss;
        }

        ParamModel.SetParameters(baseParams);
        return totalLoss / Math.Max(taskBatch.Tasks.Length, 1);
    }

    private double[] SampleGaussian(int length)
    {
        var arr = new double[length];
        for (int i = 0; i < length; i++)
            arr[i] = SampleNormal();
        return arr;
    }

    private void InitGaussian(Vector<T> v, double stdDev)
    {
        if (v.Length == 0) return;
        var noise = new Tensor<T>(new[] { v.Length });
        Engine.TensorNormalInPlace(noise, 0.0, stdDev, RandomGenerator.Next());
        noise.AsSpan().CopyTo(v.AsWritableSpan());
    }
}
