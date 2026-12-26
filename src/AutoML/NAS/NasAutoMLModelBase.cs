using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.AutoML.SearchSpace;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AutoML.NAS
{
    /// <summary>
    /// Base class for NAS-based AutoML models.
    /// </summary>
    /// <typeparam name="T">The numeric type used for calculations.</typeparam>
    public abstract class NasAutoMLModelBase<T> : AutoMLModelBase<T, Tensor<T>, Tensor<T>>
    {
        /// <summary>
        /// Gets the numeric operations provider for <typeparamref name="T"/>.
        /// </summary>
        protected abstract INumericOperations<T> NumOps { get; }

        /// <summary>
        /// Gets the NAS search space.
        /// </summary>
        protected abstract SearchSpaceBase<T> NasSearchSpace { get; }

        /// <summary>
        /// Gets the number of nodes to search over.
        /// </summary>
        protected abstract int NasNumNodes { get; }

        /// <summary>
        /// Gets the best architecture found by the NAS search.
        /// </summary>
        public Architecture<T>? BestArchitecture { get; protected set; }

        /// <summary>
        /// The trained model a search selected, when it has one: an elastic one-shot search sets it to the winning
        /// sub-network with the supernet's weights. Null makes <see cref="SearchAsync"/> materialize the architecture
        /// in a <see cref="SuperNet{T}"/>.
        /// </summary>
        private protected IFullModel<T, Tensor<T>, Tensor<T>>? SearchedModel { get; set; }

        /// <summary>
        /// Runs the NAS search and returns the best model found.
        /// </summary>
        public override async Task<IFullModel<T, Tensor<T>, Tensor<T>>> SearchAsync(
            Tensor<T> inputs,
            Tensor<T> targets,
            Tensor<T> validationInputs,
            Tensor<T> validationTargets,
            TimeSpan timeLimit,
            CancellationToken cancellationToken = default)
        {
            Status = AutoMLStatus.Running;
            ForgetEarlierSearch();
            BestArchitecture = null;

            try
            {
                cancellationToken.ThrowIfCancellationRequested();

                var searchStopwatch = System.Diagnostics.Stopwatch.StartNew();
                SearchedModel = null;
                var architecture = await Task.Run(
                    () => SearchArchitecture(inputs, targets, validationInputs, validationTargets, timeLimit, cancellationToken),
                    cancellationToken).ConfigureAwait(false);
                searchStopwatch.Stop();

                BestArchitecture = architecture;

                // A search that trained the model it selected (the elastic one-shot searches) hands that model over,
                // weights and all; otherwise the architecture is materialized in a supernet cell.
                IFullModel<T, Tensor<T>, Tensor<T>> model;
                if (SearchedModel is { } trained)
                {
                    model = trained;
                }
                else
                {
                    var supernet = new SuperNet<T>(NasSearchSpace, numNodes: NasNumNodes);
                    ApplyArchitectureToModel(supernet, architecture);

                    // Initialize model weights deterministically for downstream training/evaluation.
                    // Slice to a single sample — one forward pass materialises lazy weight
                    // shapes; pushing the full inputs tensor was the NAS sibling of #1296
                    // and OOM-prone for Transformer-class supernet cells.
                    var warmupSample = inputs.Rank >= 1 && inputs.Shape[0] > 1
                        ? inputs.Slice(axis: 0, start: 0, end: 1).Contiguous()
                        : inputs;
                    _ = supernet.Predict(warmupSample);
                    model = supernet;
                }

                BestModel = model;

                var score = await EvaluateModelAsync(model, validationInputs, validationTargets).ConfigureAwait(false);
                await ReportTrialResultAsync(
                    new Dictionary<string, object> { ["Architecture"] = architecture.GetDescription() },
                    score,
                    searchStopwatch.Elapsed).ConfigureAwait(false);

                Status = AutoMLStatus.Completed;
                return model;
            }
            catch (OperationCanceledException)
            {
                Status = AutoMLStatus.Cancelled;
                throw;
            }
            catch (Exception)
            {
                Status = AutoMLStatus.Failed;
                throw;
            }
        }

        /// <inheritdoc />
        /// <remarks>
        /// The searched model is a supernet over this instance's search space, which it has no way to rebuild on its
        /// own: restoring into a freshly constructed NAS model failed for want of a supernet to load into.
        /// </remarks>
        protected override IFullModel<T, Tensor<T>, Tensor<T>>? CreateBestModelForRestore(Type recordedType)
            => recordedType == typeof(SuperNet<T>) ? new SuperNet<T>(NasSearchSpace, numNodes: NasNumNodes)
                : recordedType == typeof(ElasticSubnetModel<T>) ? new ElasticSubnetModel<T>()
                : null;

        /// <summary>
        /// NAS does not use traditional trial suggestion; architecture search is handled by
        /// <see cref="SearchArchitecture"/>. Returns empty parameters.
        /// </summary>
        public override Task<Dictionary<string, object>> SuggestNextTrialAsync()
        {
            throw new NotSupportedException(
                "NAS models use SearchArchitecture() for architecture search, not trial-based suggestion. " +
                "Call SearchAsync() instead of SuggestNextTrialAsync().");
        }

        /// <summary>
        /// NAS creates models via <see cref="SearchArchitecture"/> and <see cref="ApplyArchitectureToModel"/>.
        /// This override constructs a SuperNet from the NAS search space, ignoring
        /// <paramref name="modelType"/> and <paramref name="parameters"/> since architecture
        /// decisions are encoded in the search space, not in traditional hyperparameters.
        /// </summary>
        protected override Task<IFullModel<T, Tensor<T>, Tensor<T>>> CreateModelAsync(Type modelType, Dictionary<string, object> parameters)
        {
            _ = modelType;
            _ = parameters;
            return Task.FromResult((IFullModel<T, Tensor<T>, Tensor<T>>)new SuperNet<T>(NasSearchSpace, numNodes: NasNumNodes));
        }

        /// <summary>
        /// NAS uses an architecture search space (<see cref="NasSearchSpace"/>) instead of
        /// traditional hyperparameter ranges. Returns empty to signal that callers should
        /// use <see cref="SearchAsync"/> rather than parameter-based trial loops.
        /// </summary>
        protected override Dictionary<string, ParameterRange> GetDefaultSearchSpace(Type modelType)
        {
            _ = modelType;
            return new Dictionary<string, ParameterRange>();
        }

        /// <summary>
        /// Performs algorithm-specific architecture search.
        /// </summary>
        protected abstract Architecture<T> SearchArchitecture(
            Tensor<T> inputs,
            Tensor<T> targets,
            Tensor<T> validationInputs,
            Tensor<T> validationTargets,
            TimeSpan timeLimit,
            CancellationToken cancellationToken);

        protected virtual void ApplyArchitectureToModel(SuperNet<T> model, Architecture<T> architecture)
        {
            if (NasSearchSpace.Operations == null || NasSearchSpace.Operations.Count == 0)
            {
                return;
            }

            var opIndex = new Dictionary<string, int>(StringComparer.Ordinal);
            for (int i = 0; i < NasSearchSpace.Operations.Count; i++)
            {
                opIndex[NasSearchSpace.Operations[i]] = i;
            }

            var alphas = model.GetArchitectureParameters();
            T low = NumOps.FromDouble(-10.0);
            T high = NumOps.FromDouble(10.0);
            int defaultOpIdx = opIndex.TryGetValue("identity", out int identityIdx) ? identityIdx : 0;

            for (int nodeIdx = 0; nodeIdx < alphas.Count; nodeIdx++)
            {
                var alpha = alphas[nodeIdx];
                var defaultRow = OneHotLogitRow(alpha.Columns, defaultOpIdx, high, low);
                for (int row = 0; row < alpha.Rows; row++)
                {
                    alpha.SetRow(row, defaultRow);
                }
            }

            foreach (var (toNode, fromNode, operation) in architecture.Operations)
            {
                int nodeIdx = toNode - 1;
                if (nodeIdx < 0 || nodeIdx >= alphas.Count)
                {
                    continue;
                }

                if (!opIndex.TryGetValue(operation, out int opIdx))
                {
                    continue;
                }

                var alpha = alphas[nodeIdx];
                if (fromNode < 0 || fromNode >= alpha.Rows)
                {
                    continue;
                }

                alpha.SetRow(fromNode, OneHotLogitRow(alpha.Columns, opIdx, high, low));
            }

            // The cell keeps only the edges the architecture names (per node it names): an unnamed edge is not
            // part of the searched cell, so it must not run as the default operation.
            model.KeepOnlyEdges(architecture.Operations
                .Where(op => opIndex.ContainsKey(op.Item3))
                .Select(op => (op.Item1 - 1, op.Item2)));
        }

        /// <summary>
        /// A logit row that is <paramref name="high"/> at <paramref name="hotIndex"/> and <paramref name="low"/>
        /// elsewhere (all <paramref name="low"/> when the index is outside the row).
        /// </summary>
        private static Vector<T> OneHotLogitRow(int columns, int hotIndex, T high, T low)
        {
            var lowRow = new Tensor<T>(new[] { columns });
            lowRow.Fill(low);
            if (hotIndex < 0 || hotIndex >= columns)
            {
                return lowRow.ToVector();
            }

            var engine = AiDotNetEngine.Current;
            var highRow = new Tensor<T>(new[] { columns });
            highRow.Fill(high);
            var hot = new Tensor<int>(new[] { 1 });
            hot.Fill(hotIndex);
            var mask = engine.TensorOneHot<T>(hot, columns).Reshape(new[] { columns });
            return engine.TensorWhere(mask, highRow, lowRow).ToVector();
        }
    }
}
