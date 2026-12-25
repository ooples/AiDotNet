using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.AutoML.Policies;
using AiDotNet.AutoML.Registry;
using AiDotNet.Enums;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNetTests.UnitTests.AutoML
{
    public class AutoMLTabularRegistryCoverageTests
    {
        [Fact(Timeout = 60000)]
        public async Task AutoMLTabularModelFactory_CanCreate_DefaultRegressionCandidates_ForAllBudgets()
        {
            foreach (AutoMLBudgetPreset preset in Enum.GetValues(typeof(AutoMLBudgetPreset)))
            {
                var candidates = AutoMLDefaultCandidateModelsPolicy.GetDefaultCandidates(
                    AutoMLTaskFamily.Regression,
                    featureCount: 8,
                    preset);

                Assert.NotEmpty(candidates);

                foreach (var modelType in candidates)
                {
                    var model = AutoMLTabularModelFactory<double>.Create(modelType, new Dictionary<string, object>());
                    Assert.NotNull(model);
                }
            }
        }

        [Theory]
        [InlineData(5000, true)]
        [InlineData(5001, false)]
        public void ModelsThatSolveAMatrixOfAllRows_AreDefaultsOnlyUpToTheDocumentedRows(int rows, bool tried)
        {
            var candidates = AutoMLDefaultCandidateModelsPolicy.GetDefaultCandidates(
                AutoMLTaskFamily.Regression, featureCount: 8, AutoMLBudgetPreset.Thorough, rows);

            Assert.Equal(tried, candidates.Contains(typeof(AiDotNet.Regression.KernelRidgeRegression<>)));
            Assert.Equal(tried, candidates.Contains(typeof(AiDotNet.Regression.GaussianProcessRegression<>)));
            Assert.Contains(typeof(AiDotNet.Regression.SupportVectorRegression<>), candidates);

            // A list of one's own is never shortened.
            var named = new List<Type> { typeof(AiDotNet.Regression.KernelRidgeRegression<>) };
            Assert.Equal(named, new AiDotNet.Configuration.AutoMLSearchSpace { CandidateModels = named }.ResolveCandidates(candidates));
        }

        [Fact(Timeout = 60000)]
        public async Task AutoMLTabularModelFactory_CanCreate_DefaultBinaryCandidates_ForAllBudgets()
        {
            foreach (AutoMLBudgetPreset preset in Enum.GetValues(typeof(AutoMLBudgetPreset)))
            {
                var candidates = AutoMLDefaultCandidateModelsPolicy.GetDefaultCandidates(
                    AutoMLTaskFamily.BinaryClassification,
                    featureCount: 8,
                    preset);

                Assert.NotEmpty(candidates);

                foreach (var modelType in candidates)
                {
                    var model = AutoMLTabularModelFactory<double>.Create(modelType, new Dictionary<string, object>());
                    Assert.NotNull(model);
                }
            }
        }

        [Fact(Timeout = 60000)]
        public async Task AutoMLTabularModelFactory_CanCreate_DefaultMultiClassCandidates_ForAllBudgets()
        {
            foreach (AutoMLBudgetPreset preset in Enum.GetValues(typeof(AutoMLBudgetPreset)))
            {
                var candidates = AutoMLDefaultCandidateModelsPolicy.GetDefaultCandidates(
                    AutoMLTaskFamily.MultiClassClassification,
                    featureCount: 8,
                    preset);

                Assert.NotEmpty(candidates);

                foreach (var modelType in candidates)
                {
                    var model = AutoMLTabularModelFactory<double>.Create(modelType, new Dictionary<string, object>());
                    Assert.NotNull(model);
                }
            }
        }

        [Fact(Timeout = 60000)]
        public async Task AutoMLTabularSearchSpaceRegistry_ReturnsSpaces_ForDefaultCandidates()
        {
            foreach (AutoMLBudgetPreset preset in Enum.GetValues(typeof(AutoMLBudgetPreset)))
            {
                foreach (var taskFamily in new[]
                {
                    AutoMLTaskFamily.Regression,
                    AutoMLTaskFamily.BinaryClassification,
                    AutoMLTaskFamily.MultiClassClassification,
                    AutoMLTaskFamily.TimeSeriesForecasting
                })
                {
                    var candidates = AutoMLDefaultCandidateModelsPolicy.GetDefaultCandidates(taskFamily, featureCount: 8, preset);
                    foreach (var modelType in candidates)
                    {
                        var space = AutoMLTabularSearchSpaceRegistry.GetDefaultSearchSpace(modelType);
                        Assert.NotNull(space);
                    }
                }
            }
        }
    }
}

