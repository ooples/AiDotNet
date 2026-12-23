using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.SyntheticData;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNetTests.IntegrationTests.SyntheticData;

/// <summary>
/// No generator may state or imply a differential-privacy guarantee it does not have: a model without valid accounting
/// refuses to fit, and a model with a proof refuses to read its column domains from the private data.
/// </summary>
public class GeneratorPrivacyClaimTests
{
    private static NeuralNetworkArchitecture<double> Architecture() =>
        new(InputType.OneDimensional, NeuralNetworkTaskType.Generative, inputSize: 2, outputSize: 2);

    private static Matrix<double> Data()
    {
        var data = new Matrix<double>(24, 2);
        for (int i = 0; i < data.Rows; i++)
        {
            data[i, 0] = i / 24.0;
            data[i, 1] = i % 2;
        }
        return data;
    }

    private static List<ColumnMetadata> Columns(bool declared = true) => new()
    {
        new ColumnMetadata("Value", ColumnDataType.Continuous, columnIndex: 0),
        new ColumnMetadata("Group", ColumnDataType.Categorical, declared ? new[] { "0", "1" } : null, columnIndex: 1),
    };

    private static Vector<double> Lower() => new(new[] { 0.0, 0.0 });

    private static Vector<double> Upper() => new(new[] { 1.0, 0.0 });

    private static DPCTGANOptions<double> DpCtgan(bool allow) => new()
    {
        Seed = 1, EmbeddingDimension = 4, GeneratorDimensions = [8], DiscriminatorDimensions = [8], BatchSize = 8,
        PacSize = 2, VGMModes = 2, AllowNonPrivateTraining = allow,
    };

    private static MedGANOptions<double> MedGan(bool allow) => new()
    {
        Seed = 1, EmbeddingDimension = 8, GeneratorDimensions = [8, 8], DiscriminatorDimensions = [8], BatchSize = 8,
        VGMModes = 2, EnablePrivacy = true, AllowNonPrivateTraining = allow,
    };

    private static PATEGANOptions<double> PateGan() => new()
    {
        Seed = 1, NumTeachers = 3, BatchSize = 4, LaplaceScale = 4.0, Epsilon = 30.0,
    };

    [Fact(Timeout = 120000)]
    public async Task DpCtgan_RefusesToFitAndNeverStatesEpsilon()
    {
        var generator = new DPCTGANGenerator<double>(Architecture(), DpCtgan(allow: false));
        var fit = Assert.Throws<NotSupportedException>(() => generator.Fit(Data(), Columns(), 1));
        Assert.Contains("not differentially private", fit.Message);
        await Assert.ThrowsAsync<NotSupportedException>(() => generator.FitAsync(Data(), Columns(), 1));
        Assert.False(generator.IsFitted);

        var allowed = new DPCTGANGenerator<double>(Architecture(), DpCtgan(allow: true));
        allowed.Fit(Data(), Columns(), 1);
        Assert.Equal(5, allowed.Generate(5).Rows);
        var claim = Assert.Throws<NotSupportedException>(() => allowed.CumulativeEpsilon);
        Assert.Contains("not differentially private", claim.Message);
        AssertNoClaim(allowed.GetModelMetadata().AdditionalInfo);
    }

    [Fact(Timeout = 120000)]
    public async Task MedGan_RefusesToFitWithEnablePrivacy()
    {
        await Task.Yield();
        var generator = new MedGANGenerator<double>(Architecture(), MedGan(allow: false));
        var fit = Assert.Throws<NotSupportedException>(() => generator.Fit(Data(), Columns(), 2));
        Assert.Contains("not differentially private", fit.Message);

        var allowed = new MedGANGenerator<double>(Architecture(), MedGan(allow: true));
        allowed.Fit(Data(), Columns(), 2);
        Assert.Equal(5, allowed.Generate(5).Rows);
        AssertNoClaim(allowed.GetModelMetadata().AdditionalInfo);
    }

    [Theory(Timeout = 120000)]
    [InlineData(true, false, "Value")]
    [InlineData(false, true, "Group")]
    public async Task PrivateGenerators_RefuseADomainReadFromTheData(bool declareCategories, bool declareBounds, string column)
    {
        await Task.Yield();
        var lower = declareBounds ? Lower() : null;
        var upper = declareBounds ? Upper() : null;
        var columns = Columns(declareCategories);
        var pate = PateGan();
        pate.DomainLowerBounds = lower;
        pate.DomainUpperBounds = upper;

        var errors = new[]
        {
            Assert.Throws<InvalidOperationException>(() => new AIMGenerator<double>(
                new AIMOptions<double> { Seed = 1, NumIterations = 2, DomainLowerBounds = lower, DomainUpperBounds = upper })
                .Fit(Data(), columns, 1)),
            Assert.Throws<InvalidOperationException>(() => new BayesianNetworkSynthGenerator<double>(
                new BayesianNetworkSynthOptions<double> { Seed = 1, DomainLowerBounds = lower, DomainUpperBounds = upper })
                .Fit(Data(), columns, 1)),
            Assert.Throws<InvalidOperationException>(() => new PATEGANGenerator<double>(Architecture(), pate)
                .Fit(Data(), columns, 1)),
        };
        Assert.All(errors, e => Assert.Contains($"'{column}'", e.Message));
    }

    [Fact(Timeout = 120000)]
    public async Task PrivateGenerators_FitWithADeclaredDomain()
    {
        await Task.Yield();
        var aim = new AIMGenerator<double>(
            new AIMOptions<double> { Seed = 1, NumIterations = 2, DomainLowerBounds = Lower(), DomainUpperBounds = Upper() });
        aim.Fit(Data(), Columns(), 1);
        Assert.Equal(5, aim.Generate(5).Rows);

        var bayes = new BayesianNetworkSynthGenerator<double>(
            new BayesianNetworkSynthOptions<double> { Seed = 1, DomainLowerBounds = Lower(), DomainUpperBounds = Upper() });
        bayes.Fit(Data(), Columns(), 1);
        Assert.Equal(5, bayes.Generate(5).Rows);

        // Without the privacy mechanisms PrivBayes makes no claim, so the data may set the domain.
        new BayesianNetworkSynthGenerator<double>(
            new BayesianNetworkSynthOptions<double> { Seed = 1, EnableDifferentialPrivacy = false }).Fit(Data(), Columns(false), 1);
    }

    [Fact(Timeout = 120000)]
    public async Task PateGan_EncodingComesFromTheDeclaredDomainNotTheData()
    {
        await Task.Yield();
        var options = PateGan();
        options.DomainLowerBounds = new Vector<double>(new[] { -1.0, 0.0 });
        options.DomainUpperBounds = new Vector<double>(new[] { 0.5, 0.0 });
        var generator = new PATEGANGenerator<double>(Architecture(), options);
        generator.Fit(Data(), Columns(), epochs: 0);
        var encoded = generator.EncodeRows(Data());
        Assert.Equal(1.0 / 1.5, encoded[0, 0], 12);
        // 23/24 is above the declared maximum and is clipped to it.
        Assert.Equal(1.0, encoded[23, 0], 12);

        options.DomainUpperBounds = new Vector<double>(new[] { -2.0, 0.0 });
        Assert.Throws<ArgumentException>(() => generator.Fit(Data(), Columns(), epochs: 0));
        options.DomainUpperBounds = null;
        Assert.Throws<ArgumentException>(() => generator.Fit(Data(), Columns(), epochs: 0));
    }

    [Fact(Timeout = 120000)]
    public async Task PateGan_StatesEpsilonOnlyForADeclaredDomainAndStaysWithinIt()
    {
        await Task.Yield();
        var options = PateGan();
        options.DomainLowerBounds = Lower();
        options.DomainUpperBounds = Upper();
        var generator = new PATEGANGenerator<double>(Architecture(), options);
        generator.Fit(Data(), Columns(), epochs: 1000);
        Assert.InRange(generator.PrivacySpent, 1e-6, options.Epsilon);
        Assert.InRange(generator.IterationsTrained, 1, 999);
        Assert.Equal(true, generator.GetModelMetadata().AdditionalInfo["DifferentiallyPrivate"]);

        var undeclared = PateGan();
        undeclared.AllowNonPrivateTraining = true;
        var open = new PATEGANGenerator<double>(Architecture(), undeclared);
        open.Fit(Data(), Columns(), epochs: 1);
        Assert.Throws<InvalidOperationException>(() => open.PrivacySpent);
        AssertNoClaim(open.GetModelMetadata().AdditionalInfo);

        // A budget below the cost of one student step trains nothing, so the generator says so instead of overspending.
        options.Epsilon = 0.1;
        var poor = new PATEGANGenerator<double>(Architecture(), options);
        var error = Assert.Throws<InvalidOperationException>(() => poor.Fit(Data(), Columns(), epochs: 5));
        Assert.Contains("does not pay for one student step", error.Message);
        Assert.False(poor.IsFitted);
    }

    private static void AssertNoClaim(IDictionary<string, object> metadata)
    {
        Assert.Equal(false, metadata["DifferentiallyPrivate"]);
        Assert.False(metadata.ContainsKey("Epsilon"));
        Assert.False(metadata.ContainsKey("CumulativeEpsilon"));
        Assert.False(metadata.ContainsKey("PrivacySpent"));
    }
}
